"""Build the OSM inputs and HMM map matches for the slowdown analysis.

Stage 1 builds a *directed* drivable-road graph for Thoothukudi.  Its edges
retain OSM road hierarchy, length, geometry, and one-way attributes, which are
the inputs needed by the later GPS-to-road matching stages.  It also downloads
the surrounding buildings and amenity/land-use features so a later stage can
separate road effects from nearby destinations.

Run from the project root::

    python scripts/5_map_matching.py

The OSM download is cached in ``data/raw osm``.  Stage 2 uses the directed
GraphML road network and the Newson--Krumm Hidden Markov Model (HMM): candidate
edges are scored by GPS distance, transitions by route-distance disagreement,
and Viterbi selects the globally most probable edge sequence.  Matched CSVs
are written under ``data/matched gps`` with the input date/vehicle layout.
"""

from __future__ import annotations
import argparse
import csv
import json
import logging
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar
import geopandas as gpd
import networkx as nx
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point, box
from shapely.ops import substring


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_OSM_DATA_DIR = PROJECT_ROOT / "data" / "raw osm"
FINAL_GPS_DATA_DIR = PROJECT_ROOT / "data" / "final gps"
MATCHED_GPS_DATA_DIR = PROJECT_ROOT / "data" / "matched gps"
FINAL_OSM_DATA_DIR = PROJECT_ROOT / "data" / "final osm"
DEFAULT_OUTPUT_DIR = RAW_OSM_DATA_DIR
PLACE_NAME = "Thoothukudi, Tamil Nadu, India"

# The generic Nominatim query for "Thoothukudi" can resolve to Thoothukudi
# District instead of the city.  The fixed city centre and radius define the
# intended urban study area consistently and avoid querying the whole district.
THOOTHUKUDI_CITY_CENTRE = (8.7642, 78.1348)  # latitude, longitude
DEFAULT_STUDY_RADIUS_METRES = 10_000.0

GRAPH_FILE_NAME = "thoothukudi_city_drive.graphml"
MATCH_GRAPH_FILE_NAME = "thoothukudi_drive.graphml"
GEO_PACKAGE_FILE_NAME = "thoothukudi_city_context.gpkg"
METADATA_FILE_NAME = "thoothukudi_city_context_metadata.json"
DEFAULT_OVERPASS_URLS = (
    # This endpoint successfully returned the Thoothukudi road graph during
    # development while the two common defaults were unavailable.
    "https://maps.mail.ru/osm/tools/overpass/api",
    # Private.coffee operates a global Overpass cluster and is recommended as
    # an alternative when the default public endpoint is overloaded.
    "https://overpass.private.coffee/api",
    "https://overpass-api.de/api",
)
DEFAULT_MAX_RETRIES = 4
DEFAULT_RETRY_DELAY_SECONDS = 10.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60
# A city-wide building query can exceed the response window of a public
# Overpass server.  Roughly 5.5 km-square tiles keep each response manageable.
DEFAULT_FEATURE_TILE_SIZE_DEGREES = 0.05

# Newson--Krumm HMM controls.  GPS observations farther than this radius have
# no plausible road candidate.  All distance calculations use a local metric
# CRS after the OSM graph is projected.
DEFAULT_CANDIDATE_RADIUS_METRES = 100.0
DEFAULT_MAX_CANDIDATES = 8
DEFAULT_GPS_ACCURACY_METRES = 20.0
DEFAULT_TRANSITION_BETA_METRES = 50.0
DEFAULT_MAXIMUM_GAP_SECONDS = 300.0

MATCH_COLUMNS = (
    "MATCH STATUS",
    "MATCHED EDGE U",
    "MATCHED EDGE V",
    "MATCHED EDGE KEY",
    "MATCHED LATITUDE",
    "MATCHED LONGITUDE",
    "MATCH DISTANCE METRES",
)

LOGGER = logging.getLogger(__name__)
Result = TypeVar("Result")

# Relative speed hierarchy, not a legal limit or a slowdown threshold. Mixed
# edges use the lowest category because they can include multiple OSM ways.
ROAD_CLASS_GROUPS = {
    "living_street": (1, "Local access"), "residential": (1, "Local access"),
    "road": (1, "Local access"), "unclassified": (2, "Minor connector"),
    "tertiary": (2, "Minor connector"), "tertiary_link": (2, "Minor connector"),
    "secondary": (3, "Secondary arterial"), "secondary_link": (3, "Secondary arterial"),
    "primary": (4, "Primary arterial"), "primary_link": (4, "Primary arterial"),
    "trunk": (5, "Trunk route"), "trunk_link": (5, "Trunk route"),
}


def classify_road(value: Any) -> tuple[int, str]:
    """Classify OSM classes conservatively and reject unknown or empty values."""
    if isinstance(value, str):
        classes = [part.strip() for part in value.split(";") if part.strip()]
    elif isinstance(value, Iterable):
        classes = [str(part).strip() for part in value if str(part).strip()]
    else:
        classes = []
    if not classes or set(classes) - ROAD_CLASS_GROUPS.keys():
        raise ValueError(f"Missing or unknown road class: {value!r}")
    return min(ROAD_CLASS_GROUPS[item] for item in classes)


class OSMDownloadError(RuntimeError):
    """Raised when a transient OSM service error persists after retries."""


def import_osmnx() -> Any:
    """Import OSMnx only when the download is requested.

    Keeping the import here gives a direct installation hint instead of a less
    useful traceback when this script is run in a new analysis environment.
    """
    try:
        import osmnx as ox
    except ImportError as error:
        raise SystemExit(
            "OSMnx is required for map matching. Install it with "
            "`python -m pip install osmnx`."
        ) from error
    return ox


def is_retryable_osm_error(error: Exception) -> bool:
    """Return whether an OSM service failure is worth retrying.

    OSMnx's HTTP exception classes are intentionally not imported here because
    they are private implementation details and have changed between releases.
    The server status and network wording are stable and cover the public
    Overpass capacity failures (429/5xx) as well as connection timeouts.
    """
    message = str(error).lower()
    retryable_markers = (
        "429",
        "500",
        "502",
        "503",
        "504",
        "bad gateway",
        "gateway timeout",
        "at capacity",
        "queue is full",
        "connection error",
        "connection timed out",
        "read timed out",
    )
    retryable_exception_names = {
        "ConnectionError",
        "ConnectTimeout",
        "ReadTimeout",
        "Timeout",
        "ProxyError",
        "ResponseStatusCodeError",
    }
    return (
        error.__class__.__name__ in retryable_exception_names
        or any(marker in message for marker in retryable_markers)
    )


def retry_osm_request(
    request: Callable[[], Result],
    description: str,
    max_retries: int,
    retry_delay_seconds: float,
    before_attempt: Callable[[int], None] | None = None,
) -> Result:
    """Run one OSM request, using exponential backoff for overloaded servers."""
    for attempt in range(max_retries + 1):
        if before_attempt is not None:
            before_attempt(attempt)
        try:
            return request()
        except Exception as error:
            if not is_retryable_osm_error(error):
                raise
            if attempt == max_retries:
                raise OSMDownloadError(
                    f"Could not download {description} after {max_retries + 1} "
                    "attempts because the public OSM service remained busy. "
                    "Run this command again later, or use a local Overpass API "
                    "instance for repeated automated downloads."
                ) from error

            delay = retry_delay_seconds * (2**attempt)
            LOGGER.warning(
                "%s failed because the OSM service is busy (%s). Retrying in "
                "%.0f seconds (%d of %d retries).",
                description,
                error,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)

    # The loop always returns or raises; this is only for static type checkers.
    raise AssertionError("unreachable")


def retry_overpass_request(
    ox: Any,
    request: Callable[[], Result],
    description: str,
    max_retries: int,
    retry_delay_seconds: float,
    overpass_urls: tuple[str, ...],
) -> Result:
    """Retry an Overpass request and rotate endpoints after each failure."""
    if not overpass_urls:
        raise ValueError("At least one Overpass endpoint is required")

    def select_endpoint(attempt: int) -> None:
        endpoint = overpass_urls[attempt % len(overpass_urls)].rstrip("/")
        ox.settings.overpass_url = endpoint
        LOGGER.info("Using Overpass endpoint: %s", endpoint)

    return retry_osm_request(
        request,
        description,
        max_retries,
        retry_delay_seconds,
        before_attempt=select_endpoint,
    )


def polygon_parts(geometry: Any) -> Iterable[Any]:
    """Yield the polygon parts of a Polygon, MultiPolygon, or collection."""
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
        return
    for part in getattr(geometry, "geoms", ()):
        yield from polygon_parts(part)


def feature_query_tiles(boundary: Any, tile_size_degrees: float) -> list[Any]:
    """Split a city boundary into small polygons suitable for Overpass queries."""
    minimum_longitude, minimum_latitude, maximum_longitude, maximum_latitude = (
        boundary.bounds
    )
    tiles: list[Any] = []
    longitude = minimum_longitude
    while longitude < maximum_longitude:
        latitude = minimum_latitude
        next_longitude = min(longitude + tile_size_degrees, maximum_longitude)
        while latitude < maximum_latitude:
            next_latitude = min(latitude + tile_size_degrees, maximum_latitude)
            clipped = boundary.intersection(
                box(longitude, latitude, next_longitude, next_latitude)
            )
            tiles.extend(polygon_parts(clipped))
            latitude = next_latitude
        longitude = next_longitude
    return tiles


def city_study_boundary(radius_metres: float) -> Any:
    """Return a metre-accurate circular study boundary around Thoothukudi city."""
    latitude, longitude = THOOTHUKUDI_CITY_CENTRE
    centre = gpd.GeoDataFrame(
        geometry=[Point(longitude, latitude)], crs="EPSG:4326"
    )
    local_crs = centre.estimate_utm_crs()
    return centre.to_crs(local_crs).buffer(radius_metres).to_crs("EPSG:4326").iloc[0]


def is_empty_feature_result(error: Exception) -> bool:
    """Return whether OSMnx reports that a tile simply has no matching tags."""
    return error.__class__.__name__ == "InsufficientResponseError"


def download_tiled_features(
    ox: Any,
    boundary: Any,
    tags: dict[str, bool],
    description: str,
    max_retries: int,
    retry_delay_seconds: float,
    overpass_urls: tuple[str, ...],
    tile_size_degrees: float,
) -> gpd.GeoDataFrame:
    """Download one feature category tile-by-tile and remove boundary duplicates."""
    tiles = feature_query_tiles(boundary, tile_size_degrees)
    LOGGER.info("Downloading %s in %d spatial tiles", description, len(tiles))
    feature_frames: list[gpd.GeoDataFrame] = []
    for tile_number, tile in enumerate(tiles, start=1):
        try:
            features = retry_overpass_request(
                ox,
                lambda tile=tile: ox.features_from_polygon(tile, tags=tags),
                f"{description} (tile {tile_number} of {len(tiles)})",
                max_retries,
                retry_delay_seconds,
                overpass_urls,
            )
        except Exception as error:
            if is_empty_feature_result(error):
                continue
            raise
        feature_frames.append(features)

    if not feature_frames:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    merged = gpd.GeoDataFrame(
        pd.concat(feature_frames), geometry="geometry", crs=feature_frames[0].crs
    )
    # Features intersecting a tile boundary can be returned by both neighbours.
    return merged.loc[~merged.index.duplicated(keep="first")]


def configure_osmnx(ox: Any, request_timeout_seconds: int) -> None:
    """Keep the OSM tags used for matching when OSMnx builds the graph."""
    required_tags = {
        "access",
        "bridge",
        "highway",
        "junction",
        "lanes",
        "maxspeed",
        "name",
        "oneway",
        "ref",
        "service",
        "surface",
        "tunnel",
    }
    ox.settings.useful_tags_way = sorted(
        set(ox.settings.useful_tags_way).union(required_tags)
    )
    # OSMnx otherwise checks an endpoint's status page and may wait in its
    # queue indefinitely.  Requests are sequential and have our own bounded
    # endpoint failover, so a direct request with a 60-second timeout is safer.
    ox.settings.overpass_rate_limit = False
    ox.settings.requests_timeout = request_timeout_seconds


def normalise_road_class(value: Any) -> str | None:
    """Return one readable hierarchy value from an OSM ``highway`` tag."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Iterable):
        values = [str(item) for item in value if item is not None]
        return ";".join(values) if values else None
    return str(value)


def enrich_road_attributes(graph: Any) -> None:
    """Add explicit hierarchy and direction fields without changing topology."""
    for source, target, key, attributes in graph.edges(keys=True, data=True):
        attributes["road_class"] = normalise_road_class(attributes.get("highway"))
        oneway = attributes.get("oneway", False)
        attributes["is_oneway"] = (
            oneway.strip().lower() in {"1", "true", "yes", "-1"}
            if isinstance(oneway, str)
            else bool(oneway)
        )
        # The graph itself is directed.  These fields make that direction clear
        # when road segments are viewed outside NetworkX/OSMnx.
        attributes["from_node"] = str(source)
        attributes["to_node"] = str(target)
        attributes["edge_key"] = int(key)


def serialise_non_scalar_attributes(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Make OSM list/dict tags safe to write to a GeoPackage attribute field."""
    result = frame.copy()
    geometry_column = result.geometry.name
    for column in result.columns:
        if column == geometry_column or result[column].dtype != "object":
            continue

        def serialise(value: Any) -> Any:
            if isinstance(value, dict):
                return json.dumps(value, sort_keys=True)
            if isinstance(value, (list, tuple, set)):
                return ";".join(str(item) for item in value)
            return value

        result[column] = result[column].map(serialise)
    return result


def graph_layers(ox: Any, graph: Any) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return intersections and directed road-segment layers for GIS export."""
    nodes, edges = ox.graph_to_gdfs(graph, nodes=True, edges=True, fill_edge_geometry=True)
    intersections = nodes.reset_index()
    road_segments = edges.reset_index()
    return (
        serialise_non_scalar_attributes(intersections),
        serialise_non_scalar_attributes(road_segments),
    )


def download_context_layers(
    ox: Any,
    boundary: Any,
    max_retries: int,
    retry_delay_seconds: float,
    overpass_urls: tuple[str, ...],
    feature_tile_size_degrees: float,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Download buildings and nearby features relevant to traffic activity."""
    buildings = download_tiled_features(
        ox,
        boundary,
        {"building": True},
        "building footprints",
        max_retries,
        retry_delay_seconds,
        overpass_urls,
        feature_tile_size_degrees,
    )
    amenities_and_landuse = download_tiled_features(
        ox,
        boundary,
        {"amenity": True, "landuse": True},
        "amenity and land-use features",
        max_retries,
        retry_delay_seconds,
        overpass_urls,
        feature_tile_size_degrees,
    )
    return (
        serialise_non_scalar_attributes(buildings.reset_index()),
        serialise_non_scalar_attributes(amenities_and_landuse.reset_index()),
    )


def write_geopackage(
    destination: Path,
    intersections: gpd.GeoDataFrame,
    road_segments: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    amenities_and_landuse: gpd.GeoDataFrame,
) -> None:
    """Write all exported spatial data atomically as layers in one GeoPackage."""
    temporary_destination = destination.with_name(f".{destination.stem}.tmp.gpkg")
    if temporary_destination.exists():
        temporary_destination.unlink()

    layers = (
        ("intersections", intersections),
        ("road_segments", road_segments),
        ("buildings", buildings),
        ("amenities_landuse", amenities_and_landuse),
    )
    for position, (layer_name, layer) in enumerate(layers):
        layer.to_file(
            temporary_destination,
            layer=layer_name,
            driver="GPKG",
            mode="w" if position == 0 else "a",
            index=False,
        )
    temporary_destination.replace(destination)


def write_metadata(
    destination: Path,
    graph: Any,
    buildings: gpd.GeoDataFrame,
    amenities_and_landuse: gpd.GeoDataFrame,
    study_radius_metres: float,
) -> None:
    """Record counts and provenance alongside the downloaded artifacts."""
    metadata = {
        "place": PLACE_NAME,
        "study_area": {
            "centre_latitude": THOOTHUKUDI_CITY_CENTRE[0],
            "centre_longitude": THOOTHUKUDI_CITY_CENTRE[1],
            "radius_metres": study_radius_metres,
        },
        "network_type": "drive",
        "graph_is_directed": graph.is_directed(),
        "nodes": graph.number_of_nodes(),
        "directed_road_segments": graph.number_of_edges(),
        "buildings": len(buildings),
        "amenities_and_landuse_features": len(amenities_and_landuse),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "files": {
            "graph": GRAPH_FILE_NAME,
            "spatial_layers": GEO_PACKAGE_FILE_NAME,
        },
    }
    temporary_destination = destination.with_name(f".{destination.name}.tmp")
    temporary_destination.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_destination.replace(destination)


def output_is_complete(output_dir: Path) -> bool:
    """Return whether this stage has already downloaded all of its artifacts."""
    return all(
        (output_dir / file_name).is_file()
        for file_name in (GRAPH_FILE_NAME, GEO_PACKAGE_FILE_NAME, METADATA_FILE_NAME)
    )


def save_graph(ox: Any, graph: Any, destination: Path) -> None:
    """Save the graph atomically so feature-query retries need not repeat it."""
    temporary_graph = destination.with_name(f".{destination.name}.tmp")
    ox.save_graphml(graph, filepath=temporary_graph)
    temporary_graph.replace(destination)


def obtain_road_network(
    output_dir: Path,
    refresh: bool = False,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
    overpass_urls: tuple[str, ...] = DEFAULT_OVERPASS_URLS,
    feature_tile_size_degrees: float = DEFAULT_FEATURE_TILE_SIZE_DEGREES,
    study_radius_metres: float = DEFAULT_STUDY_RADIUS_METRES,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> None:
    """Download and persist all Stage 1 OSM inputs for Thoothukudi."""
    if output_is_complete(output_dir) and not refresh:
        LOGGER.info("Using cached OSM Stage 1 artifacts in %s", output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    ox = import_osmnx()
    configure_osmnx(ox, request_timeout_seconds)

    LOGGER.info(
        "Using a %.0f km radius around the Thoothukudi city centre",
        study_radius_metres / 1_000,
    )
    boundary = city_study_boundary(study_radius_metres)
    graph_destination = output_dir / GRAPH_FILE_NAME
    if graph_destination.is_file() and not refresh:
        LOGGER.info("Using cached directed drivable road network")
        graph = ox.load_graphml(filepath=graph_destination)
    else:
        LOGGER.info("Downloading directed drivable road network")
        graph = retry_overpass_request(
            ox,
            lambda: ox.graph_from_polygon(
                boundary,
                network_type="drive",
                simplify=True,
                retain_all=True,
                truncate_by_edge=True,
            ),
            "the directed drivable road network",
            max_retries,
            retry_delay_seconds,
            overpass_urls,
        )
        enrich_road_attributes(graph)
        save_graph(ox, graph, graph_destination)

    enrich_road_attributes(graph)
    intersections, road_segments = graph_layers(ox, graph)

    LOGGER.info("Downloading buildings, amenities, and land-use features")
    buildings, amenities_and_landuse = download_context_layers(
        ox,
        boundary,
        max_retries,
        retry_delay_seconds,
        overpass_urls,
        feature_tile_size_degrees,
    )

    write_geopackage(
        output_dir / GEO_PACKAGE_FILE_NAME,
        intersections,
        road_segments,
        buildings,
        amenities_and_landuse,
    )
    write_metadata(
        output_dir / METADATA_FILE_NAME,
        graph,
        buildings,
        amenities_and_landuse,
        study_radius_metres,
    )
    LOGGER.info(
        "Saved %d intersections, %d directed road segments, %d buildings, and "
        "%d amenity/land-use features to %s",
        len(intersections),
        len(road_segments),
        len(buildings),
        len(amenities_and_landuse),
        output_dir,
    )


@dataclass(frozen=True)
class Candidate:
    """A directed edge on which one GPS observation could lie."""

    source: Any
    target: Any
    key: Any
    edge_length_metres: float
    position_fraction: float
    distance_metres: float
    snapped_x: float
    snapped_y: float

    @property
    def distance_from_start_metres(self) -> float:
        """Return distance along the directed edge from its source node."""
        return self.position_fraction * self.edge_length_metres

    @property
    def distance_to_end_metres(self) -> float:
        """Return distance along the directed edge to its target node."""
        return self.edge_length_metres - self.distance_from_start_metres


@dataclass(frozen=True)
class GPSObservation:
    """One valid GPS record converted to the graph's projected CRS."""

    row_index: int
    timestamp: datetime
    x: float
    y: float


def parse_gps_timestamp(value: str) -> datetime:
    """Parse the timestamp formats emitted by the earlier GPS pipeline."""
    value = value.strip()
    for timestamp_format in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, timestamp_format)
        except ValueError:
            pass
    raise ValueError(f"invalid DEVICE TIMESTAMP: {value!r}")


class NewsonKrummMatcher:
    """Match GPS observations to a directed road graph with an HMM/Viterbi."""

    def __init__(
        self,
        ox: Any,
        graph: Any,
        candidate_radius_metres: float,
        max_candidates: int,
        gps_accuracy_metres: float,
        transition_beta_metres: float,
    ) -> None:
        if candidate_radius_metres <= 0 or gps_accuracy_metres <= 0:
            raise ValueError("candidate radius and GPS accuracy must be positive")
        if max_candidates < 1 or transition_beta_metres <= 0:
            raise ValueError("max candidates and transition beta must be positive")

        self.graph = ox.project_graph(graph)
        self.candidate_radius_metres = candidate_radius_metres
        self.max_candidates = max_candidates
        self.gps_accuracy_metres = gps_accuracy_metres
        self.transition_beta_metres = transition_beta_metres
        self.to_projected = Transformer.from_crs(
            "EPSG:4326", self.graph.graph["crs"], always_xy=True
        )
        self.to_wgs84 = Transformer.from_crs(
            self.graph.graph["crs"], "EPSG:4326", always_xy=True
        )
        self.edges = ox.graph_to_gdfs(
            self.graph, nodes=False, edges=True, fill_edge_geometry=True
        )
        self.edge_index = self.edges.sindex
        self.shortest_path_cache: dict[tuple[Any, Any], float | None] = {}

    def candidates(self, observation: GPSObservation) -> list[Candidate]:
        """Return the nearest directed road edges within the search radius."""
        point = Point(observation.x, observation.y)
        candidate_positions = self.edge_index.query(point.buffer(self.candidate_radius_metres))
        matches: list[Candidate] = []
        for position in candidate_positions:
            edge = self.edges.iloc[position]
            geometry = edge.geometry
            geometry_length = geometry.length
            if geometry_length == 0:
                continue
            projected_distance = geometry.project(point)
            snapped_point = geometry.interpolate(projected_distance)
            distance_metres = point.distance(snapped_point)
            if distance_metres > self.candidate_radius_metres:
                continue
            source, target, key = self.edges.index[position]
            matches.append(
                Candidate(
                    source=source,
                    target=target,
                    key=key,
                    edge_length_metres=float(edge["length"]),
                    position_fraction=projected_distance / geometry_length,
                    distance_metres=distance_metres,
                    snapped_x=snapped_point.x,
                    snapped_y=snapped_point.y,
                )
            )
        return sorted(matches, key=lambda candidate: candidate.distance_metres)[
            : self.max_candidates
        ]

    def emission_log_probability(self, candidate: Candidate) -> float:
        """Log Gaussian likelihood of observing the GPS point from this edge."""
        normalised_distance = candidate.distance_metres / self.gps_accuracy_metres
        return -0.5 * normalised_distance**2

    def shortest_path_distance(self, source: Any, target: Any) -> float | None:
        """Return directed shortest-path length, caching repeated node pairs."""
        if source == target:
            return 0.0
        cache_key = (source, target)
        if cache_key not in self.shortest_path_cache:
            if len(self.shortest_path_cache) >= 250_000:
                self.shortest_path_cache.clear()
            try:
                self.shortest_path_cache[cache_key] = float(
                    nx.shortest_path_length(
                        self.graph, source, target, weight="length"
                    )
                )
            except nx.NetworkXNoPath:
                self.shortest_path_cache[cache_key] = None
        return self.shortest_path_cache[cache_key]

    def route_distance(self, previous: Candidate, current: Candidate) -> float | None:
        """Return the legal directed route distance between two edge positions."""
        if (
            previous.source == current.source
            and previous.target == current.target
            and previous.key == current.key
            and current.distance_from_start_metres >= previous.distance_from_start_metres
        ):
            return current.distance_from_start_metres - previous.distance_from_start_metres

        middle_distance = self.shortest_path_distance(previous.target, current.source)
        if middle_distance is None:
            return None
        return (
            previous.distance_to_end_metres
            + middle_distance
            + current.distance_from_start_metres
        )

    def transition_log_probability(
        self,
        previous: Candidate,
        current: Candidate,
        observed_distance_metres: float,
    ) -> float:
        """Log Newson--Krumm transition score based on route-distance error."""
        route_distance = self.route_distance(previous, current)
        if route_distance is None:
            return -math.inf
        route_discrepancy = abs(route_distance - observed_distance_metres)
        return -route_discrepancy / self.transition_beta_metres

    @staticmethod
    def observation_distance(previous: GPSObservation, current: GPSObservation) -> float:
        """Return the straight-line distance between two projected GPS fixes."""
        return math.hypot(current.x - previous.x, current.y - previous.y)

    def decode_viterbi(
        self, candidate_sets: list[list[Candidate]], observations: list[GPSObservation]
    ) -> list[Candidate | None]:
        """Globally select the most probable candidate sequence with Viterbi.

        A directed graph can have disconnected components.  If no legal
        transition exists between two otherwise valid candidate sets, the HMM
        starts a fresh sequence at that observation instead of forcing an
        impossible route across components.
        """
        matched: list[Candidate | None] = [None] * len(observations)
        start = 0
        while start < len(observations):
            scores = [self.emission_log_probability(candidate) for candidate in candidate_sets[start]]
            back_pointers: list[list[int]] = [[-1] * len(scores)]
            end = start + 1

            while end < len(observations):
                observed_distance = self.observation_distance(
                    observations[end - 1], observations[end]
                )
                next_scores: list[float] = []
                next_back_pointers: list[int] = []
                for current in candidate_sets[end]:
                    transitions = [
                        previous_score
                        + self.transition_log_probability(
                            candidate_sets[end - 1][previous_index],
                            current,
                            observed_distance,
                        )
                        for previous_index, previous_score in enumerate(scores)
                    ]
                    best_previous = max(range(len(transitions)), key=transitions.__getitem__)
                    best_score = transitions[best_previous]
                    next_scores.append(
                        best_score + self.emission_log_probability(current)
                    )
                    next_back_pointers.append(best_previous)

                if all(math.isinf(score) and score < 0 for score in next_scores):
                    break
                scores = next_scores
                back_pointers.append(next_back_pointers)
                end += 1

            candidate_index = max(range(len(scores)), key=scores.__getitem__)
            for local_index in range(len(back_pointers) - 1, -1, -1):
                matched[start + local_index] = candidate_sets[start + local_index][candidate_index]
                candidate_index = back_pointers[local_index][candidate_index]
            start = end
        return matched

    def match(self, observations: list[GPSObservation], maximum_gap_seconds: float) -> dict[int, Candidate]:
        """Map-match observations, splitting only on missing candidates or gaps."""
        candidates_by_observation = [self.candidates(observation) for observation in observations]
        matched_by_row: dict[int, Candidate] = {}
        segment_start: int | None = None

        def decode_segment(start: int, end: int) -> None:
            segment_observations = observations[start:end]
            selected = self.decode_viterbi(
                candidates_by_observation[start:end], segment_observations
            )
            for observation, candidate in zip(segment_observations, selected, strict=True):
                if candidate is not None:
                    matched_by_row[observation.row_index] = candidate

        for index, observation in enumerate(observations):
            previous = observations[index - 1] if index else None
            has_gap = (
                previous is not None
                and (
                    observation.row_index != previous.row_index + 1
                    or (observation.timestamp - previous.timestamp).total_seconds() < 0
                    or (observation.timestamp - previous.timestamp).total_seconds()
                    > maximum_gap_seconds
                )
            )
            if has_gap and segment_start is not None:
                decode_segment(segment_start, index)
                segment_start = None
            if not candidates_by_observation[index]:
                if segment_start is not None:
                    decode_segment(segment_start, index)
                    segment_start = None
                continue
            if segment_start is None:
                segment_start = index
        if segment_start is not None:
            decode_segment(segment_start, len(observations))
        return matched_by_row

    def snapped_latitude_longitude(self, candidate: Candidate) -> tuple[float, float]:
        """Convert a projected snapped candidate point back to WGS84."""
        longitude, latitude = self.to_wgs84.transform(candidate.snapped_x, candidate.snapped_y)
        return latitude, longitude


def read_observations(
    rows: list[dict[str, str]], matcher: NewsonKrummMatcher
) -> list[GPSObservation]:
    """Return valid CSV observations in source order, projected for matching."""
    observations: list[GPSObservation] = []
    for row_index, row in enumerate(rows):
        try:
            latitude = float(row["LATITUDE"])
            longitude = float(row["LONGITUDE"])
            timestamp = parse_gps_timestamp(row["DEVICE TIMESTAMP"])
        except (KeyError, TypeError, ValueError):
            continue
        x, y = matcher.to_projected.transform(longitude, latitude)
        observations.append(GPSObservation(row_index, timestamp, x, y))
    return observations


def matched_row_values(
    candidate: Candidate | None, matcher: NewsonKrummMatcher
) -> dict[str, str]:
    """Return CSV fields for one decoded candidate, or an explicit no-match."""
    if candidate is None:
        return {
            "MATCH STATUS": "unmatched",
            "MATCHED EDGE U": "",
            "MATCHED EDGE V": "",
            "MATCHED EDGE KEY": "",
            "MATCHED LATITUDE": "",
            "MATCHED LONGITUDE": "",
            "MATCH DISTANCE METRES": "",
        }
    latitude, longitude = matcher.snapped_latitude_longitude(candidate)
    return {
        "MATCH STATUS": "matched",
        "MATCHED EDGE U": str(candidate.source),
        "MATCHED EDGE V": str(candidate.target),
        "MATCHED EDGE KEY": str(candidate.key),
        "MATCHED LATITUDE": f"{latitude:.7f}",
        "MATCHED LONGITUDE": f"{longitude:.7f}",
        "MATCH DISTANCE METRES": f"{candidate.distance_metres:.2f}",
    }


def match_file(source_file: Path, destination_file: Path, matcher: NewsonKrummMatcher, maximum_gap_seconds: float) -> tuple[int, int]:
    """Viterbi-match one GPS CSV and return its matched and total record counts."""
    with source_file.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"GPS file has no header: {source_file}")
        required = {"DEVICE TIMESTAMP", "LATITUDE", "LONGITUDE"}
        if not required.issubset(reader.fieldnames):
            raise ValueError(f"GPS file is missing {sorted(required)}: {source_file}")
        rows = list(reader)
        fieldnames = list(reader.fieldnames)

    observations = read_observations(rows, matcher)
    matches = matcher.match(observations, maximum_gap_seconds)
    output_fields = fieldnames + [column for column in MATCH_COLUMNS if column not in fieldnames]
    destination_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_destination = destination_file.with_name(f".{destination_file.name}.tmp")
    with temporary_destination.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=output_fields)
        writer.writeheader()
        for row_index, row in enumerate(rows):
            writer.writerow(row | matched_row_values(matches.get(row_index), matcher))
    temporary_destination.replace(destination_file)
    return len(matches), len(rows)


def map_match_all_files(
    raw_osm_dir: Path,
    input_dir: Path,
    output_dir: Path,
    candidate_radius_metres: float,
    max_candidates: int,
    gps_accuracy_metres: float,
    transition_beta_metres: float,
    maximum_gap_seconds: float,
    rematch: bool,
) -> None:
    """Map-match every final GPS file using the cached directed OSM graph."""
    graph_file = raw_osm_dir / MATCH_GRAPH_FILE_NAME
    if not graph_file.is_file():
        raise FileNotFoundError(
            f"Extended directed road graph not found: {graph_file}. "
            "The city graph alone does not cover the GPS routes."
        )
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Final GPS directory not found: {input_dir}")

    ox = import_osmnx()
    LOGGER.info("Loading extended road graph: %s", graph_file)
    graph = ox.load_graphml(filepath=graph_file)
    matcher = NewsonKrummMatcher(
        ox,
        graph,
        candidate_radius_metres,
        max_candidates,
        gps_accuracy_metres,
        transition_beta_metres,
    )
    source_files = sorted(input_dir.rglob("*.csv"))
    if not source_files:
        raise ValueError(f"No GPS CSV files found under {input_dir}")

    total_matched = total_rows = 0
    for file_number, source_file in enumerate(source_files, start=1):
        relative_path = source_file.relative_to(input_dir)
        destination_file = output_dir / relative_path
        if destination_file.is_file() and not rematch:
            LOGGER.info("Keeping existing match: %s", relative_path)
            continue
        matched, rows = match_file(
            source_file, destination_file, matcher, maximum_gap_seconds
        )
        total_matched += matched
        total_rows += rows
        LOGGER.info(
            "Matched %s (%d/%d rows; file %d of %d)",
            relative_path,
            matched,
            rows,
            file_number,
            len(source_files),
        )
    LOGGER.info(
        "Map matching complete: %d/%d GPS records matched into %s",
        total_matched,
        total_rows,
        output_dir,
    )


def write_segment_table(edges: gpd.GeoDataFrame, segments: gpd.GeoDataFrame, destination: Path) -> None:
    """Write one row per directed segment with its original edge length."""
    edge_lengths = edges.reindex(columns=["u", "v", "key", "geometry_length_m", "road_class", "maxspeed"]).copy()
    edge_lengths["road_class"] = edge_lengths["road_class"].map(normalise_road_class)
    edge_lengths["maxspeed"] = edge_lengths["maxspeed"].map(
        lambda value: None if value is None or (isinstance(value, float) and math.isnan(value)) else normalise_road_class(value)
    )
    categories = edge_lengths["road_class"].map(classify_road)
    edge_lengths["category_rank"] = categories.map(lambda value: value[0])
    edge_lengths["category"] = categories.map(lambda value: value[1])
    table = segments[["u", "v", "key", "segment_count", "length_m", "segment_id"]].merge(
        edge_lengths, on=["u", "v", "key"], how="left", validate="many_to_one", sort=False
    )
    if table["geometry_length_m"].isna().any():
        raise ValueError("A segment has no corresponding original edge")
    table = table[["u", "v", "key", "geometry_length_m", "segment_count", "length_m", "segment_id", "road_class", "category_rank", "category", "maxspeed"]]
    table.columns = ["U", "V", "KEY", "EDGE LENGTH (m)", "NUMBER OF SEGMENTS", "SEGMENT LENGTH (m)", "SEGMENT ID", "ROAD CLASS", "ROAD CATEGORY RANK", "ROAD CATEGORY", "OSM MAXSPEED"]
    temporary = destination.with_name(f".{destination.name}.tmp")
    table.to_csv(temporary, index=False, float_format="%.6f")
    temporary.replace(destination)


def build_edge_segments(raw_osm_dir: Path, final_osm_dir: Path, target_length: float) -> tuple[dict, Transformer]:
    """Measure and split each directed edge in the projected graph's metre CRS."""
    ox = import_osmnx()
    graph = ox.project_graph(ox.load_graphml(raw_osm_dir / MATCH_GRAPH_FILE_NAME))
    edges = ox.graph_to_gdfs(graph, nodes=False, fill_edge_geometry=True)
    if not graph.is_directed() or not edges.crs.is_projected or any(abs(axis.unit_conversion_factor - 1) > 1e-9 for axis in edges.crs.axis_info):
        raise ValueError("The road graph must be directed and projected in metres")
    lengths = edges.geometry.length
    stats = {
        "graph": MATCH_GRAPH_FILE_NAME,
        "crs": str(edges.crs),
        "edge_count": len(edges),
        "target_segment_length_metres": target_length,
        "minimum_metres": float(lengths.min()),
        "median_metres": float(lengths.median()),
        "percentile_75_metres": float(lengths.quantile(0.75)),
        "percentile_90_metres": float(lengths.quantile(0.90)),
        "maximum_metres": float(lengths.max()),
        "edges_over_100_metres": int((lengths > 100).sum()),
        "edges_over_150_metres": int((lengths > 150).sum()),
        "edges_over_200_metres": int((lengths > 200).sum()),
    }
    LOGGER.info("Edge length distribution before splitting: %s", json.dumps(stats))
    indexed = edges.reset_index()
    indexed["geometry_length_m"] = lengths.to_numpy()
    indexed["segment_count"] = [max(1, math.ceil(length / target_length)) for length in lengths]
    segment_rows = []
    lookup = {}
    for row in indexed.itertuples(index=False):
        geometry = row.geometry
        length = row.geometry_length_m
        count = row.segment_count
        edge_id = (int(row.u), int(row.v), int(row.key))
        lookup[edge_id] = (geometry, length, count)
        for index in range(count):
            start, end = length * index / count, length * (index + 1) / count
            # Preserve zero-length edge geometry as a degenerate line.
            piece = substring(geometry, start, end) if length else geometry
            segment_rows.append({"segment_id": f"{row.u}_{row.v}_{row.key}_{index}", "u": row.u, "v": row.v, "key": row.key, "segment_index": index, "segment_count": count, "start_m": start, "end_m": end, "length_m": end - start, "geometry": piece})
    segments = gpd.GeoDataFrame(segment_rows, geometry="geometry", crs=edges.crs)
    stats["segment_count"] = len(segments)
    final_osm_dir.mkdir(parents=True, exist_ok=True)
    destination = final_osm_dir / "road_segments.gpkg"
    temporary = final_osm_dir / ".road_segments.tmp.gpkg"
    if temporary.exists():
        temporary.unlink()
    serialise_non_scalar_attributes(indexed).to_file(temporary, layer="edges", driver="GPKG", index=False)
    segments.to_file(temporary, layer="segments", driver="GPKG", mode="a", index=False)
    temporary.replace(destination)
    write_segment_table(indexed, segments, final_osm_dir / "edge_segments.csv")
    (final_osm_dir / "edge_length_statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return lookup, Transformer.from_crs("EPSG:4326", edges.crs, always_xy=True)


def assign_segment_ids(matched_dir: Path, lookup: dict, transformer: Transformer) -> None:
    """Annotate existing matched CSVs by linear reference to their directed edge."""
    files = sorted(matched_dir.rglob("*.csv"))
    if not files:
        raise ValueError(f"No matched GPS files found under {matched_dir}")
    total = assigned = invalid = 0
    for number, path in enumerate(files, 1):
        temporary = path.with_name(f".{path.name}.segments.tmp")
        with path.open(newline="", encoding="utf-8-sig", buffering=1024 * 1024) as source:
            reader = csv.DictReader(source)
            required = {"MATCH STATUS", "MATCHED EDGE U", "MATCHED EDGE V", "MATCHED EDGE KEY", "MATCHED LATITUDE", "MATCHED LONGITUDE"}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError(f"Missing matching columns in {path}")
            columns = list(reader.fieldnames)
            if "SEGMENT ID" not in columns:
                columns.append("SEGMENT ID")
            with temporary.open("w", newline="", encoding="utf-8", buffering=1024 * 1024) as output:
                writer = csv.DictWriter(output, fieldnames=columns)
                writer.writeheader()
                for row in reader:
                    total += 1
                    row["SEGMENT ID"] = ""
                    if row["MATCH STATUS"] == "matched":
                        try:
                            edge = tuple(int(row[column]) for column in ("MATCHED EDGE U", "MATCHED EDGE V", "MATCHED EDGE KEY"))
                            geometry, length, count = lookup[edge]
                            lat, lon = float(row["MATCHED LATITUDE"]), float(row["MATCHED LONGITUDE"])
                            if not math.isfinite(lat) or not math.isfinite(lon):
                                raise ValueError("non-finite coordinate")
                            x, y = transformer.transform(lon, lat)
                            distance = geometry.project(Point(x, y))
                            index = min(count - 1, int(distance * count / length)) if length else 0
                            row["SEGMENT ID"] = f"{edge[0]}_{edge[1]}_{edge[2]}_{index}"
                            assigned += 1
                        except (KeyError, ValueError, TypeError, OverflowError):
                            invalid += 1
                    writer.writerow(row)
        temporary.replace(path)
        if number % 100 == 0 or number == len(files):
            LOGGER.info("Assigned segment IDs in %d/%d files", number, len(files))
    LOGGER.info("Segment assignment: %d assigned of %d rows; %d matched rows had invalid coordinates or unknown edges", assigned, total, invalid)


def assign_road_categories(matched_dir: Path, segment_table: Path) -> None:
    """Add parent-edge categories to matched rows, leaving unmatched rows blank."""
    attributes = {}
    with segment_table.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            key = (row["U"], row["V"], row["KEY"])
            road = row["ROAD CLASS"]
            rank, name = classify_road(road)
            values = (road, str(rank), name)
            if key in attributes and attributes[key] != values:
                raise ValueError(f"Inconsistent categories for edge {key}")
            attributes[key] = values
    files = sorted(matched_dir.rglob("*.csv"))
    if not files:
        raise ValueError(f"No matched GPS files found under {matched_dir}")
    columns_added = ("ROAD CLASS", "ROAD CATEGORY RANK", "ROAD CATEGORY")
    total = matched = assigned = 0
    for number, path in enumerate(files, 1):
        temporary = path.with_name(f".{path.name}.categories.tmp")
        try:
            with path.open(newline="", encoding="utf-8-sig", buffering=1024 * 1024) as source:
                reader = csv.DictReader(source)
                required = {"MATCH STATUS", "MATCHED EDGE U", "MATCHED EDGE V", "MATCHED EDGE KEY"}
                if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                    raise ValueError(f"Missing matching columns in {path}")
                columns = list(reader.fieldnames)
                columns.extend(col for col in columns_added if col not in columns)
                with temporary.open("w", newline="", encoding="utf-8", buffering=1024 * 1024) as output:
                    writer = csv.DictWriter(output, fieldnames=columns)
                    writer.writeheader()
                    for row in reader:
                        total += 1
                        values = ("", "", "")
                        if row["MATCH STATUS"] == "matched":
                            matched += 1
                            key = tuple(row[col] for col in ("MATCHED EDGE U", "MATCHED EDGE V", "MATCHED EDGE KEY"))
                            values = attributes.get(key, values)
                            assigned += bool(values[0])
                        row.update(zip(columns_added, values))
                        writer.writerow(row)
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
        if number % 100 == 0 or number == len(files):
            LOGGER.info("Assigned road categories in %d/%d files", number, len(files))
    LOGGER.info("Road categories: %d assigned of %d matched rows (%d total); %d matched edges not found", assigned, matched, total, matched - assigned)


def parse_arguments() -> argparse.Namespace:
    """Parse the small command-line interface for this acquisition stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory for OSM artifacts (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="query OSM again even when cached Stage 1 artifacts exist",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="retries per transient OSM request (default: %(default)s)",
    )
    parser.add_argument(
        "--retry-delay-seconds",
        type=float,
        default=DEFAULT_RETRY_DELAY_SECONDS,
        help="initial retry delay; it doubles each retry (default: %(default)s)",
    )
    parser.add_argument(
        "--overpass-url",
        action="append",
        metavar="URL",
        help=(
            "Overpass API base URL to use; repeat for fallback endpoints. "
            "Defaults to maps.mail.ru, Private.coffee, then overpass-api.de."
        ),
    )
    parser.add_argument(
        "--feature-tile-size-degrees",
        type=float,
        default=DEFAULT_FEATURE_TILE_SIZE_DEGREES,
        help="maximum width/height of each feature query tile (default: %(default)s)",
    )
    parser.add_argument(
        "--study-radius-metres",
        type=float,
        default=DEFAULT_STUDY_RADIUS_METRES,
        help="radius around the Thoothukudi city centre (default: %(default)s)",
    )
    parser.add_argument(
        "--request-timeout-seconds",
        type=int,
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
        help="maximum time to wait for an individual OSM HTTP response (default: %(default)s)",
    )
    parser.add_argument(
        "--input-gps-dir",
        type=Path,
        default=FINAL_GPS_DATA_DIR,
        help=f"GPS files to match (default: {FINAL_GPS_DATA_DIR})",
    )
    parser.add_argument(
        "--matched-gps-dir",
        type=Path,
        default=MATCHED_GPS_DATA_DIR,
        help=f"matched GPS output directory (default: {MATCHED_GPS_DATA_DIR})",
    )
    parser.add_argument(
        "--skip-map-matching",
        action="store_true",
        help="obtain/check raw OSM data without writing matched GPS files",
    )
    parser.add_argument("--target-segment-metres", type=float, default=200.0, help="maximum target length for equal-sized directed edge segments (default: 200)")
    parser.add_argument("--final-osm-dir", type=Path, default=FINAL_OSM_DATA_DIR, help="output directory for measured edges and segments")
    parser.add_argument("--skip-segmentation", action="store_true", help="skip segment creation and GPS segment assignment")
    parser.add_argument("--annotate-road-categories-only", action="store_true", help="annotate existing matched GPS files from the existing segment table")
    parser.add_argument(
        "--rematch",
        action="store_true",
        help="overwrite existing matched GPS files instead of resuming",
    )
    parser.add_argument(
        "--candidate-radius-metres",
        type=float,
        default=DEFAULT_CANDIDATE_RADIUS_METRES,
        help="maximum GPS-to-road candidate distance (default: %(default)s)",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=DEFAULT_MAX_CANDIDATES,
        help="directed edge candidates retained per GPS observation (default: %(default)s)",
    )
    parser.add_argument(
        "--gps-accuracy-metres",
        type=float,
        default=DEFAULT_GPS_ACCURACY_METRES,
        help="GPS standard deviation for the HMM emission model (default: %(default)s)",
    )
    parser.add_argument(
        "--transition-beta-metres",
        type=float,
        default=DEFAULT_TRANSITION_BETA_METRES,
        help="route-discrepancy scale for HMM transitions (default: %(default)s)",
    )
    parser.add_argument(
        "--maximum-gap-seconds",
        type=float,
        default=DEFAULT_MAXIMUM_GAP_SECONDS,
        help="split HMM trajectories at longer GPS gaps (default: %(default)s)",
    )
    arguments = parser.parse_args()
    if arguments.max_retries < 0:
        parser.error("--max-retries must be zero or greater")
    if arguments.retry_delay_seconds <= 0:
        parser.error("--retry-delay-seconds must be greater than zero")
    if arguments.overpass_url and any(not url.strip() for url in arguments.overpass_url):
        parser.error("--overpass-url values cannot be empty")
    if arguments.feature_tile_size_degrees <= 0:
        parser.error("--feature-tile-size-degrees must be greater than zero")
    if arguments.study_radius_metres <= 0:
        parser.error("--study-radius-metres must be greater than zero")
    if arguments.request_timeout_seconds <= 0:
        parser.error("--request-timeout-seconds must be greater than zero")
    if arguments.candidate_radius_metres <= 0:
        parser.error("--candidate-radius-metres must be greater than zero")
    if arguments.max_candidates < 1:
        parser.error("--max-candidates must be at least one")
    if arguments.gps_accuracy_metres <= 0:
        parser.error("--gps-accuracy-metres must be greater than zero")
    if arguments.transition_beta_metres <= 0:
        parser.error("--transition-beta-metres must be greater than zero")
    if arguments.maximum_gap_seconds <= 0:
        parser.error("--maximum-gap-seconds must be greater than zero")
    if not math.isfinite(arguments.target_segment_metres) or arguments.target_segment_metres <= 0:
        parser.error("--target-segment-metres must be positive and finite")
    return arguments


def main() -> None:
    """Run OSM acquisition when needed, then HMM/Viterbi map matching."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    arguments = parse_arguments()
    if arguments.annotate_road_categories_only:
        assign_road_categories(arguments.matched_gps_dir.resolve(), arguments.final_osm_dir.resolve() / "edge_segments.csv")
        return
    try:
        obtain_road_network(
            arguments.output_dir.resolve(),
            refresh=arguments.refresh,
            max_retries=arguments.max_retries,
            retry_delay_seconds=arguments.retry_delay_seconds,
            overpass_urls=tuple(arguments.overpass_url or DEFAULT_OVERPASS_URLS),
            feature_tile_size_degrees=arguments.feature_tile_size_degrees,
            study_radius_metres=arguments.study_radius_metres,
            request_timeout_seconds=arguments.request_timeout_seconds,
        )
        if not arguments.skip_map_matching:
            map_match_all_files(
                arguments.output_dir.resolve(),
                arguments.input_gps_dir.resolve(),
                arguments.matched_gps_dir.resolve(),
                arguments.candidate_radius_metres,
                arguments.max_candidates,
                arguments.gps_accuracy_metres,
                arguments.transition_beta_metres,
                arguments.maximum_gap_seconds,
                arguments.rematch,
            )
        if not arguments.skip_segmentation:
            lookup, transformer = build_edge_segments(arguments.output_dir.resolve(), arguments.final_osm_dir.resolve(), arguments.target_segment_metres)
            assign_segment_ids(arguments.matched_gps_dir.resolve(), lookup, transformer)
            assign_road_categories(arguments.matched_gps_dir.resolve(), arguments.final_osm_dir.resolve() / "edge_segments.csv")
        elif not arguments.skip_map_matching:
            assign_road_categories(arguments.matched_gps_dir.resolve(), arguments.final_osm_dir.resolve() / "edge_segments.csv")
    except OSMDownloadError as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
