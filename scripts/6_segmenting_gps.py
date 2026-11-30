"""Create interpolated directed-segment bus traversal events and quality flags.

Run: python scripts/6_segmenting_gps.py

Consecutive matched positions are joined by the directed shortest road path,
using the same OSM edge-length weight as the matcher. Boundary times are
interpolated linearly in distance along that path. Each GPS speed is linearly
interpolated in time, then integrated over the complete traversal. A missing or
invalid endpoint speed leaves the event's mean speed blank. Traversals with
unknown entry or exit are flagged incomplete and have no traversal speed.
Unmatched points, non-increasing timestamps, gaps over 300 seconds and backward
motion on the same directed edge break the chain; no extrapolation is used.
Gaps over 30 s, match distances over 50 m, inferred intermediate edges, and
route/traversal speeds above 150 km/h are flagged. These cutoffs are configurable.
Intervals spanning removed stop observations are flagged by comparing the
matched files against their pre-filtered cleaned GPS files. Flagged events are
ineligible for threshold calculation. Event flags are conservative: any
affected observation interval flags the entire overlapping traversal.

This is an estimate, especially when intermediate roads are inferred. Timestamps
are treated as naive device-local times, not converted between time zones.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sqlite3
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import networkx as nx
from pyproj import Transformer
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
EPOCH = datetime(1970, 1, 1)
EPS = 1e-7
OUTPUT_COLUMNS = [
    "SEGMENT ID", "DEVICE IMEI", "VEHICLE NUMBER", "ENTRY TIME", "EXIT TIME",
    "TRAVEL TIME (s)", "SEGMENT LENGTH (m)", "TRAVERSAL SPEED (km/h)",
    "TIME-WEIGHTED GPS SPEED (km/h)", "INFERRED INTERMEDIATE EDGE",
    "EVENT START TIME", "EVENT END TIME", "MAX GPS GAP (s)",
    "MAX MATCH DISTANCE (m)", "LARGE GAP FLAG", "MAP MATCHING ISSUE FLAG",
    "INCOMPLETE TRAVERSAL FLAG", "BUS STOP EXCLUSION FLAG", "THRESHOLD ELIGIBLE",
]


@dataclass(frozen=True)
class Edge:
    u: int
    v: int
    key: int
    geometry: object
    length: float
    count: int

    def segment_id(self, index: int) -> str:
        return f"{self.u}_{self.v}_{self.key}_{index}"


@dataclass(frozen=True)
class Observation:
    time: float
    edge: tuple[int, int, int]
    position: float
    speed: float | None
    imei: str
    match_distance: float | None = None


@dataclass
class Active:
    edge: Edge
    index: int
    start: float
    imei: str
    entry_known: bool = True
    last_time: float = 0.0
    has_motion: bool = False
    speed_integral: float = 0.0
    speed_complete: bool = True
    inferred: bool = False
    max_gap: float = 0.0
    max_match_distance: float | None = None
    large_gap: bool = False
    matching_issue: bool = False
    stop_exclusion: bool = False


class Processor:
    def __init__(self, gpkg: Path, db: sqlite3.Connection, buses: dict[str, str], max_gap: float, large_gap: float, max_match_distance: float, max_speed: float):
        self.db, self.buses, self.max_gap = db, buses, max_gap
        self.large_gap, self.max_match_distance, self.max_speed = large_gap, max_match_distance, max_speed
        self.stats = Counter()
        self.active: Active | None = None
        self.pending: list[tuple] = []
        frame = gpd.read_file(gpkg, layer="edges")
        if not frame.crs or not frame.crs.is_projected:
            raise ValueError("Edge geometries must have a projected CRS")
        self.transformer = Transformer.from_crs("EPSG:4326", frame.crs, always_xy=True)
        self.edges: dict[tuple[int, int, int], Edge] = {}
        self.graph = nx.DiGraph()
        for row in frame.itertuples(index=False):
            key = (int(row.u), int(row.v), int(row.key))
            edge = Edge(*key, row.geometry, float(row.geometry_length_m), int(row.segment_count))
            if edge.length <= 0 or edge.count < 1:
                raise ValueError(f"Invalid edge geometry: {key}")
            self.edges[key] = edge
            weight = float(row.length)
            existing = self.graph.get_edge_data(edge.u, edge.v)
            if existing is None or (weight, edge.key) < (existing["weight"], existing["key"]):
                self.graph.add_edge(edge.u, edge.v, weight=weight, key=edge.key)
        del frame

    @lru_cache(maxsize=250_000)
    def middle_path(self, u: int, v: int) -> tuple[tuple[int, int, int], ...] | None:
        if u == v:
            return ()
        try:
            nodes = nx.shortest_path(self.graph, u, v, weight="weight", method="dijkstra")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        return tuple((a, b, self.graph[a][b]["key"]) for a, b in zip(nodes, nodes[1:]))

    @lru_cache(maxsize=300_000)
    def position(self, key: tuple[int, int, int], lat: float, lon: float) -> float:
        x, y = self.transformer.transform(lon, lat)
        edge = self.edges[key]
        return min(edge.length, max(0.0, float(edge.geometry.project(Point(x, y)))))

    def read_observation(self, row: dict) -> Observation | None:
        if row["MATCH STATUS"] != "matched":
            self.stats["unmatched_rows"] += 1
            return None
        try:
            stamp = datetime.fromisoformat(row["DEVICE TIMESTAMP"].strip())
            if stamp.tzinfo is not None:
                raise ValueError("Unexpected timezone-aware timestamp")
            time = (stamp - EPOCH).total_seconds()
            key = tuple(int(row[c]) for c in ("MATCHED EDGE U", "MATCHED EDGE V", "MATCHED EDGE KEY"))
            lat, lon = float(row["MATCHED LATITUDE"]), float(row["MATCHED LONGITUDE"])
            if not math.isfinite(lat) or not math.isfinite(lon):
                raise ValueError("Invalid coordinates")
            position = self.position(key, lat, lon)
            try:
                speed = float(row["SPEED"])
                if not math.isfinite(speed) or speed < 0:
                    speed = None
            except (TypeError, ValueError):
                speed = None
            try:
                match_distance = float(row["MATCH DISTANCE METRES"])
                if not math.isfinite(match_distance) or match_distance < 0:
                    match_distance = None
            except (KeyError, TypeError, ValueError):
                match_distance = None
            return Observation(time, key, position, speed, row["DEVICE IMEI"].strip(), match_distance)
        except (ValueError, KeyError, TypeError, OverflowError):
            self.stats["invalid_matched_rows"] += 1
            return None

    def emit(self, active: Active, end: float, exit_known: bool) -> None:
        if not active.has_motion:
            return
        duration = end - active.start
        if duration <= 1e-6:
            self.stats["zero_duration_events"] += 1
            return
        length = active.edge.length / active.edge.count
        incomplete = not active.entry_known or not exit_known
        mean = active.speed_integral / duration if active.speed_complete and not incomplete else None
        if mean is None and not incomplete:
            self.stats["events_without_complete_gps_speed"] += 1
        speed = 3.6 * length / duration if not incomplete else None
        if speed is not None and speed > self.max_speed:
            self.stats["events_over_speed_limit"] += 1
            active.matching_issue = True
        eligible = not (active.large_gap or active.matching_issue or incomplete or active.stop_exclusion)
        self.pending.append((active.edge.u, active.edge.v, active.edge.segment_id(active.index), active.imei,
            self.buses.get(active.imei, ""), active.start if active.entry_known else None, end if exit_known else None,
            duration if not incomplete else None, length, speed, mean, int(active.inferred), active.start, end,
            active.max_gap, active.max_match_distance, int(active.large_gap), int(active.matching_issue),
            int(incomplete), int(active.stop_exclusion), int(eligible)))
        self.stats["events"] += 1
        self.stats["incomplete_events"] += int(incomplete)
        self.stats["eligible_events"] += int(eligible)
        self.stats["large_gap_events"] += int(active.large_gap)
        self.stats["map_matching_issue_events"] += int(active.matching_issue)
        self.stats["stop_exclusion_events"] += int(active.stop_exclusion)
        if len(self.pending) >= 10000:
            self.flush()

    def flush(self) -> None:
        self.db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", self.pending)
        self.pending.clear()

    def break_chain(self, reason: str) -> None:
        if self.active is not None:
            self.stats["incomplete_traversals"] += 1
            self.emit(self.active, self.active.last_time, False)
        self.active = None
        self.stats[reason] += 1

    def pair(self, a: Observation, b: Observation, stop_exclusion: bool = False) -> None:
        dt = b.time - a.time
        if a.imei != b.imei or dt <= 0 or dt > self.max_gap:
            if self.active:
                self.active.large_gap |= dt > self.large_gap
                self.active.max_gap = max(self.active.max_gap, dt)
                self.active.stop_exclusion |= stop_exclusion
            self.break_chain("time_or_device_breaks")
            return
        first, last = self.edges[a.edge], self.edges[b.edge]
        if a.edge == b.edge:
            if b.position < a.position - EPS:
                if self.active:
                    self.active.matching_issue = True
                    self.active.stop_exclusion |= stop_exclusion
                self.break_chain("backward_position_breaks")
                return
            parts = [(first, a.position, max(a.position, b.position), False)]
        else:
            middle = self.middle_path(first.v, last.u)
            if middle is None:
                if self.active:
                    self.active.matching_issue = True
                    self.active.stop_exclusion |= stop_exclusion
                self.break_chain("disconnected_breaks")
                return
            inferred = bool(middle)
            parts = [(first, a.position, first.length, inferred)]
            parts.extend((self.edges[k], 0.0, self.edges[k].length, True) for k in middle)
            parts.append((last, 0.0, b.position, inferred))
            if inferred:
                self.stats["intervals_with_inferred_edges"] += 1
        distance = sum(end - start for _, start, end, _ in parts)
        match_distances = (a.match_distance, b.match_distance)
        matching_issue = any(d is None or d > self.max_match_distance for d in match_distances)
        matching_issue |= any(part[3] for part in parts) or 3.6 * distance / dt > self.max_speed
        max_match = max((d for d in match_distances if d is not None), default=None)
        if distance <= EPS:
            if self.active:
                self.active.last_time = b.time
                self.active.max_gap = max(self.active.max_gap, dt)
                if max_match is not None:
                    self.active.max_match_distance = max(self.active.max_match_distance or 0.0, max_match)
                self.active.large_gap |= dt > self.large_gap
                self.active.matching_issue |= matching_issue
                self.active.stop_exclusion |= stop_exclusion
                if a.speed is None or b.speed is None:
                    self.active.speed_complete = False
                else:
                    self.active.speed_integral += (a.speed + b.speed) * 0.5 * dt
            return
        travelled = 0.0
        for edge, start, end, inferred in parts:
            size = edge.length / edge.count
            pos = start
            while pos < end - EPS:
                index = min(edge.count - 1, max(0, int((pos + EPS) / size)))
                boundary = size * (index + 1)
                stop = min(end, boundary)
                if stop <= pos:
                    break
                t0 = a.time + dt * travelled / distance
                t1 = a.time + dt * (travelled + stop - pos) / distance
                if self.active and (self.active.edge != edge or self.active.index != index):
                    self.break_chain("unexpected_segment_breaks")
                if self.active is None:
                    self.active = Active(edge, index, t0, a.imei, abs(pos - index * size) <= EPS, t0)
                if self.active:
                    self.active.has_motion = True
                    self.active.last_time = t1
                    self.active.inferred |= inferred
                    self.active.max_gap = max(self.active.max_gap, dt)
                    if max_match is not None:
                        self.active.max_match_distance = max(self.active.max_match_distance or 0.0, max_match)
                    self.active.large_gap |= dt > self.large_gap
                    self.active.matching_issue |= matching_issue
                    self.active.stop_exclusion |= stop_exclusion
                    if a.speed is None or b.speed is None:
                        self.active.speed_complete = False
                    else:
                        s0 = a.speed + (b.speed - a.speed) * (t0 - a.time) / dt
                        s1 = a.speed + (b.speed - a.speed) * (t1 - a.time) / dt
                        self.active.speed_integral += (s0 + s1) * 0.5 * (t1 - t0)
                travelled += stop - pos
                if abs(stop - boundary) <= EPS:
                    if self.active:
                        self.emit(self.active, t1, True)
                        self.active = None
                    # If a fix falls exactly on an internal boundary, retain
                    # its crossing time through any following stationary fixes.
                    if index + 1 < edge.count and abs(stop - end) <= EPS:
                        self.active = Active(edge, index + 1, t1, a.imei, True, t1)
                pos = stop

    def process(self, files: list[Path], matched_root: Path, clean_root: Path) -> None:
        previous = None
        excluded_pending = False
        identity = ("DEVICE TIMESTAMP", "DEVICE IMEI", "LATITUDE", "LONGITUDE", "SPEED")
        for path in files:
            clean_path = clean_root / path.relative_to(matched_root)
            with path.open(newline="", encoding="utf-8-sig", buffering=1024 * 1024) as f, clean_path.open(newline="", encoding="utf-8-sig", buffering=1024 * 1024) as clean_file:
                reader = csv.DictReader(f)
                clean_rows = iter(csv.DictReader(clean_file))
                required = {"DEVICE TIMESTAMP", "DEVICE IMEI", "SPEED", "MATCH STATUS", "MATCHED EDGE U", "MATCHED EDGE V", "MATCHED EDGE KEY", "MATCHED LATITUDE", "MATCHED LONGITUDE"}
                if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                    raise ValueError(f"Missing required columns in {path}")
                for row in reader:
                    self.stats["input_rows"] += 1
                    wanted = tuple(row[c] for c in identity)
                    for clean_row in clean_rows:
                        if tuple(clean_row[c] for c in identity) == wanted:
                            break
                        excluded_pending = True
                        self.stats["removed_stop_observations"] += 1
                    else:
                        raise ValueError(f"Matched row not found in cleaned GPS in sequence: {path}, {wanted}")
                    current = self.read_observation(row)
                    if current is None:
                        if previous is not None:
                            if self.active:
                                self.active.matching_issue = True
                                self.active.stop_exclusion |= excluded_pending
                            self.break_chain("invalid_or_unmatched_breaks")
                        previous = None
                        excluded_pending = False
                        continue
                    if previous is not None:
                        self.pair(previous, current, excluded_pending)
                    previous = current
                    excluded_pending = False
                for _ in clean_rows:
                    excluded_pending = True
                    self.stats["removed_stop_observations"] += 1
            self.stats["files_processed"] += 1
            if self.stats["files_processed"] % 50 == 0:
                logging.info("Processed %d files, %d rows, %d events", self.stats["files_processed"], self.stats["input_rows"], self.stats["events"])
        self.break_chain("bus_end_breaks")


def format_time(value: float) -> str:
    return (EPOCH + timedelta(seconds=value)).isoformat(sep=" ", timespec="microseconds")


def export(db: sqlite3.Connection, output: Path, stats: Counter) -> None:
    output.mkdir(parents=True, exist_ok=False)
    logging.info("Sorting events by segment and entry time")
    cursor = db.execute("SELECT * FROM events ORDER BY u, v, segment_id, start_time, imei, end_time")
    current = None
    handle = None
    try:
        for u, v, segment, imei, vehicle, entry, exit_, duration, length, speed, mean, inferred, start, end, max_gap, max_dist, gap_flag, match_flag, incomplete, stop_flag, eligible in cursor:
            if segment != current:
                if handle:
                    handle.close()
                folder = output / f"{u}_{v}"
                folder.mkdir(exist_ok=True)
                handle = (folder / f"{segment}.csv").open("w", newline="", encoding="utf-8", buffering=65536)
                writer = csv.writer(handle)
                writer.writerow(OUTPUT_COLUMNS)
                current = segment
                stats["segment_files"] += 1
            writer.writerow((segment, imei, vehicle, "" if entry is None else format_time(entry), "" if exit_ is None else format_time(exit_), "" if duration is None else f"{duration:.6f}", f"{length:.6f}", "" if speed is None else f"{speed:.6f}", "" if mean is None else f"{mean:.6f}", inferred, format_time(start), format_time(end), f"{max_gap:.6f}", "" if max_dist is None else f"{max_dist:.2f}", gap_flag, match_flag, incomplete, stop_flag, eligible))
    finally:
        if handle:
            handle.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-dir", type=Path, default=ROOT / "data/matched gps")
    parser.add_argument("--clean-dir", type=Path, default=ROOT / "data/clean gps")
    parser.add_argument("--gpkg", type=Path, default=ROOT / "data/final osm/road_segments.gpkg")
    parser.add_argument("--buses", type=Path, default=ROOT / "data/final bus details/unique_buses.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/segmented gps")
    parser.add_argument("--max-gap-seconds", type=float, default=300.0)
    parser.add_argument("--large-gap-seconds", type=float, default=30.0, help="flag intervals longer than this (default 30)")
    parser.add_argument("--max-match-distance-metres", type=float, default=50.0, help="flag larger match distances (default 50)")
    parser.add_argument("--max-plausible-speed-kmh", type=float, default=150.0, help="flag higher inferred or traversal speeds (default 150)")
    args = parser.parse_args()
    if any(not math.isfinite(x) or x <= 0 for x in (args.max_gap_seconds, args.large_gap_seconds, args.max_match_distance_metres, args.max_plausible_speed_kmh)):
        parser.error("Quality thresholds must be positive and finite")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}; choose a new output path")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    files = sorted(args.matched_dir.rglob("*.csv"))
    if not files:
        parser.error(f"No matched CSV files in {args.matched_dir}")
    with args.buses.open(newline="", encoding="utf-8-sig") as f:
        buses = {r["DEVICE IMEI"]: r["VEHICLE NUMBER"] for r in csv.DictReader(f)}
    by_bus = defaultdict(list)
    for path in files:
        by_bus[path.stem].append(path)
    with tempfile.TemporaryDirectory(prefix="segment-events-") as temporary:
        db = sqlite3.connect(str(Path(temporary) / "events.sqlite"))
        db.execute("CREATE TABLE events (u INTEGER, v INTEGER, segment_id TEXT, imei TEXT, vehicle TEXT, entry REAL, exit REAL, duration REAL, length REAL, speed REAL, mean REAL, inferred INTEGER, start_time REAL, end_time REAL, max_gap REAL, max_dist REAL, gap_flag INTEGER, match_flag INTEGER, incomplete INTEGER, stop_flag INTEGER, eligible INTEGER)")
        processor = Processor(args.gpkg, db, buses, args.max_gap_seconds, args.large_gap_seconds, args.max_match_distance_metres, args.max_plausible_speed_kmh)
        for paths in by_bus.values():
            processor.process(sorted(paths), args.matched_dir, args.clean_dir)
        processor.flush()
        db.commit()
        logging.info("Finished %d files; exporting %d events", len(files), processor.stats["events"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # A completed dataset appears at its requested path only after export.
        with tempfile.TemporaryDirectory(prefix=".segmented-gps-", dir=args.output.parent) as staged:
            staging_output = Path(staged) / "output"
            export(db, staging_output, processor.stats)
            staging_output.rename(args.output)
        db.close()
    summary_path = args.output.parent / f"{args.output.name} summary.json"
    summary = dict(processor.stats)
    summary["quality_policy"] = {
        "large_gap_seconds": args.large_gap_seconds,
        "break_gap_seconds": args.max_gap_seconds,
        "max_match_distance_metres": args.max_match_distance_metres,
        "max_plausible_speed_kmh": args.max_plausible_speed_kmh,
        "inferred_intermediate_edges_are_map_matching_issues": True,
        "stop_exclusions_source": "observations present in cleaned GPS but removed from matched GPS",
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logging.info("Done: %s", dict(processor.stats))


if __name__ == "__main__":
    main()
