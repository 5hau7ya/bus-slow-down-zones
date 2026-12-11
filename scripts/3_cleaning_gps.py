"""Clean raw GPS records in stages.

Stage 1 removes impossible coordinates: a record is discarded when either its
latitude or longitude is zero. The raw files are never modified; cleaned CSVs
are written to an equivalent dated-folder structure under ``data/clean gps``.

The cleaned files retain only the fields needed to identify repeatable bus
slowdowns: when and where each bus was observed, its identifier, and its speed.
Long zero-speed runs at file boundaries are condensed to their boundary records
so they do not dominate the subsequent slowdown-zone analysis.
Coordinates in those runs are grouped into nearby staging areas.
"""

from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_GPS_DATA_DIR = PROJECT_ROOT / "data" / "raw gps"
CLEANED_GPS_DATA_DIR = PROJECT_ROOT / "data" / "clean gps"
BUS_LIST_FILE = PROJECT_ROOT / "data" / "final bus details" / "unique_buses.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
# Maximum distance from an area's representative GPS reading. Adjust this
# tolerance when the expected GPS accuracy or spacing between areas changes.
STAGING_RADIUS_METRES = 50.0
EARTH_RADIUS_METRES = 6_371_000.0


def staging_coordinate(row: dict[str, str | None]) -> tuple[Decimal, Decimal] | None:
    """Return a valid study-area coordinate, normalized for numeric equality."""
    try:
        latitude = Decimal(str(row["Latitude"]).strip())
        longitude = Decimal(str(row["Longitude"]).strip())
    except InvalidOperation:
        return None
    if not latitude.is_finite() or not longitude.is_finite():
        return None
    if not (MIN_LATITUDE <= latitude <= MAX_LATITUDE and
            MIN_LONGITUDE <= longitude <= MAX_LONGITUDE):
        return None
    return latitude, longitude


def load_vehicle_numbers(path: Path) -> dict[str, str]:
    """Load the device-to-vehicle mapping created by 1_unique_buses.py."""
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not {"DEVICE IMEI", "VEHICLE NUMBER"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing device or vehicle column in {path}")
        return {row["DEVICE IMEI"].strip(): row["VEHICLE NUMBER"].strip()
                for row in reader if row["DEVICE IMEI"].strip()}


def write_staging_areas(path: Path, coordinates: set[tuple[Decimal, Decimal]]) -> None:
    """Write one row per exact numeric coordinate pair."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["LATITUDE", "LONGITUDE"])
        writer.writerows(sorted(coordinates))


def group_staging_areas(
    bus_areas: dict[str, set[tuple[Decimal, Decimal]]],
) -> dict[str, set[tuple[Decimal, Decimal]]]:
    """Assign each reading to the nearest representative within the radius.

    Representatives are actual readings, selected in sorted order across all
    buses. A fixed representative prevents a chain of readings from merging
    areas arbitrarily far apart, and gives every bus the same area coordinate.
    """
    coordinates = sorted(set().union(*bus_areas.values()))
    representatives: list[tuple[tuple[Decimal, Decimal], float, float]] = []
    assignments: dict[tuple[Decimal, Decimal], tuple[Decimal, Decimal]] = {}
    for coordinate in coordinates:
        lat, lon = map(math.radians, map(float, coordinate))
        nearest = None
        nearest_distance = STAGING_RADIUS_METRES
        for representative, rep_lat, rep_lon in representatives:
            dlat, dlon = lat - rep_lat, lon - rep_lon
            haversine = (math.sin(dlat / 2) ** 2 + math.cos(lat) *
                         math.cos(rep_lat) * math.sin(dlon / 2) ** 2)
            distance = 2 * EARTH_RADIUS_METRES * math.asin(min(1.0, math.sqrt(haversine)))
            if distance <= nearest_distance:
                nearest, nearest_distance = representative, distance
        if nearest is None:
            nearest = coordinate
            representatives.append((coordinate, lat, lon))
        assignments[coordinate] = nearest
    return {bus: {assignments[coordinate] for coordinate in areas}
            for bus, areas in bus_areas.items()}

# Broad geographic bounds around the study area, in decimal degrees.
MIN_LATITUDE = Decimal("6")
MAX_LATITUDE = Decimal("12")
MIN_LONGITUDE = Decimal("70")
MAX_LONGITUDE = Decimal("90")

# Output names follow the all-caps convention used by the project's other
# generated datasets. Device time is preferred over server time because it is
# the time reported for the GPS observation itself.
OUTPUT_COLUMNS = {
    "Device_Timestamp": "DEVICE TIMESTAMP",
    "IMEI": "DEVICE IMEI",
    "Latitude": "LATITUDE",
    "Longitude": "LONGITUDE",
    "Speed": "SPEED",
}


def is_zero_coordinate(value: str | None) -> bool:
    """Return whether a CSV coordinate represents numeric zero.

    Decimal treats values such as ``0``, ``0.0``, and ``-0.000`` uniformly,
    while malformed or blank values are left for a later cleaning stage.
    """
    if value is None or not value.strip():
        return False

    try:
        return Decimal(value.strip()) == 0
    except InvalidOperation:
        return False


def is_outside_study_area(latitude: str | None, longitude: str | None) -> bool:
    """Return whether valid numeric coordinates lie outside the study bounds."""
    try:
        latitude_value = Decimal(str(latitude).strip())
        longitude_value = Decimal(str(longitude).strip())
    except (InvalidOperation, ValueError):
        # Missing or malformed values are not covered by this cleaning stage.
        return False

    if not latitude_value.is_finite() or not longitude_value.is_finite():
        return False

    return not (
        MIN_LATITUDE <= latitude_value <= MAX_LATITUDE
        and MIN_LONGITUDE <= longitude_value <= MAX_LONGITUDE
    )


def is_zero_speed(value: str | None) -> bool:
    """Return whether a speed value represents numeric zero."""
    if value is None or not value.strip():
        return False

    try:
        return Decimal(value.strip()) == 0
    except InvalidOperation:
        return False


def removal_reason(row: dict[str, str | None]) -> str | None:
    """Return the coordinate-filter removal reason, if the row is discarded."""
    if is_zero_coordinate(row["Latitude"]) or is_zero_coordinate(row["Longitude"]):
        return "zero_coordinate"
    if is_outside_study_area(row["Latitude"], row["Longitude"]):
        return "out_of_bounds"
    return None


def find_endpoint_zero_run_boundaries(source_file: Path) -> tuple[int | None, int | None]:
    """Return the retained indexes for the initial and final zero-speed runs.

    Indexes refer only to rows that survived the coordinate filters. For a file
    made entirely of zero-speed rows, both its first and last row are retained
    to preserve the observed time span.
    """
    start_run_active = True
    last_start_zero_index: int | None = None
    first_end_zero_index: int | None = None
    retained_index = 0

    with source_file.open("r", newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if removal_reason(row) is not None:
                continue

            if is_zero_speed(row["Speed"]):
                if start_run_active:
                    last_start_zero_index = retained_index
                if first_end_zero_index is None:
                    first_end_zero_index = retained_index
            else:
                start_run_active = False
                first_end_zero_index = None

            retained_index += 1

    return last_start_zero_index, first_end_zero_index


def should_remove_endpoint_zero_row(
    row_index: int,
    last_start_zero_index: int | None,
    first_end_zero_index: int | None,
) -> bool:
    """Return whether an endpoint zero-speed row is redundant.

    The explicit exceptions preserve both ends when one zero-speed run spans an
    entire file.
    """
    if (
        last_start_zero_index is not None
        and row_index < last_start_zero_index
        and row_index != first_end_zero_index
    ):
        return True
    if (
        first_end_zero_index is not None
        and row_index > first_end_zero_index
        and row_index != last_start_zero_index
    ):
        return True
    return False


def clean_file(source_file: Path, destination_file: Path,
               staging_areas: set[tuple[Decimal, Decimal]] | None = None) -> tuple[int, int, int, int]:
    """Write one cleaned GPS file and return kept and removal counts."""
    with source_file.open("r", newline="", encoding="utf-8-sig", buffering=1024 * 1024) as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"GPS file has no header row: {source_file}")

        required_columns = set(OUTPUT_COLUMNS)
        missing_columns = required_columns.difference(reader.fieldnames)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"GPS file is missing {missing}: {source_file}")

        destination_file.parent.mkdir(parents=True, exist_ok=True)
        with destination_file.open("w", newline="", encoding="utf-8", buffering=1024 * 1024) as destination:
            writer = csv.writer(destination)
            writer.writerow(OUTPUT_COLUMNS.values())
            kept_rows = zero_coordinate_rows = out_of_bounds_rows = endpoint_zero_rows = 0
            first_initial_zero: list[str | None] | None = None
            last_initial_zero: list[str | None] | None = None
            initial_zero_count = 0
            pending_zeros: list[list[str | None]] = []
            initial_coordinates: set[tuple[Decimal, Decimal]] = set()
            pending_coordinates: set[tuple[Decimal, Decimal]] = set()
            seen_nonzero = False
            for row in reader:
                reason = removal_reason(row)
                if reason == "zero_coordinate":
                    zero_coordinate_rows += 1
                    continue
                if reason == "out_of_bounds":
                    out_of_bounds_rows += 1
                    continue

                output_row = [row[source_name] for source_name in OUTPUT_COLUMNS]
                if is_zero_speed(row["Speed"]):
                    coordinate = staging_coordinate(row) if staging_areas is not None else None
                    if seen_nonzero:
                        pending_zeros.append(output_row)
                        if coordinate is not None:
                            pending_coordinates.add(coordinate)
                    else:
                        if coordinate is not None:
                            initial_coordinates.add(coordinate)
                        if first_initial_zero is None:
                            first_initial_zero = output_row
                        last_initial_zero = output_row
                        initial_zero_count += 1
                    continue

                if not seen_nonzero:
                    if initial_zero_count:
                        writer.writerow(last_initial_zero)
                        kept_rows += 1
                        endpoint_zero_rows += initial_zero_count - 1
                    seen_nonzero = True
                if pending_zeros:
                    writer.writerows(pending_zeros)
                    kept_rows += len(pending_zeros)
                    pending_zeros.clear()
                    pending_coordinates.clear()
                writer.writerow(output_row)
                kept_rows += 1

            if seen_nonzero and pending_zeros:
                writer.writerow(pending_zeros[0])
                kept_rows += 1
                endpoint_zero_rows += len(pending_zeros) - 1
            elif not seen_nonzero and initial_zero_count:
                writer.writerow(first_initial_zero)
                kept_rows += 1
                if initial_zero_count > 1:
                    writer.writerow(last_initial_zero)
                    kept_rows += 1
                endpoint_zero_rows += max(0, initial_zero_count - 2)

            if staging_areas is not None:
                staging_areas.update(initial_coordinates)
                staging_areas.update(pending_coordinates)

    return kept_rows, zero_coordinate_rows, out_of_bounds_rows, endpoint_zero_rows


def main() -> None:
    """Apply stage 1 to every raw GPS CSV, retaining the source layout."""
    if not RAW_GPS_DATA_DIR.is_dir():
        raise FileNotFoundError(f"Raw GPS directory was not found: {RAW_GPS_DATA_DIR}")

    processed_files = 0
    kept_rows = 0
    zero_coordinate_rows = 0
    out_of_bounds_rows = 0
    endpoint_zero_rows = 0
    vehicle_numbers = load_vehicle_numbers(BUS_LIST_FILE)
    bus_areas: dict[str, set[tuple[Decimal, Decimal]]] = {}
    missing_vehicles: set[str] = set()

    for source_file in sorted(RAW_GPS_DATA_DIR.rglob("*.csv")):
        relative_path = source_file.relative_to(RAW_GPS_DATA_DIR)
        imei = source_file.stem.strip()
        vehicle_number = vehicle_numbers.get(imei, "")
        if not vehicle_number:
            missing_vehicles.add(imei)
            vehicle_number = f"IMEI_{imei}"
        if not re.fullmatch(r"[A-Za-z0-9_-]+", vehicle_number):
            raise ValueError(f"Vehicle number cannot be used as a filename: {vehicle_number!r}")
        areas = bus_areas.setdefault(vehicle_number, set())
        (
            kept,
            removed_for_zero_coordinates,
            removed_for_bounds,
            removed_for_endpoint_zero_runs,
        ) = clean_file(
            source_file, CLEANED_GPS_DATA_DIR / relative_path, areas
        )
        processed_files += 1
        kept_rows += kept
        zero_coordinate_rows += removed_for_zero_coordinates
        out_of_bounds_rows += removed_for_bounds
        endpoint_zero_rows += removed_for_endpoint_zero_runs

    dropped_rows = zero_coordinate_rows + out_of_bounds_rows + endpoint_zero_rows

    bus_areas = group_staging_areas(bus_areas)
    all_areas: set[tuple[Decimal, Decimal]] = set()
    for vehicle_number, areas in sorted(bus_areas.items()):
        write_staging_areas(RESULTS_DIR / "bus_staging" / f"{vehicle_number}.csv", areas)
        all_areas.update(areas)
    write_staging_areas(RESULTS_DIR / "staging_areas.csv", all_areas)
    if missing_vehicles:
        print(f"No vehicle number for {len(missing_vehicles)} devices; used IMEI filenames.")
    print(f"Wrote {len(all_areas):,} staging areas for {len(bus_areas)} vehicles "
          f"(grouping radius: {STAGING_RADIUS_METRES:g} m).")

    print(
        f"Processed {processed_files} GPS files: kept {kept_rows:,} rows and "
        f"dropped {dropped_rows:,} rows "
        f"({zero_coordinate_rows:,} with a zero latitude or longitude; "
        f"{out_of_bounds_rows:,} outside the study bounds; "
        f"{endpoint_zero_rows:,} redundant endpoint zero-speed rows)."
    )


if __name__ == "__main__":
    main()
