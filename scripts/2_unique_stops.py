"""Create a bus-stop list keyed by coordinates from the TNSTC geofence workbook."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from openpyxl import load_workbook


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_BUS_DETAILS_DIR = PROJECT_ROOT / "data" / "raw bus details"
SOURCE_FILE = RAW_BUS_DETAILS_DIR / "GEOFENCE CODE.xlsx"
OUTPUT_FILE = PROJECT_ROOT / "data" / "final bus details" / "unique_stops.csv"


def normalise_header(value: object) -> str:
    """Make header matching insensitive to surrounding spaces and case."""
    return " ".join(str(value or "").strip().upper().split())


def main() -> None:
    workbook = load_workbook(SOURCE_FILE, read_only=True, data_only=True)
    try:
        sheet = workbook["GEOCODES"]
        rows = sheet.iter_rows(values_only=True)

        # Locate the source headers instead of relying on their column positions.
        for headers in rows:
            column_lookup = {
                normalise_header(header): index for index, header in enumerate(headers)
            }
            if {
                "STAGE_NAME",
                "GEOCODE",
            }.issubset(column_lookup):
                break
        else:
            raise ValueError(
                "STAGE_NAME and GEOCODE headers were not found in GEOCODES."
            )

        stop_column = column_lookup["STAGE_NAME"]
        geocode_column = column_lookup["GEOCODE"]
        stops: dict[tuple[float, float], str] = {}

        for row in rows:
            stop_name = str(row[stop_column] or "").strip()
            geocode = str(row[geocode_column] or "").strip()
            if not geocode:
                continue

            try:
                latitude_text, longitude_text = (part.strip() for part in geocode.split(","))
                latitude = float(latitude_text)
                longitude = float(longitude_text)
            except ValueError:
                # Ignore malformed or incomplete geocodes rather than emitting
                # an unusable stop record.
                continue

            if not (math.isfinite(latitude) and math.isfinite(longitude)
                    and -90 <= latitude <= 90 and -180 <= longitude <= 180):
                continue

            # Keep the first name for each exact coordinate pair, in source order.
            stops.setdefault((latitude, longitude), stop_name)
    finally:
        workbook.close()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output, fieldnames=["STOP NAME", "LATITUDE", "LONGITUDE"]
        )
        writer.writeheader()
        for (latitude, longitude), stop_name in stops.items():
            writer.writerow(
                {
                    "STOP NAME": stop_name,
                    "LATITUDE": latitude,
                    "LONGITUDE": longitude,
                }
            )

    print(f"Wrote {len(stops)} unique bus stops to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
