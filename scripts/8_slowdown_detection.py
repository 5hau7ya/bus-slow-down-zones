"""Detect below-threshold traversals and summarize recurrence by segment.

Run: python scripts/8_slowdown_detection.py
Adjust the strict consistent-slowdown cutoffs, for example:
  python scripts/8_slowdown_detection.py --min-traversals 60 --min-recurrence 55 --min-severity 35

The default cutoffs are more than 40 usable traversals, more than 50%
recurrence, and more than 30% mean severity. Comparisons use unrounded values.

An occurrence is a traversal with a finite, non-negative traversal speed
strictly below its road category's threshold. Severity is the percentage by
which the speed is below that threshold. Recurrence is the percentage of
usable traversals on the segment that are slowdowns. All usable traversals,
including quality-flagged ones, are included; the raw output retains the
upstream eligibility flag. The timestamp is the segment entry time and the
bus ID is the device IMEI. Timestamps are device-local, as in the input.

Segments with no usable traversals are omitted. Segments without a category
threshold have blank rates and severity scores. A segment with usable
traversals but no slowdowns has a zero recurrence rate and a blank mean severity.
"""
from __future__ import annotations

import argparse
import csv
import math
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_FIELDS = ["TIMESTAMP", "SEGMENT ID", "ROAD CATEGORY", "BUS ID",
              "SEVERITY (%)", "THRESHOLD ELIGIBLE"]
SUMMARY_FIELDS = ["SEGMENT ID", "ROAD CATEGORY", "USABLE TRAVERSALS",
                  "SLOWDOWN OCCURRENCES", "RECURRENCE RATE (%)", "MEAN SEVERITY (%)"]


def read_table(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns in {path}: {required}")
        return list(reader)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments-dir", type=Path, default=ROOT / "data/segmented gps")
    parser.add_argument("--segment-table", type=Path, default=ROOT / "data/final osm/edge_segments.csv")
    parser.add_argument("--thresholds", type=Path, default=ROOT / "results/speed thresholds.csv")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--min-traversals", type=int, default=40,
                        help="require more than this many usable traversals (default: 40)")
    parser.add_argument("--min-recurrence", type=float, default=50.0,
                        help="require recurrence above this percentage (default: 50)")
    parser.add_argument("--min-severity", type=float, default=30.0,
                        help="require mean severity above this percentage (default: 30)")
    args = parser.parse_args()
    if args.min_traversals < 0:
        parser.error("--min-traversals must be non-negative")
    if any(not math.isfinite(value) or not 0 <= value <= 100
           for value in (args.min_recurrence, args.min_severity)):
        parser.error("percentage cutoffs must be finite and between 0 and 100")

    segments = {}
    for row in read_table(args.segment_table, {"SEGMENT ID", "ROAD CATEGORY"}):
        sid, category = row["SEGMENT ID"], row["ROAD CATEGORY"]
        if not sid or not category or sid in segments:
            raise ValueError(f"Empty or duplicate segment ID or category: {sid!r}")
        segments[sid] = category
    thresholds = {}
    for row in read_table(args.thresholds, {"ROAD CATEGORY", "SPEED THRESHOLD (km/h)"}):
        category, value = row["ROAD CATEGORY"], row["SPEED THRESHOLD (km/h)"].strip()
        if not category or category in thresholds:
            raise ValueError(f"Empty or duplicate threshold category: {category!r}")
        threshold = float(value) if value else None
        if threshold is not None and (not math.isfinite(threshold) or threshold <= 0):
            raise ValueError(f"Invalid threshold for {category}: {value}")
        thresholds[category] = threshold
    missing = set(segments.values()) - thresholds.keys()
    if missing:
        raise ValueError(f"Missing threshold categories: {sorted(missing)}")

    files = sorted(args.segments_dir.rglob("*.csv"))
    if not files:
        parser.error(f"No traversal files in {args.segments_dir}")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    # Stage outputs so a failed input validation does not publish partial files.
    with tempfile.TemporaryDirectory(prefix=".slowdowns-", dir=args.results_dir) as temp:
        raw_path, summary_path = Path(temp) / "raw_slowdowns.csv", Path(temp) / "segmentwise_slowdowns.csv"
        consistent_path = Path(temp) / "consistent_slowdowns.csv"
        stats = {}
        with raw_path.open("w", newline="", encoding="utf-8", buffering=1024 * 1024) as raw:
            writer = csv.DictWriter(raw, fieldnames=RAW_FIELDS)
            writer.writeheader()
            for number, path in enumerate(files, 1):
                sid = path.stem
                if sid not in segments or sid in stats:
                    raise ValueError(f"Unknown or duplicate segment file: {path}")
                category = segments[sid]
                threshold = thresholds[category]
                usable = slowdowns = 0
                severity_sum = 0.0
                with path.open(newline="", encoding="utf-8-sig", buffering=1024 * 1024) as f:
                    reader = csv.DictReader(f)
                    required = {"SEGMENT ID", "DEVICE IMEI", "ENTRY TIME", "TRAVERSAL SPEED (km/h)", "THRESHOLD ELIGIBLE"}
                    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                        raise ValueError(f"Missing required columns in {path}")
                    for row in reader:
                        if row["SEGMENT ID"] != sid:
                            raise ValueError(f"Wrong segment in {path}")
                        value = row["TRAVERSAL SPEED (km/h)"].strip()
                        if not value:
                            continue
                        try:
                            speed = float(value)
                        except ValueError as exc:
                            raise ValueError(f"Invalid traversal speed in {path}: {value}") from exc
                        if not math.isfinite(speed) or speed < 0:
                            raise ValueError(f"Invalid traversal speed in {path}: {value}")
                        usable += 1
                        if threshold is not None and speed < threshold:
                            if not row["ENTRY TIME"] or not row["DEVICE IMEI"] or row["THRESHOLD ELIGIBLE"] not in ("0", "1"):
                                raise ValueError(f"Missing occurrence identity or invalid eligibility flag in {path}")
                            severity = 100.0 * (threshold - speed) / threshold
                            slowdowns += 1
                            severity_sum += severity
                            writer.writerow({"TIMESTAMP": row["ENTRY TIME"], "SEGMENT ID": sid,
                                "ROAD CATEGORY": category, "BUS ID": row["DEVICE IMEI"],
                                "SEVERITY (%)": f"{severity:.6f}",
                                "THRESHOLD ELIGIBLE": row["THRESHOLD ELIGIBLE"]})
                stats[sid] = (usable, slowdowns, severity_sum)
                if number % 2000 == 0:
                    print(f"Processed {number}/{len(files)} segment files", flush=True)

        consistent_count = 0
        with summary_path.open("w", newline="", encoding="utf-8") as output, \
                consistent_path.open("w", newline="", encoding="utf-8") as consistent:
            writer = csv.DictWriter(output, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            consistent_writer = csv.DictWriter(consistent, fieldnames=SUMMARY_FIELDS)
            consistent_writer.writeheader()
            for sid, category in segments.items():
                usable, slowdowns, severity_sum = stats.get(sid, (0, 0, 0.0))
                if not usable:
                    continue
                rate = 100.0 * slowdowns / usable if usable and thresholds[category] is not None else None
                mean_severity = severity_sum / slowdowns if slowdowns else None
                row = {"SEGMENT ID": sid, "ROAD CATEGORY": category,
                    "USABLE TRAVERSALS": usable, "SLOWDOWN OCCURRENCES": slowdowns,
                    "RECURRENCE RATE (%)": "" if rate is None else f"{rate:.6f}",
                    "MEAN SEVERITY (%)": "" if mean_severity is None else f"{mean_severity:.6f}"}
                writer.writerow(row)
                if (usable > args.min_traversals and rate is not None and rate > args.min_recurrence
                        and mean_severity is not None and mean_severity > args.min_severity):
                    consistent_writer.writerow(row)
                    consistent_count += 1
        raw_path.replace(args.results_dir / raw_path.name)
        summary_path.replace(args.results_dir / summary_path.name)
        consistent_path.replace(args.results_dir / consistent_path.name)
    print(f"Processed {len(files)} segment files; found {sum(v[1] for v in stats.values())} slowdowns "
          f"and {consistent_count} consistent slowdown segments.")


if __name__ == "__main__":
    main()
