"""Compute category thresholds from quality-eligible segment traversal speeds.

For each segment, use the linearly interpolated 85th percentile of its eligible
traversal speeds. Each segment contributes equally to its category's median,
including segments with only one eligible traversal. The threshold is a
configurable multiplier (default 0.75) times that median.
The segment output includes only segments with a usable traversal speed;
quality-ineligible speeds do not contribute to the percentile.

Run: python scripts/7_speed_thresholds.py --multiplier 0.75
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAG_COLUMNS = ("LARGE GAP FLAG", "MAP MATCHING ISSUE FLAG", "INCOMPLETE TRAVERSAL FLAG", "BUS STOP EXCLUSION FLAG")


def percentile(values: list[float], probability: float) -> float:
    """Linear interpolation between neighbouring ordered values (n - 1)."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments-dir", type=Path, default=ROOT / "data/segmented gps")
    parser.add_argument("--segment-table", type=Path, default=ROOT / "data/final osm/edge_segments.csv")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--multiplier", type=float, default=0.75)
    args = parser.parse_args()
    if not math.isfinite(args.multiplier) or args.multiplier <= 0:
        parser.error("--multiplier must be positive and finite")
    segments = {}
    with args.segment_table.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sid = row["SEGMENT ID"]
            if sid in segments:
                raise ValueError(f"Duplicate segment ID: {sid}")
            segments[sid] = (row["ROAD CATEGORY"], int(row["ROAD CATEGORY RANK"]))
    files = sorted(args.segments_dir.rglob("*.csv"))
    if not files:
        parser.error(f"No traversal files in {args.segments_dir}")
    per_segment = {}
    categories = defaultdict(list)
    eligible_by_category = Counter()
    flag_counts = Counter()
    all_events = eligible_events = 0
    for number, path in enumerate(files, 1):
        sid = path.stem
        if sid not in segments or sid in per_segment:
            raise ValueError(f"Unknown or duplicate segment file: {path}")
        speeds = []
        usable = 0
        count = 0
        with path.open(newline="", encoding="utf-8-sig", buffering=1024 * 1024) as f:
            reader = csv.DictReader(f)
            required = set(FLAG_COLUMNS) | {"SEGMENT ID", "THRESHOLD ELIGIBLE", "TRAVERSAL SPEED (km/h)"}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError(f"Missing quality columns in {path}")
            for row in reader:
                count += 1
                if row["SEGMENT ID"] != sid:
                    raise ValueError(f"Wrong segment in {path}")
                flags = [row[c] for c in FLAG_COLUMNS]
                if any(v not in ("0", "1") for v in flags) or row["THRESHOLD ELIGIBLE"] not in ("0", "1"):
                    raise ValueError(f"Invalid quality flag in {path}")
                for col, value in zip(FLAG_COLUMNS, flags):
                    flag_counts[col] += int(value)
                eligible = row["THRESHOLD ELIGIBLE"] == "1"
                if eligible != all(v == "0" for v in flags):
                    raise ValueError(f"Inconsistent eligibility in {path}")
                value = row["TRAVERSAL SPEED (km/h)"].strip()
                if value:
                    speed = float(value)
                    if not math.isfinite(speed) or speed < 0:
                        raise ValueError(f"Invalid traversal speed in {path}")
                    usable += 1
                if eligible:
                    if not value:
                        raise ValueError(f"Missing eligible speed in {path}")
                    if not math.isfinite(speed) or speed <= 0:
                        raise ValueError(f"Invalid eligible speed in {path}")
                    speeds.append(speed)
        if not count:
            raise ValueError(f"Empty segment file: {path}")
        p85 = percentile(speeds, 0.85) if speeds else None
        per_segment[sid] = (count, len(speeds), p85, usable)
        all_events += count
        eligible_events += len(speeds)
        category, _ = segments[sid]
        eligible_by_category[category] += len(speeds)
        if p85 is not None:
            categories[category].append(p85)
        if number % 2000 == 0:
            print(f"Processed {number}/{len(files)} segment files", flush=True)
    segment_rows = []
    totals = Counter()
    traversed = Counter()
    ranks = {}
    for sid, (category, rank) in segments.items():
        if category in ranks and ranks[category] != rank:
            raise ValueError(f"Inconsistent category rank: {category}")
        ranks[category] = rank
        totals[category] += 1
        if sid in per_segment:
            traversed[category] += 1
        count, eligible, p85, usable = per_segment.get(sid, (0, 0, None, 0))
        if not usable:
            continue
        segment_rows.append({"SEGMENT ID": sid, "ROAD CATEGORY RANK": rank, "ROAD CATEGORY": category,
            "TRAVERSAL EVENTS": count, "ELIGIBLE EVENTS": eligible,
            "85TH PERCENTILE TRAVERSAL SPEED (km/h)": "" if p85 is None else f"{p85:.6f}"})
    category_rows = []
    for category in sorted(ranks, key=ranks.get):
        values = categories[category]
        median = statistics.median(values) if values else None
        category_rows.append({"ROAD CATEGORY RANK": ranks[category], "ROAD CATEGORY": category,
            "TOTAL SEGMENTS": totals[category], "SEGMENTS WITH EVENTS": traversed[category],
            "SEGMENTS WITH ELIGIBLE SPEEDS": len(values), "ELIGIBLE EVENTS": eligible_by_category[category],
            "MEDIAN SEGMENT 85TH PERCENTILE (km/h)": "" if median is None else f"{median:.6f}",
            "THRESHOLD MULTIPLIER": args.multiplier,
            "SPEED THRESHOLD (km/h)": "" if median is None else f"{median * args.multiplier:.6f}"})
    write_csv(args.results_dir / "segment_speed_percentiles.csv", ["SEGMENT ID", "ROAD CATEGORY RANK", "ROAD CATEGORY",
        "TRAVERSAL EVENTS", "ELIGIBLE EVENTS", "85TH PERCENTILE TRAVERSAL SPEED (km/h)"], segment_rows)
    write_csv(args.results_dir / "speed thresholds.csv", list(category_rows[0]), category_rows)
    summary = {"events": all_events, "eligible_events": eligible_events, "traversed_segment_files": len(files),
        "segments_with_eligible_speeds": sum(len(v) for v in categories.values()),
        "flagged_event_counts_overlapping": dict(flag_counts), "multiplier": args.multiplier,
        "speed_measure": "segment length divided by complete traversal duration (km/h)",
        "percentile_method": "linear interpolation at index (n - 1) * 0.85",
        "minimum_eligible_traversals_per_segment": 1}
    (args.results_dir / "traversal quality summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
