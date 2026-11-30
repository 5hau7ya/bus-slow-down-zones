"""Render detected slowdown segments by mean severity as a PNG map.

Run: python scripts/9_slowdown_visualisation.py
Use --slowdowns results/segmentwise_slowdowns.csv to map all detected slowdowns.
Severity is the mean percentage below the road category's speed threshold,
calculated over slowdown occurrences. Segments with no severity are omitted.
Requires geopandas, matplotlib, and a GeoPackage reader such as pyogrio.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slowdowns", type=Path, default=ROOT / "results/consistent_slowdowns.csv")
    parser.add_argument("--roads", type=Path, default=ROOT / "data/final osm/road_segments.gpkg")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/slowdown_visualisation/slowdown_map.png")
    args = parser.parse_args()

    data = pd.read_csv(args.slowdowns, dtype={"SEGMENT ID": str})
    required = {"SEGMENT ID", "MEAN SEVERITY (%)"}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing columns in {args.slowdowns}: {sorted(required - set(data.columns))}")
    if data["SEGMENT ID"].isna().any() or data["SEGMENT ID"].duplicated().any():
        raise ValueError("Slowdown segment IDs must be present and unique")
    severity = pd.to_numeric(data["MEAN SEVERITY (%)"], errors="raise")
    if ((severity.notna()) & ~severity.between(0, 100)).any():
        raise ValueError("Mean severity must be between 0 and 100 percent")
    data = data.assign(severity=severity).dropna(subset=["severity"])
    if data.empty:
        raise ValueError("No segments with a mean severity to plot")

    segments = gpd.read_file(args.roads, layer="segments")
    if segments.crs is None or "segment_id" not in segments:
        raise ValueError("The segments layer must have a CRS and segment_id column")
    if segments["segment_id"].isna().any() or segments["segment_id"].duplicated().any():
        raise ValueError("Road segment IDs must be present and unique")
    mapped = segments.merge(data, left_on="segment_id", right_on="SEGMENT ID", how="inner", validate="one_to_one")
    if len(mapped) != len(data):
        raise ValueError(f"{len(data) - len(mapped)} slowdown segments have no matching road geometry")
    if mapped.geometry.is_empty.any() or mapped.geometry.isna().any():
        raise ValueError("Some slowdown segments have missing or empty geometry")

    # Project to a local metric CRS for a spatially accurate map and margins.
    if segments.crs.is_geographic:
        metric_crs = segments.estimate_utm_crs()
        segments = segments.to_crs(metric_crs)
        mapped = mapped.to_crs(metric_crs)
    xmin, ymin, xmax, ymax = mapped.total_bounds
    pad = max(xmax - xmin, ymax - ymin, 1000) * 0.05
    fig, ax = plt.subplots(figsize=(12, 12), constrained_layout=True)
    segments.plot(ax=ax, color="#d5d9dc", linewidth=0.35, zorder=1)
    # Draw more severe segments last when opposite-direction geometries overlap.
    norm = Normalize(vmin=0, vmax=100)
    mapped.sort_values("severity").plot(ax=ax, column="severity", cmap="YlOrRd",
                                        norm=norm, linewidth=1.8, zorder=2)
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("Bus slowdown segments", fontsize=18, weight="bold")
    colourbar = fig.colorbar(ScalarMappable(norm=norm, cmap="YlOrRd"), ax=ax,
                             orientation="horizontal", fraction=0.035, pad=0.02, shrink=0.7)
    colourbar.set_label("Mean severity (% below speed threshold)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {len(mapped)} slowdown segments to {args.output}")


if __name__ == "__main__":
    main()
