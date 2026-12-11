# Bus Slow Down Zones

This repository contains the scripts written to analyse the GPS tracking data of 39 buses in Thoothukudi, Tamil Nadu. The analysis aims at finding the consistent slow down zones in the city. 

The results can be accessed [here](https://drive.google.com/drive/folders/103YZmpPIkmjrGaFCiwIm_CAYyymBfDJV?usp=share_link)

## AIM

Identify road segments where buses repeatedly travel substantially slower than a representative speed for their road category, while accounting for GPS quality and slowdowns associated with bus stops. The results can help prioritize locations for further investigation.

## METHODOLOGY

1. **Prepare the inputs.** Match GPS device identifiers to vehicle numbers and extract bus stop locations from the source spreadsheets. Clean invalid or out-of-area coordinates and condense long zero-speed runs at the ends of GPS files; group their coordinates into staging areas.
2. **Account for bus stops.** Assign observations within 100 m of a stop to their nearest stop. Remove a stop-buffer visit when its minimum speed is at least 10 km/h below nearby approach/departure speeds, and record qualifying stop visits separately.
3. **Match to roads.** Use a directed OSM driving network and a Newson–Krumm hidden Markov model to match GPS observations to roads. Divide directed edges into segments with a target maximum length of 200 m and assign road categories.
4. **Estimate traversals.** Interpolate segment entry and exit times along directed paths and calculate traversal speed from segment length and duration. Flag potentially unreliable traversals, including long GPS gaps, map-matching issues, incomplete traversals, and intervals spanning excluded stop observations.
5. **Calculate thresholds.** For each segment, calculate the 85th percentile of quality-eligible traversal speeds. For each road category, take the median of those segment percentiles and multiply it by 0.75. Each segment with an eligible speed contributes equally, even if it has only one eligible traversal.
6. **Detect and map slowdowns.** A traversal is a slowdown when its speed is below its category threshold. Severity is the percentage below that threshold; recurrence is the percentage of usable traversals that are slowdowns. By default, a consistent slowdown has **more than 40** usable traversals, **more than 50%** recurrence, and **more than 30%** mean slowdown severity. Detection includes usable quality-flagged traversals; the raw output retains their eligibility flag.

## RESULTS

The results currently in [results](https://drive.google.com/drive/folders/103YZmpPIkmjrGaFCiwIm_CAYyymBfDJV?usp=share_link) contain **3,851,665 slowdown occurrences**, summaries for **15,277 segments** with usable traversals, and **2,215 consistent slowdown segments**. These are counts in the existing output files, not independent road locations: segments are directional and a road may contain several segments. Results depend on the input data and parameters used for the run.

| Road category | Speed threshold (km/h) |
| --- | ---: |
| Local access | 16.19 |
| Minor connector | 24.42 |
| Secondary arterial | 24.22 |
| Primary arterial | 31.36 |
| Trunk route | 39.88 |

Key outputs:

- `results/consistent_slowdowns.csv`: segments meeting the consistency criteria.
- `results/segmentwise_slowdowns.csv`: traversal counts, recurrence, and mean severity by segment.
- `results/raw_slowdowns.csv`: individual slowdown events and their threshold-eligibility flag.
- `results/speed thresholds.csv` and `results/segment_speed_percentiles.csv`: category thresholds and underlying segment percentiles.
- `results/traversal quality summary.json`: event and quality-flag counts used in threshold calculation.
- `results/slowdown_visualisation/slowdown_map.png`: consistent slowdown segments colored by mean severity.
- `results/stop time/` and `results/bus_staging/`: stop-visit and vehicle staging outputs.

## INTERPRETATION AND LIMITATIONS

Traversal times and speeds are estimates based on GPS observations, interpolated segment boundaries, and inferred road paths. The method flags uncertain events, but slowdown detection includes all usable traversal speeds, including flagged ones. Bus-stop filtering is heuristic and may not capture every stop-related delay. Thresholds are derived from the observed fleet and road categories, rather than legal speed limits or free-flow measurements; sparsely observed segments can influence them. Device timestamps are treated as local times without time-zone conversion. Findings are candidates for investigation, not proof of the cause of a slowdown.
