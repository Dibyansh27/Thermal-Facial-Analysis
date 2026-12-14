#!/usr/bin/env python3
"""
STEP 3 (optional but recommended) - AVERAGE ACROSS FRAMES  ->  more reliable numbers
====================================================================================

You capture several frames of the same person. A single frame carries sensor
noise and tiny landmark jitter. Averaging each region over all the frames gives
a much more stable, trustworthy temperature - and tells you how steady it was.

For each person folder it writes:
    region_AVERAGE.xlsx   one row per region with:
        mean_temp           <- the region temperature, AVERAGED over all frames (use this)
        frame_to_frame_sd   <- how much that reading wobbled between frames (small = reliable)
        min_temp / max_temp <- averaged over frames
        within_region_sd    <- average spread of temperature inside the region
        n_frames            <- how many frames it was averaged over

USAGE
-----
    python 3_average.py                       # auto: every person folder
    python 3_average.py thermal_output\\Alice  # just one folder
"""

import os
import sys
import json
import importlib
import numpy as np
import pandas as pd

# reuse the tested readers from step 2 (module name starts with a digit)
stats = importlib.import_module("2_region_stats")
ROOT = "thermal_output"


def average_folder(folder):
    jsons = sorted(f for f in os.listdir(folder) if f.endswith("_regions.json"))
    per_region = {}
    n = 0
    for jf in jsons:
        base = jf.replace("_regions.json", "")
        csv_path = os.path.join(folder, base + "_raw.csv")
        if not os.path.exists(csv_path):
            continue
        data = json.load(open(os.path.join(folder, jf)))
        regions = data.get("regions", data)
        rows = stats.region_stats_for_capture(
            stats.load_temperature_matrix(csv_path), regions)
        if not rows:
            continue
        n += 1
        for r in rows:
            per_region.setdefault(r["region"], []).append(r)

    if n == 0:
        return 0

    out = []
    for region, rows in per_region.items():
        means = np.array([r["mean_temp"] for r in rows], dtype=float)
        out.append({
            "region": region,
            "n_frames": len(rows),
            "mean_temp": round(float(means.mean()), 2),
            "frame_to_frame_sd": round(float(means.std()), 2),
            "min_temp": round(float(np.mean([r["min_temp"] for r in rows])), 2),
            "max_temp": round(float(np.mean([r["max_temp"] for r in rows])), 2),
            "within_region_sd": round(float(np.mean([r["sd_temp"] for r in rows])), 2),
            "skin_fraction": round(float(np.mean([r.get("skin_fraction", 1.0) for r in rows])), 2),
        })

    df = pd.DataFrame(out, columns=["region", "n_frames", "mean_temp",
                                    "frame_to_frame_sd", "min_temp", "max_temp",
                                    "within_region_sd", "skin_fraction"])
    df.to_excel(os.path.join(folder, "region_AVERAGE.xlsx"),
                index=False, sheet_name="Averaged")
    label = os.path.basename(folder.rstrip("\\/")) or folder
    print(f"[{label}] -> region_AVERAGE.xlsx  ({len(df)} regions, averaged over {n} frames)")
    return 1


def main():
    if len(sys.argv) > 1:
        if not os.path.isdir(sys.argv[1]):
            print(f"Folder not found: {sys.argv[1]}")
            return
        if average_folder(sys.argv[1]) == 0:
            print("No captures found there.")
        return

    if not os.path.isdir(ROOT):
        print(f"'{ROOT}' not found. Run 1_CAPTURE first.")
        return

    did = 0
    if any(f.endswith("_regions.json") for f in os.listdir(ROOT)):
        did += average_folder(ROOT)
    for name in sorted(os.listdir(ROOT)):
        sub = os.path.join(ROOT, name)
        if os.path.isdir(sub) and any(f.endswith("_regions.json") for f in os.listdir(sub)):
            did += average_folder(sub)
    if did == 0:
        print(f"No captures found in '{ROOT}'.")


if __name__ == "__main__":
    main()
