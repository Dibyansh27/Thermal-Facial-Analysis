#!/usr/bin/env python3
"""
STEP 2 - REGION TEMPERATURE STATISTICS  ->  EXCEL
=================================================

For every capture it reads:
    <name>_raw.csv       (the 240 x 320 temperature matrix, deg C)
    <name>_regions.json  (the face-region polygons produced in step 1)

...and for EACH face region it computes:
    min , max , mean , SD (standard deviation)      (+ pixel_count and range)

It writes, per capture:
    <name>_stats.xlsx    one sheet, one row per region  (open this in Excel)
and one combined file PER FOLDER:
    region_stats_ALL.xlsx   and   region_stats_ALL.csv

PERSON SEPARATION
-----------------
Step 1 saves each person into their own sub-folder, e.g.
    thermal_output\\Alice\\ ,  thermal_output\\Bob\\
When you just double-click 2_MAKE_EXCEL.bat (no argument) this script makes a
SEPARATE Excel report inside each person's folder - people are never mixed.

USAGE
-----
    python 2_region_stats.py                 # auto: one report per person folder
    python 2_region_stats.py thermal_output\\Alice   # just this one folder
    python 2_region_stats.py thermal_output/demo   # synthetic example
"""

import os
import sys
import json
import cv2
import numpy as np
import pandas as pd

REF_H, REF_W = 240, 320
ROOT = "thermal_output"


def load_temperature_matrix(csv_path):
    """Read the raw temperature CSV as a REF_H x REF_W float matrix.
    The capture script writes a header row (0,1,2,...), so the default read
    (header=True) already gives 240 x 320."""
    mat = pd.read_csv(csv_path).to_numpy(dtype=np.float32)
    if mat.shape != (REF_H, REF_W):
        h, w = mat.shape
        fixed = np.zeros((REF_H, REF_W), dtype=np.float32)
        fixed[:min(h, REF_H), :min(w, REF_W)] = mat[:REF_H, :REF_W]
        mat = fixed
    return mat


USE_SKIN_MASK = True   # ignore background/hair pixels inside each region

STAT_COLUMNS = ["region", "min_temp", "max_temp", "mean_temp",
                "sd_temp", "temp_range", "skin_fraction", "pixel_count"]


def compute_skin_mask(temperature_map):
    """Separate the warm face (skin) from the cooler background / hair.

    A thermal face is much warmer than the room and than hair, so Otsu's
    threshold on the temperature image cleanly splits skin from non-skin.
    Returns a 0/1 mask the same size as the temperature map.
    """
    norm = cv2.normalize(temperature_map, None, 0, 255,
                         cv2.NORM_MINMAX).astype(np.uint8)
    thr, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (norm >= thr).astype(np.uint8)
    # tidy up specks and holes, keep the solid face blob
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def region_stats_for_capture(temperature_map, regions, skin_mask=None):
    if skin_mask is None and USE_SKIN_MASK:
        skin_mask = compute_skin_mask(temperature_map)

    rows = []
    for region_name, polygon_points in regions.items():
        polygon = np.array(polygon_points, dtype=np.int32)
        rmask = np.zeros((REF_H, REF_W), dtype=np.uint8)
        cv2.fillPoly(rmask, [polygon], 1)
        total = int(rmask.sum())
        if total == 0:
            continue

        if skin_mask is not None:
            skin_px = temperature_map[(rmask == 1) & (skin_mask == 1)]
            frac = skin_px.size / total
            # if the region is almost entirely off the skin, keep whatever skin
            # pixels exist (frac flags it as unreliable); else use skin pixels.
            pixels = skin_px if skin_px.size >= 10 else (
                skin_px if skin_px.size > 0 else temperature_map[rmask == 1])
        else:
            pixels = temperature_map[rmask == 1]
            frac = 1.0

        if pixels.size == 0:
            continue

        rows.append({
            "region":      region_name,
            "min_temp":    round(float(pixels.min()),  2),
            "max_temp":    round(float(pixels.max()),  2),
            "mean_temp":   round(float(pixels.mean()), 2),
            "sd_temp":     round(float(pixels.std()),  2),   # standard deviation
            "temp_range":  round(float(pixels.max() - pixels.min()), 2),
            "skin_fraction": round(float(frac), 2),          # 1.0=all skin, low=off-face
            "pixel_count": int(pixels.size),
        })
    return rows


def process_folder(folder):
    """Make per-capture + combined Excel for ONE folder (= one person)."""
    json_files = sorted(f for f in os.listdir(folder) if f.endswith("_regions.json"))
    if not json_files:
        return 0

    label = os.path.basename(folder.rstrip("\\/")) or folder
    print(f"\n[{label}]  {len(json_files)} capture(s)")
    combined = []

    for jf in json_files:
        base = jf.replace("_regions.json", "")
        csv_path = os.path.join(folder, base + "_raw.csv")
        if not os.path.exists(csv_path):
            print(f"   [skip] {base}: matching {base}_raw.csv not found")
            continue

        with open(os.path.join(folder, jf)) as f:
            data = json.load(f)
        regions = data.get("regions", data)

        rows = region_stats_for_capture(load_temperature_matrix(csv_path), regions)
        if not rows:
            print(f"   [skip] {base}: no region pixels landed on the image")
            continue

        df = pd.DataFrame(rows, columns=STAT_COLUMNS)
        df.to_excel(os.path.join(folder, base + "_stats.xlsx"),
                    index=False, sheet_name="RegionStats")
        print(f"   [ok]   {base}: {len(df)} regions")

        df.insert(0, "capture", base)
        combined.append(df)

    if combined:
        all_df = pd.concat(combined, ignore_index=True)
        all_df.to_csv(os.path.join(folder, "region_stats_ALL.csv"), index=False)
        all_df.to_excel(os.path.join(folder, "region_stats_ALL.xlsx"),
                        index=False, sheet_name="AllCaptures")
        print(f"   => {folder}\\region_stats_ALL.xlsx  "
              f"({len(all_df)} rows, {all_df['capture'].nunique()} captures)")
    return len(combined)


def main():
    # Explicit folder given -> process just that one.
    if len(sys.argv) > 1:
        folder = sys.argv[1]
        if not os.path.isdir(folder):
            print(f"Folder not found: {folder}")
            return
        if process_folder(folder) == 0:
            print(f"No captures (_regions.json) found in '{folder}'.")
        return

    # No argument -> auto mode over thermal_output:
    #   - loose captures directly in thermal_output\
    #   - one report per person sub-folder
    if not os.path.isdir(ROOT):
        print(f"'{ROOT}' folder not found. Run 1_CAPTURE first.")
        return

    did = 0
    if any(f.endswith("_regions.json") for f in os.listdir(ROOT)):
        did += process_folder(ROOT)
    for name in sorted(os.listdir(ROOT)):
        sub = os.path.join(ROOT, name)
        if os.path.isdir(sub) and any(f.endswith("_regions.json") for f in os.listdir(sub)):
            did += process_folder(sub)

    if did == 0:
        print(f"No captures found in '{ROOT}'. Run 1_CAPTURE first, then try again.")
    else:
        print("\nDone. Each person's Excel is inside their own folder.")


if __name__ == "__main__":
    main()
