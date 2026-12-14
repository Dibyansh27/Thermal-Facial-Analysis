#!/usr/bin/env python3
"""
OPTIONAL - PROCESS A FOLDER OF ALREADY-CAPTURED IMAGE + CSV PAIRS
================================================================

Use this ONLY if you already have thermal captures saved as pairs:
    <name>.png   (the thermal picture)
    <name>.csv   (the matching 240 x 320 temperature matrix)
(for example your old  Seek\  or  seek_image\  folders).

It does the whole pipeline in one go for every pair in the folder:
    detect face -> fit the ~24 regions -> compute min/max/mean/SD per region
and writes:
    <name>_regions.json / _regions.png   next to each input
    region_stats_ALL.xlsx / .csv         one combined Excel report

USAGE
-----
    python optional_batch_from_pairs.py  path\to\folder

If your CSV has NO header row, change HAS_HEADER to False below.
"""

import os
import sys
import json
import cv2
import dlib
import numpy as np
import pandas as pd

# ---- config ---------------------------------------------------------------
FOLDER = sys.argv[1] if len(sys.argv) > 1 else "sample_data"
HAS_HEADER = True          # True: CSV first row is 0,1,2,...  ->  read as header
REF_H, REF_W = 240, 320

FACE_DETECTOR_PATH   = "models/dlib_face_detector.svm"
LANDMARK_MODEL_PATH  = "models/dlib_landmark_predictor.dat"
CANONICAL_LANDMARKS_PATH = "canonical/canonical_landmarks.npy"
CANONICAL_REGIONS_PATH   = "canonical/canonical_regions.npy"

# ---- load models ----------------------------------------------------------
detector  = dlib.simple_object_detector(FACE_DETECTOR_PATH)
predictor = dlib.shape_predictor(LANDMARK_MODEL_PATH)
CANONICAL_LANDMARKS = np.load(CANONICAL_LANDMARKS_PATH).astype(np.float32)
CANONICAL_REGIONS   = np.load(CANONICAL_REGIONS_PATH, allow_pickle=True).item()


def infer_regions(img_gray):
    faces = detector(img_gray, 1)
    if len(faces) == 0:
        return None
    shape = predictor(img_gray, faces[0])
    landmarks = np.array([(shape.part(i).x, shape.part(i).y)
                          for i in range(shape.num_parts)], dtype=np.float32)
    M_norm, _ = cv2.estimateAffinePartial2D(landmarks, CANONICAL_LANDMARKS,
                                            method=cv2.LMEDS)
    if M_norm is None:
        return None
    M_inv = cv2.invertAffineTransform(M_norm)
    regions = {}
    for name, canon_poly in CANONICAL_REGIONS.items():
        pts = np.hstack([canon_poly.astype(np.float32),
                         np.ones((canon_poly.shape[0], 1))])
        regions[name] = (M_inv @ pts.T).T.astype(int)
    return regions


def load_matrix(csv_path):
    mat = pd.read_csv(csv_path, header=0 if HAS_HEADER else None).to_numpy(np.float32)
    h, w = mat.shape
    fixed = np.zeros((REF_H, REF_W), np.float32)
    fixed[:min(h, REF_H), :min(w, REF_W)] = mat[:REF_H, :REF_W]
    return fixed


def main():
    if not os.path.isdir(FOLDER):
        print(f"Folder not found: {FOLDER}")
        return

    pngs = sorted(f for f in os.listdir(FOLDER) if f.lower().endswith(".png")
                  and not f.endswith("_regions.png"))
    print(f"Found {len(pngs)} image(s) in '{FOLDER}'")
    combined = []

    for png in pngs:
        base = os.path.splitext(png)[0]
        csv_path = os.path.join(FOLDER, base + ".csv")
        if not os.path.exists(csv_path):
            print(f"  [skip] {base}: no matching {base}.csv")
            continue

        gray = cv2.imread(os.path.join(FOLDER, png), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"  [skip] {base}: image unreadable")
            continue

        regions = infer_regions(gray)
        if regions is None:
            print(f"  [skip] {base}: no face detected")
            continue

        # save regions json + overlay
        with open(os.path.join(FOLDER, base + "_regions.json"), "w") as f:
            json.dump({"regions": {n: p.tolist() for n, p in regions.items()}},
                      f, indent=2)
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for poly in regions.values():
            cv2.polylines(overlay, [poly.astype(np.int32)], True, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(FOLDER, base + "_regions.png"), overlay)

        # temperature stats
        temp = load_matrix(csv_path)
        for name, poly in regions.items():
            mask = np.zeros((REF_H, REF_W), np.uint8)
            cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
            px = temp[mask == 1]
            if px.size == 0:
                continue
            combined.append({
                "capture": base, "region": name,
                "min_temp": round(float(px.min()), 2),
                "max_temp": round(float(px.max()), 2),
                "mean_temp": round(float(px.mean()), 2),
                "sd_temp": round(float(px.std()), 2),
                "temp_range": round(float(px.max() - px.min()), 2),
                "pixel_count": int(px.size),
            })
        print(f"  [ok]   {base}: {len(regions)} regions")

    if combined:
        df = pd.DataFrame(combined)
        df.to_csv(os.path.join(FOLDER, "region_stats_ALL.csv"), index=False)
        df.to_excel(os.path.join(FOLDER, "region_stats_ALL.xlsx"),
                    index=False, sheet_name="AllCaptures")
        print(f"\nReport: {FOLDER}/region_stats_ALL.xlsx  ({len(df)} rows)")
    else:
        print("\nNothing processed (no face detected in any pair).")


if __name__ == "__main__":
    main()
