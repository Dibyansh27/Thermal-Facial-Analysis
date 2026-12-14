#!/usr/bin/env python3
"""
STEP 1 - LIVE CAPTURE FROM THE SEEK THERMAL CAMERA + FACE REGIONS
================================================================

Uses the official Seek Thermal Python SDK to stream the camera live.
A window shows the live thermal image. Each time you press 'c' it saves,
into thermal_output\\:

    <timestamp>_raw.csv      the per-pixel TEMPERATURE matrix in deg C  (this is
                             what Step 2 uses for min/max/mean/SD)
    <timestamp>_raw.png      colour thermal picture
    <timestamp>_regions.png  the picture with the face regions outlined
    <timestamp>_regions.json the region polygons

Keys:   c = capture a frame     q = quit

Then run  2_region_stats.py  to get the Excel per-region statistics.
"""

import os
import sys
from pathlib import Path

# =====================================================
# SEEK RUNTIME LOCATION  (must be set BEFORE importing seekcamera)
# =====================================================
# Folder that contains seekcamera.dll (from the Seek Thermal SDK you unzipped).
SEEK_LIB_DIR = os.environ.get("SEEKTHERMAL_LIB_DIR", "")
if "SEEKTHERMAL_LIB_DIR" not in os.environ:
    os.environ["SEEKTHERMAL_LIB_DIR"] = SEEK_LIB_DIR
# Also add to the DLL search path (needed on Python 3.8+ Windows)
if os.path.isdir(os.environ["SEEKTHERMAL_LIB_DIR"]):
    try:
        os.add_dll_directory(os.environ["SEEKTHERMAL_LIB_DIR"])
    except Exception:
        pass

import cv2
import dlib
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime
from threading import Condition, Lock
import msvcrt   # Windows console keyboard - reliable, does not need window focus

from seekcamera import (
    SeekCameraIOType,
    SeekCameraManager,
    SeekCameraManagerEvent,
    SeekCameraFrameFormat,
    SeekCamera,
)

# =====================================================
# MODELS  (already in place - no change needed)
# =====================================================
FACE_DETECTOR_PATH   = "models/dlib_face_detector.svm"
LANDMARK_MODEL_PATH  = "models/dlib_landmark_predictor.dat"
CANONICAL_LANDMARKS_PATH = "canonical/canonical_landmarks.npy"
CANONICAL_REGIONS_PATH   = "canonical/canonical_regions.npy"

OUTPUT_DIR = "thermal_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

detector  = dlib.simple_object_detector(FACE_DETECTOR_PATH)
predictor = dlib.shape_predictor(LANDMARK_MODEL_PATH)
CANONICAL_LANDMARKS = np.load(CANONICAL_LANDMARKS_PATH).astype(np.float32)
CANONICAL_REGIONS   = np.load(CANONICAL_REGIONS_PATH, allow_pickle=True).item()


# =====================================================
# FACE LANDMARKS -> REGIONS
# =====================================================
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


def colormap(thermal):
    norm = cv2.normalize(thermal, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)


# =====================================================
# LIVE FRAME HOLDER (filled by the SDK callback thread)
# =====================================================
class FrameHolder:
    def __init__(self):
        self.lock = Lock()
        self.cond = Condition(self.lock)
        self.thermography = None      # HxW float32, deg C
        self.camera = None
        self.busy = False


def on_frame(_camera, camera_frame, holder):
    therm = camera_frame.thermography_float
    if therm is None:
        return
    with holder.cond:
        holder.thermography = np.asarray(therm.data, dtype=np.float32).copy()
        holder.cond.notify()


def on_event(camera, event_type, event_status, holder):
    if event_type == SeekCameraManagerEvent.CONNECT:
        if holder.busy:
            return
        holder.busy = True
        holder.camera = camera
        camera.register_frame_available_callback(on_frame, holder)
        camera.capture_session_start(SeekCameraFrameFormat.THERMOGRAPHY_FLOAT)
        print("Camera connected:", camera.chipid)
    elif event_type == SeekCameraManagerEvent.DISCONNECT:
        if holder.camera == camera:
            camera.capture_session_stop()
            holder.camera = None
            holder.busy = False
        print("Camera disconnected")
    elif event_type == SeekCameraManagerEvent.ERROR:
        print("Camera error:", event_status)


# =====================================================
# SAVE ONE CAPTURE
# =====================================================
def save_capture(thermal):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1) temperature matrix -> CSV (with header row, like the original pipeline)
    pd.DataFrame(thermal).to_csv(f"{OUTPUT_DIR}/{ts}_raw.csv", index=False)

    # 2) colour picture
    color_img = colormap(thermal)
    cv2.imwrite(f"{OUTPUT_DIR}/{ts}_raw.png", color_img)

    # 3) face regions
    gray = cv2.normalize(thermal, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    regions = infer_regions(gray)
    if regions is None:
        print(f"  Saved csv+png, but NO FACE detected - face the camera and retry. ({ts})")
        return

    overlay = color_img.copy()
    for poly in regions.values():
        cv2.polylines(overlay, [poly.astype(np.int32)], True, (0, 255, 0), 1)
    cv2.imwrite(f"{OUTPUT_DIR}/{ts}_regions.png", overlay)
    with open(f"{OUTPUT_DIR}/{ts}_regions.json", "w") as f:
        json.dump({"timestamp": ts,
                   "regions": {n: p.tolist() for n, p in regions.items()}},
                  f, indent=2)
    print(f"  Saved {ts}_raw.csv + _raw.png + _regions.png + _regions.json  "
          f"({len(regions)} regions)")


# =====================================================
# MAIN
# =====================================================
def main():
    # Ask who is being captured so each person's frames stay in their own folder.
    # Press Enter to skip (saves straight into thermal_output\ like before).
    global OUTPUT_DIR
    subject = input("\nPerson / session name (press Enter to skip): ").strip()
    if subject:
        safe = "".join(c if (c.isalnum() or c in " _-") else "_" for c in subject).strip().replace(" ", "_")
        OUTPUT_DIR = os.path.join("thermal_output", safe)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Saving captures to:  {OUTPUT_DIR}\\")

    # Choose how frames are triggered. Reading this from the console always works.
    mode = input(
        "\nCapture mode:\n"
        "   [ENTER] = MANUAL  (press c to capture, q to quit)\n"
        "   a + ENTER = AUTO  (saves a frame every 2 seconds, no keys needed)\n"
        "Choice: "
    ).strip().lower()
    auto = mode.startswith("a")
    interval = 2.0

    window = "Seek Thermal - preview"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 640, 480)

    with SeekCameraManager(SeekCameraIOType.USB) as manager:
        holder = FrameHolder()
        manager.register_event_callback(on_event, holder)

        if auto:
            print("\n>>> AUTO mode: a frame is saved every 2 seconds automatically.")
            print(">>> Sit facing the camera. Press  q  (or Ctrl+C) IN THIS CONSOLE to stop.\n")
        else:
            print("\n>>> MANUAL mode. Type the keys IN THIS BLACK CONSOLE WINDOW (not the image):")
            print(">>>     c = capture        q = quit\n")

        placeholder = np.zeros((480, 640, 3), np.uint8)
        count = 0
        last_auto = time.time()

        def do_capture(therm):
            nonlocal count
            if therm is None:
                print("  No frame yet - is the camera connected?")
                return
            print("Capturing...")
            save_capture(therm)
            count += 1
            print(f"  total saved: {count}")

        try:
            while True:
                with holder.lock:
                    thermal = holder.thermography.copy() if holder.thermography is not None else None

                if thermal is not None:
                    view = cv2.resize(colormap(thermal), (640, 480),
                                      interpolation=cv2.INTER_NEAREST)
                else:
                    view = placeholder.copy()
                    cv2.putText(view, "waiting for camera...", (150, 240),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                hud = "AUTO: saving every 2s" if auto else "type c / q in the CONSOLE window"
                cv2.putText(view, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(view, f"saved: {count}", (12, 466),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow(window, view)

                # Pump the GUI, and also accept keys from the image window as a fallback.
                wk = cv2.waitKey(30) & 0xFF

                # PRIMARY: read keys from the console (reliable, no window focus needed).
                ck = None
                while msvcrt.kbhit():
                    ck = msvcrt.getch().decode(errors="ignore").lower()

                pressed = None
                if ck in ("c", "q"):
                    pressed = ck
                elif wk in (ord("c"), ord("C")):
                    pressed = "c"
                elif wk in (ord("q"), ord("Q"), 27):
                    pressed = "q"

                if pressed == "c" and not auto:
                    do_capture(thermal)
                elif pressed == "q":
                    print("Quitting.")
                    break

                if auto and thermal is not None and (time.time() - last_auto) >= interval:
                    do_capture(thermal)
                    last_auto = time.time()

                try:
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
        except KeyboardInterrupt:
            print("\nStopped (Ctrl+C).")

    cv2.destroyAllWindows()
    for _ in range(4):        # flush the GUI queue so the window actually closes
        cv2.waitKey(1)


if __name__ == "__main__":
    main()
