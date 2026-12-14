#!/usr/bin/env python3
"""
SELF-TEST / DIAGNOSTIC
======================
Checks that everything needed is installed and working:
  - Python packages (numpy, pandas, opencv, openpyxl, dlib)
  - the native Seek runtime DLL loads
  - the model + canonical template files are present and load
  - whether a Seek camera is currently connected
Run it any time things don't work.  Double-click 0_CHECK_SETUP.bat
"""
import os
import sys

SEEK_LIB_DIR = os.environ.get("SEEKTHERMAL_LIB_DIR", "")
os.environ.setdefault("SEEKTHERMAL_LIB_DIR", SEEK_LIB_DIR)
if os.path.isdir(os.environ["SEEKTHERMAL_LIB_DIR"]):
    try:
        os.add_dll_directory(os.environ["SEEKTHERMAL_LIB_DIR"])
    except Exception:
        pass

ok = True
def check(label, fn):
    global ok
    try:
        info = fn()
        print(f"  [ OK ] {label}" + (f"  ({info})" if info else ""))
    except Exception as e:
        ok = False
        print(f"  [FAIL] {label}  ->  {e}")

print("\n== Python packages ==")
check("numpy",    lambda: __import__("numpy").__version__)
check("pandas",   lambda: __import__("pandas").__version__)
check("opencv",   lambda: __import__("cv2").__version__)
check("openpyxl", lambda: __import__("openpyxl").__version__)
check("dlib",     lambda: __import__("dlib").__version__)

print("\n== Seek runtime ==")
def _seek():
    import seekcamera  # noqa
    return "native seekcamera.dll loaded from " + os.environ["SEEKTHERMAL_LIB_DIR"]
check("seekcamera SDK + DLL", _seek)

print("\n== Model / template files ==")
def _models():
    import dlib, numpy as np
    dlib.simple_object_detector("models/dlib_face_detector.svm")
    dlib.shape_predictor("models/dlib_landmark_predictor.dat")
    np.load("canonical/canonical_landmarks.npy")
    r = np.load("canonical/canonical_regions.npy", allow_pickle=True).item()
    return f"{len(r)} face regions in template"
check("models + canonical", _models)

print("\n== Camera connection (optional) ==")
def _camera():
    import time
    from seekcamera import SeekCameraManager, SeekCameraIOType, SeekCameraManagerEvent
    found = {"n": 0}
    def on_event(camera, event_type, status, _):
        if event_type == SeekCameraManagerEvent.CONNECT:
            found["n"] += 1
            found["id"] = camera.chipid
    with SeekCameraManager(SeekCameraIOType.USB) as mgr:
        mgr.register_event_callback(on_event, None)
        time.sleep(2.0)   # give USB a moment to enumerate
    if found["n"]:
        return f"camera detected: {found.get('id','?')}"
    raise RuntimeError("no camera detected - plug in the Seek camera (this is fine if you just want Step 2)")
check("Seek camera", _camera)

print("\n" + ("ALL GOOD - you can capture (Step 1) and make Excel (Step 2)."
              if ok else
              "Some checks failed - see [FAIL] lines above."))
sys.exit(0 if ok else 1)
