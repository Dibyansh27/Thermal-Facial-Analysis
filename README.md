# Thermal Facial Analysis

A Python pipeline for comparing temperature across facial regions and over time. It pairs radiometric frames with polygon coordinates. A colour rendering alone cannot recover the temperature at each pixel.

## Run the synthetic example

With Python 3.11, run `python -m pip install -r requirements.txt` and then `python demo.py`. The demo builds three 320 × 240 frames, processes them with the same statistics code used for camera captures, and checks the resulting workbook. It requires no face images or camera.

Open `thermal_output/demo/region_stats_ALL.xlsx` to compare the two artificial regions, or `region_AVERAGE.xlsx` to inspect averages across the three frames. Expected means are 32.1 and 33.1 °C.

## Processing pipeline

1. **Capture** — `1_capture_seek.py` reads a Seek Thermal camera, estimates facial landmarks with dlib and transforms a reference region template into image coordinates.
2. **Measure** — `python 2_region_stats.py PATH` pairs files named `FRAME_raw.csv` (240 rows × 320 columns with a header) and `FRAME_regions.json` (region names mapped to arrays of x,y pairs). OpenCV fills each polygon and uses Otsu thresholding to estimate the warm area. Each row includes the minimum, maximum, mean, standard deviation, pixel count and fraction retained.
3. **Compare** — `python 3_average.py PATH` aggregates the frames in one session. Check coverage alongside temperature. A mask with no retained pixels falls back to all pixels inside the region.

## Optional hardware path

The Windows capture scripts also require dlib, the Seek Thermal SDK and its Python bindings. Set `SEEKTHERMAL_LIB_DIR` to the directory containing the SDK DLLs. Run `python check_setup.py` from the repository root after providing these compatible files from a trusted source.

- `models/dlib_face_detector.svm` and `models/dlib_landmark_predictor.dat`
- `canonical/canonical_landmarks.npy` with reference landmark coordinates, and `canonical/canonical_regions.npy` with a dictionary of region polygons in the same coordinate space

The scripts load a pickled NumPy dictionary. Use a template you trust. The SDK, detector weights, reference template, participant captures and exported spreadsheets are excluded from this repository. The original analysis used a 19-region template. This is an experimental measurement tool with no diagnostic claims.

