# CellScope Research v3

A research prototype for three goals:
1. Cell/tissue morphology and exploratory cancer-vs-normal image classification.
2. Spheroid morphology and time-lapse measurement comparisons.
3. Basic handling of grayscale TIFF stacks with a threshold-based voxel proxy.

## Install and run
Requires Python 3.10+.

Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Typical workflow
1. Upload images in **Image analysis** and inspect each segmentation overlay.
2. Download the CSV of features.
3. For classification, add a `label` column with `normal` or `cancer`, then upload it under **Cancer / normal model**.
4. For time-lapse analysis, prepare a CSV with `timepoint`, a measurement column, and ideally `spheroid_id` and `group`.
5. For TIFF stacks, check the stack axis order and provide pixel size and Z spacing if known.

## Safety and scientific validity
This is not a validated diagnostic system. Do not use outputs for clinical decisions. With fewer than 100 images, predictive modelling is exploratory and unstable. Cross-validation in this prototype is not group-aware; use specimen/patient-level validation before drawing scientific conclusions. The 3D stack volume is a rough threshold-based proxy and must not be treated as a validated volumetric segmentation.
