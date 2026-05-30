# N-Fold Marker Temporal Filtering Pipeline

Minimal thesis repository for reproducing the temporal filtering output from one Tello fullTest video.

## What Is Included

- Pipeline scripts needed to process one video end-to-end.
- Shared detector code for 3-fold, 4-fold, and 5-fold markers.
- Core `src/` modules used by the detectors and temporal filter.
- Minimal `MarkerLocator` code used for N-fold marker convolution.
- Marker templates used for pose estimation.
- One sample video and matching OptiTrack CSV:
  - `sample_data/fulltest/3fold_23_001.mp4`
  - `sample_data/fulltest/3fold_23_001_optitrack.csv`

Large datasets, old outputs, archived experiments, generated plots/videos, and unrelated documentation are intentionally excluded.

## Install

Using `uv`:

```bash
uv sync
```

Or using `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run The Sample

Quick test:

```bash
python3 run_temporal_filter_gaussian_xyz_pipeline_fulltest.py \
  sample_data/fulltest/3fold_23_001.mp4 \
  --fold-type 3fold \
  --optitrack-csv sample_data/fulltest/3fold_23_001_optitrack.csv \
  --output-root outputs \
  --run-name 3fold_23_001_quick \
  --max-frames 30
```

Full sample video:

```bash
python3 run_temporal_filter_gaussian_xyz_pipeline_fulltest.py \
  sample_data/fulltest/3fold_23_001.mp4 \
  --fold-type 3fold \
  --optitrack-csv sample_data/fulltest/3fold_23_001_optitrack.csv \
  --output-root outputs \
  --run-name 3fold_23_001
```

## Expected Outputs

The run folder will contain the same kind of files as `master/temporalfilter/testfull`, including:

- `annotated_filtered.mp4`
- `poses_filtered.csv`
- `world_frame_comparison.csv`
- `world_frame_comparison.png`
- `world_frame_rotation_comparison.png`
- `xyz_bias_analysis.png`
- `xyz_bias_analysis_corrected.csv`
- `xyz_bias_filtered.csv`
- `gaussian_filtered_xyz_comparison.png`
- `temporal_filter_gaussian_pipeline_report.md`
