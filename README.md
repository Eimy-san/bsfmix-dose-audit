# Auditing Dose Matching in Frequency and Amplitude Mixing for Robust Steel Surface Defect Detection

Code, protocol and audit artifacts for the paper *"Auditing Dose Matching in Frequency and Amplitude Mixing for Robust Steel Surface Defect Detection"* (Discover Computing, Springer Nature).

## Overview

We train YOLOv8 detectors with a frequency-amplitude (FMix) augmentation
suite on NEU-DET and ask whether the *delivered* dose of each augmented
training arm matches its *intended* dose. The central audit compares a
visibility-gated arm against a box-blind dose-matched arm whose per-attempt
targets are drawn from the gated arm's conditional dose distribution
(approximate distribution matching within the calibration tolerance; see
`docs/REVISION_PROTOCOL_V1.md`). All gates, budgets and
calibration are auditable from logged per-attempt doses.

## Layout

- `code/` — implementation, evaluation, audit and figure/table scripts
- `docs/REVISION_PROTOCOL_V1.md` — the prespecified protocol and its amendment log
- `experiments/` — summary artifacts backing the numbers in the paper

## Key files

| File | Purpose |
| --- | --- |
| `code/fmix.py` | FMix augmentation suite (mixing masks, band-limited noise) |
| `code/fmix_ops.py` | Shared operator math (band-limited perturbations) |
| `code/fmix_budget.py` | Per-image RMS dose budgets (q = unscaled per-image delta RMS) |
| `code/fmix_visibility.py` | Visibility-gated augmentation |
| `code/fmix_trainer.py` | Training loop integration |
| `code/calibrate_revision_rms.py` | SHA-256-grouped 50/50 calibration/replay split and RMS calibration |
| `code/fmix_run_audit.py` | Parses per-epoch dose logs; hit rates, zero rates, KS statistics |
| `code/eval_tta.py`, `code/tta_methods.py` | Evaluation protocol (BN adaptation, TENT) and test-time adaptation methods |
| `code/summarize_revision_neu.py` | Aggregate runs into the main/condition tables |
| `code/make_revision_figures2.py` | Paper figures (heatmap, dose audit ECDFs) |
| `code/export_revision_visibility_review.py` | Export paired views for the visibility audit |
| `code/spectral_analysis.py` | Defect vs. background high-frequency spectral analysis |

## Environment

- Python 3, PyTorch (CUDA), Ultralytics YOLOv8
- Training: 100 epochs, batch 16, 640x640, SGD lr0=0.01, momentum 0.937, weight decay 5e-4, FP32
- Hardware used for all reported runs: one NVIDIA RTX 3090

## Data

The NEU-DET steel surface defect dataset is publicly available through the
Kaggle dataset repository at
https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database
(archive downloadable directly via the Kaggle API endpoint; the 1,800
images verified byte-identical to the distribution used here by SHA-256).
An archival mirror is available at https://doi.org/10.5281/zenodo.21867307.
See the paper's Data availability statement for the staging/manifest
details (train 1295 / val 143 / test 360 images, SHA-256 manifest).

## License

MIT — see [LICENSE](LICENSE).
