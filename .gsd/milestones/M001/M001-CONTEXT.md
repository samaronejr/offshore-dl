# M001: Experimental Pipeline

**Gathered:** 2026-03-15
**Status:** Ready for planning

## Project Description

Benchmarking framework for comparing six deep learning architectures across three offshore production monitoring tasks: supervised 10-class fault classification (3W v2.0.0), unsupervised anomaly discovery via prediction/reconstruction error (CDF), and multi-horizon gas production forecasting (NSTA Ganymede). Four architectural paradigms compared: recurrent baseline (LSTM), zero-shot foundation models (TimesFM 2.5, Chronos-2, TiRex), fine-tuned foundation model (PatchTST-FM), and neural operator (Time-Dependent DeepONet).

## Why This Milestone

This is the entire experimental pipeline — the complete path from raw data to dissertation-ready results. There's no prior milestone; the project starts here. The dissertation defense is months away, giving time for methodical execution.

## User-Visible Outcome

### When this milestone is complete, the user can:

- Run `python -m offshore_dl.train --config configs/base.yaml` to reproduce all experiments
- Run `dvc repro` to recreate all results from raw data
- Browse MLflow UI to inspect any experiment, fold, or trial
- Open generated LaTeX tables and figures directly in the COPPE thesis document
- Install the package and plug in a new model by subclassing BaseModel

### Entry point / environment

- Entry point: Python module CLI (`python -m offshore_dl.train`) and DVC pipeline (`dvc repro`)
- Environment: Docker container (cloud GPU) or Singularity on NACAD HPC (Slurm)
- Live dependencies involved: MLflow tracking server (local), Optuna SQLite storage

## Completion Class

- Contract complete means: All models produce fold-level metrics on all applicable tracks; metrics match expected ranges; naive baselines are beaten
- Integration complete means: Full pipeline runs end-to-end from raw data through reporting; MLflow logs are consistent; DVC reproduces
- Operational complete means: Pipeline runs on both Docker and NACAD HPC environments

## Final Integrated Acceptance

To call this milestone complete, we must prove:

- `dvc repro` from a clean clone produces identical metric values to the original run
- All 6 models have results on all applicable tracks with fold-level statistics
- Comparative tables show statistical significance tests between model pairs
- Generated LaTeX compiles in the COPPE template without manual edits
- A new model can be added by implementing BaseModel + adding a YAML config

## Risks and Unknowns

- DeepONet for time series is unconventional — may not converge or compete; early slice retires this risk
- CDF data is very small (4.4k hourly) — deep models may overfit; need careful regularization strategy
- Zero-shot FMs may not support all sensor variable types — API/model compatibility needs verification
- Foundation model weights may be large — download and caching strategy for HPC environments
- 3W existing folds cover only 7 of 10 classes (real wells) — models trained on this subset won't see classes 4, 8, 9
- NVIDIA driver mismatch on local machine — all GPU work happens remotely

## Existing Codebase / Prior Art

- `IMPLEMENTATION_PLAN.md` — Detailed 38KB implementation plan with file structure, module specs, and phased approach
- `data/raw/3w/` — 3W v2.0.0 parquet files, 10 classes, 2,228 instances, 1.8GB
- `data/raw/3w/folds/folds_clf_02.csv` — Pre-assigned 5-fold CV splits for real-well instances (166 instances, 7 classes)
- `data/raw/CogniteDataFusion/` — Single compressor CSV, 4,367 hourly rows, 12 sensor variables, no labels
- `data/raw/NSTA_datasets/` — Ganymede field data (raw xlsx + cleaned CSV), prior EDA notebooks and figures

> See `.gsd/DECISIONS.md` for all architectural and pattern decisions — it is an append-only register; read it during planning, append to it during execution.

## Relevant Requirements

- R001–R005: Core experimental tracks and comparisons
- R006–R010: Reproducibility and methodological rigor
- R011–R015: Output quality and operability
- R016–R018: Scientific standards (baselines, cost tracking, significance testing)

## Scope

### In Scope

- All 6 model architectures on all applicable tracks
- 3W supervised classification (10 classes, existing benchmark folds)
- CDF unsupervised anomaly discovery (all 6 models, prediction/reconstruction error)
- Ganymede multi-horizon forecasting (7d, 14d, 30d, 90d; per-well + multi-well)
- MLflow tracking, Optuna HPO, DVC pipelines
- Docker multi-stage image (Singularity-compatible)
- Publication-quality COPPE LaTeX output
- Reusable framework with pluggable models/datasets

### Out of Scope / Non-Goals

- Real-time/streaming inference
- Web UI dashboard
- Polished CLI (functional scripts are sufficient)
- Dedicated Singularity .def file (Docker pull is sufficient initially)

## Technical Constraints

- Python 3.13, PyTorch (version TBD based on FM requirements)
- Must run on both Docker (cloud) and Singularity (NACAD HPC/Slurm)
- Foundation model weights cached and shareable across HPC users
- All random seeds must be controllable for reproducibility
- COPPE LaTeX template styling for all figures/tables

## Integration Points

- MLflow — local tracking server for experiment logging and model registry
- Optuna — SQLite-backed study storage for HPO trials
- DVC — pipeline orchestration and artifact versioning
- HuggingFace Hub — foundation model weight downloads (TimesFM, Chronos-2, PatchTST)
- NACAD/Slurm — job submission scripts for HPC training

## Open Questions

- 3W folds cover only 7 of 10 classes — should we supplement with simulated data for missing classes (4, 8, 9)? Current plan: use existing folds as-is for comparability, note limitation in dissertation
- CDF has one column 100% missing (Poly Eff Dev) — drop or impute? Likely drop.
- TimesFM 2.5 / Chronos-2 / TiRex compatibility with multivariate sensor data — needs verification during S07
