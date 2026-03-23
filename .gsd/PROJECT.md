# Project

## What This Is

An MLOps-driven experimental benchmarking framework for offshore production monitoring using deep learning. Compares six DL architectures across three tasks: supervised fault classification (3W/Petrobras), unsupervised anomaly discovery (CDF/PI System), and gas production forecasting (NSTA Ganymede). Built as a reusable framework where others can plug in new models or datasets.

MSc dissertation project at UFRJ/COPPE PEE — "Production Forecasting and Anomaly Detection on Offshore Platforms Using Deep Learning."

## Core Value

Reproducible, statistically rigorous benchmark results comparing four DL paradigms (recurrent baseline, zero-shot FMs, fine-tuned FM, neural operator) on real offshore production data — with publication-quality output for the dissertation and a reusable framework for future researchers.

## Current State

**M002 complete.** All 5 slices (S01–S05) done.

- Docker image `offshore-dl:train` built and GPU-verified (CUDA 12.4.1, Python 3.11 venv, all core+FM+dev deps including timesfm-1.3.0 and tirex-ts-1.4.0)
- All 6 models (LSTM, DeepONet, PatchTST, Chronos, TimesFM, TiRex) produce Ganymede and CDF results
- `scripts/docker_run.sh` convenience wrapper operational
- Multi-horizon production sweep wired: `run_production_ganymede.py` covers 6 models × 4 horizons (7/14/30/90d) × 2 modes (192 runs total)
- Per-well mode operational: all 7 wells at all 4 horizons, output naming `ganymede_h{H}_per_well_{well}.json`
- Full 3W training script: `run_production_3w.py` trains LSTM/DeepONet/PatchTST on 208k-sample dataset with TemporalSplitCV
- DVC pipeline: 11 stages including `train_ganymede_multihorizon` and `train_3w_full`
- `--horizon` and `--mode` CLI flags added to `run_experiment.py`; horizon/mode-aware output naming
- **S04 complete: HPC scripts** — `push_to_registry.sh` (GHCR push + air-gapped fallback), `singularity_run.sh` (Apptainer/Singularity runner mirroring docker_run.sh), `nacad_job.slurm` (Ganymede, 4h), `nacad_job_3w.slurm` (3W, 24h); TiRex V100 incompatibility and HF cache pre-download documented inline; all scripts pass `bash -n` and have `set -euo pipefail`
- **S05 complete: Publication Output Refresh** — 7 report files in `reports/`: 3 track tables (6 models each), 2 new tables (multi-horizon 7d/14d/30d/90d, per-well vs multi-well), comparison_summary.md, statistical_tests.json (Friedman p=0.0382, significant=True, native bool); 245/245 tests pass
- D#41: 3W production uses TemporalSplitCV (folds_clf_02.csv v1.x incompatible with v2.0.0 parquets)
- D#42-44: Apptainer-first detection, SINGULARITYENV_/APPTAINERENV_ token prefix, --no-home venv isolation
- D#45-47: numpy.bool_ serialization fix, per-well name extraction, per-well table layout switching
- LSTM smoke test: 32 files across 4 horizons × 8 targets (1 multi_well + 7 per_well) confirmed
- 245 tests pass (8 FM library skips expected)
- All 18 active requirements at PASS status

**Next action:** GPU production runs for non-LSTM models to fully populate multi-horizon/per-well tables; LaTeX visual inspection (advisor UAT).

- 3W v2.0.0: 2,228 parquet instances across 10 classes (0=normal, 1-9=faults), 1.8GB, 208k windows full dataset
- CDF: Single compressor (23-KA-9101), 4,367 hourly rows, 12 sensor variables, no labels
- Ganymede: 7 wells, ~49k daily rows (1995–2016), 25 columns, gas production target

## Architecture / Key Patterns

- **Language:** Python >=3.11 (Docker uses 3.11), PyTorch
- **Config:** OmegaConf/Hydra-style hierarchical YAML (`configs/`)
- **Tracking:** MLflow (nested runs) + Optuna HPO
- **Reproducibility:** DVC pipelines, deterministic seeds, config-driven everything
- **Compute:** Docker (cloud GPU) + Singularity (NACAD/COPPE HPC Slurm)
- **Structure:** `src/` package layout — `data/`, `models/`, `training/`, `evaluation/`, `utils/`
- **Models:** Common `BaseModel` interface, pluggable architecture registry

## Capability Contract

See `.gsd/REQUIREMENTS.md` for the explicit capability contract, requirement status, and coverage mapping.

## Milestone Sequence

- [ ] M001: Experimental Pipeline — Full benchmarking pipeline from raw data to dissertation-ready comparative analysis
