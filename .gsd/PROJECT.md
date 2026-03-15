# Project

## What This Is

An MLOps-driven experimental benchmarking framework for offshore production monitoring using deep learning. Compares six DL architectures across three tasks: supervised fault classification (3W/Petrobras), unsupervised anomaly discovery (CDF/PI System), and gas production forecasting (NSTA Ganymede). Built as a reusable framework where others can plug in new models or datasets.

MSc dissertation project at UFRJ/COPPE PEE — "Production Forecasting and Anomaly Detection on Offshore Platforms Using Deep Learning."

## Core Value

Reproducible, statistically rigorous benchmark results comparing four DL paradigms (recurrent baseline, zero-shot FMs, fine-tuned FM, neural operator) on real offshore production data — with publication-quality output for the dissertation and a reusable framework for future researchers.

## Current State

Raw data downloaded for all three datasets. No code yet. Implementation plan documented in `IMPLEMENTATION_PLAN.md`.

- 3W v2.0.0: 2,228 parquet instances across 10 classes (0=normal, 1-9=faults), 1.8GB, pre-assigned benchmark folds for real-well subset
- CDF: Single compressor (23-KA-9101), 4,367 hourly rows, 12 sensor variables, no labels
- Ganymede: 7 wells, ~49k daily rows (1995–2016), 25 columns, gas production target

## Architecture / Key Patterns

- **Language:** Python 3.13, PyTorch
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
