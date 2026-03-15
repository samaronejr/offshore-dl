# M002: GPU Production Runs & Full Benchmark — Context

**Gathered:** 2026-03-15
**Status:** Ready for planning

## Background

M001 delivered the complete framework: 4 model architectures running locally (LSTM, DeepONet, PatchTST, Chronos), 2 zero-shot FM wrappers ready for Docker (TimesFM, TiRex), comparison tables, statistical tests, LaTeX output, and a DVC pipeline. All on CPU with small epoch counts.

M002 closes the remaining gaps for dissertation-ready results: Docker containerization for GPU training, multi-horizon forecasting sweeps, per-well vs multi-well comparison, full-epoch runs with proper CV, and updated publication output reflecting production results.

## What's Already Built

- `docker/Dockerfile` — multi-stage (base + train), CUDA 12.4.1, Python 3.11, `pip install -e .`
- `src/offshore_dl/run_experiment.py` — CLI with MODEL_REGISTRY, DATASET_REGISTRY, `build_experiment()`
- `scripts/run_{lstm,deeponet,patchtst,chronos}_baseline.py` — CPU baseline scripts
- `configs/data/ganymede.yaml` — already declares `horizons: [7, 14, 30, 90]` and `modes: [per_well, multi_well]`
- `src/offshore_dl/models/{timesfm_wrapper,tirex_wrapper}.py` — complete wrappers with graceful ImportError
- `src/offshore_dl/analysis/compare.py` — loads results, ranks, tests, generates LaTeX
- `dvc.yaml` — 7-stage pipeline
- 214 tests passing

## Key Constraints

- Local machine has no usable GPU (CUDA driver mismatch) — all GPU work must be via Docker or HPC
- TimesFM requires Python <3.12 — Docker image uses Python 3.11, which satisfies this
- TiRex needs GPU with CUDA compute capability ≥8.0
- NACAD HPC uses Singularity, not Docker — needs `singularity pull docker://` or a `.def` file
- Dissertation defense timeline — results must be production-quality

## Decisions Locked from M001

- 10 classes for 3W (D#1)
- Multi-horizon 7d/14d/30d/90d (D#5)
- Both per-well and multi-well Ganymede (D#4)
- StratifiedGroupKFoldCV for GPU 3W runs (D#21)
- Dual compute: Docker + Singularity (D#6)
- COPPE LaTeX output (D#8)
- Wilcoxon + Friedman statistical tests (D#9)
