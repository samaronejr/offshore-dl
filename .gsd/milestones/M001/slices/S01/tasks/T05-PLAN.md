---
estimated_steps: 7
estimated_files: 7
---

# T05: DataLoader factory, Docker image, and integration verification

**Slice:** S01 — Scaffold, Configs & Data Pipeline
**Milestone:** M001

## Description

Close the slice: implement `BalancedBatchSampler`, `create_dataloader()` factory with GPU-optimized defaults, diagnostic `check.py` script, Docker multi-stage image, and integration tests proving all 3 datasets work end-to-end through DataLoaders.

## Steps

1. Implement `BalancedBatchSampler` in `src/offshore_dl/data/dataloaders.py`: given labels array, produces batch indices ensuring each batch contains representatives of multiple event classes. Round-robin sampling across classes.
2. Implement `create_dataloader(dataset, batch_size, balanced=False, ...)` factory: sets GPU-optimized defaults (pin_memory=True, prefetch_factor=2, persistent_workers=True, num_workers from config). When `balanced=True`, uses BalancedBatchSampler.
3. Create `src/offshore_dl/data/check.py`: runnable via `python -m offshore_dl.data.check`. Loads all 3 datasets from config, prints summary stats (dataset name, length, sample shapes, dtypes, NaN check, memory estimate). Exits 0 on success, 1 with clear error message on failure.
4. Create `docker/Dockerfile`: multi-stage build. Stage 1 (base): `nvidia/cuda:12.4-cudnn9-runtime-ubuntu22.04`, installs Python 3.11, pip, PyTorch (CUDA 12.4), scientific stack. Stage 2 (train): copies source, installs package with FM optional deps, downloads HF model cache dir. Use `ARG HF_TOKEN` for gated model access.
5. Create `docker/docker-compose.yml`: services `train` (GPU, volumes for data/mlruns/configs), `mlflow` (port 5000, sqlite backend, artifact root). Create `docker/.env.template` with placeholder env vars.
6. Write `tests/test_integration.py`: create DataLoader for each of the 3 datasets, iterate one batch, verify batch tensor shapes (batch_size, w, n_vars) and dtypes (float32). Test BalancedBatchSampler produces batches with ≥2 distinct classes. Test create_dataloader with default and custom params.
7. Update `.gitignore` to exclude `data/processed/`, `mlruns/`, `optuna.db`, `*.egg-info`. Run full test suite and verify Docker build.

## Must-Haves

- [ ] `create_dataloader()` produces batched tensors for all 3 datasets
- [ ] `BalancedBatchSampler` produces class-diverse batches (≥2 classes per batch)
- [ ] `python -m offshore_dl.data.check` runs without errors and prints stats for all 3 datasets
- [ ] `docker build -f docker/Dockerfile -t offshore-dl .` succeeds
- [ ] `pytest tests/ -v` — all tests pass (config, reproducibility, transforms, datasets, integration)

## Verification

- `pytest tests/ -v --tb=short` — full test suite passes
- `python -m offshore_dl.data.check` — prints stats for ThreeW, CDF, Ganymede without errors
- `docker build -f docker/Dockerfile -t offshore-dl .` — image builds successfully

## Observability Impact

- Signals added/changed: `check.py` prints structured dataset summary (name, length, shapes, dtypes, NaN counts, memory estimate)
- How a future agent inspects this: `python -m offshore_dl.data.check` — single command validates all data pipeline health
- Failure state exposed: check.py exits 1 with dataset name, file path, and error message on any failure

## Inputs

- `src/offshore_dl/data/datasets.py` — all 3 dataset classes from T02-T04
- `src/offshore_dl/data/base.py` — BaseDataset ABC from T01
- `configs/` — all YAML configs from T01
- `IMPLEMENTATION_PLAN.md` — Phase 0 Step 0.4 (Docker), Phase 2 Steps 2.2-2.3 (DataLoader)

## Expected Output

- `src/offshore_dl/data/dataloaders.py` — BalancedBatchSampler + create_dataloader factory
- `src/offshore_dl/data/check.py` — diagnostic script
- `docker/Dockerfile` — multi-stage GPU image
- `docker/docker-compose.yml` — train + mlflow services
- `docker/.env.template` — environment variable template
- `tests/test_integration.py` — integration tests for all 3 datasets through DataLoaders
- `.gitignore` — updated with processed data, mlruns, optuna exclusions
