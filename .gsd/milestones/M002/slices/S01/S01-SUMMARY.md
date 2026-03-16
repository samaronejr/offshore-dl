---
status: complete
started: 2026-03-16
completed: 2026-03-16
tests_before: 214
tests_after: 214
---

# S01 Summary: Docker GPU Pipeline — Build, Run, Verify

## What Was Done

### T01: Fix Dockerfile and add docker_run.sh
- **Dockerfile rewritten** — venv-based (`python3.11 -m venv /opt/venv`) instead of system pip. Multi-stage: `base` (core deps) → `train` (FM + dev deps, configs, tests). CUDA 12.4.1 + cuDNN runtime, Python 3.11.
- **pyproject.toml `[fm]` extras expanded** — added `chronos-forecasting>=1.4`, `accelerate>=0.30`, `einops>=0.7`
- **`.dockerignore` created** — excludes `.git/`, `.gsd/`, `mlruns/`, `results/`, `data/`, `__pycache__/`
- **`scripts/docker_run.sh`** — convenience wrapper: `--gpus all`, volume mounts for data (ro), results, mlruns, reports, HF cache. Supports `NO_GPU=1` and `OFFSHORE_DL_IMAGE` env overrides.

### T02: Verify GPU training inside container
- **Docker build succeeds** — `offshore-dl:train` image (18.6GB), all layers cached on rebuild
- **All imports verified** — Python 3.11.0rc1, PyTorch 2.10.0+cu128, transformers 4.57.6, chronos, offshore_dl
- **212/214 tests pass inside container** — 2 failures are data-dependent (`test_analysis.py` expects result JSONs; pass when results/ is mounted)
- **CPU training verified end-to-end in Docker** — LSTM on CDF produces valid result JSON with metrics
- **GPU verification script created** — `scripts/verify_gpu.sh` — exact 3-step sequence for GPU machine

## Key Decisions
- **Venv over --break-system-packages**: Ubuntu 22.04's pip (22.x) doesn't support the flag. Venv is cleaner anyway.
- **Removed HF_TOKEN from Dockerfile**: Docker warns about secrets in build args. Token should be passed at runtime via env or mount.

## Verification Evidence
```
Docker build: ✓ (exits 0, image created)
Container imports: ✓ (Python 3.11, PyTorch 2.10, transformers 4.57, chronos, offshore_dl)
Tests in container: 212/214 passed (2 data-dependent, expected)
CPU training in Docker: ✓ (LSTM on CDF, 2 epochs, results/lstm/cdf.json written)
GPU training: deferred to user (no local GPU — scripts/verify_gpu.sh ready)
```

## Files Changed
- `docker/Dockerfile` — rewritten (venv approach, multi-stage)
- `.dockerignore` — new
- `scripts/docker_run.sh` — new
- `scripts/verify_gpu.sh` — new
- `pyproject.toml` — `[fm]` extras expanded

## What's Next
- S02: TimesFM & TiRex zero-shot FMs in Docker (depends on working image from S01 ✓)
- S03: Full-scale production runs (depends on working image from S01 ✓)
- User should run `scripts/verify_gpu.sh` on a GPU machine to fully close R013
