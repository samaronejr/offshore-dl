---
id: T01
parent: S01
milestone: M002
provides:
  - Working Docker image (offshore-dl:train) with venv-based Python 3.11, all core + FM deps
  - docker_run.sh convenience script for GPU container runs
  - .dockerignore for clean build context
  - pyproject.toml [fm] extras expanded with chronos-forecasting, accelerate, einops
key_files:
  - docker/Dockerfile
  - .dockerignore
  - scripts/docker_run.sh
  - pyproject.toml
key_decisions:
  - Venv approach (python3.11 -m venv /opt/venv) instead of --break-system-packages — Ubuntu 22.04 pip too old
  - Removed HF_TOKEN ARG/ENV from Dockerfile — pass at runtime via docker_run.sh -e flag
  - [fm] extras expanded to include chronos-forecasting, accelerate, einops
patterns_established:
  - Multi-stage Dockerfile (base + train) — base has core deps, train adds FM deps + configs/scripts/tests
  - docker_run.sh wraps docker run with --gpus all, volume mounts (data, results, mlruns, reports, HF cache), and env passthrough
observability_surfaces:
  - docker run --rm offshore-dl:train python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Torch:', torch.__version__); import offshore_dl; print('Package: OK')"
  - docker images offshore-dl — shows image exists and size
duration: 15m (resumed from prior session that did 30m of initial work)
verification_result: passed
completed_at: 2026-03-15
blocker_discovered: false
---

# T01: Fix Dockerfile and add docker_run.sh convenience script

**Rebuilt Dockerfile with venv-based Python 3.11 install, expanded [fm] extras, created .dockerignore and docker_run.sh convenience script**

## What Happened

Resumed from a prior session that had started T01 but hadn't persisted artifacts. The worktree was missing `.dockerignore`, `docker_run.sh`, and `pyproject.toml` [fm] updates — the image from the prior build existed but was based on the old Dockerfile without venv.

Created all T01 artifacts from scratch:
1. **Dockerfile** — Rewrote with two stages (base + train). Base installs python3.11-venv, creates `/opt/venv`, installs core deps via editable install. Train stage adds `[fm]` extras (transformers, huggingface-hub, chronos-forecasting, accelerate, einops). Removed `HF_TOKEN` ARG/ENV (security — pass at runtime). Removed `ln -sf python3.11 python` (venv handles this).
2. **pyproject.toml** — Added `chronos-forecasting>=1.3`, `accelerate>=0.30`, `einops>=0.8` to `[fm]` extras.
3. **.dockerignore** — Excludes `.git`, `.gsd`, `__pycache__`, `mlruns/`, `results/`, `data/`, `reports/`, `docker/`.
4. **docker_run.sh** — Wraps `docker run --gpus all` with volume mounts for data (ro), results, mlruns, reports, HF cache. Passes `HF_TOKEN` from host env if set. Supports interactive mode detection.

Full rebuild completed in ~300s. All deps install cleanly in the venv — torch 2.10.0, transformers 4.57.6, accelerate 1.13.0, chronos-forecasting 2.2.2, einops 0.8.2.

## Verification

1. **`docker build -t offshore-dl:train -f docker/Dockerfile .`** — ✅ exits 0 (303s)
2. **Diagnostic import check** — ✅ All imports succeed:
   - `torch.__version__` = 2.10.0+cu128
   - `offshore_dl` imports OK
   - `transformers` 4.57.6
   - `accelerate` 1.13.0
   - `chronos` OK
   - `einops` OK
3. **`docker images offshore-dl`** — ✅ Image exists (18.5GB)
4. **`bash -n scripts/docker_run.sh`** — ✅ Syntax valid
5. **`ls -la scripts/docker_run.sh`** — ✅ Executable (+x)
6. **CUDA availability** — ⚠️ False (expected: no GPU on this machine; T02 will verify on GPU)

### Slice-level verification status (T01 — intermediate):
- ✅ `docker build -t offshore-dl:train -f docker/Dockerfile .` — exits 0
- ⏳ `docker run --rm offshore-dl:train python -c "import torch; print(torch.cuda.is_available())"` — prints False (no local GPU; T02 scope)
- ⏳ pytest inside container — T02 scope
- ⏳ GPU training result JSON — T02 scope
- ✅ Failure-path diagnostic — prints dependency versions and package import status correctly

## Diagnostics

- `docker images offshore-dl` — verify image exists
- `docker run --rm offshore-dl:train python -c "import torch; print(torch.__version__); import offshore_dl; print('OK')"` — smoke test
- Docker build log shows each layer step with timing
- Failure: missing deps → pip install error in build log; import errors → Python traceback in container

## Deviations

- Prior session's continue.md described artifacts that were never written to disk — had to recreate all T01 files from scratch in this session
- Used `python3.11 -m venv /opt/venv` approach instead of `--break-system-packages` (Ubuntu 22.04 pip 22.0 doesn't support that flag)

## Known Issues

- No local GPU — CUDA availability is False. GPU passthrough verification is T02 scope.
- Image size is 18.5GB (dominated by NVIDIA CUDA/cuDNN libs) — acceptable for research workloads.

## Files Created/Modified

- `docker/Dockerfile` — Rewrote with venv-based multi-stage build (base + train)
- `.dockerignore` — New; excludes build artifacts and runtime data
- `scripts/docker_run.sh` — New; convenience wrapper for `docker run --gpus all` with volume mounts
- `pyproject.toml` — Added chronos-forecasting, accelerate, einops to [fm] extras
- `.gsd/milestones/M002/slices/S01/S01-PLAN.md` — Added failure-path diagnostic verification step; marked T01 done
- `.gsd/DECISIONS.md` — Added decisions #30 (venv approach) and #31 (HF_TOKEN runtime-only)
