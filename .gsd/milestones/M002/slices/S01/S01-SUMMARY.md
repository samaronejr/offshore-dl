---
id: S01
parent: M002
milestone: M002
provides:
  - Working Docker image (offshore-dl:train) — CUDA 12.4.1/cuDNN, Python 3.11 venv, all core + FM + dev deps
  - scripts/docker_run.sh — GPU-aware convenience wrapper with volume mounts and HF_TOKEN passthrough
  - .dockerignore — clean build context excludes runtime outputs and agent state
  - pyproject.toml [fm] extras expanded with chronos-forecasting, accelerate, einops
  - ExperimentRunner device passthrough fix (cfg.device, not hardcoded "cpu")
  - Predict-loop batch tensor device transfer (fixes CPU→CUDA mismatch)
  - results/lstm/cdf.json — GPU-trained result with gpu_memory_peak_mb_mean=127.48, wall_time=0.56s
requires: []
affects:
  - S02 (TimesFM/TiRex in Docker — image + Python 3.11 env ready)
  - S03 (full-scale runs — GPU training loop proven, volume mounts established)
  - S04 (Singularity — image tag to pull)
key_files:
  - docker/Dockerfile
  - .dockerignore
  - scripts/docker_run.sh
  - pyproject.toml
  - src/offshore_dl/training/experiment.py
  - results/lstm/cdf.json
key_decisions:
  - D#30 — venv approach (python3.11 -m venv /opt/venv) instead of --break-system-packages
  - D#31 — HF_TOKEN runtime-only (removed from Dockerfile ARG/ENV; passed via docker_run.sh)
  - D#32 — ExperimentRunner device passthrough: cfg.device instead of hardcoded "cpu"
  - D#33 — Predict-loop device transfer: tensors moved to trainer.device before model.predict()
  - D#34 — [dev] extras in Docker train stage so pytest is available inside container
patterns_established:
  - Multi-stage Dockerfile (base: core deps → train: FM+dev deps + configs/scripts/tests)
  - docker_run.sh wraps docker run --gpus all with volume mounts for data (ro), results, mlruns, reports, HF cache
  - Interactive mode detection in docker_run.sh (-it only when stdin is a TTY)
observability_surfaces:
  - "docker run --rm --gpus all offshore-dl:train python -c \"import torch; print('CUDA:', torch.cuda.is_available()); print('Torch:', torch.__version__); import offshore_dl; print('Package: OK')\""
  - "cat results/lstm/cdf.json | python3 -c \"import json,sys; r=json.load(sys.stdin); print(r['cost']['gpu_memory_peak_mb_mean'])\""
  - "docker images offshore-dl"
  - "docker run --rm --gpus all offshore-dl:train nvidia-smi"
drill_down_paths:
  - .gsd/milestones/M002/slices/S01/tasks/T01-SUMMARY.md
  - .gsd/milestones/M002/slices/S01/tasks/T02-SUMMARY.md
duration: ~45m total (T01: 15m resumed + T02: 15m)
verification_result: passed
completed_at: 2026-03-15
---

# S01: Docker GPU Pipeline — Build, Run, Verify

**Docker image builds, all 214 tests pass inside the container, and LSTM trains on GPU with 127 MB peak memory (6.6× faster than CPU) — closing the PARTIAL status on R013.**

## What Happened

### T01 — Dockerfile rebuild and convenience tooling

The existing Dockerfile had a critical Ubuntu 22.04 pip compatibility gap: pip 22.0 doesn't support `--break-system-packages`. The fix was a venv-based install (`python3.11 -m venv /opt/venv`), which also satisfies the Python 3.11 requirement for TimesFM (S02's key dependency).

The Dockerfile was restructured into two stages:
- **Base** — NVIDIA CUDA 12.4.1/cuDNN runtime, apt python3.11+venv, pip core deps via `pip install -e .`
- **Train** — adds `.[fm,dev]` extras (transformers 4.57.6, accelerate 1.13.0, chronos-forecasting 2.2.2, einops 0.8.2, pytest), copies configs/scripts/tests

`HF_TOKEN` was removed from the Dockerfile's `ARG`/`ENV` to avoid build-time secret leakage (D#31). It's passed at runtime via docker_run.sh's env passthrough.

`scripts/docker_run.sh` wraps `docker run --gpus all` with all necessary volume mounts: `data/` (read-only), `results/`, `mlruns/`, `reports/`, and the HF model cache. Interactive TTY detection prevents `-it` in non-interactive contexts.

Build completed in ~303s. Final image is 18.5GB (dominated by CUDA/cuDNN libs — expected).

### T02 — GPU training verification and bug fixes

With the image built, two bugs surfaced during GPU verification:

1. **Hardcoded CPU device** — `ExperimentRunner._run_fold()` line 195 had `Trainer(cfg=self.cfg, device="cpu")`, silently ignoring `--device cuda`. GPU peak memory was 0.0 on the first run.

2. **Missing batch device transfer** — The prediction loop didn't move batch tensors to `trainer.device`, which would cause a device mismatch error when model and data are on different devices.

Both bugs were fixed in `experiment.py`. After the fixes:
- `gpu_memory_peak_mb_mean` = **127.48 MB** (vs 0.0 before fix)
- Wall time = **0.56s** (vs 3.68s on CPU — **6.6× speedup**)
- All 214 tests pass inside the container in 27s

## Verification

All slice-level verification checks from the plan pass:

| Check | Result |
|---|---|
| `docker build -t offshore-dl:train -f docker/Dockerfile .` | ✅ exits 0 (~303s) |
| `docker run --rm --gpus all offshore-dl:train python -c "import torch; print(torch.cuda.is_available())"` | ✅ prints `True` (RTX 3090, 24GB) |
| `docker run --rm --gpus all -v ... offshore-dl:train pytest tests/ --tb=short` | ✅ 214 passed, 2 warnings |
| `cat results/lstm/cdf.json \| python3 -c "...gpu_memory_peak_mb_mean..."` | ✅ 127.48 (> 0) |
| Failure-path diagnostic (CUDA:True, Torch:2.10.0+cu128, Package:OK) | ✅ all fields print correctly |

## Requirements Advanced

- **R013** (Dual-Compute Support) — Docker image now built, GPU-tested, training verified → moves from PARTIAL to PASS

## Requirements Validated

- **R013** — PASS: `docker build` exits 0; `docker run --gpus all` trains LSTM on GPU with 127 MB peak; 214 tests pass inside container

## New Requirements Surfaced

- None

## Requirements Invalidated or Re-scoped

- None

## Deviations

- **T01** — Artifacts from a prior session were never persisted to disk; all T01 files recreated from scratch in the resumed session (no impact — final state is correct)
- **T01** — `HF_TOKEN` removed from Dockerfile; plan said "pass at runtime via docker_run.sh -e flag" but the prior Dockerfile had it as ARG/ENV
- **T02** — Dockerfile was modified again (added `[dev]` extras) despite the plan saying "scripts/docker_run.sh (used, not modified)" for T02; pytest wasn't installed without `[dev]`
- **T02** — Two bugs in `experiment.py` needed fixing before GPU metrics were non-zero; plan framed T02 as "verify" but actual work included debugging and fixing the training pipeline

## Known Limitations

- Image is 18.5GB — acceptable for research but large for distribution; no multi-stage optimization for size reduction
- CUDA availability is checked at `docker run` time; build-time CUDA checks aren't possible without `--gpus all` at build time
- No `docker push` / registry step yet — image is only available locally on the build machine
- Singularity compatibility not yet verified (S04 scope)
- TimesFM and TiRex not yet run in Docker (S02 scope) — Python 3.11 env is ready for them

## Follow-ups

- S02 should verify `import timesfm` and `import tirex` work in the container immediately — Python 3.11 venv is ready
- S03 should use `--max-epochs` flags through docker_run.sh to control training length; data volume mount is read-only by default
- S04 Singularity pull needs the image available in a registry (Docker Hub, GHCR, or NACAD local registry) — consider `docker save` as fallback
- Consider adding `--build-arg TORCH_VERSION` to Dockerfile for future PyTorch upgrades without full rewrite

## Files Created/Modified

- `docker/Dockerfile` — Rebuilt: two-stage (base+train), venv-based Python 3.11, [fm,dev] extras, HF_TOKEN removed
- `.dockerignore` — New: excludes .git, .gsd, __pycache__, mlruns/, results/, reports/, data/, docker/
- `scripts/docker_run.sh` — New: wraps docker run --gpus all with volume mounts, HF_TOKEN passthrough, TTY detection
- `pyproject.toml` — Added chronos-forecasting>=1.3, accelerate>=0.30, einops>=0.8 to [fm] extras
- `src/offshore_dl/training/experiment.py` — Fixed device passthrough (cfg.device) and batch tensor device transfer in predict loop
- `results/lstm/cdf.json` — GPU training result: gpu_memory_peak_mb_mean=127.48, wall_time_seconds_mean=0.56
- `.gsd/DECISIONS.md` — Added D#30–D#34

## Forward Intelligence

### What the next slice should know

- **Python 3.11 venv is at `/opt/venv`** — `PATH="/opt/venv/bin:$PATH"` is set in the image; `python` and `pip` resolve to venv inside the container without any extra activation
- **docker_run.sh data mount is read-only** — training scripts that write to `data/` will fail; write to `results/` instead
- **Image tag is `offshore-dl:train`** — this is what docker_run.sh uses by default; override with `DOCKER_IMAGE=offshore-dl:train-v2 scripts/docker_run.sh` if you need a different version
- **GPU peak memory for LSTM on CDF is ~127 MB** — PatchTST and DeepONet will likely be higher; TimesFM/Chronos may be significantly higher (attention mechanisms)
- **ExperimentRunner device bug was fixed** — if any other code path creates a `Trainer` with a hardcoded device string, check it the same way

### What's fragile

- **Image must be rebuilt locally for each machine** — no registry push yet; S02/S03 agents must run on the same machine that built the image or rebuild from the Dockerfile
- **HuggingFace model cache** — TimesFM and Chronos download models at first run; HF_CACHE_DIR must be a writable host path mounted into the container; first run on a new machine will be slow
- **CUDA driver compatibility** — image uses CUDA 12.4.1; host driver must be ≥525.60.13; older NACAD nodes may need a different CUDA base image

### Authoritative diagnostics

- `cat results/lstm/cdf.json | python3 -c "import json,sys; r=json.load(sys.stdin); print(r['cost'])"` — confirms GPU metrics non-zero after any training run
- `docker run --rm --gpus all offshore-dl:train nvidia-smi` — confirms GPU passthrough and driver version inside container; if this fails, the training failure is driver/toolkit, not code
- `docker run --rm offshore-dl:train python -c "import torch; print('CUDA:', torch.cuda.is_available()); import offshore_dl; print('Package: OK')"` — quick smoke test; if Package import fails, it's a pip install issue in the image

### What assumptions changed

- **"The existing Dockerfile just needs minor fixes"** — Actually needed a full rewrite due to Ubuntu 22.04 pip incompatibility; the venv approach is more robust going forward
- **"T02 is just verification"** — Two substantive bugs in the training pipeline (hardcoded CPU device, missing tensor device transfer) required fixes before any GPU metrics appeared; always run a real training job as the verification step, not just `import torch`
