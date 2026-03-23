# S01: Docker GPU Pipeline — Build, Run, Verify

**Goal:** A working Docker image that builds, passes tests, and trains a model on GPU — proving the container environment works end-to-end before full-scale runs.
**Demo:** `docker build -t offshore-dl:train docker/` succeeds; `scripts/docker_run.sh pytest` passes 214+ tests inside the container; `scripts/docker_run.sh python -m offshore_dl.run_experiment --model lstm --dataset cdf --device cuda --max-epochs 3` trains on GPU and produces `results/lstm/cdf.json` with `gpu_memory_peak_mb > 0`.

## Must-Haves

- `docker build -t offshore-dl:train docker/` completes without errors
- `docker run` with GPU passthrough can run `python -c "import torch; assert torch.cuda.is_available()"`
- `pytest tests/` passes inside the container (214+ tests)
- A GPU-trained result JSON exists with `gpu_memory_peak_mb > 0` in cost data
- `scripts/docker_run.sh` is a usable convenience wrapper for common operations

## Proof Level

- This slice proves: integration (Docker + GPU + training loop end-to-end)
- Real runtime required: yes (GPU via Docker `--gpus all`)
- Human/UAT required: no (verifiable by checking result JSON)

## Verification

- `docker build -t offshore-dl:train -f docker/Dockerfile .` — exits 0
- `docker run --rm offshore-dl:train python -c "import torch; print(torch.cuda.is_available())"` — prints True
- `docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/results:/app/results --gpus all offshore-dl:train pytest tests/ --tb=short` — 214+ passed
- `cat results/lstm/cdf.json | python -c "import json,sys; r=json.load(sys.stdin); print(r.get('cost',{}).get('gpu_memory_peak_mb_mean',0))"` — value > 0
- Failure-path diagnostic: `docker run --rm offshore-dl:train python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Torch:', torch.__version__); import offshore_dl; print('Package: OK')"` — prints dependency versions and package import status even when GPU is absent, surfacing missing-dep or import errors

## Observability / Diagnostics

- Runtime signals: Docker build log, training loss per epoch, GPU memory peak in result JSON
- Inspection surfaces: `docker images offshore-dl`, result JSON cost section, `nvidia-smi` inside container
- Failure visibility: Docker build errors in stdout; training errors in Python traceback

## Integration Closure

- Upstream surfaces consumed: `docker/Dockerfile` (M001/S01), `pyproject.toml`, all `src/`, `configs/`, `scripts/`, `tests/`
- New wiring introduced: `scripts/docker_run.sh` convenience script, updated Dockerfile with build fixes
- What remains: S02 (FM deps), S03 (full-scale runs), S04 (Singularity), S05 (publication refresh)

## Tasks

- [x] **T01: Fix Dockerfile and add docker_run.sh convenience script** `est:45m`
  - Why: The existing Dockerfile has gaps — no `--break-system-packages` for pip on Ubuntu 22.04, `[fm]` extra missing chronos/accelerate, no `.dockerignore`, build context is wrong (Dockerfile in `docker/` but needs project root). Fix these and add a convenience wrapper.
  - Files: `docker/Dockerfile`, `.dockerignore`, `scripts/docker_run.sh`, `pyproject.toml`
  - Do: Fix Dockerfile pip install (add `--break-system-packages` or use venv), update `[fm]` extras to include `chronos-forecasting`, `accelerate`, `einops`. Create `.dockerignore` excluding `.git`, `mlruns/`, `__pycache__`, `.gsd/`. Add `scripts/docker_run.sh` that wraps `docker run --gpus all -v data:/app/data -v results:/app/results`. Ensure build context is project root with `-f docker/Dockerfile .`.
  - Verify: `docker build -t offshore-dl:train -f docker/Dockerfile .` exits 0 (on any machine — CPU build is fine for now)
  - Done when: Image builds successfully; docker_run.sh exists and is executable

- [x] **T02: Verify GPU training inside container with real metrics** `est:30m`
  - Why: Building isn't enough — need to prove GPU passthrough works and training produces real GPU metrics. This is the risk-retiring step.
  - Files: `scripts/docker_run.sh` (used, not modified)
  - Do: Run `scripts/docker_run.sh pytest tests/ --tb=short` to verify all tests pass inside container. Run `scripts/docker_run.sh python -m offshore_dl.run_experiment --model lstm --dataset cdf --device cuda --max-epochs 3` to produce a GPU-trained result. Inspect result JSON for `gpu_memory_peak_mb > 0`. If GPU is not available locally, document the exact commands for the user to run on a GPU machine and verify the Dockerfile is correct by running tests in CPU mode inside the container.
  - Verify: Result JSON has `gpu_memory_peak_mb_mean > 0` in cost section (or CPU container test passes if no local GPU)
  - Done when: Tests pass inside container AND either GPU training verified or exact GPU-run commands documented for user

## Files Likely Touched

- `docker/Dockerfile`
- `.dockerignore`
- `scripts/docker_run.sh`
- `pyproject.toml` (`[fm]` extras)
