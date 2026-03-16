---
milestone: M002
slice: S01
task: T01
step: 4
total_steps: 5
saved_at: 2026-03-16T00:30:00Z
---

## Completed Work
- S01-PLAN.md written with 2 tasks (T01, T02)
- Branch gsd/M002/S01 created
- Dockerfile rewritten: venv-based (python3.11 -m venv /opt/venv), multi-stage (base + train)
- pyproject.toml [fm] extras updated: added chronos-forecasting, accelerate, einops
- .dockerignore created (excludes .git, .gsd, mlruns, results, data, __pycache__)
- scripts/docker_run.sh created: convenience wrapper with --gpus all, volume mounts for data/results/mlruns/reports/HF cache
- First build attempt failed: --break-system-packages not supported on Ubuntu 22.04's pip
- Fixed: switched to venv approach (python3.11 -m venv /opt/venv, ENV PATH="/opt/venv/bin:$PATH")
- Second build kicked off as bg_26dfa488 — awaiting result

## Remaining Work
- Await Docker build result (bg_26dfa488)
- If build succeeds: run CPU-mode test inside container (docker run --rm offshore-dl:train pytest tests/ --tb=short)
- If build fails: fix and retry
- Commit T01 artifacts
- Proceed to T02: GPU verification (may need user to run on GPU machine)

## Decisions Made
- Venv approach instead of --break-system-packages: Ubuntu 22.04 pip too old for that flag
- Removed HF_TOKEN ARG/ENV from Dockerfile (Docker warns about secrets in build args)
- [fm] extras expanded to include chronos-forecasting, accelerate, einops

## Context
The local machine has no working GPU (CUDA driver mismatch). Docker build will succeed for image creation, but GPU verification (T02) requires either a GPU-equipped machine or documenting exact commands for the user. CPU-mode pytest inside the container is the verification we can do locally.

## Next Action
Run `await_job bg_26dfa488` to get the Docker build result. If success, run `docker run --rm offshore-dl:train pytest tests/ --tb=short` to verify tests pass inside container. Then commit T01.
