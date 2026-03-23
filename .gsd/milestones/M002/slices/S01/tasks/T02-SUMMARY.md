---
id: T02
parent: S01
milestone: M002
provides:
  - GPU training verified end-to-end inside Docker container with real metrics
  - ExperimentRunner now respects cfg.device (was hardcoded to "cpu")
  - Prediction loop moves batch data to correct device
  - Docker image includes pytest (via [dev] extras)
key_files:
  - src/offshore_dl/training/experiment.py
  - docker/Dockerfile
  - results/lstm/cdf.json
key_decisions:
  - ExperimentRunner device passthrough — reads from cfg.device instead of hardcoded "cpu"
  - Predict-loop device transfer — batch tensors moved to trainer.device before model.predict()
  - Docker [dev] extras in train stage — pytest available inside container
patterns_established:
  - none (fixes applied to existing patterns)
observability_surfaces:
  - results/lstm/cdf.json cost.gpu_memory_peak_mb_mean — non-zero confirms GPU training
  - nvidia-smi inside container — confirms GPU passthrough
  - docker run diagnostic command — prints CUDA availability, torch version, package status
duration: 15m
verification_result: passed
completed_at: 2026-03-15
blocker_discovered: false
---

# T02: Verify GPU training inside container with real metrics

**Fixed ExperimentRunner hardcoded "cpu" device, verified 214 tests pass and LSTM trains on GPU with 127 MB peak memory**

## What Happened

1. **CUDA availability check** — `torch.cuda.is_available()` returns True inside offshore-dl:train container with `--gpus all` (RTX 3090, 24 GB).

2. **pytest missing** — Container didn't have pytest; it was in `[dev]` extras but Dockerfile only installed `.[fm]`. Fixed Dockerfile to `pip install -e ".[fm,dev]"`. Rebuilt image.

3. **214 tests pass** — All tests pass inside the container in 27s.

4. **GPU training produced 0.0 peak memory** — First training run completed but `gpu_memory_peak_mb_mean` was 0.0. Investigation found `ExperimentRunner._run_fold()` line 195 hardcoded `Trainer(cfg=self.cfg, device="cpu")` — ignoring `--device cuda` from CLI. Two bugs:
   - **Bug 1**: Trainer device hardcoded to `"cpu"` instead of reading `cfg.device`
   - **Bug 2**: Prediction loop didn't move batch tensors to the trainer's device, which would cause device mismatch errors on CUDA

5. **Fixes applied**:
   - `experiment.py:195`: Changed `device="cpu"` → `device=getattr(self.cfg, "device", "cpu")`
   - `experiment.py:209-213`: Added batch tensor device transfer in predict loop

6. **Re-verified** — Rebuilt image, re-ran training. GPU peak memory now 127.48 MB, wall time 0.56s (vs 3.68s on CPU — 6.6x speedup). All 214 tests still pass.

## Verification

### Slice-level verification (all pass — final task):
- ✅ `docker build -t offshore-dl:train -f docker/Dockerfile .` — exits 0
- ✅ `docker run --rm --gpus all offshore-dl:train python -c "import torch; print(torch.cuda.is_available())"` — prints `True`
- ✅ `docker run --rm --gpus all -v ... offshore-dl:train pytest tests/ --tb=short` — 214 passed, 2 warnings
- ✅ `cat results/lstm/cdf.json | python -c "..."` — gpu_memory_peak_mb_mean = 127.48 (> 0)
- ✅ Failure-path diagnostic — prints CUDA: True, Torch: 2.10.0+cu128, Package: OK

### Additional verification:
- ✅ Training epochs show decreasing loss (13680K → 13629K train, 13702K → 13654K val)
- ✅ Wall time on GPU: 0.56s vs 3.68s on CPU (6.6x speedup)
- ✅ Tests pass after device fix (no regressions)

## Diagnostics

- `cat results/lstm/cdf.json | python3 -c "import json,sys; r=json.load(sys.stdin); print(r['cost']['gpu_memory_peak_mb_mean'])"` — check GPU memory metric
- `docker run --rm --gpus all offshore-dl:train nvidia-smi` — verify GPU visible inside container
- `docker run --rm --gpus all offshore-dl:train python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Torch:', torch.__version__); import offshore_dl; print('Package: OK')"` — full diagnostic

## Deviations

- **Added [dev] extras to Dockerfile** — T02 plan said "scripts/docker_run.sh (used, not modified)" but pytest wasn't installed in the image. Had to modify Dockerfile to add `[dev]` extras.
- **Fixed two bugs in experiment.py** — T02 plan said "verify GPU training" but the training pipeline had a hardcoded CPU device bug that needed fixing to produce real GPU metrics.

## Known Issues

- None. All slice must-haves met.

## Files Created/Modified

- `src/offshore_dl/training/experiment.py` — Fixed device passthrough (cfg.device instead of "cpu") and batch device transfer in predict loop
- `docker/Dockerfile` — Added [dev] extras to train stage (`pip install -e ".[fm,dev]"`)
- `results/lstm/cdf.json` — GPU training result with real metrics (127.48 MB peak, 0.56s wall time)
- `.gsd/DECISIONS.md` — Added decisions #32 (device passthrough), #33 (predict device), #34 (dev extras)
- `.gsd/milestones/M002/slices/S01/S01-PLAN.md` — Marked T02 done
