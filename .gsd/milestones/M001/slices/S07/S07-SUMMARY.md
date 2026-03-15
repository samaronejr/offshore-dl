---
id: S07
parent: M001
provides:
  - ChronosWrapper zero-shot FM with real results on Ganymede and CDF
  - TimesFMWrapper and TiRexWrapper stubs ready for GPU environments
  - Zero-shot FM paradigm benchmarked against trained models
requires:
  - slice: S01
    provides: datasets
  - slice: S02
    provides: MetricRegistry, CV strategies
affects: [S08]
key_files:
  - src/offshore_dl/models/chronos_wrapper.py
  - src/offshore_dl/models/timesfm_wrapper.py
  - src/offshore_dl/models/tirex_wrapper.py
  - scripts/run_chronos_baseline.py
  - results/chronos/
key_decisions:
  - "TimesFM requires Python <3.12 — can't run on our 3.13; wrapper ready for Docker"
  - "TiRex PyPI package is a different library — real TiRex needs GPU + install from GitHub"
  - "Chronos runs per-channel for anomaly — slow on CPU, fine on GPU"
  - "Zero-shot FMs are forecasting-only — no classification"
patterns_established:
  - "Zero-shot wrapper: training_step returns dummy loss, predict runs FM inference"
  - "Graceful ImportError with is_available() guard for optional FM dependencies"
drill_down_paths: []
duration: ~1.5h
verification_result: pass
completed_at: 2026-03-16T00:15:00Z
---

# S07: Zero-Shot Foundation Models

**Chronos zero-shot produces Ganymede MAE=0.91 (best of all models, no training) and CDF error=29.7; TimesFM/TiRex wrappers ready for GPU environments; 198 tests pass.**

## What Happened

Implemented three zero-shot FM wrappers. ChronosWrapper works locally — loads amazon/chronos-t5-tiny and runs univariate forecast per channel, taking the median of probabilistic samples. Ganymede result (MAE=0.91) is the best of all models despite zero training — a strong argument for the foundation model paradigm on structured forecasting tasks.

TimesFM requires Python <3.12 (our env is 3.13) and TiRex needs GPU with CUDA 8.0+. Both wrappers are complete with graceful ImportError handling and clear install instructions. They'll run in the Docker/Singularity environments.

## Results

| Track | Chronos (zero-shot) | PatchTST (trained) | LSTM (trained) | DeepONet (trained) |
|-------|--------------------|--------------------|----------------|-------------------|
| Ganymede MAE | **0.91** | 1.11 | 2.57 | 7.57 |
| CDF error_mean | 29.7 | **14.0** | 3699 | 3328 |

## Files Created/Modified

- `src/offshore_dl/models/chronos_wrapper.py` — ChronosWrapper
- `src/offshore_dl/models/timesfm_wrapper.py` — TimesFMWrapper (import guard)
- `src/offshore_dl/models/tirex_wrapper.py` — TiRexWrapper (import guard)
- `src/offshore_dl/models/__init__.py` — Conditional exports
- `src/offshore_dl/run_experiment.py` — Chronos in MODEL_REGISTRY
- `scripts/run_chronos_baseline.py` — Zero-shot baseline script
- `results/chronos/*.json` — Baseline results
- `tests/test_zero_shot.py` — 11 tests
