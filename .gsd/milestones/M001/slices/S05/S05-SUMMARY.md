---
id: S05
parent: M001
provides:
  - DeepONetModel(BaseModel) with branch/trunk neural operator architecture
  - Baseline results on all 3 tracks (JSON in results/deeponet/)
  - DeepONet convergence proof — loss decreases, risk retired
requires:
  - slice: S03
    provides: BaseModel ABC, Trainer, ExperimentRunner
  - slice: S04
    provides: run_experiment registry pattern, LSTM baselines for comparison
affects: [S08]
key_files:
  - src/offshore_dl/models/deeponet.py
  - scripts/run_deeponet_baseline.py
  - results/deeponet/3w.json
  - results/deeponet/ganymede.json
  - results/deeponet/cdf.json
key_decisions:
  - "DeepONet classification uses linear head (no trunk), forecasting/anomaly use branch⊗trunk inner product"
  - "Branch flattens entire window; trunk encodes query positions as normalized coordinates"
  - "DeepONet is competitive — beats LSTM on 3W (0.23 vs 0.18) and CDF (3328 vs 3699 error)"
patterns_established:
  - "MLP-based neural operator fits the BaseModel pattern cleanly"
  - "Query position encoding: 1D for forecasting (time), 2D for anomaly (time, variable)"
drill_down_paths:
  - .gsd/milestones/M001/slices/S05/tasks/T01-PLAN.md
  - .gsd/milestones/M001/slices/S05/tasks/T02-PLAN.md
duration: ~2h
verification_result: pass
completed_at: 2026-03-15T23:45:00Z
---

# S05: Time-Dependent DeepONet

**DeepONet trains on all 3 tracks — 3W F1=0.23 (beats LSTM 0.18), Ganymede MAE=7.57, CDF error=3328 (beats LSTM 3699) — neural operator convergence risk retired; 174 tests pass.**

## What Happened

Implemented DeepONetModel with branch/trunk architecture adapted for time series. Branch network (MLP) encodes the flattened sensor window into a rank-dimensional embedding. For forecasting and anomaly tasks, trunk network encodes query positions (time or time×variable coordinates) into rank-dimensional embeddings, and output is the inner product plus a learned bias. For classification, a direct linear head replaces the trunk.

DeepONet converges on all 3 tracks even with just 3-5 epochs on CPU. Notably competitive — beats LSTM on 3W classification and CDF anomaly detection. LSTM remains better on Ganymede forecasting, which makes sense given LSTM's temporal inductive bias vs DeepONet's MLP-based approach.

## Results

| Track | DeepONet | LSTM | Naive |
|-------|----------|------|-------|
| 3W F1-macro | **0.23** | 0.18 | 0.10 |
| Ganymede MAE | 7.57 | **2.57** | 43.0 |
| CDF error_mean | **3328** | 3699 | — |

## Deviations

None — the slice went smoothly. DeepONet convergence was the key risk and it's now retired.

## Files Created/Modified

- `src/offshore_dl/models/deeponet.py` — DeepONetModel (3 tasks)
- `src/offshore_dl/models/__init__.py` — Updated exports
- `src/offshore_dl/run_experiment.py` — DeepONet in MODEL_REGISTRY
- `scripts/run_deeponet_baseline.py` — Baseline runner
- `results/deeponet/*.json` — Baseline results
- `tests/test_deeponet.py` — 15 tests (unit + integration + convergence)
