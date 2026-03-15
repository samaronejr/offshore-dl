---
estimated_steps: 4
estimated_files: 4
---

# T02: Register DeepONet and run on all 3 tracks

**Slice:** S05 — Time-Dependent DeepONet
**Milestone:** M001

## Description

Wire DeepONet into the model registry, run on real data, and save baseline results. Mirror the LSTM baseline pattern.

## Steps

1. Add DeepONetModel to MODEL_REGISTRY in run_experiment.py
2. Create `scripts/run_deeponet_baseline.py` following the LSTM baseline script pattern
3. Run on CDF (fastest) → verify convergence (loss decreasing)
4. Run on Ganymede and 3W → save all results to `results/deeponet/`

## Must-Haves

- [ ] `--model deeponet` works via CLI
- [ ] `results/deeponet/cdf.json` with anomaly error metrics
- [ ] `results/deeponet/ganymede.json` with forecasting metrics
- [ ] `results/deeponet/3w.json` with classification metrics
- [ ] DeepONet loss decreases across epochs on at least 2 of 3 tracks

## Verification

- `python -m offshore_dl.run_experiment --model deeponet --dataset cdf --max-epochs 2 --no-mlflow`
- `python scripts/run_deeponet_baseline.py` completes
- `pytest tests/ -v` — full suite green

## Inputs

- `src/offshore_dl/models/deeponet.py` — DeepONetModel from T01
- `src/offshore_dl/run_experiment.py` — Registry pattern from S04
- `scripts/run_lstm_baseline.py` — Script pattern to follow

## Expected Output

- Updated `src/offshore_dl/run_experiment.py` — DeepONet in registry
- `scripts/run_deeponet_baseline.py` — Baseline runner
- `results/deeponet/*.json` — Results for all 3 tracks
