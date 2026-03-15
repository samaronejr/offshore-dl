---
estimated_steps: 5
estimated_files: 5
---

# T03: Run LSTM on real data and validate against baselines

**Slice:** S04 — LSTM Baseline (End-to-End Proof)
**Milestone:** M001

## Description

Run the LSTM through the real pipeline on all 3 datasets with small epoch counts (CPU-feasible verification). Save fold-level JSON results. Validate that LSTM beats naive baselines where expected. This is the proof that the entire pipeline works end-to-end.

## Steps

1. Create `scripts/run_lstm_baseline.py` that:
   - Runs LSTM on 3W (StratifiedGroupKFoldCV, classification) with 3 epochs
   - Runs LSTM on Ganymede (ExpandingWindowCV, forecasting) with 3 epochs
   - Runs LSTM on CDF (TemporalSplitCV, anomaly) with 3 epochs
   - Uses small batch size and CPU for CI/verification feasibility
   - Saves results to `results/lstm/{3w,ganymede,cdf}.json`
2. Run on 3W — verify F1-macro metric exists and compare to majority baseline (0.10)
3. Run on Ganymede — verify MAE metric exists and compare to seasonal naive (43.0)
4. Run on CDF — verify error distribution metrics (error_mean, error_p95, error_p99)
5. Add test in `tests/test_lstm.py` that checks result JSONs exist and have expected metric keys

## Must-Haves

- [ ] `results/lstm/3w.json` contains fold_results with f1_macro
- [ ] `results/lstm/ganymede.json` contains fold_results with mae
- [ ] `results/lstm/cdf.json` contains fold_results with error_mean, error_p95
- [ ] At least 3W F1-macro > 0.10 or Ganymede MAE < 43 (beats one baseline)
- [ ] Script completes on CPU within reasonable time

## Verification

- `python scripts/run_lstm_baseline.py` — completes without error
- Result JSON files present in `results/lstm/`
- `pytest tests/test_lstm.py -v` — all tests pass
- `pytest tests/ -v` — full suite green

## Inputs

- `src/offshore_dl/run_experiment.py` — CLI/library entrypoint from T02
- `src/offshore_dl/models/lstm.py` — LSTMModel from T01
- Real datasets at `data/raw/3w/`, `data/raw/NSTA_datasets/`, `data/raw/CogniteDataFusion/`
- Baseline results at `results/baselines/`

## Expected Output

- `scripts/run_lstm_baseline.py` — LSTM baseline runner script
- `results/lstm/3w.json` — 3W classification metrics
- `results/lstm/ganymede.json` — Ganymede forecasting metrics
- `results/lstm/cdf.json` — CDF anomaly metrics
