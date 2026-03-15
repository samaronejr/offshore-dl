---
estimated_steps: 7
estimated_files: 4
---

# T03: Naive baselines and evaluation check script

**Slice:** S02 — Cross-Validation, Metrics & Naive Baselines
**Milestone:** M001

## Description

Implement naive baselines for all 3 tracks, run them through their respective CV strategies, compute per-fold metrics, save results, and create a diagnostic check script. These baselines set the performance floor that every DL model must beat.

## Steps

1. Create `src/offshore_dl/evaluation/baselines.py` with a `BaselineModel` protocol: `fit(X_train, y_train)`, `predict(X_val) → predictions`.
2. Implement `MajorityClassBaseline`: `fit()` records the most frequent class in y_train; `predict()` returns that class for every sample. Used for 3W classification.
3. Implement `SeasonalNaiveBaseline`: `fit()` stores the last `period` values from training data; `predict()` repeats them cyclically over the forecast horizon. Default period=7 for Ganymede daily data. For multi-horizon, generates predictions up to max horizon.
4. Implement `MeanReconstructionBaseline`: `fit()` computes the per-variable mean from training data; `predict()` returns the mean vector as reconstruction for every input window. Anomaly score is L2 distance between input and mean reconstruction.
5. Run each baseline through CV: load dataset, get splits from the appropriate CV strategy, fit on train, predict on val, compute metrics via MetricRegistry. Collect per-fold results into a dict. Save to `results/baselines/{dataset}_baseline.json`.
6. Create `src/offshore_dl/evaluation/check.py`: runnable via `python -m offshore_dl.evaluation.check`. Runs all 3 baselines through their CV, prints formatted results tables (per-fold + mean±std), saves JSON results. Exits 0 on success, 1 on failure.
7. Write `tests/test_baselines.py`: test each baseline on synthetic data (MajorityClass predicts the majority; SeasonalNaive repeats the period; MeanReconstruction returns the mean). Test that running through CV + metrics produces valid result dicts with expected keys.

## Must-Haves

- [ ] `MajorityClassBaseline` predicts the majority class on synthetic data
- [ ] `SeasonalNaiveBaseline` repeats the seasonal pattern correctly
- [ ] `MeanReconstructionBaseline` returns the mean vector
- [ ] `python -m offshore_dl.evaluation.check` runs without errors and prints per-fold metrics for all 3 tracks
- [ ] Baseline results saved as JSON in `results/baselines/`
- [ ] `pytest tests/test_baselines.py -v` passes

## Verification

- `pytest tests/test_baselines.py -v --tb=short` — all tests pass
- `python -m offshore_dl.evaluation.check` — prints summary tables for 3W, CDF, Ganymede baselines
- JSON results exist in `results/baselines/`

## Observability Impact

- Signals added/changed: `check.py` prints per-fold baseline metrics for all tracks
- How a future agent inspects this: `python -m offshore_dl.evaluation.check` — validates entire evaluation pipeline
- Failure state exposed: check.py exits 1 with dataset name and error message on failure

## Inputs

- `src/offshore_dl/evaluation/cv.py` — CV strategies from T01
- `src/offshore_dl/evaluation/metrics.py` — MetricRegistry from T02
- `src/offshore_dl/data/datasets.py` — all 3 dataset classes from S01

## Expected Output

- `src/offshore_dl/evaluation/baselines.py` — 3 baseline implementations
- `src/offshore_dl/evaluation/check.py` — diagnostic check script
- `tests/test_baselines.py` — baseline tests
- `results/baselines/*.json` — per-fold baseline results
