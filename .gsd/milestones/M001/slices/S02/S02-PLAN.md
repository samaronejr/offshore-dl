# S02: Cross-Validation, Metrics & Naive Baselines

**Goal:** CV splits, evaluation metrics, leakage guard, and naive baselines — so downstream model slices have a calibrated evaluation framework and a performance floor.
**Demo:** `pytest tests/test_cv.py tests/test_metrics.py tests/test_baselines.py -v` all pass; naive baseline results printed for all 3 tracks with per-fold statistics.

## Must-Haves

- `StratifiedGroupKFoldCV` loads 3W folds from `folds_clf_02.csv` and produces 5 train/val index splits with no well leakage
- `ExpandingWindowCV` produces temporal splits for Ganymede where all train timestamps precede all val timestamps
- `TemporalSplitCV` produces a single temporal train/val split for CDF (80/20)
- `LeakageGuard` validates that no future data appears in train partitions (temporal check) and no well appears in both train and val (group check)
- `MetricRegistry` computes all required metrics: F1-macro, AUC-PR, classification report for 3W; MAE, MASE, R² for Ganymede; reconstruction error distribution stats for CDF
- Naive baselines produce per-fold results: majority class for 3W, seasonal naive (period=7 days) for Ganymede, mean reconstruction for CDF
- All naive baseline results saved as JSON for downstream comparison

## Proof Level

- This slice proves: contract
- Real runtime required: no
- Human/UAT required: no

## Verification

- `pytest tests/test_cv.py tests/test_metrics.py tests/test_baselines.py -v` — all pass
- `python -m offshore_dl.evaluation.check` — prints naive baseline summaries for all 3 tracks

## Tasks

- [x] **T01: CV split strategies and leakage guard** `est:1h30m`
  - Why: All model slices need correct train/val splits. Leakage would invalidate every result downstream.
  - Files: `src/offshore_dl/evaluation/cv.py`, `tests/test_cv.py`
  - Do: Implement `StratifiedGroupKFoldCV` (wraps folds_clf_02.csv, maps instance paths to ThreeWDataset indices), `ExpandingWindowCV` (configurable min_train_size, step_size, gap for temporal forecasting), `TemporalSplitCV` (single split by ratio for CDF), and `LeakageGuard` (checks temporal ordering + group separation). CV classes share a common `BaseCVStrategy` ABC with `get_splits(dataset) → list[(train_idx, val_idx)]`. Per-fold z-score normalization: `FoldNormalizer` fits on train indices, transforms both train and val — wraps `compute_zscore_stats`/`apply_zscore` from S01.
  - Verify: `pytest tests/test_cv.py -v` — splits are correct sizes, no temporal leakage, no group leakage, z-score stats computed from train only.
  - Done when: All 3 CV strategies produce valid splits on their respective datasets; LeakageGuard passes on correct splits and catches injected violations.

- [x] **T02: Metric registry for all three tracks** `est:1h`
  - Why: Models need a single unified interface to compute all metrics from predictions + targets.
  - Files: `src/offshore_dl/evaluation/metrics.py`, `tests/test_metrics.py`
  - Do: Implement `MetricRegistry` with `compute(task, predictions, targets, **kwargs) → dict[str, float]`. Classification metrics: F1-macro (sklearn), AUC-PR (macro-averaged), per-class precision/recall, Event Detection Rate (EDR — fraction of events where at least one timestep is correctly predicted). Forecasting metrics: MAE, MASE (needs seasonal_period for naive denominator), R², RMSE. Anomaly metrics: reconstruction error distribution (mean, std, p95, p99), prediction error distribution. All metrics return float dicts keyed by metric name. Include `format_metrics(results_dict) → str` for human-readable tables.
  - Verify: `pytest tests/test_metrics.py -v` — metrics match expected values on synthetic data; known-perfect predictions yield F1=1.0, MAE=0.0, etc.
  - Done when: `MetricRegistry.compute("classification", preds, labels)` returns all classification metrics; same for "forecasting" and "anomaly" tasks.

- [x] **T03: Naive baselines and evaluation check script** `est:1h`
  - Why: Every model must beat naive baselines — without them, claims of "good performance" are meaningless.
  - Files: `src/offshore_dl/evaluation/baselines.py`, `src/offshore_dl/evaluation/check.py`, `tests/test_baselines.py`
  - Do: Implement `MajorityClassBaseline` (predicts most common class in train split), `SeasonalNaiveBaseline` (repeats last observed period — 7 days for Ganymede), `MeanReconstructionBaseline` (uses train mean as reconstruction — anomaly score is deviation from mean). Each baseline conforms to a `BaselineModel` protocol with `fit(train_data)` and `predict(val_data)` methods. Run each baseline through its CV strategy, compute metrics per fold, and save results to `results/baselines/`. Create `check.py` runnable via `python -m offshore_dl.evaluation.check` that runs all baselines and prints summary tables.
  - Verify: `pytest tests/test_baselines.py -v` and `python -m offshore_dl.evaluation.check` produces 3-track summary with per-fold metrics.
  - Done when: Naive baseline JSON results exist in `results/baselines/` with per-fold metrics for all 3 tracks; check script runs without errors.

## Files Likely Touched

- `src/offshore_dl/evaluation/__init__.py`
- `src/offshore_dl/evaluation/cv.py`
- `src/offshore_dl/evaluation/metrics.py`
- `src/offshore_dl/evaluation/baselines.py`
- `src/offshore_dl/evaluation/check.py`
- `tests/test_cv.py`
- `tests/test_metrics.py`
- `tests/test_baselines.py`
