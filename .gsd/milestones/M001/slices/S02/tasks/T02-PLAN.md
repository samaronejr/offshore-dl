---
estimated_steps: 6
estimated_files: 3
---

# T02: Metric registry for all three tracks

**Slice:** S02 — Cross-Validation, Metrics & Naive Baselines
**Milestone:** M001

## Description

Unified metric computation interface that accepts predictions + targets and returns a dict of all relevant metrics for the given task type. Downstream model evaluation calls this once per fold.

## Steps

1. Create `src/offshore_dl/evaluation/metrics.py` with `MetricRegistry` class.
2. Implement classification metrics: F1-macro (sklearn.metrics.f1_score), weighted F1, AUC-PR (macro-averaged, sklearn.metrics.average_precision_score with one-vs-rest), per-class precision/recall/F1 (classification_report as dict), accuracy, and Event Detection Rate (EDR: for each true event instance, check if ≥1 timestep was correctly predicted — fraction of events detected).
3. Implement forecasting metrics: MAE, RMSE, R² (sklearn.metrics.r2_score), MASE (mean absolute scaled error — requires `seasonal_period` param, uses naive seasonal forecast as denominator; handles multi-horizon by computing per-horizon and overall).
4. Implement anomaly metrics: reconstruction error distribution (mean, std, percentiles p50/p95/p99 of per-sample reconstruction errors), anomaly score threshold at various percentiles.
5. Implement `format_metrics(results: dict, task: str) → str` for human-readable output and `format_comparison_table(results_list: list[dict], model_names: list[str]) → str` for model comparison tables.
6. Write `tests/test_metrics.py`: test against synthetic data with known outcomes (perfect predictions → F1=1.0, MAE=0.0, R²=1.0; random predictions → F1≈1/n_classes; constant predictions → R²=0.0; MASE with known seasonal naive denominator).

## Must-Haves

- [ ] `MetricRegistry.compute("classification", preds, labels)` returns dict with f1_macro, auc_pr, accuracy, edr keys
- [ ] `MetricRegistry.compute("forecasting", preds, targets)` returns dict with mae, rmse, r2, mase keys
- [ ] `MetricRegistry.compute("anomaly", errors)` returns dict with error_mean, error_std, error_p95, error_p99 keys
- [ ] Perfect predictions yield expected metric values (F1=1.0, MAE=0.0, R²=1.0)
- [ ] `pytest tests/test_metrics.py -v` passes

## Verification

- `pytest tests/test_metrics.py -v --tb=short` — all tests pass
- Metric values match expected outcomes on synthetic data

## Inputs

- R014 requirements: F1-macro, AUC-PR, EDR, MAE, MASE, CRPS, R²
- sklearn.metrics for standard implementations

## Expected Output

- `src/offshore_dl/evaluation/metrics.py` — MetricRegistry with compute() and format_metrics()
- `tests/test_metrics.py` — metric validation tests
