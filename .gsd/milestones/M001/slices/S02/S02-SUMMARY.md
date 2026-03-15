---
id: S02
parent: M001
provides:
  - BaseCVStrategy ABC with 3 implementations (StratifiedGroupKFold, ExpandingWindow, TemporalSplit)
  - LeakageGuard for temporal and group leakage detection (raises on violation)
  - FoldNormalizer for per-fold z-score (train stats only, wraps S01 transforms)
  - MetricRegistry.compute(task, preds, targets) for all 3 tracks
  - Naive baselines: MajorityClass (3W), SeasonalNaive (Ganymede), MeanReconstruction (CDF)
  - Per-fold baseline results saved as JSON in results/baselines/
  - Diagnostic check: python -m offshore_dl.evaluation.check
requires:
  - slice: S01
    provides: compute_zscore_stats, apply_zscore, dataset classes, config system
affects: [S03, S04, S05, S06, S07, S08]
key_files:
  - src/offshore_dl/evaluation/cv.py
  - src/offshore_dl/evaluation/metrics.py
  - src/offshore_dl/evaluation/baselines.py
  - src/offshore_dl/evaluation/check.py
  - results/baselines/3w_majority_baseline.json
  - results/baselines/ganymede_seasonal_naive_baseline.json
  - results/baselines/cdf_mean_reconstruction_baseline.json
key_decisions:
  - "3W check uses instance-level classification from folds CSV directly (not per-window dataset iteration)"
  - "Ganymede MASE uses seasonal_period=7 (weekly cycle in daily data)"
  - "CDF anomaly metrics use L2 reconstruction error (RMSE over features per sample)"
patterns_established:
  - "BaseCVStrategy.get_splits(n) → list[(train_idx, val_idx)] — common interface for all CV"
  - "MetricRegistry.compute(task, preds, targets) → dict[str, float] — unified metric API"
  - "LeakageGuard.check_temporal() and check_group() raise ValueError on violation"
  - "Baselines follow fit/predict protocol — same interface models will use"
drill_down_paths:
  - .gsd/milestones/M001/slices/S02/tasks/T01-PLAN.md
  - .gsd/milestones/M001/slices/S02/tasks/T02-PLAN.md
  - .gsd/milestones/M001/slices/S02/tasks/T03-PLAN.md
duration: ~2h30m
verification_result: pass
completed_at: 2026-03-15T22:00:00Z
---

# S02: Cross-Validation, Metrics & Naive Baselines

**CV strategies produce correct splits; metric registry computes all required metrics; naive baselines set performance floor on all 3 tracks; 115 tests pass.**

## What Happened

Built the evaluation framework: three CV strategies (StratifiedGroupKFold for 3W, ExpandingWindow for Ganymede, TemporalSplit for CDF), a unified MetricRegistry computing classification/forecasting/anomaly metrics, and naive baselines establishing the performance floor.

Naive baseline results: 3W majority class F1-macro ≈ 0.10 (very low — 7 classes with imbalanced distribution), Ganymede seasonal naive MAE ≈ 43 (poor — seasonal pattern doesn't capture well-level variation), CDF mean reconstruction error ≈ 41 (high — mean is a weak reconstruction).

LeakageGuard catches both temporal and group leakage with descriptive error messages. FoldNormalizer wraps S01's z-score transforms with a fit/transform API that prevents train→val stat leakage.

## Deviations

- 3W baseline check uses folds CSV directly instead of iterating ThreeWDataset (performance — loading all 166 instances with sliding windows was too slow for a check script)
- Some Ganymede expanding window folds show extreme R² values (e.g., -2M on fold 0) — mathematically correct, seasonal naive is genuinely terrible on small training windows

## Files Created/Modified

- `src/offshore_dl/evaluation/cv.py` — CV strategies + LeakageGuard + FoldNormalizer
- `src/offshore_dl/evaluation/metrics.py` — MetricRegistry
- `src/offshore_dl/evaluation/baselines.py` — 3 naive baselines
- `src/offshore_dl/evaluation/check.py` — diagnostic check script
- `src/offshore_dl/evaluation/__init__.py` — exports
- `tests/test_cv.py` — 22 tests
- `tests/test_metrics.py` — 16 tests
- `tests/test_baselines.py` — 12 tests
- `results/baselines/*.json` — per-fold baseline metrics
