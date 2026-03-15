# S02: Cross-Validation, Metrics & Naive Baselines — UAT

## Quick Smoke Test

### 1. All tests pass
```bash
pytest tests/test_cv.py tests/test_metrics.py tests/test_baselines.py -v
```
Expected: 50 passed (22 + 16 + 12)

### 2. Full suite still green
```bash
pytest tests/ -v
```
Expected: 115 passed

### 3. Baseline check script
```bash
python -m offshore_dl.evaluation.check
```
Expected: "All 3 baselines complete ✓" with per-fold metrics for 3W, Ganymede, CDF

### 4. Baseline results exist
```bash
ls results/baselines/
```
Expected: 3 JSON files (3w_majority_baseline.json, ganymede_seasonal_naive_baseline.json, cdf_mean_reconstruction_baseline.json)

## What to look for

- 3W majority class F1-macro should be low (~0.10) — confirms the baseline is correctly naive
- Ganymede seasonal naive MAE should be moderate (~40-45) — model must beat this
- CDF mean reconstruction error should be high (~40) — model must produce lower reconstruction errors
- No temporal leakage warnings in the output
- Check script completes within 10 seconds
