# README academic metrics snapshot — 2026-06-15

Generated from local source artifacts by `python -m offshore_dl.analysis.readme_academic_metrics`.

## 3W classification

Stage 1 source: `results/hpo/3w/3w-hpo-latest-20260510T180941Z/summary.json` (exists locally: `False`).
Expanded all-model classification metrics are emitted only when the current HPO summary exists locally; historical `results/pre_fix/` artifacts are not used for current claims.

| Rank | Model | Macro-F1 | Accuracy | Trials | Best CV objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Random Forest | 0.968972 | 0.970228 | 30 | 0.966316 |
| 2 | DeepONet | 0.962579 | 0.968734 | 30 | 0.960540 |
| 3 | MambaSL | 0.962185 | 0.967313 | 30 | 0.958081 |
| 4 | LSTM | 0.960046 | 0.965314 | 30 | 0.953991 |
| 5 | FKMAD | 0.956388 | 0.964061 | 30 | 0.951980 |
| 6 | ConvTimeNet | 0.954953 | 0.959894 | 30 | 0.953499 |
| 7 | PatchTST | 0.953556 | 0.958738 | 30 | 0.957745 |

### FK-MAD A0 confirmation

| Scope | Seeds | Train/test windows | Macro-F1 | Weighted-F1 | Accuracy | AUC-PR | EDR | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FK-MAD A0 fixed-parameter confirmation | 5 | 167,458 / 41,515 | 0.959583 ± 0.000890 | 0.965075 ± 0.001237 | 0.964899 ± 0.001237 | 0.954331 ± 0.003087 | 0.992593 ± 0.001691 | `promote_candidate` |

| CV metric | Mean of per-seed CV means | Mean fold std | Seed-to-seed std of CV means |
| --- | ---: | ---: | ---: |
| Macro-F1 | 0.952748 | 0.012235 | 0.002650 |
| Weighted-F1 | 0.966028 | 0.012142 | 0.001723 |
| Accuracy | 0.966060 | 0.012130 | 0.001727 |
| AUC-PR | 0.964086 | 0.012381 | 0.001735 |
| EDR | 0.994199 | 0.003335 | 0.001390 |

## Forecasting

Source CSV: `reports/forecasting_performance_audit/forecasting_result_rows_with_effective_mase.csv`.
The `±` values below are standard deviations across the 16 multi-well dataset × horizon scenarios per model.

| Model | n | MAE | RMSE | effective MASE | R² | R²_prod |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TiRex | 16 | 1.810789 ± 1.488395 | 4.742325 ± 2.660642 | 1.284597 ± 1.184162 | 0.343106 ± 0.216935 | 0.217299 ± 0.323296 |
| Chronos-2 | 16 | 1.899681 ± 1.490139 | 4.937786 ± 2.724550 | 1.325730 ± 1.177525 | 0.248638 ± 0.316473 | 0.135368 ± 0.388180 |
| TimesFM | 16 | 2.235101 ± 1.746710 | 4.977464 ± 2.787217 | 1.620973 ± 1.491779 | 0.287371 ± 0.232285 | 0.171253 ± 0.306890 |
| PatchTST | 16 | 2.715644 ± 1.866426 | 5.436866 ± 2.720843 | 1.904169 ± 1.498649 | -0.097533 ± 0.616778 | -0.181178 ± 0.848714 |
| TCN | 16 | 2.939390 ± 2.071677 | 5.577293 ± 3.066169 | 2.157752 ± 1.895952 | 0.139315 ± 0.225160 | -0.035284 ± 0.321353 |
| LSTM | 16 | 3.172344 ± 2.406468 | 5.862071 ± 3.480429 | 2.203732 ± 1.774552 | 0.046455 ± 0.406702 | -0.177541 ± 0.512361 |
| DeepONet | 16 | 4.642046 ± 3.919484 | 7.024900 ± 4.986685 | 3.084302 ± 2.334333 | -0.447295 ± 1.371673 | -0.603709 ± 1.320392 |

| Model | Scenario count | effective MASE mean | effective MASE median | mean rank |
| --- | ---: | ---: | ---: | ---: |
| TiRex | 32 | 2.877148 | 1.375581 | 1.1875 |
| Chronos-2 | 32 | 2.875073 | 1.394330 | 2.0312 |
| TimesFM | 32 | 3.920293 | 1.861655 | 3.1875 |
| LSTM | 32 | 5.644028 | 2.160373 | 4.7500 |
| PatchTST | 32 | 5.270728 | 2.082685 | 5.0938 |
| TCN | 32 | 5.747176 | 2.164346 | 5.2188 |
| DeepONet | 32 | 7.953992 | 3.837904 | 6.5312 |

## CDF anomaly detection

Source summary: `reports/cdf_post_fix_summary_2026-05.json`; SLURM job `28934`; status `cdf_gate_passed`.

### Trained reconstruction models

| Model | Train/test | error_mean | error_std | error_p50 | error_p95 | error_p99 | CV error_mean mean ± std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | 3,409 / 864 | 0.005878 | 0.001993 | 0.005289 | 0.007909 | 0.015403 | 0.117188 ± 0.123675 |
| PatchTST | 3,409 / 864 | 0.081621 | 0.041723 | 0.071603 | 0.150840 | 0.271780 | 0.279358 ± 0.124713 |
| DeepONet | 3,409 / 864 | 0.230735 | 0.083707 | 0.223694 | 0.414683 | 0.425859 | 1.012869 ± 0.592645 |

### Foundation one-step forecast models

| Model | Train/test | forecast_error_mean | forecast_error_std | forecast_error_p50 | forecast_error_p95 | forecast_error_p99 | CV forecast_error_mean mean ± std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chronos-2 | 3,370 / 855 | 0.243968 | 0.111151 | 0.226866 | 0.457304 | 0.565650 | 0.755301 ± 0.424120 |
| TiRex | 3,370 / 855 | 0.268548 | 0.125099 | 0.246441 | 0.501056 | 0.695557 | 0.890288 ± 0.511116 |
| TimesFM | 3,370 / 855 | 0.295999 | 0.113961 | 0.283747 | 0.496752 | 0.589213 | 1.054075 ± 0.586277 |
