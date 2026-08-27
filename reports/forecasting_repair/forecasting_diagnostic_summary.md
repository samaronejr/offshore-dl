# Forecasting diagnostic summary

Diagnostic evidence only. No preprocessing selection or performance claim is made.

## Audited MASE statistics

Selection-grade provenance rows: 200 included, 0 excluded; collapsed to 56 scenario values.

- Median effective MASE: 0.131514
- P90 effective MASE: 0.257383
- Share MASE < 1: 1
- Share MASE > 10: 0

## Worst scenarios by audited MASE

| dataset | horizon | mode | model | fold/test | effective MASE |
| --- | ---: | --- | --- | --- | ---: |
| ganymede | 7 | per_well | timesfm | cv_fold_2 | 0.35599 |
| ganymede | 7 | per_well | deeponet | test | 0.330481 |
| ganymede | 7 | per_well | tcn | test | 0.302977 |
| ganymede | 7 | multi_well | timesfm | cv_fold_2 | 0.298148 |
| ganymede | 7 | per_well | tirex | cv_fold_2 | 0.291009 |
| ganymede | 7 | per_well | chronos | cv_fold_2 | 0.26209 |
| ganymede | 7 | multi_well | chronos | cv_fold_2 | 0.252676 |
| ganymede | 7 | multi_well | tirex | cv_fold_2 | 0.242654 |
| ganymede | 7 | per_well | lstm | test | 0.218175 |
| ganymede | 7 | per_well | patchtst | cv_fold_2 | 0.209508 |

## Label classification

| label | true | false | not assessable |
| --- | ---: | ---: | ---: |
| NONFINITE_PREDICTION | 0 | 200 | 0 |
| MASE_DENOMINATOR_INSTABILITY | 0 | 200 | 0 |
| MODEL_FAILURE | 0 | 200 | 0 |
| HORIZON_DATA_INSUFFICIENT | 0 | 0 | 200 |
| SPARSE_WELL | 0 | 28 | 172 |
| SHUTDOWN_REGIME_FAILURE | 14 | 186 | 0 |
| TARGET_SCALE_SHIFT | 120 | 0 | 80 |
| MISSINGNESS_HEAVY | 0 | 200 | 0 |
| MULTIWELL_HETEROGENEITY | 19 | 181 | 0 |
| TARGET_RANGE_DOMINATION | 0 | 0 | 200 |
| BASELINE_BEATS_MODEL | 90 | 30 | 80 |
