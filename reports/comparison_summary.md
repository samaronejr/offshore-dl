# Model Comparison Summary


======================================================================
  3W Classification — Primary metric: f1_macro (↑ better)
======================================================================
  Rank  Model         f1_macro         Folds  Other metrics
  ----  ------------  ---------------  -----  ------------------------------
     1  lstm          0.0428               1  accuracy=0.0810, auc_pr=0.3855, edr=0.3333, f1_wei
     2  deeponet      0.0000               1  accuracy=0.0000, auc_pr=0.3333, edr=0.0000, f1_wei
     3  patchtst      0.0000               1  accuracy=0.0000, auc_pr=0.3333, edr=0.0000, f1_wei
======================================================================

======================================================================
  Ganymede Forecasting — Primary metric: mae (↓ better)
======================================================================
  Rank  Model         mae              Folds  Other metrics
  ----  ------------  ---------------  -----  ------------------------------
     1  tirex         1.0694               3  mase=0.9968, r2=0.6913, rmse=3.6523
     2  patchtst      1.1446               3  mase=1.1768, r2=0.7066, rmse=3.2720
     3  chronos       1.1950               3  mase=1.1158, r2=0.5997, rmse=4.2047
     4  timesfm       1.2422               3  mase=1.1602, r2=0.6453, rmse=4.0077
     5  lstm          3.3150               3  mase=4.3461, r2=-1.1513, rmse=7.6687
     6  deeponet      14.5238              3  mase=23.8927, r2=-4575.3986, rmse=102.9324
======================================================================

======================================================================
  CDF Anomaly Detection — Primary metric: error_mean (↓ better)
======================================================================
  Rank  Model         error_mean       Folds  Other metrics
  ----  ------------  ---------------  -----  ------------------------------
     1  patchtst      14.0275              1  error_p50=11.7728, error_p95=31.7926, error_p99=50
     2  timesfm       27.7000              1  error_p50=19.3653, error_p95=85.4690, error_p99=27
     3  chronos       29.6838              1  error_p50=20.6256, error_p95=83.0460, error_p99=25
     4  tirex         32.0965              1  error_p50=21.5418, error_p95=88.8118, error_p99=27
     5  deeponet      3327.7391            1  error_p50=3327.7000, error_p95=3355.5105, error_p9
     6  lstm          3695.4077            1  error_p50=3695.3013, error_p95=3725.9628, error_p9
======================================================================

## Statistical Tests


  Statistical Tests — 3W Classification
  ⚠ Insufficient fold data for statistical testing

  Statistical Tests — Ganymede Forecasting
  Wilcoxon signed-rank (pairwise):
       chronos vs deeponet    p=0.2500 ✗
       chronos vs lstm        p=0.2500 ✗
       chronos vs patchtst    p=1.0000 ✗
       chronos vs timesfm     p=0.2500 ✗
       chronos vs tirex       p=0.2500 ✗
      deeponet vs lstm        p=0.2500 ✗
      deeponet vs patchtst    p=0.2500 ✗
      deeponet vs timesfm     p=0.2500 ✗
      deeponet vs tirex       p=0.2500 ✗
          lstm vs patchtst    p=0.2500 ✗
          lstm vs timesfm     p=0.2500 ✗
          lstm vs tirex       p=0.2500 ✗
      patchtst vs timesfm     p=1.0000 ✗
      patchtst vs tirex       p=0.5000 ✗
       timesfm vs tirex       p=0.2500 ✗
  Friedman χ²=12.7143, p=0.0262 ✓

  Statistical Tests — CDF Anomaly Detection
  ⚠ Insufficient fold data for statistical testing

## Multi-Horizon Degradation (Ganymede)

| Model | 7d MAE | 14d MAE | 30d MAE | 90d MAE |
|-------|--------|---------|---------|---------|
| lstm | 3.8381 | 4.0645 | 3.3150 | 3.6087 |
| deeponet | 8.6182 | 66.4154 | 14.5238 | 54.6520 |
| patchtst | 0.9710 | 1.0550 | 1.1446 | 1.2838 |
| chronos | 0.8983 | 1.0311 | 1.1950 | 1.8933 |
| timesfm | 0.9452 | 1.0909 | 1.2422 | 1.4793 |
| tirex | 0.8261 | 0.9432 | 1.0694 | 1.2733 |
| Seasonal Naive | 43.0319 | 43.0319 | 43.0319 | 43.0319 |

## Per-Well vs Multi-Well (h=30d)

### CHRONOS
| Well | Multi-well MAE | Per-well MAE |
|------|---------------|-------------|
| 49_22-Z01Z | 1.1950 | 0.0098 |
| 49_22-Z02Z | 1.1950 | 1.3403 |
| 49_22-Z04 | 1.1950 | 0.5173 |
| 49_22-Z05Z | 1.1950 | 0.0102 |
| 49_22-Z06 | 1.1950 | 0.0101 |
| 49_22-Z07 | 1.1950 | 0.8550 |
| 49_22-Z08 | 1.1950 | 0.0158 |
### DEEPONET
| Well | Multi-well MAE | Per-well MAE |
|------|---------------|-------------|
| 49_22-Z01Z | 14.5238 | 3.0034 |
| 49_22-Z02Z | 14.5238 | 14.7939 |
| 49_22-Z04 | 14.5238 | 7.6325 |
| 49_22-Z05Z | 14.5238 | 2.8638 |
| 49_22-Z06 | 14.5238 | 6.1838 |
| 49_22-Z07 | 14.5238 | 5.7120 |
| 49_22-Z08 | 14.5238 | 1.0264 |
### LSTM
| Well | Multi-well MAE | Per-well MAE |
|------|---------------|-------------|
| 49_22-Z01Z | 3.3150 | 0.3131 |
| 49_22-Z02Z | 3.3150 | 6.3886 |
| 49_22-Z04 | 3.3150 | 2.7150 |
| 49_22-Z05Z | 3.3150 | 0.0486 |
| 49_22-Z06 | 3.3150 | 0.2097 |
| 49_22-Z07 | 3.3150 | 2.1549 |
| 49_22-Z08 | 3.3150 | 0.0811 |
### PATCHTST
| Well | Multi-well MAE | Per-well MAE |
|------|---------------|-------------|
| 49_22-Z01Z | 1.1446 | 0.0020 |
| 49_22-Z02Z | 1.1446 | 1.6413 |
| 49_22-Z04 | 1.1446 | 0.5749 |
| 49_22-Z05Z | 1.1446 | 0.0002 |
| 49_22-Z06 | 1.1446 | 0.0007 |
| 49_22-Z07 | 1.1446 | 0.9648 |
| 49_22-Z08 | 1.1446 | 0.0102 |
### TIMESFM
| Well | Multi-well MAE | Per-well MAE |
|------|---------------|-------------|
| 49_22-Z01Z | 1.2422 | 0.0027 |
| 49_22-Z02Z | 1.2422 | 1.5622 |
| 49_22-Z04 | 1.2422 | 0.5600 |
| 49_22-Z05Z | 1.2422 | 0.0025 |
| 49_22-Z06 | 1.2422 | 0.0024 |
| 49_22-Z07 | 1.2422 | 0.8843 |
| 49_22-Z08 | 1.2422 | 0.0070 |
### TIREX
| Well | Multi-well MAE | Per-well MAE |
|------|---------------|-------------|
| 49_22-Z01Z | 1.0694 | 0.0003 |
| 49_22-Z02Z | 1.0694 | 1.3226 |
| 49_22-Z04 | 1.0694 | 0.5023 |
| 49_22-Z05Z | 1.0694 | 0.0000 |
| 49_22-Z06 | 1.0694 | 0.0000 |
| 49_22-Z07 | 1.0694 | 0.7994 |
| 49_22-Z08 | 1.0694 | 0.0039 |