# Model Comparison Summary


======================================================================
  3W Classification — Primary metric: f1_macro (↑ better)
======================================================================
  Rank  Model         f1_macro         Folds  Other metrics
  ----  ------------  ---------------  -----  ------------------------------
     1  deeponet      0.2290               1  accuracy=0.7155, auc_pr=0.3764, edr=0.3333, f1_wei
     2  lstm          0.1811               1  accuracy=0.7155, auc_pr=0.3706, edr=0.3333, f1_wei
     3  patchtst      0.1246               1  accuracy=0.7155, auc_pr=0.4262, edr=0.3333, f1_wei
======================================================================

======================================================================
  Ganymede Forecasting — Primary metric: mae (↓ better)
======================================================================
  Rank  Model         mae              Folds  Other metrics
  ----  ------------  ---------------  -----  ------------------------------
     1  chronos       0.9124               3  mase=1.2177, r2=-1.4574, rmse=1.2135
     2  patchtst      1.1074               3  mase=1.0696, r2=0.7157, rmse=3.4707
     3  lstm          2.5668               3  mase=2.2874, r2=0.2304, rmse=6.3628
     4  deeponet      7.5739               3  mase=9.7625, r2=-37.3123, rmse=18.8192
======================================================================

======================================================================
  CDF Anomaly Detection — Primary metric: error_mean (↓ better)
======================================================================
  Rank  Model         error_mean       Folds  Other metrics
  ----  ------------  ---------------  -----  ------------------------------
     1  patchtst      14.0275              1  error=14.0275, error_p50=11.7728, error_p95=31.792
     2  chronos       29.6838              1  error=29.6838, error_p50=20.6256, error_p95=83.046
     3  deeponet      3327.7391            1  error=3327.7391, error_p50=3327.7000, error_p95=33
     4  lstm          3698.9995            1  error=3698.9995, error_p50=3698.9424, error_p95=37
======================================================================

## Statistical Tests


  Statistical Tests — 3W Classification
  ⚠ Insufficient fold data for statistical testing

  Statistical Tests — Ganymede Forecasting
  Wilcoxon signed-rank (pairwise):
       chronos vs deeponet    p=0.2500 ✗
       chronos vs lstm        p=0.7500 ✗
       chronos vs patchtst    p=0.7500 ✗
      deeponet vs lstm        p=0.2500 ✗
      deeponet vs patchtst    p=0.2500 ✗
          lstm vs patchtst    p=0.2500 ✗
  Friedman χ²=6.6000, p=0.0858 ✗

  Statistical Tests — CDF Anomaly Detection
  ⚠ Insufficient fold data for statistical testing