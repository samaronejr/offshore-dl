# Decisions Register

<!-- Append-only. Never edit or remove existing rows.
     To reverse a decision, add a new row that supersedes it.
     Read this file at the start of any planning or research phase. -->

| # | When | Scope | Decision | Choice | Rationale | Revisable? |
|---|------|-------|----------|--------|-----------|------------|
| 1 | 2026-03-15 | M001 | 3W classification class count | 10 classes (normal + 9 faults) | Plan originally said 9-class softmax but class 0 (normal operation) must be included for a complete classifier | no |
| 2 | 2026-03-15 | M001 | CDF anomaly detection approach | Unsupervised via prediction/reconstruction error | No labels available; models learn normal behavior and flag deviations; validated by domain expert review | no |
| 3 | 2026-03-15 | M001 | 3W cross-validation folds | Use existing folds_clf_02.csv | Maintains comparability with published 3W benchmark results; covers real-well subset (166 instances, 7 classes, 5 folds + holdout) | yes |
| 4 | 2026-03-15 | M001 | Ganymede forecasting comparison | Both per-well and multi-well approaches benchmarked | Adds scientific value — shows whether cross-well generalization helps or hurts | no |
| 5 | 2026-03-15 | M001 | Forecast horizons | Multi-horizon: 7d, 14d, 30d, 90d | Shows accuracy degradation with horizon length — expected by dissertation committee | no |
| 6 | 2026-03-15 | M001 | Compute target | Dual: Docker (cloud GPU) + Singularity (NACAD HPC/Slurm) | User needs both environments; stack must work on both | yes |
| 7 | 2026-03-15 | M001 | Package scope | Reusable benchmarking framework | Not just dissertation scripts — others can plug in new models/datasets | no |
| 8 | 2026-03-15 | M001 | Dissertation output format | COPPE/UFRJ LaTeX template | Figures and tables must match official thesis template styling | no |
| 9 | 2026-03-15 | M001 | Statistical rigor requirements | Wilcoxon signed-rank + Friedman tests across folds | Required to make defensible claims about model comparisons in dissertation | no |
| 10 | 2026-03-15 | M001/S01 | data | 3W label source | Folder class_id (0-9) | Per-timestep class column contains transient states (101+); folder is the ground truth event type | no |
| 11 | 2026-03-15 | M001/S01 | data | Ganymede multi-well column alignment | Union of all wells' columns, fill missing with 0 | Wells have different sensor availability after preprocessing; alignment needed for DataLoader stacking | no |
| 12 | 2026-03-15 | M001/S01 | pattern | Normalization timing | Deferred to training time (per-fold) | Preprocessing saves cleaned data; z-score applied per train partition to prevent leakage | no |
| 13 | 2026-03-15 | M001/S02 | pattern | Metric registry dispatch | MetricRegistry.compute(task, preds, targets) → dict | Single entry point routes to classification/forecasting/anomaly metrics by task string | no |
| 14 | 2026-03-15 | M001/S02 | data | MASE seasonal period | 7 days for Ganymede | Daily production data has weekly operational cycle | no |
| 15 | 2026-03-15 | M001/S02 | pattern | Anomaly error metric | L2 reconstruction error (RMSE per sample) | Standard for autoencoder-based anomaly detection; distribution stats (mean, p95, p99) as metrics | no |
| 16 | 2026-03-15 | M001/S03 | arch | Training loop ownership | Trainer owns the loop; models only implement forward/step methods | Prevents each model from reimplementing train loop with subtle differences | no |
| 17 | 2026-03-15 | M001/S03 | pattern | ExperimentRunner entry point | ExperimentRunner.run(model_class, dataset, cv, cfg) → results | Single orchestration point downstream slices call; composes Trainer + CV + metrics + MLflow | no |
| 18 | 2026-03-15 | M001/S03 | library | MLflow tracking backend | Filesystem (mlruns/) initially, SQLite migration later | Filesystem works for local dev; MLflow warns about deprecation but it's functional | yes — migrate to sqlite when MLflow forces it |
| 19 | 2026-03-15 | M001/S04 | arch | LSTM output head strategy | Final hidden state for classification/forecasting; full sequence output for anomaly | Classification/forecasting need fixed-length output from variable-length input; anomaly needs per-timestep reconstruction | no |
| 20 | 2026-03-15 | M001/S04 | pattern | Model/dataset registry | run_experiment.py maps names→classes via MODEL_REGISTRY and DATASET_REGISTRY dicts | New models: add class to registry + YAML config; new datasets: add registry entry with cv_factory | no |
| 21 | 2026-03-15 | M001/S04 | scope | 3W CPU baseline CV | TemporalSplitCV with max_instances=3 for CPU; StratifiedGroupKFoldCV for GPU runs | Benchmark folds don't map to random instance subsets; full CV requires all instances | yes — switch to StratifiedGroupKFoldCV for final GPU runs |
| 22 | 2026-03-15 | M001/S05 | arch | DeepONet task adaptation | Classification: branch→linear head (no trunk); Forecasting/anomaly: branch⊗trunk inner product | Trunk encodes query positions which don't have a natural analog for class labels | no |
| 23 | 2026-03-15 | M001/S05 | pattern | DeepONet query encoding | Forecasting: 1D normalized time positions; Anomaly: 2D (time, variable) grid | Matches the output dimensionality of each task naturally | no |
| 24 | 2026-03-15 | M001/S06 | arch | PatchTST training mode | From scratch (not pretrained) | HF pretrained weights expect specific channel dimensions incompatible with our data; architecture still provides transformer inductive bias | yes — revisit if domain-specific pretrained weights emerge |
| 25 | 2026-03-15 | M001/S06 | pattern | HF model wrapper | PatchTSTConfig from our kwargs → HF class → bridge output in forward() | Clean pattern for wrapping any HF time series model | no |
| 26 | 2026-03-15 | M001/S07 | scope | Zero-shot FM availability | Only Chronos runs locally (Py 3.13 CPU); TimesFM needs Py <3.12, TiRex needs GPU CUDA 8+ | Wrappers complete — run in Docker for full comparison | yes — run all 3 in Docker |
| 27 | 2026-03-15 | M001/S07 | pattern | Zero-shot wrapper contract | training_step returns 0.0 loss with warning; predict runs FM inference; configure_optimizers returns dummy SGD | Consistent BaseModel interface even though no training happens | no |
| 28 | 2026-03-15 | M002 | scope | M002 milestone scope | Close 4 PARTIAL reqs + 2 deferred via Docker GPU pipeline, full-scale runs, Singularity, and refreshed publication output | All code exists from M001 — M002 is containerization + execution + output refresh | no |
| 29 | 2026-03-15 | M002 | arch | Docker Python version | Python 3.11 in Docker (satisfies TimesFM <3.12 requirement) | Project uses 3.13 locally but Docker needs 3.11 for FM compatibility | no |
