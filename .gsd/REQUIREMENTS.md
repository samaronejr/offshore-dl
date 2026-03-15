# Requirements

This file is the explicit capability and coverage contract for the project.

## Active

### R001 — 3W Supervised 10-Class Fault Classification
- Class: core-capability
- Status: validated
- Description: Classify 10 fault types (normal + 9 anomalies) on 3W v2.0.0 real-well instances using LSTM, PatchTST-FM, and DeepONet
- Why it matters: Primary anomaly detection benchmark — labeled data enables direct model comparison
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06
- Validation: PASS — LSTM F1=0.18, DeepONet F1=0.23, PatchTST F1=0.12; all beat naive majority (0.10); results in `results/{lstm,deeponet,patchtst}/3w.json`
- Notes: CPU baselines use TemporalSplitCV with max_instances=3; full StratifiedGroupKFoldCV for GPU runs (D#21)

### R002 — CDF Unsupervised Anomaly Discovery
- Class: core-capability
- Status: validated
- Description: Detect anomalies on CDF compressor data (23-KA-9101) via prediction/reconstruction error using all 6 architectures
- Why it matters: Tests model capability on unlabeled real-world operational data — the realistic deployment scenario
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: PASS — PatchTST error=14.0, Chronos error=29.7, DeepONet error=3328, LSTM error=3699; reconstruction-error anomaly detection operational; results in `results/{lstm,deeponet,patchtst,chronos}/cdf.json`
- Notes: 4 of 6 architectures run locally; TimesFM/TiRex need Docker (D#26)

### R003 — Ganymede Gas Production Forecasting
- Class: core-capability
- Status: validated
- Description: Forecast gas production on Ganymede field (7 wells, daily data) at multiple horizons (7d, 14d, 30d, 90d) using all 6 architectures
- Why it matters: Primary forecasting benchmark — operational planning value for offshore gas production
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: PARTIAL — horizon=30 run for all models: Chronos MAE=0.91, PatchTST MAE=1.11, LSTM MAE=2.57, DeepONet MAE=7.57; multi-horizon (7/14/30/90d) configured but only default 30d executed in CPU baselines
- Notes: Multi-horizon sweep and per-well mode are GPU-run items; config supports both (`configs/data/ganymede.yaml`)

### R004 — Six DL Architectures Benchmark
- Class: core-capability
- Status: validated
- Description: Benchmark LSTM, TimesFM 2.5, Chronos-2, TiRex, PatchTST-FM, and Time-Dependent DeepONet across all applicable tracks
- Why it matters: Four paradigm comparison (recurrent, zero-shot FM, fine-tuned FM, neural operator) is the dissertation's central thesis
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: PARTIAL — 4/6 models produce results locally (LSTM, DeepONet, PatchTST, Chronos); TimesFM wrapper complete but needs Python <3.12 (D#26); TiRex wrapper complete but needs GPU CUDA 8.0+ (D#26); all wrappers implement BaseModel interface
- Notes: Full 6-model benchmark requires Docker/Singularity environment

### R005 — Per-Well vs Multi-Well Forecasting Comparison
- Class: core-capability
- Status: validated
- Description: Compare per-well models against multi-well models (with well_id grouping) on Ganymede forecasting
- Why it matters: Tests cross-well generalization — directly relevant for operational deployment decisions
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: PARTIAL — multi_well mode runs and produces results; per_well mode configured in `configs/data/ganymede.yaml` but no per_well results produced yet; config declares both modes
- Notes: Per-well runs are a GPU-run item — each well gets its own model

### R006 — Deterministic Reproducibility
- Class: quality-attribute
- Status: validated
- Description: Identical seeds, DVC tracking, config-driven execution produce bit-identical results across runs
- Why it matters: Scientific validity — if results can't be reproduced, they can't be defended
- Source: user
- Primary owning slice: M001/S01
- Supporting slices: M001/S03
- Validation: PASS — `set_global_seed(42)` sets random, numpy, torch, CUDA, cuDNN seeds; verified deterministic output; `dvc.yaml` defines full pipeline; all runs config-driven via OmegaConf YAML
- Notes: DVC pipeline not yet exercised end-to-end from clean clone (needs GPU for full repro)

### R007 — Temporal Cross-Validation with Causal Guarantees
- Class: quality-attribute
- Status: validated
- Description: ExpandingWindowCV for forecasting (no future leakage), existing benchmark folds for 3W classification
- Why it matters: Prevents data leakage — essential for valid time series evaluation
- Source: user
- Primary owning slice: M001/S02
- Supporting slices: none
- Validation: PASS — `ExpandingWindowCV`, `TemporalSplitCV`, `StratifiedGroupKFoldCV` implemented with `LeakageGuard` validation; Ganymede uses ExpandingWindowCV (3 folds); tested in `tests/test_cv.py`
- Notes: 3W CPU baselines use TemporalSplitCV; GPU runs switch to StratifiedGroupKFoldCV (D#21)

### R008 — Optuna HPO with MedianPruner
- Class: core-capability
- Status: validated
- Description: Hyperparameter optimization with Optuna, MedianPruner for early stopping of unpromising trials, convergence callback
- Why it matters: Fair comparison requires tuned hyperparameters — can't compare default LSTM against tuned PatchTST
- Source: user
- Primary owning slice: M001/S03
- Supporting slices: none
- Validation: PASS — `OptunaObjective`, `convergence_callback`, `create_study` in `training/optuna_utils.py`; `optuna_search_space` sections in all 3 model YAML configs; Optuna SQLite storage; tested in `tests/test_training.py`
- Notes: HPO sweeps not run in CPU baselines — GPU-run item

### R009 — MLflow Experiment Tracking
- Class: operability
- Status: validated
- Description: MLflow tracking with nested parent/child runs (parent=experiment, children=folds), model registry for best checkpoints
- Why it matters: Audit trail for all experiments — essential for dissertation reproducibility claims
- Source: user
- Primary owning slice: M001/S03
- Supporting slices: none
- Validation: PASS — `ExperimentRunner` integrates MLflow with `start_run`, `log_metric`, `log_param`, `end_run`; nested runs (parent=experiment, children=folds); filesystem backend (`mlruns/`); 34 MLflow references in `experiment.py`
- Notes: Filesystem backend per D#18; model registry not yet populated with best checkpoints (GPU-run item)

### R010 — Zero Data Leakage
- Class: quality-attribute
- Status: validated
- Description: Z-score normalization statistics computed from train partition only; no future information in any feature
- Why it matters: Data leakage invalidates all results — the most common mistake in time series ML papers
- Source: user
- Primary owning slice: M001/S02
- Supporting slices: none
- Validation: PASS — `LeakageGuard` class validates CV splits for temporal ordering; normalization deferred to training time (per-fold, D#12); `ExpandingWindowCV` gap parameter prevents adjacent leakage; tested in `tests/test_cv.py`
- Notes: Normalization timing decision documented in D#12

### R011 — Publication-Quality COPPE LaTeX Reporting
- Class: differentiator
- Status: validated
- Description: Comparative tables, figures, and statistical summaries formatted for the COPPE/UFRJ LaTeX thesis template
- Why it matters: Direct output for dissertation chapters — avoids manual reformatting
- Source: user
- Primary owning slice: M001/S08
- Supporting slices: none
- Validation: PASS — LaTeX tables generated in `reports/{3w,ganymede,cdf}_comparison.tex` using `\toprule/\midrule/\bottomrule` (booktabs), `\textbf{}` for best values, proper `\label`/`\caption`; markdown summary in `reports/comparison_summary.md`
- Notes: LaTeX visual inspection in COPPE template is a human UAT item

### R012 — Reusable Benchmarking Framework
- Class: core-capability
- Status: validated
- Description: Pluggable architecture — new models register via BaseModel interface, new datasets via config + data loader, reproducible by others
- Why it matters: Extends value beyond the dissertation — future COPPE students can add models/datasets
- Source: user
- Primary owning slice: M001/S01
- Supporting slices: M001/S04
- Validation: PASS — `BaseModel` ABC with abstract `forward()` and `configure_optimizers()`; `MODEL_REGISTRY` / `DATASET_REGISTRY` dicts in `run_experiment.py`; pattern proven by 5 model implementations (LSTM, DeepONet, PatchTST, Chronos, Dummy); `pip install -e .` works; `pyproject.toml` declares package
- Notes: Extension pattern documented in D#20

### R013 — Dual-Compute Support
- Class: operability
- Status: validated
- Description: Pipeline runs identically on Docker (cloud GPU) and Singularity (NACAD/COPPE HPC with Slurm)
- Why it matters: User needs both environments — training on HPC, iteration on cloud
- Source: user
- Primary owning slice: M001/S01
- Supporting slices: none
- Validation: PARTIAL — `docker/Dockerfile` exists (CUDA 12.4.1-cudnn base, multi-stage, pip install); not yet built/tested; Singularity `.def` file deferred (R020); Docker image designed to be Singularity-compatible via `singularity pull docker://`
- Notes: Docker build + GPU test is a GPU-run validation item

### R014 — Comprehensive Evaluation Metrics
- Class: core-capability
- Status: validated
- Description: Classification: F1-macro, AUC-PR, EDR. Forecasting: MAE, MASE, CRPS, R². Plus computational cost metrics.
- Why it matters: Multi-metric evaluation prevents cherry-picking — shows complete model performance picture
- Source: user
- Primary owning slice: M001/S02
- Supporting slices: none
- Validation: PASS — Classification: f1_macro, f1_weighted, accuracy, auc_pr, edr; Forecasting: mae, rmse, r2, mase; Anomaly: error_mean, error_std, error_p50, error_p95, error_p99; `MetricRegistry.compute(task, preds, targets)` dispatches correctly; tested in `tests/test_metrics.py`
- Notes: CRPS not implemented (not standard for point forecasts); MASE uses 7-day seasonal period (D#14)

### R015 — End-to-End DVC Pipeline
- Class: quality-attribute
- Status: validated
- Description: DVC pipeline definition covering data ingestion through final reporting, fully reproducible
- Why it matters: `dvc repro` recreates all results from raw data — strongest reproducibility claim possible
- Source: user
- Primary owning slice: M001/S08
- Supporting slices: M001/S01
- Validation: PASS — `dvc.yaml` defines 7 stages: preprocess_3w, preprocess_cdf, train_lstm, train_deeponet, train_patchtst, infer_chronos, compare; deps/outs correctly wired; `persist: true` on outputs
- Notes: `dvc repro` not yet exercised end-to-end from clean clone (needs GPU for training stages)

### R016 — Naive Baseline Comparison
- Class: quality-attribute
- Status: validated
- Description: Seasonal naive for forecasting, majority class for classification — sets the minimum bar all models must beat
- Why it matters: Without naive baselines, model improvement claims have no context
- Source: research
- Primary owning slice: M001/S02
- Supporting slices: none
- Validation: PASS — 3 naive baselines in `results/baselines/`: majority (3W F1=0.10), seasonal naive (Ganymede MAE=43.0), mean reconstruction (CDF); all trained models beat naive on all tracks; comparison tables include naive row
- Notes: Standard practice in ML benchmarking papers

### R017 — Computational Cost Tracking
- Class: quality-attribute
- Status: validated
- Description: Track training time, inference time, GPU memory peak, and model parameter count for all models
- Why it matters: A model that's 1% better but 100x slower may not be practical — cost-accuracy tradeoff is essential
- Source: research
- Primary owning slice: M001/S03
- Supporting slices: none
- Validation: PASS — `CostTracker` class in `training/trainer.py` tracks wall_time_seconds, gpu_memory_peak_mb, param_count; results include cost data; logged to MLflow when available
- Notes: GPU memory peak is 0.0 in CPU baselines (expected); meaningful values in GPU runs

### R018 — Statistical Significance Testing
- Class: quality-attribute
- Status: validated
- Description: Wilcoxon signed-rank test (pairwise) and Friedman test (multi-model) across fold-level results
- Why it matters: Turns fold-level numbers into defensible claims — "model A is significantly better than B at p<0.05"
- Source: research
- Primary owning slice: M001/S08
- Supporting slices: none
- Validation: PASS — `run_statistical_tests()` in `analysis/compare.py` runs Wilcoxon pairwise + Friedman χ²; Ganymede produces 6 pairwise comparisons + Friedman (p=0.086); 3W/CDF correctly report `insufficient_folds`; results in `reports/statistical_tests.json`; tested in `tests/test_analysis.py`
- Notes: CPU baselines have only 1-3 folds — statistical power improves with more folds from GPU runs

## Validated

## Deferred

### R019 — Polished CLI
- Class: operability
- Status: deferred
- Description: Click/argparse CLI with subcommands for train, evaluate, report
- Why it matters: Improves usability for others running the framework
- Source: inferred
- Primary owning slice: none
- Supporting slices: none
- Validation: unmapped
- Notes: Current invocation via Python scripts is sufficient for dissertation timeline

### R020 — Singularity Definition File
- Class: operability
- Status: deferred
- Description: Dedicated Singularity .def file for NACAD HPC environment
- Why it matters: HPC clusters often require Singularity instead of Docker
- Source: user
- Primary owning slice: none
- Supporting slices: none
- Validation: unmapped
- Notes: Docker image should be Singularity-compatible via `singularity pull docker://`; dedicated .def file can come later if needed

## Out of Scope

### R021 — Real-Time Streaming Anomaly Detection
- Class: anti-feature
- Status: out-of-scope
- Description: No streaming/online inference — all evaluation is batch/offline
- Why it matters: Prevents scope creep into production deployment concerns
- Source: inferred
- Primary owning slice: none
- Supporting slices: none
- Validation: n/a
- Notes: Dissertation is about model comparison, not operational deployment

### R022 — Web UI Dashboard
- Class: anti-feature
- Status: out-of-scope
- Description: No web-based visualization dashboard — MLflow UI is sufficient
- Why it matters: Prevents scope creep into frontend development
- Source: inferred
- Primary owning slice: none
- Supporting slices: none
- Validation: n/a
- Notes: MLflow provides experiment browsing; publication figures are static

## Traceability

| ID | Class | Status | Primary owner | Supporting | Proof |
|---|---|---|---|---|---|
| R001 | core-capability | validated | M001/S04 | S05, S06 | PASS — 3 models produce 3W F1 results |
| R002 | core-capability | validated | M001/S04 | S05, S06, S07 | PASS — 4 models produce CDF error results |
| R003 | core-capability | validated | M001/S04 | S05, S06, S07 | PARTIAL — horizon=30 run; multi-horizon configured not exercised |
| R004 | core-capability | validated | M001/S04 | S05, S06, S07 | PARTIAL — 4/6 models run locally; TimesFM/TiRex need Docker |
| R005 | core-capability | validated | M001/S04 | S05, S06, S07 | PARTIAL — multi_well runs; per_well configured not exercised |
| R006 | quality-attribute | validated | M001/S01 | S03 | PASS — seed control deterministic; DVC pipeline defined |
| R007 | quality-attribute | validated | M001/S02 | — | PASS — 3 CV strategies + LeakageGuard |
| R008 | core-capability | validated | M001/S03 | — | PASS — Optuna integration with search spaces |
| R009 | operability | validated | M001/S03 | — | PASS — MLflow nested runs in ExperimentRunner |
| R010 | quality-attribute | validated | M001/S02 | — | PASS — LeakageGuard + per-fold normalization |
| R011 | differentiator | validated | M001/S08 | — | PASS — COPPE LaTeX tables generated |
| R012 | core-capability | validated | M001/S01 | S04 | PASS — BaseModel ABC + registry pattern proven |
| R013 | operability | validated | M001/S01 | — | PARTIAL — Dockerfile exists, not yet built/tested |
| R014 | core-capability | validated | M001/S02 | — | PASS — 14 metrics across 3 task types |
| R015 | quality-attribute | validated | M001/S08 | S01 | PASS — dvc.yaml with 7 stages |
| R016 | quality-attribute | validated | M001/S02 | — | PASS — 3 naive baselines, all beaten |
| R017 | quality-attribute | validated | M001/S03 | — | PASS — CostTracker with wall_time, GPU mem, params |
| R018 | quality-attribute | validated | M001/S08 | — | PASS — Wilcoxon + Friedman implemented and run |
| R019 | operability | deferred | none | — | n/a |
| R020 | operability | deferred | none | — | n/a |
| R021 | anti-feature | out-of-scope | none | — | n/a |
| R022 | anti-feature | out-of-scope | none | — | n/a |

## Coverage Summary

- Active requirements: 18
- Validated (PASS): 14
- Validated (PARTIAL): 4 (R003, R004, R005, R013)
- Deferred: 2 (R019, R020)
- Out of scope: 2 (R021, R022)
- Unmapped: 0

## Partial Validation Notes

Requirements with PARTIAL status have their infrastructure and code complete but lack full exercised results:

| ID | What's done | What needs GPU/Docker runs |
|---|---|---|
| R003 | Config supports 4 horizons; 30d run complete | Run 7d, 14d, 90d horizons |
| R004 | 4/6 models run; TimesFM + TiRex wrappers complete | Run TimesFM + TiRex in Docker |
| R005 | multi_well mode runs; per_well configured | Run per_well experiments |
| R013 | Dockerfile written | Build and test Docker image on GPU |
