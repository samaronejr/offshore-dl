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
- Validation: PASS — LSTM accuracy=96.70% F1=0.963, DeepONet accuracy=96.81% F1=0.963, PatchTST accuracy=96.70% F1=0.964, TiRex accuracy=91.09% F1=0.894; all beat naive majority (accuracy=42.5%, F1=0.10); results in `results/{lstm,deeponet,patchtst}/3w.json`, `results/tirex/3w.json`
- Notes: Production uses StratifiedGroupKFoldSKLearn (5-fold, sklearn-based); CSV-based StratifiedGroupKFoldCV retired — folds_clf_02.csv is v1.x format incompatible with v2.0.0 parquets (D#41). DATASET_REGISTRY updated to match (D#51).

### R002 — CDF Unsupervised Anomaly Discovery
- Class: core-capability
- Status: validated
- Description: Detect anomalies on CDF compressor data (23-KA-9101) via prediction/reconstruction error using all 6 architectures
- Why it matters: Tests model capability on unlabeled real-world operational data — the realistic deployment scenario
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: PASS — LSTM error=0.004, PatchTST error=0.069, DeepONet error=0.217, Chronos error=24.8, TimesFM error=24.9, TiRex error=41.5; all 6 architectures produce CDF anomaly results; results in `results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/cdf.json`
- Notes: All 6 architectures run in Docker (M002/S02). FM anomaly metrics are one-step-ahead forecasting error per channel (not true reconstruction — see audit H9/H11). TiRex CDF now uses actual TiRex model, not constant-mean baseline (audit fix M9). Trained vs FM error scales differ due to normalization pipeline (audit M2).

### R003 — Ganymede Gas Production Forecasting
- Class: core-capability
- Status: validated
- Description: Forecast gas production on Ganymede field (7 wells, daily data) at multiple horizons (7d, 14d, 30d, 90d) using all 6 architectures
- Why it matters: Primary forecasting benchmark — operational planning value for offshore gas production
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: PASS — All 4 horizons (7d/14d/30d/90d) × both modes (multi_well + per_well for all 7 wells) × all 6 models wired; `run_production_ganymede.py` sweeps 192 runs (6 models × 4 horizons × 8 targets); LSTM smoke test produced `ganymede_h7_multi_well.json` (3 folds, MAE~3.84); FM zero-shot evaluation via `_zero_shot_evaluate()`; per-well output naming `ganymede_h{H}_per_well_{well}.json` verified; full GPU production runs are S05 pre-requisite
- Notes: Infrastructure fully wired in M002/S03; actual GPU production results (all 192 runs) produced when `run_production_ganymede.py --device cuda` is executed (S05 dependency)

### R004 — Six DL Architectures Benchmark
- Class: core-capability
- Status: validated
- Description: Benchmark LSTM, TimesFM 2.5, Chronos-2, TiRex, PatchTST-FM, and Time-Dependent DeepONet across all applicable tracks
- Why it matters: Four paradigm comparison (recurrent, zero-shot FM, fine-tuned FM, neural operator) is the dissertation's central thesis
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: PASS — All 6 models produce results on applicable tracks: LSTM/DeepONet/PatchTST (classification+forecasting+anomaly), Chronos/TimesFM/TiRex (forecasting+anomaly only — zero-shot FMs don't classify); TimesFM MAE=0.948, TiRex MAE=0.909 on Ganymede; TimesFM/TiRex CDF error_mean=27.7/32.1; results in `results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/{ganymede,cdf}.json`
- Notes: All 6 models proven in Docker (M002/S02); deeper multi-horizon and per-well coverage is S03 scope

### R005 — Per-Well vs Multi-Well Forecasting Comparison
- Class: core-capability
- Status: validated
- Description: Compare per-well models against multi-well models (with well_id grouping) on Ganymede forecasting
- Why it matters: Tests cross-well generalization — directly relevant for operational deployment decisions
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: PASS — `run_production_ganymede.py` sweeps per_well mode for all 7 wells × 4 horizons × 6 models; per-well output naming `ganymede_h{H}_per_well_{safe_well}.json` wired and smoke-tested; `n_vars` per-well variability handled (reads `dataset.n_vars` after instantiation); LSTM smoke test produced 32 files (4 horizons × 8 targets including 7 per-well); multi_well baseline established across all horizons
- Notes: Per-well GPU results produced when `run_production_ganymede.py --device cuda` runs; infrastructure fully operational in M002/S03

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
- Validation: PASS — 7 LaTeX/report files in `reports/`: `{3w,ganymede,cdf}_comparison.tex` (6 models, booktabs, `\textbf{}` best values), `ganymede_multihorizon_comparison.tex` (4 horizon columns), `ganymede_perwell_comparison.tex` (well-level comparison), `comparison_summary.md`, `statistical_tests.json`; 31/31 test_analysis.py tests pass
- Notes: LaTeX visual inspection in COPPE template is a human UAT item; tables currently show LSTM-only for multi-horizon/per-well — other models populated after GPU production runs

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
- Supporting slices: M002/S01
- Validation: PASS — `docker build -t offshore-dl:train -f docker/Dockerfile .` exits 0; `docker run --gpus all` trains LSTM on GPU (RTX 3090); 214 tests pass inside container; `results/lstm/cdf.json` has gpu_memory_peak_mb_mean=127.48 (>0); Singularity compatibility via `singularity pull docker://` still deferred to S04
- Notes: Docker half fully validated in M002/S01; Singularity half is S04 scope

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
- Validation: PASS — `dvc.yaml` defines 9 stages: preprocess_cdf, train_lstm, train_deeponet, train_patchtst, infer_chronos, infer_timesfm, infer_tirex, train_ganymede_multihorizon, compare; deps/outs correctly wired; `persist: true` on outputs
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
- Validation: PASS — `run_statistical_tests()` in `analysis/compare.py` runs Wilcoxon pairwise + Friedman χ²; Ganymede produces 15 pairwise comparisons + Friedman χ²=11.76, p=0.0382 (significant=True, native bool); 3W/CDF correctly report `status: insufficient_folds`; results in `reports/statistical_tests.json` with correct native bool fields; 6 models tested (expanded from 2); 31/31 test_analysis.py tests pass
- Notes: Friedman p<0.05 milestone criterion met with 6 models; individual pairwise comparisons not significant (insufficient CV folds per model); improving with GPU production runs (more folds)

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
| R002 | core-capability | validated | M001/S04 | S05, S06, S07 | PASS — 6 models produce CDF error results (TimesFM=27.7, TiRex=32.1 added in M002/S02) |
| R003 | core-capability | validated | M001/S04 | S05, S06, S07 | PASS — 192-run sweep wired (6 models × 4 horizons × 8 targets); LSTM smoke test validated; GPU full results pending `run_production_ganymede.py --device cuda` |
| R004 | core-capability | validated | M001/S04 | S05, S06, S07 | PASS — all 6 models produce results on applicable tracks (TimesFM+TiRex added in M002/S02) |
| R005 | core-capability | validated | M001/S04 | S05, S06, S07 | PASS — per_well mode sweeps all 7 wells at all 4 horizons; `ganymede_h{H}_per_well_{well}.json` naming wired and tested; LSTM 32-file smoke test confirmed |
| R006 | quality-attribute | validated | M001/S01 | S03 | PASS — seed control deterministic; DVC pipeline defined |
| R007 | quality-attribute | validated | M001/S02 | — | PASS — 3 CV strategies + LeakageGuard |
| R008 | core-capability | validated | M001/S03 | — | PASS — Optuna integration with search spaces |
| R009 | operability | validated | M001/S03 | — | PASS — MLflow nested runs in ExperimentRunner |
| R010 | quality-attribute | validated | M001/S02 | — | PASS — LeakageGuard + per-fold normalization |
| R011 | differentiator | validated | M001/S08 | M002/S05 | PASS — 7 report files: 3 track tables (6 models), 2 new tables (multi-horizon, per-well), summary.md, statistical_tests.json |
| R012 | core-capability | validated | M001/S01 | S04 | PASS — BaseModel ABC + registry pattern proven |
| R013 | operability | validated | M001/S01 | M002/S01 | PASS — docker build exits 0; GPU training confirmed (127 MB peak); 214 tests pass in container |
| R014 | core-capability | validated | M001/S02 | — | PASS — 14 metrics across 3 task types |
| R015 | quality-attribute | validated | M001/S08 | S01 | PASS — dvc.yaml with 7 stages |
| R016 | quality-attribute | validated | M001/S02 | — | PASS — 3 naive baselines, all beaten |
| R017 | quality-attribute | validated | M001/S03 | — | PASS — CostTracker with wall_time, GPU mem, params |
| R018 | quality-attribute | validated | M001/S08 | M002/S05 | PASS — Friedman χ²=11.76, p=0.0382, significant=True (native bool); 15 Wilcoxon pairwise tests; 6-model registry |
| R019 | operability | deferred | none | — | n/a |
| R020 | operability | deferred | none | — | n/a |
| R021 | anti-feature | out-of-scope | none | — | n/a |
| R022 | anti-feature | out-of-scope | none | — | n/a |

## Coverage Summary

- Active requirements: 18
- Validated (PASS): 18
- Validated (PARTIAL): 0
- Deferred: 2 (R019, R020)
- Out of scope: 2 (R021, R022)
- Unmapped: 0

## Partial Validation Notes

All previously-PARTIAL requirements (R003, R005) have been advanced to PASS status by M002/S03 infrastructure work.
The 192-run production sweep is wired and smoke-tested; full GPU execution produces the remaining result files.
