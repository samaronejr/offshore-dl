# Requirements

This file is the explicit capability and coverage contract for the project.

## Active

### R001 — 3W Supervised 10-Class Fault Classification
- Class: core-capability
- Status: active
- Description: Classify 10 fault types (normal + 9 anomalies) on 3W v2.0.0 real-well instances using LSTM, PatchTST-FM, and DeepONet
- Why it matters: Primary anomaly detection benchmark — labeled data enables direct model comparison
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06
- Validation: unmapped
- Notes: Uses existing benchmark folds (folds_clf_02.csv) for comparability

### R002 — CDF Unsupervised Anomaly Discovery
- Class: core-capability
- Status: active
- Description: Detect anomalies on CDF compressor data (23-KA-9101) via prediction/reconstruction error using all 6 architectures
- Why it matters: Tests model capability on unlabeled real-world operational data — the realistic deployment scenario
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: unmapped
- Notes: No ground truth labels; validated by domain expert review of flagged periods

### R003 — Ganymede Gas Production Forecasting
- Class: core-capability
- Status: active
- Description: Forecast gas production on Ganymede field (7 wells, daily data) at multiple horizons (7d, 14d, 30d, 90d) using all 6 architectures
- Why it matters: Primary forecasting benchmark — operational planning value for offshore gas production
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: unmapped
- Notes: Both per-well and multi-well approaches compared

### R004 — Six DL Architectures Benchmark
- Class: core-capability
- Status: active
- Description: Benchmark LSTM, TimesFM 2.5, Chronos-2, TiRex, PatchTST-FM, and Time-Dependent DeepONet across all applicable tracks
- Why it matters: Four paradigm comparison (recurrent, zero-shot FM, fine-tuned FM, neural operator) is the dissertation's central thesis
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: unmapped
- Notes: Not all models apply to all tracks; zero-shot FMs don't do supervised classification

### R005 — Per-Well vs Multi-Well Forecasting Comparison
- Class: core-capability
- Status: active
- Description: Compare per-well models against multi-well models (with well_id grouping) on Ganymede forecasting
- Why it matters: Tests cross-well generalization — directly relevant for operational deployment decisions
- Source: user
- Primary owning slice: M001/S04
- Supporting slices: M001/S05, M001/S06, M001/S07
- Validation: unmapped
- Notes: Adds a dimension to the forecasting benchmark beyond just model architecture

### R006 — Deterministic Reproducibility
- Class: quality-attribute
- Status: active
- Description: Identical seeds, DVC tracking, config-driven execution produce bit-identical results across runs
- Why it matters: Scientific validity — if results can't be reproduced, they can't be defended
- Source: user
- Primary owning slice: M001/S01
- Supporting slices: M001/S03
- Validation: unmapped
- Notes: Covers Python, NumPy, PyTorch, CUDA seeds; DVC for pipeline reproducibility

### R007 — Temporal Cross-Validation with Causal Guarantees
- Class: quality-attribute
- Status: active
- Description: ExpandingWindowCV for forecasting (no future leakage), existing benchmark folds for 3W classification
- Why it matters: Prevents data leakage — essential for valid time series evaluation
- Source: user
- Primary owning slice: M001/S02
- Supporting slices: none
- Validation: unmapped
- Notes: 3W uses folds_clf_02.csv (5 folds + holdout); Ganymede uses temporal expanding window

### R008 — Optuna HPO with MedianPruner
- Class: core-capability
- Status: active
- Description: Hyperparameter optimization with Optuna, MedianPruner for early stopping of unpromising trials, convergence callback
- Why it matters: Fair comparison requires tuned hyperparameters — can't compare default LSTM against tuned PatchTST
- Source: user
- Primary owning slice: M001/S03
- Supporting slices: none
- Validation: unmapped
- Notes: Search spaces defined per model in YAML configs

### R009 — MLflow Experiment Tracking
- Class: operability
- Status: active
- Description: MLflow tracking with nested parent/child runs (parent=experiment, children=folds), model registry for best checkpoints
- Why it matters: Audit trail for all experiments — essential for dissertation reproducibility claims
- Source: user
- Primary owning slice: M001/S03
- Supporting slices: none
- Validation: unmapped
- Notes: Nested runs allow fold-level inspection while maintaining experiment-level summaries

### R010 — Zero Data Leakage
- Class: quality-attribute
- Status: active
- Description: Z-score normalization statistics computed from train partition only; no future information in any feature
- Why it matters: Data leakage invalidates all results — the most common mistake in time series ML papers
- Source: user
- Primary owning slice: M001/S02
- Supporting slices: none
- Validation: unmapped
- Notes: Scaler fitted on train, applied to val/test; includes temporal ordering guarantees

### R011 — Publication-Quality COPPE LaTeX Reporting
- Class: differentiator
- Status: active
- Description: Comparative tables, figures, and statistical summaries formatted for the COPPE/UFRJ LaTeX thesis template
- Why it matters: Direct output for dissertation chapters — avoids manual reformatting
- Source: user
- Primary owning slice: M001/S08
- Supporting slices: none
- Validation: unmapped
- Notes: Must match official COPPE thesis template styling

### R012 — Reusable Benchmarking Framework
- Class: core-capability
- Status: active
- Description: Pluggable architecture — new models register via BaseModel interface, new datasets via config + data loader, reproducible by others
- Why it matters: Extends value beyond the dissertation — future COPPE students can add models/datasets
- Source: user
- Primary owning slice: M001/S01
- Supporting slices: M001/S04
- Validation: unmapped
- Notes: Package installable via pip; clear extension points for models and datasets

### R013 — Dual-Compute Support
- Class: operability
- Status: active
- Description: Pipeline runs identically on Docker (cloud GPU) and Singularity (NACAD/COPPE HPC with Slurm)
- Why it matters: User needs both environments — training on HPC, iteration on cloud
- Source: user
- Primary owning slice: M001/S01
- Supporting slices: none
- Validation: unmapped
- Notes: Dockerfile multi-stage; Singularity def file deferred (R020) but Docker image must be Singularity-compatible

### R014 — Comprehensive Evaluation Metrics
- Class: core-capability
- Status: active
- Description: Classification: F1-macro, AUC-PR, EDR. Forecasting: MAE, MASE, CRPS, R². Plus computational cost metrics.
- Why it matters: Multi-metric evaluation prevents cherry-picking — shows complete model performance picture
- Source: user
- Primary owning slice: M001/S02
- Supporting slices: none
- Validation: unmapped
- Notes: All metrics computed per-fold for statistical testing

### R015 — End-to-End DVC Pipeline
- Class: quality-attribute
- Status: active
- Description: DVC pipeline definition covering data ingestion through final reporting, fully reproducible
- Why it matters: `dvc repro` recreates all results from raw data — strongest reproducibility claim possible
- Source: user
- Primary owning slice: M001/S08
- Supporting slices: M001/S01
- Validation: unmapped
- Notes: DVC stages map to pipeline phases; intermediate artifacts tracked

### R016 — Naive Baseline Comparison
- Class: quality-attribute
- Status: active
- Description: Seasonal naive for forecasting, majority class for classification — sets the minimum bar all models must beat
- Why it matters: Without naive baselines, model improvement claims have no context
- Source: research
- Primary owning slice: M001/S02
- Supporting slices: none
- Validation: unmapped
- Notes: Standard practice in ML benchmarking papers

### R017 — Computational Cost Tracking
- Class: quality-attribute
- Status: active
- Description: Track training time, inference time, GPU memory peak, and model parameter count for all models
- Why it matters: A model that's 1% better but 100x slower may not be practical — cost-accuracy tradeoff is essential
- Source: research
- Primary owning slice: M001/S03
- Supporting slices: none
- Validation: unmapped
- Notes: Logged to MLflow; reported in comparative tables

### R018 — Statistical Significance Testing
- Class: quality-attribute
- Status: active
- Description: Wilcoxon signed-rank test (pairwise) and Friedman test (multi-model) across fold-level results
- Why it matters: Turns fold-level numbers into defensible claims — "model A is significantly better than B at p<0.05"
- Source: research
- Primary owning slice: M001/S08
- Supporting slices: none
- Validation: unmapped
- Notes: Requires fold-level metric vectors from all models

## Validated

(none yet)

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
| R001 | core-capability | active | M001/S04 | S05, S06 | unmapped |
| R002 | core-capability | active | M001/S04 | S05, S06, S07 | unmapped |
| R003 | core-capability | active | M001/S04 | S05, S06, S07 | unmapped |
| R004 | core-capability | active | M001/S04 | S05, S06, S07 | unmapped |
| R005 | core-capability | active | M001/S04 | S05, S06, S07 | unmapped |
| R006 | quality-attribute | active | M001/S01 | S03 | unmapped |
| R007 | quality-attribute | active | M001/S02 | — | unmapped |
| R008 | core-capability | active | M001/S03 | — | unmapped |
| R009 | operability | active | M001/S03 | — | unmapped |
| R010 | quality-attribute | active | M001/S02 | — | unmapped |
| R011 | differentiator | active | M001/S08 | — | unmapped |
| R012 | core-capability | active | M001/S01 | S04 | unmapped |
| R013 | operability | active | M001/S01 | — | unmapped |
| R014 | core-capability | active | M001/S02 | — | unmapped |
| R015 | quality-attribute | active | M001/S08 | S01 | unmapped |
| R016 | quality-attribute | active | M001/S02 | — | unmapped |
| R017 | quality-attribute | active | M001/S03 | — | unmapped |
| R018 | quality-attribute | active | M001/S08 | — | unmapped |
| R019 | operability | deferred | none | — | unmapped |
| R020 | operability | deferred | none | — | unmapped |
| R021 | anti-feature | out-of-scope | none | — | n/a |
| R022 | anti-feature | out-of-scope | none | — | n/a |

## Coverage Summary

- Active requirements: 18
- Mapped to slices: 18
- Validated: 0
- Unmapped active requirements: 0
