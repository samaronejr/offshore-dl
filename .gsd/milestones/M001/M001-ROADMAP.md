# M001: Experimental Pipeline

**Vision:** Reproducible, statistically rigorous benchmarking of six DL architectures across three offshore production monitoring tasks, producing dissertation-ready comparative analysis and a reusable framework.

## Success Criteria

- All 6 models produce fold-level results on all applicable tracks
- `dvc repro` from a clean clone produces identical metrics
- Naive baselines are beaten by at least one model on every track
- Statistical significance tests support all comparative claims in the dissertation
- A new model can be added via BaseModel subclass + YAML config without modifying core code
- Pipeline runs on both Docker (cloud GPU) and Singularity (NACAD HPC)

## Key Risks / Unknowns

- DeepONet convergence on time series tasks — unconventional application, may not be competitive
- CDF small data regime — 4.4k hourly rows may cause overfitting with deep models
- Zero-shot FM compatibility — TimesFM/Chronos-2/TiRex may not handle multivariate sensor data as expected
- FM weight size and caching — large downloads on HPC with limited internet access

## Proof Strategy

- DeepONet convergence → retire in S05 by proving it trains and produces meaningful metrics on all 3 tracks
- CDF small data → retire in S04 (LSTM first) by showing whether 4.4k rows are sufficient for reconstruction-error anomaly detection
- Zero-shot FM compatibility → retire in S07 by running all three FMs on Ganymede and CDF and verifying output quality
- FM caching → retire in S01 by establishing download/cache strategy in Docker image

## Verification Classes

- Contract verification: pytest unit tests for data loaders, metrics, CV splits, model forward passes; integration tests for full train loop
- Integration verification: MLflow logs match expected structure; DVC pipeline reproduces; Optuna DB persists trials
- Operational verification: Docker image builds and runs GPU training; same image runs under Singularity
- UAT / human verification: CDF anomaly detection results reviewed by domain expert; LaTeX output visually inspected in COPPE template

## Milestone Definition of Done

This milestone is complete only when all are true:

- All 8 slices are complete with verification passing
- All 6 models have fold-level results on all applicable tracks
- Comparative tables with statistical significance tests are generated
- LaTeX output compiles cleanly in COPPE thesis template
- `dvc repro` from clean clone reproduces all results
- A new model can be plugged in by following documented extension pattern
- MLflow experiment tree is browsable and complete

## Requirement Coverage

- Covers: R001, R002, R003, R004, R005, R006, R007, R008, R009, R010, R011, R012, R013, R014, R015, R016, R017, R018
- Partially covers: none
- Leaves for later: R019 (polished CLI), R020 (Singularity .def file)
- Orphan risks: none

## Slices

- [x] **S01: Scaffold, Configs & Data Pipeline** `risk:high` `depends:[]`
  > After this: All 3 datasets (3W, CDF, Ganymede) load into standardized PyTorch tensors via config-driven data loaders; Docker image builds and runs; package is installable via pip
- [ ] **S02: Cross-Validation, Metrics & Naive Baselines** `risk:medium` `depends:[S01]`
  > After this: CV folds produce correct temporal/stratified splits; all metrics compute correctly; naive baselines set the performance bar on all 3 tracks
- [ ] **S03: Training Engine & Experiment Tracking** `risk:medium` `depends:[S01,S02]`
  > After this: A dummy model trains through the full pipeline with MLflow logging, Optuna HPO, checkpointing, and computational cost tracking
- [ ] **S04: LSTM Baseline (End-to-End Proof)** `risk:high` `depends:[S03]`
  > After this: LSTM produces real fold-level results on 3W classification, Ganymede forecasting, and CDF anomaly detection — proving the entire pipeline works end-to-end
- [ ] **S05: Time-Dependent DeepONet** `risk:high` `depends:[S03]`
  > After this: DeepONet produces results on all 3 tracks — answers whether the neural operator paradigm is competitive for offshore monitoring
- [ ] **S06: PatchTST-FM (Fine-Tuned Foundation Model)** `risk:medium` `depends:[S03]`
  > After this: Fine-tuned PatchTST-FM produces results on all 3 tracks; fine-tuning vs from-scratch comparison available
- [ ] **S07: Zero-Shot Foundation Models** `risk:medium` `depends:[S01,S02]`
  > After this: TimesFM 2.5, Chronos-2, and TiRex produce forecasting and anomaly detection results without any training — zero-shot paradigm benchmarked
- [ ] **S08: Comparative Analysis & Publication Output** `risk:low` `depends:[S04,S05,S06,S07]`
  > After this: Publication-quality dissertation chapter with comparative tables, statistical significance tests, multi-horizon analysis, and COPPE-formatted LaTeX figures; DVC pipeline defined end-to-end

## Boundary Map

### S01 → S02

Produces:
- `BaseDataset` ABC with `__getitem__` returning `(tensor, label/target, metadata)` tuples
- `ThreeWDataset`, `CDFDataset`, `GanymedeDataset` concrete implementations
- `DataConfig` schema (OmegaConf structured config) for all dataset parameters
- `configs/base.yaml` and `configs/data/*.yaml` with default configurations
- `src/offshore_dl/` installable package structure with `__init__.py` entry points
- Dockerfile multi-stage (base + train) with GPU support

Consumes:
- nothing (first slice)

### S02 → S03

Produces:
- `CVStrategy` ABC with `get_splits()` → list of (train_idx, val_idx) tuples
- `ExpandingWindowCV`, `StratifiedGroupKFoldCV` implementations
- `MetricRegistry` — compute all metrics from predictions + targets, return dict
- Naive baseline results (seasonal naive, majority class) as reference JSON/Parquet files
- `LeakageGuard` utility that validates no future data in train partitions

Consumes:
- Dataset instances from S01 (to compute splits and baseline predictions)

### S03 → S04, S05, S06

Produces:
- `BaseModel` ABC with `forward()`, `training_step()`, `validation_step()`, `configure_optimizers()`
- `Trainer` class orchestrating train loop, validation, checkpointing, early stopping
- `ExperimentRunner` class wiring model + data + CV + metrics + MLflow + Optuna
- MLflow tracking setup (nested runs: parent=experiment, children=folds)
- Optuna integration (MedianPruner, convergence callback, study persistence)
- Computational cost tracker (time, GPU memory, parameter count)

Consumes:
- Datasets from S01
- CV splits and metrics from S02

### S01, S02 → S07

Produces:
- (S07 consumes datasets and metrics directly — no training engine needed)

Consumes:
- Dataset instances from S01 (raw data access for FM inference)
- Metric functions from S02 (to evaluate FM predictions)

### S04, S05, S06, S07 → S08

Produces:
- Fold-level metric vectors for all models on all tracks (Parquet files)
- MLflow experiment tree with all runs logged
- Trained model checkpoints in MLflow model registry

Consumes:
- All model results from S04–S07
