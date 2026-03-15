---
id: S03
parent: M001
provides:
  - BaseModel ABC with forward, training_step, validation_step, predict, configure_optimizers
  - DummyModel proving the interface for classification, forecasting, anomaly tasks
  - Trainer with epoch-based train/val loop, gradient clipping, early stopping, checkpoint save/load
  - CostTracker (wall time, GPU memory peak, param count)
  - ExperimentRunner orchestrating model + dataset + CV + metrics + Trainer + MLflow
  - MLflow nested runs (parent=experiment, children=folds) with param/metric/cost logging
  - Optuna integration: create_study, convergence_callback, OptunaObjective, run_hpo
  - Model config templates for LSTM, DeepONet, PatchTST with Optuna search spaces
requires:
  - slice: S01
    provides: datasets, config system, seed management, DataLoader factory
  - slice: S02
    provides: CV strategies, MetricRegistry, FoldNormalizer
affects: [S04, S05, S06]
key_files:
  - src/offshore_dl/models/base.py
  - src/offshore_dl/models/dummy.py
  - src/offshore_dl/training/trainer.py
  - src/offshore_dl/training/experiment.py
  - src/offshore_dl/training/optuna_utils.py
  - configs/models/lstm.yaml
  - configs/models/deeponet.yaml
  - configs/models/patchtst.yaml
key_decisions:
  - "Task-aware loss dispatch in BaseModel: classification → CrossEntropy, forecasting/anomaly → MSE"
  - "Trainer.fit() returns history dict with per-epoch losses and cost tracker results"
  - "ExperimentRunner owns the full pipeline; downstream slices just provide model_class + config"
  - "MLflow filesystem backend with nested runs; Optuna SQLite storage"
patterns_established:
  - "BaseModel ABC pattern: forward/training_step/validation_step/predict/configure_optimizers"
  - "Trainer.fit(model, train_loader, val_loader) → history dict"
  - "ExperimentRunner.run() → {fold_results, aggregate, cost}"
  - "Model configs: configs/models/{name}.yaml with architecture + optuna_search_space sections"
drill_down_paths:
  - .gsd/milestones/M001/slices/S03/tasks/T01-PLAN.md
  - .gsd/milestones/M001/slices/S03/tasks/T02-PLAN.md
  - .gsd/milestones/M001/slices/S03/tasks/T03-PLAN.md
  - .gsd/milestones/M001/slices/S03/tasks/T04-PLAN.md
duration: ~3h
verification_result: pass
completed_at: 2026-03-15T23:00:00Z
---

# S03: Training Engine & Experiment Tracking

**DummyModel trains through the full pipeline — CV folds, train/val loop, gradient clipping, early stopping, checkpointing, MLflow nested runs, Optuna HPO — proven on all 3 task types; 143 tests pass.**

## What Happened

Built the training engine that every model will use. BaseModel ABC defines the interface (forward, training_step, validation_step, predict, configure_optimizers) with task-aware loss dispatch. Trainer handles the epoch-based train/val loop with gradient clipping, early stopping, and checkpoint save/load. ExperimentRunner wires it all together with CV folds from S02 and metrics from MetricRegistry.

MLflow logs nested runs (parent experiment → child per-fold) with config params, per-epoch losses, fold-level metrics, and cost tracker results. Optuna integration provides MedianPruner, convergence callback, and a clean run_hpo() entry point.

Model config templates for LSTM, DeepONet, and PatchTST establish the YAML pattern for architecture params and Optuna search spaces.

## Deviations

- CostTracker wall_time_seconds can round to 0.0 for tiny models — adjusted test assertion accordingly
- MLflow filesystem backend generates a deprecation warning (suggests sqlite) — functional but should migrate eventually
- Optuna convergence_callback can only call study.stop() inside optimize() context — test adjusted

## Files Created/Modified

- `src/offshore_dl/models/base.py` — BaseModel ABC + model_summary
- `src/offshore_dl/models/dummy.py` — DummyModel
- `src/offshore_dl/training/trainer.py` — Trainer, CostTracker, EarlyStopping
- `src/offshore_dl/training/experiment.py` — ExperimentRunner
- `src/offshore_dl/training/optuna_utils.py` — Optuna utilities
- `configs/models/*.yaml` — 3 model config templates
- `tests/test_training.py` — 28 tests
