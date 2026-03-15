# S03: Training Engine & Experiment Tracking

**Goal:** A reusable training engine where any BaseModel subclass trains through the full pipeline — CV folds, per-fold z-score, train loop, validation, checkpointing, early stopping, MLflow logging, Optuna HPO, and computational cost tracking — proven with a dummy linear model on all 3 tracks.
**Demo:** `pytest tests/test_training.py -v` passes; a dummy model trains on 3W, Ganymede, and CDF through the ExperimentRunner, with MLflow runs logged and Optuna trials persisted.

## Must-Haves

- `BaseModel` ABC with `forward()`, `training_step()`, `validation_step()`, `configure_optimizers()`, and task-aware loss
- `Trainer` class with train loop, validation, gradient clipping, early stopping, and checkpoint save/load
- `ExperimentRunner` wiring model + dataset + CV + metrics + MLflow + Optuna into a single `run()` call
- MLflow nested runs (parent=experiment, children=folds) with metrics, params, and artifact logging
- Optuna integration with MedianPruner, study persistence, and convergence callback
- Computational cost tracker (wall time, GPU memory peak, parameter count) logged per run
- A `DummyModel(BaseModel)` proves the pipeline on all 3 tracks via tests

## Proof Level

- This slice proves: contract + integration (MLflow + Optuna wired to real training)
- Real runtime required: yes (local, no GPU needed — dummy model is tiny)
- Human/UAT required: no

## Verification

- `pytest tests/test_training.py -v --tb=short` — all tests pass
- MLflow tracking directory (`mlruns/`) contains logged runs after test execution
- Optuna SQLite DB persists trials after test execution

## Observability / Diagnostics

- Runtime signals: per-epoch train_loss, val_loss, val_metrics logged to MLflow; Optuna trial values
- Inspection surfaces: `mlflow ui` shows experiments; `optuna-dashboard sqlite:///optuna.db` shows trials
- Failure visibility: Trainer logs last error with epoch, batch, and loss values; ExperimentRunner catches and re-raises with fold/trial context

## Integration Closure

- Upstream surfaces consumed: datasets from S01 (`ThreeWDataset`, `CDFDataset`, `GanymedeDataset`), CV from S02 (`BaseCVStrategy`, `ExpandingWindowCV`, `StratifiedGroupKFoldCV`, `TemporalSplitCV`), metrics from S02 (`MetricRegistry`), config from S01 (`load_merged_config`), seed from S01 (`set_global_seed`)
- New wiring: ExperimentRunner composes all upstream into single `run()` entry point
- What remains: real models (S04-S07) plugging into this engine

## Tasks

- [x] **T01: BaseModel ABC and DummyModel** `est:45m`
  - Why: Defines the model contract all architectures must follow; DummyModel proves the interface works.
  - Files: `src/offshore_dl/models/base.py`, `src/offshore_dl/models/dummy.py`, `tests/test_training.py`
  - Do: `BaseModel(nn.Module, ABC)` with `forward()`, `training_step(batch) → loss`, `validation_step(batch) → dict`, `configure_optimizers(cfg) → optimizer`, `predict(batch) → tensor`. Three loss modes: classification (CrossEntropyLoss), forecasting (MSELoss), anomaly (MSELoss reconstruction). `DummyModel` — single linear layer per task, just proves wiring. Include `model_summary(model) → dict` returning param_count, trainable_params, model_size_mb.
  - Verify: `pytest tests/test_training.py -k "dummy" -v` — DummyModel forward pass works for all 3 task types
  - Done when: DummyModel produces loss values for classification, forecasting, and anomaly inputs

- [x] **T02: Trainer with train loop, validation, and checkpointing** `est:1h`
  - Why: The core engine — every model trains through this. Without it, nothing runs.
  - Files: `src/offshore_dl/training/trainer.py`, `tests/test_training.py`
  - Do: `Trainer` with `fit(model, train_loader, val_loader, cfg) → history_dict`. Inner loop: epoch → batch → forward → loss → backward → step. Gradient clipping via `cfg.training.gradient_clip_val`. Validation after each epoch. Early stopping (patience from config, monitors val_loss). Checkpoint save/load (torch state_dict to disk). `CostTracker` measures wall_time, gpu_memory_peak (if CUDA), param_count. Returns training history: per-epoch train_loss, val_loss, val_metrics dict.
  - Verify: `pytest tests/test_training.py -k "trainer" -v` — DummyModel trains for 3 epochs, val_loss decreases or stays reasonable, checkpoint saves and reloads correctly
  - Done when: Trainer.fit() runs a complete train/val loop with gradient clipping, early stopping, and checkpoint save/load

- [x] **T03: ExperimentRunner with MLflow and Optuna integration** `est:1h30m`
  - Why: Wires everything together — this is the entry point downstream model slices call.
  - Files: `src/offshore_dl/training/experiment.py`, `src/offshore_dl/training/optuna_utils.py`, `tests/test_training.py`
  - Do: `ExperimentRunner.run(model_class, dataset, cv_strategy, cfg)`: outer loop over CV folds, per-fold FoldNormalizer, creates DataLoaders, instantiates model, calls Trainer.fit(), computes MetricRegistry on val predictions, aggregates fold results. MLflow integration: parent run (experiment name from config), child runs per fold logging params, per-epoch metrics, fold-level metrics, cost metrics. `log_model_summary()` logs param count and architecture. Optuna: `OptunaObjective` class wrapping ExperimentRunner for HPO; `create_study()` with MedianPruner and convergence callback; search space defined in model YAML config. `convergence_callback(study, patience, threshold)` stops when best value hasn't improved.
  - Verify: `pytest tests/test_training.py -k "experiment" -v` — full run with DummyModel on a small dataset, MLflow directory has runs, Optuna study has trials
  - Done when: ExperimentRunner.run() produces per-fold metrics dicts; MLflow runs are logged; Optuna study persists trials

- [x] **T04: Model configs, exports, and integration smoke test** `est:30m`
  - Why: Ensures model configs follow the established pattern and everything is importable; creates the model config template downstream slices will copy.
  - Files: `configs/models/lstm.yaml`, `configs/models/deeponet.yaml`, `configs/models/patchtst.yaml`, `src/offshore_dl/models/__init__.py`, `src/offshore_dl/training/__init__.py`
  - Do: Create model YAML config template with `model.name`, `model.architecture.*`, `model.optuna_search_space.*`. Write placeholder LSTM/DeepONet/PatchTST configs with architecture params and Optuna search space. Update `__init__.py` exports. Run full test suite to confirm nothing broke. Verify DummyModel runs through the complete ExperimentRunner→Trainer→MLflow→Optuna pipeline in one integration test.
  - Verify: `pytest tests/ -v --tb=short` — full suite passes (existing + new tests)
  - Done when: All model configs exist with valid YAML; full test suite passes; `from offshore_dl.training import Trainer, ExperimentRunner` works

## Files Likely Touched

- `src/offshore_dl/models/base.py`
- `src/offshore_dl/models/dummy.py`
- `src/offshore_dl/models/__init__.py`
- `src/offshore_dl/training/trainer.py`
- `src/offshore_dl/training/experiment.py`
- `src/offshore_dl/training/optuna_utils.py`
- `src/offshore_dl/training/__init__.py`
- `configs/models/lstm.yaml`
- `configs/models/deeponet.yaml`
- `configs/models/patchtst.yaml`
- `tests/test_training.py`
