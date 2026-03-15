---
estimated_steps: 8
estimated_files: 4
---

# T03: ExperimentRunner with MLflow and Optuna integration

**Slice:** S03 — Training Engine & Experiment Tracking
**Milestone:** M001

## Description

The orchestration layer: wires model + dataset + CV + metrics + Trainer + MLflow + Optuna into a single `run()` call. This is the entry point downstream model slices use. MLflow nested runs (parent=experiment, children=folds). Optuna with MedianPruner and convergence callback.

## Steps

1. Create `src/offshore_dl/training/experiment.py` with `ExperimentRunner` class. Constructor takes `model_class`, `dataset`, `cv_strategy`, `cfg`.
2. Implement `ExperimentRunner.run()`: outer loop over CV folds from `cv_strategy.get_splits()`. Per fold: create DataLoaders from train/val indices (using `create_dataloader`), apply FoldNormalizer if configured, instantiate model, call `Trainer.fit()`, collect predictions on val set via `model.predict()`, compute metrics via `MetricRegistry.compute()`, store per-fold results. Returns aggregated results dict.
3. Implement MLflow integration: `setup_mlflow(cfg)` configures tracking URI. In `run()`: start parent run (experiment name = `cfg.mlflow.experiment_prefix + "/" + model_name + "/" + dataset_name`), per fold start nested child run logging: config params (flat dict), per-epoch train_loss and val_loss as metrics, fold-level metrics, cost tracker results, model summary. Use `mlflow.log_metrics()` for step-level logging.
4. Create `src/offshore_dl/training/optuna_utils.py` with `create_study(cfg, study_name)` → Optuna study with MedianPruner and SQLite storage. `convergence_callback(patience, threshold)` → callback that stops study when best value hasn't improved for `patience` trials by more than `threshold`.
5. Implement `OptunaObjective` class: wraps ExperimentRunner, receives trial, samples hyperparams from search space config, runs experiment, returns primary metric. Reports intermediate values for pruning.
6. Implement `run_hpo(model_class, dataset, cv_strategy, cfg)` top-level function: creates study, optimizes with OptunaObjective, returns best trial and params.
7. Add ExperimentRunner tests: run DummyModel through full pipeline on a tiny synthetic dataset with 2 folds, verify per-fold metrics returned, MLflow directory populated, Optuna study created with trials.
8. Update `src/offshore_dl/training/__init__.py` with exports.

## Must-Haves

- [ ] `ExperimentRunner.run()` produces per-fold metrics dicts for all 3 task types
- [ ] MLflow runs are logged with params, metrics, and cost tracker results
- [ ] Optuna study persists trials to SQLite
- [ ] `convergence_callback` stops study when improvement plateaus
- [ ] `pytest tests/test_training.py -k "experiment" -v` passes

## Verification

- `pytest tests/test_training.py -k "experiment" -v --tb=short` — all experiment tests pass
- After test run: `mlruns/` directory contains experiment directories
- After test run: Optuna SQLite DB exists and contains trials

## Observability Impact

- Signals added: MLflow per-epoch metrics, fold-level metrics, cost tracker, model summary
- How a future agent inspects: `mlflow ui` or `mlflow.search_runs()` programmatically
- Failure state exposed: ExperimentRunner logs fold index, trial number, error message on failure

## Inputs

- `src/offshore_dl/training/trainer.py` — Trainer from T02
- `src/offshore_dl/models/dummy.py` — DummyModel from T01
- `src/offshore_dl/evaluation/cv.py` — CV strategies from S02
- `src/offshore_dl/evaluation/metrics.py` — MetricRegistry from S02
- `src/offshore_dl/data/dataloaders.py` — create_dataloader from S01
- `configs/base.yaml` — mlflow and optuna config sections

## Expected Output

- `src/offshore_dl/training/experiment.py` — ExperimentRunner
- `src/offshore_dl/training/optuna_utils.py` — Optuna utilities
- `tests/test_training.py` — experiment tests added
