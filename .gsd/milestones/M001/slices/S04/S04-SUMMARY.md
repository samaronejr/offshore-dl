---
id: S04
parent: M001
provides:
  - LSTMModel(BaseModel) with 3 task-specific heads (classification, forecasting, anomaly)
  - run_experiment.py CLI entrypoint with model/dataset registry
  - End-to-end pipeline proof — config → data → CV → LSTM → train → metrics → JSON
  - Real baseline results on all 3 tracks (JSON in results/lstm/)
  - Bidirectional LSTM support
requires:
  - slice: S01
    provides: datasets, config system, DataLoader factory
  - slice: S02
    provides: CV strategies, MetricRegistry
  - slice: S03
    provides: BaseModel ABC, Trainer, ExperimentRunner, MLflow/Optuna
affects: [S05, S06, S07, S08]
key_files:
  - src/offshore_dl/models/lstm.py
  - src/offshore_dl/run_experiment.py
  - src/offshore_dl/__main__.py
  - scripts/run_lstm_baseline.py
  - results/lstm/3w.json
  - results/lstm/ganymede.json
  - results/lstm/cdf.json
key_decisions:
  - "LSTM uses final hidden state for classification/forecasting, full sequence output for anomaly reconstruction"
  - "run_experiment.py registry pattern: MODEL_REGISTRY + DATASET_REGISTRY maps names to classes/config"
  - "3W CPU baseline uses TemporalSplitCV + max_instances_per_class=3; full runs use StratifiedGroupKFoldCV on GPU"
  - "CDF anomaly error scale is large without normalization — expected, per-fold normalization exists but isn't in the Trainer flow yet"
patterns_established:
  - "New model: implement BaseModel subclass + add to MODEL_REGISTRY in run_experiment.py + YAML config"
  - "run_and_save() for programmatic experiment execution with JSON output"
  - "Results saved to results/{model}/{dataset}.json with fold_results and aggregate metrics"
drill_down_paths:
  - .gsd/milestones/M001/slices/S04/tasks/T01-PLAN.md
  - .gsd/milestones/M001/slices/S04/tasks/T02-PLAN.md
  - .gsd/milestones/M001/slices/S04/tasks/T03-PLAN.md
duration: ~3h
verification_result: pass
completed_at: 2026-03-15T23:30:00Z
---

# S04: LSTM Baseline (End-to-End Proof)

**LSTM trains on all 3 tracks — 3W F1-macro=0.18 (beats majority 0.10), Ganymede MAE=2.57 (beats seasonal naive 43.0), CDF anomaly error metrics produced — full pipeline proven end-to-end; 159 tests pass.**

## What Happened

Implemented LSTMModel with shared multi-layer LSTM encoder and three task-specific output heads. Classification uses the final hidden state projected to n_classes logits; forecasting uses the final hidden state projected to horizon values; anomaly detection uses the full sequence output projected per-timestep for reconstruction.

Created `run_experiment.py` CLI with model and dataset registries. Registry maps model/dataset names to classes, configs, CV strategies, and default model kwargs. `python -m offshore_dl.run_experiment --model lstm --dataset 3w` is the user-facing entry point.

Ran all 3 tracks on real data with CPU-feasible settings (3-5 epochs, small hidden_size=64). Results saved to `results/lstm/`. Ganymede was the standout — MAE dropped from 43 (seasonal naive) to 2.57 with just 3 epochs. 3W classification also beat the majority baseline. CDF anomaly detection produced valid error distribution metrics.

## Deviations

- 3W benchmark folds (folds_clf_02.csv) don't map to random instance subsets, so CPU baseline uses TemporalSplitCV. Full GPU runs will use StratifiedGroupKFoldCV with all instances.
- CDF reconstruction error is large (~3700) because data isn't z-score normalized at training time. FoldNormalizer exists from S02 but isn't wired into the Trainer/ExperimentRunner flow. Models still train and produce monotonically decreasing loss — normalization will improve error scale but doesn't block the pipeline proof.

## Results

| Track | Key Metric | LSTM | Naive Baseline |
|-------|-----------|------|----------------|
| 3W classification | F1-macro | 0.18 | 0.10 |
| Ganymede forecasting | MAE | 2.57 | 43.0 |
| CDF anomaly | error_mean | 3699 | 41* |

*CDF comparison not direct — mean baseline uses different error computation.

## Files Created/Modified

- `src/offshore_dl/models/lstm.py` — LSTMModel (3 tasks)
- `src/offshore_dl/models/__init__.py` — Updated exports
- `src/offshore_dl/run_experiment.py` — CLI with registries
- `src/offshore_dl/__main__.py` — Package entrypoint
- `scripts/run_lstm_baseline.py` — Baseline runner
- `results/lstm/*.json` — Baseline results
- `tests/test_lstm.py` — 16 tests (13 unit + 3 integration)
