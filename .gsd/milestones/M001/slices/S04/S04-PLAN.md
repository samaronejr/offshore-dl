# S04: LSTM Baseline (End-to-End Proof)

**Goal:** LSTM produces real fold-level results on all 3 tracks (3W classification, Ganymede forecasting, CDF anomaly detection), proving the entire pipeline works end-to-end from data to metrics.
**Demo:** `python -m offshore_dl.run_experiment --model lstm --dataset 3w` (and `ganymede`, `cdf`) trains on CPU with small epochs, logs to MLflow, and prints fold-level metrics.

## Must-Haves

- LSTMModel(BaseModel) handles all 3 tasks with appropriate output heads
- 3W classification: F1-macro > 0.10 (beats majority baseline)
- Ganymede forecasting: MAE < 43.0 (beats seasonal naive baseline)
- CDF anomaly detection: produces error distribution metrics (mean, p50, p95, p99)
- `run_experiment.py` CLI entrypoint wires config → dataset → model → ExperimentRunner
- MLflow logs are created for each experiment run
- All existing tests still pass + new LSTM tests

## Proof Level

- This slice proves: integration (full pipeline from config → data → train → eval → metrics)
- Real runtime required: yes — training loop executes on CPU for verification, GPU for production runs
- Human/UAT required: no — metrics beat baselines mechanically

## Verification

- `pytest tests/test_lstm.py -v` — LSTM forward/step/predict for all 3 tasks
- `pytest tests/ -v` — full suite stays green
- `python -m offshore_dl.run_experiment --model lstm --dataset 3w --max-epochs 3` — produces metrics
- `python -m offshore_dl.run_experiment --model lstm --dataset ganymede --max-epochs 3` — produces metrics
- `python -m offshore_dl.run_experiment --model lstm --dataset cdf --max-epochs 3` — produces metrics

## Observability / Diagnostics

- Runtime signals: per-epoch train/val loss logged to stdout and MLflow
- Inspection surfaces: MLflow UI shows experiment runs with nested folds; JSON results written to `results/lstm/`
- Failure visibility: Trainer logs epoch-level losses; ExperimentRunner logs fold-level metrics; CostTracker reports wall time

## Integration Closure

- Upstream surfaces consumed:
  - `src/offshore_dl/models/base.py` — BaseModel ABC
  - `src/offshore_dl/training/experiment.py` — ExperimentRunner
  - `src/offshore_dl/training/trainer.py` — Trainer
  - `src/offshore_dl/data/datasets.py` — ThreeWDataset, CDFDataset, GanymedeDataset
  - `src/offshore_dl/evaluation/cv.py` — StratifiedGroupKFoldCV, ExpandingWindowCV, TemporalSplitCV
  - `src/offshore_dl/evaluation/metrics.py` — MetricRegistry
  - `configs/models/lstm.yaml` — LSTM architecture config
- New wiring introduced: `run_experiment.py` CLI composing all components
- What remains before milestone end-to-end: S05-S07 model implementations, S08 comparative analysis

## Tasks

- [x] **T01: LSTMModel implementation for all 3 tasks** `est:1h`
  - Why: Core LSTM architecture that handles classification (3W), forecasting (Ganymede), and anomaly detection (CDF) through shared encoder with task-specific heads
  - Files: `src/offshore_dl/models/lstm.py`, `src/offshore_dl/models/__init__.py`, `tests/test_lstm.py`
  - Do: Implement LSTMModel(BaseModel) with multi-layer LSTM encoder and 3 output heads — classification (linear → n_classes logits), forecasting (linear → horizon), anomaly (linear → window×n_vars reconstruction). Architecture params from config: hidden_size, num_layers, dropout, bidirectional. Input: `(batch, window, n_vars)`. All 3 tasks share the LSTM backbone; only the output head differs. Include configure_optimizers with AdamW. Write tests covering forward shape, training_step, predict for each task.
  - Verify: `pytest tests/test_lstm.py -v` passes for all 3 tasks
  - Done when: LSTMModel produces correct output shapes and valid losses for classification `(B, 10)`, forecasting `(B, 30)`, and anomaly `(B, 48, 11)` tasks

- [x] **T02: run_experiment CLI entrypoint and end-to-end integration test** `est:1h`
  - Why: Wires config→dataset→CV→model→ExperimentRunner into a single CLI command; proves the full pipeline runs for each track
  - Files: `src/offshore_dl/run_experiment.py`, `src/offshore_dl/__main__.py`, `tests/test_lstm.py`
  - Do: Create `run_experiment.py` that parses `--model`, `--dataset`, `--max-epochs` args, loads merged config, instantiates the right dataset/CV/model, and calls ExperimentRunner.run(). Map dataset names to (DatasetClass, CVStrategy, task, model_kwargs). Write integration test that runs LSTM on tiny synthetic data through the full pipeline. Ensure results dict contains fold_results with metrics and cost.
  - Verify: `python -m offshore_dl.run_experiment --model lstm --dataset 3w --max-epochs 2` completes without error; integration test passes
  - Done when: CLI produces fold-level metrics for all 3 datasets on CPU with small epoch count

- [x] **T03: Run LSTM on real data (3W, Ganymede, CDF) and validate against baselines** `est:1h`
  - Why: Final proof that LSTM beats naive baselines on real offshore data; saves results for downstream comparative analysis
  - Files: `scripts/run_lstm_baseline.py`, `results/lstm/`, `tests/test_lstm.py`
  - Do: Write a script that runs LSTM with small epoch counts (3-5 epochs, CPU) on each track. For 3W: use StratifiedGroupKFoldCV, expect F1 > majority baseline (0.10). For Ganymede: use ExpandingWindowCV, expect MAE < seasonal naive (43). For CDF: use TemporalSplitCV, report error distribution. Save JSON results to `results/lstm/{3w,ganymede,cdf}.json`. Add test that loads results and verifies they exist with expected metric keys.
  - Verify: `python scripts/run_lstm_baseline.py` completes; result JSONs contain expected metrics; at least 3W or Ganymede beats baseline
  - Done when: JSON results in `results/lstm/` prove LSTM produces real metrics on all 3 tracks; at least one track clearly beats the naive baseline

## Files Likely Touched

- `src/offshore_dl/models/lstm.py`
- `src/offshore_dl/models/__init__.py`
- `src/offshore_dl/run_experiment.py`
- `src/offshore_dl/__main__.py`
- `scripts/run_lstm_baseline.py`
- `tests/test_lstm.py`
- `results/lstm/3w.json`
- `results/lstm/ganymede.json`
- `results/lstm/cdf.json`
- `configs/models/lstm.yaml`
