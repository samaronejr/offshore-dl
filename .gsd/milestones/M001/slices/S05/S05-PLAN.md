# S05: Time-Dependent DeepONet

**Goal:** DeepONet produces real fold-level results on all 3 tracks, answering whether the neural operator paradigm is competitive for offshore monitoring.
**Demo:** `python -m offshore_dl.run_experiment --model deeponet --dataset ganymede --max-epochs 3` trains and prints fold-level metrics. Results in `results/deeponet/`.

## Must-Haves

- DeepONetModel(BaseModel) handles all 3 tasks via branch/trunk architecture
- Model trains and converges (loss decreases) on all 3 tracks
- Produces fold-level metrics comparable to LSTM baseline
- Registered in MODEL_REGISTRY — `--model deeponet` works via CLI
- All existing tests still pass + new DeepONet tests

## Proof Level

- This slice proves: integration (DeepONet trains through the pipeline on real data)
- Real runtime required: yes — training loop on CPU for verification
- Human/UAT required: no — metrics produced and compared to LSTM mechanically

## Verification

- `pytest tests/test_deeponet.py -v` — DeepONet forward/step/predict for all 3 tasks
- `pytest tests/ -v` — full suite stays green
- `python -m offshore_dl.run_experiment --model deeponet --dataset cdf --max-epochs 3 --no-mlflow` — produces metrics

## Observability / Diagnostics

- Runtime signals: per-epoch train/val loss logged; gradient norms visible if clipping activates
- Inspection surfaces: MLflow logs; JSON results in `results/deeponet/`
- Failure visibility: non-convergence detectable by constant or increasing val_loss across epochs

## Integration Closure

- Upstream surfaces consumed:
  - `src/offshore_dl/models/base.py` — BaseModel ABC
  - `src/offshore_dl/run_experiment.py` — MODEL_REGISTRY, DATASET_REGISTRY, run_and_save
  - `src/offshore_dl/training/` — Trainer, ExperimentRunner
  - `configs/models/deeponet.yaml` — architecture config (created in S03)
- New wiring: DeepONetModel added to MODEL_REGISTRY
- What remains: S06 (PatchTST-FM), S07 (zero-shot FMs), S08 (comparative analysis)

## Tasks

- [x] **T01: DeepONetModel implementation for all 3 tasks** `est:1h30m`
  - Why: Core neural operator architecture adapted for time series — branch network encodes sensor history, trunk encodes query locations, output via inner product. This is the high-risk model.
  - Files: `src/offshore_dl/models/deeponet.py`, `src/offshore_dl/models/__init__.py`, `tests/test_deeponet.py`
  - Do: Implement DeepONetModel(BaseModel) with branch network (MLP over flattened sensor window), trunk network (MLP over query positions), and bilinear output (inner product of branch/trunk embeddings). Classification: query locations are class indices → logits. Forecasting: query locations are horizon timesteps → predictions. Anomaly: query locations are (timestep, variable) pairs → per-element reconstruction. Architecture params from config: branch_hidden, trunk_hidden, rank, activation, dropout. Configure_optimizers with AdamW.
  - Verify: `pytest tests/test_deeponet.py -v` passes for all 3 tasks
  - Done when: DeepONetModel produces correct output shapes and valid losses for all 3 tasks

- [x] **T02: Register DeepONet and run on all 3 tracks** `est:1h`
  - Why: Wire DeepONet into the experiment registry and run on real data to prove convergence and produce metrics for comparative analysis
  - Files: `src/offshore_dl/run_experiment.py`, `scripts/run_deeponet_baseline.py`, `results/deeponet/`
  - Do: Add DeepONetModel to MODEL_REGISTRY. Create `scripts/run_deeponet_baseline.py` mirroring the LSTM baseline script. Run on CDF, Ganymede, 3W with small epochs. Save JSON results. Compare to LSTM baseline.
  - Verify: `python scripts/run_deeponet_baseline.py` completes; result JSONs exist with expected metric keys
  - Done when: `results/deeponet/{cdf,ganymede,3w}.json` contain fold-level metrics; DeepONet converges (loss decreases)

## Files Likely Touched

- `src/offshore_dl/models/deeponet.py`
- `src/offshore_dl/models/__init__.py`
- `src/offshore_dl/run_experiment.py`
- `scripts/run_deeponet_baseline.py`
- `tests/test_deeponet.py`
- `results/deeponet/`
