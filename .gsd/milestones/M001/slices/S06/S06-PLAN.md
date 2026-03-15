# S06: PatchTST-FM (Fine-Tuned Foundation Model)

**Goal:** PatchTST architecture (from HuggingFace transformers) produces fold-level results on all 3 tracks, representing the transformer foundation model paradigm.
**Demo:** `python -m offshore_dl.run_experiment --model patchtst --dataset ganymede --max-epochs 3` trains and prints metrics. Results in `results/patchtst/`.

## Must-Haves

- PatchTSTModel(BaseModel) wraps HF PatchTST for all 3 tasks
- Uses PatchTSTForClassification for 3W, PatchTSTForPrediction for Ganymede/CDF
- Produces fold-level metrics on all 3 tracks
- Registered in MODEL_REGISTRY — `--model patchtst` works
- All existing tests still pass + new PatchTST tests

## Verification

- `pytest tests/test_patchtst.py -v` — PatchTST forward/step/predict for all 3 tasks
- `pytest tests/ -v` — full suite green
- `python -m offshore_dl.run_experiment --model patchtst --dataset cdf --max-epochs 2 --no-mlflow`

## Tasks

- [x] **T01: PatchTSTModel wrapping HuggingFace PatchTST for all 3 tasks** `est:1h30m`
  - Why: Wraps HF's PatchTSTForClassification and PatchTSTForPrediction behind our BaseModel ABC
  - Files: `src/offshore_dl/models/patchtst.py`, `src/offshore_dl/models/__init__.py`, `tests/test_patchtst.py`
  - Do: Build PatchTSTModel(BaseModel) that creates PatchTSTConfig from our kwargs, instantiates the appropriate HF model class per task. Classification: PatchTSTForClassification with loss from HF. Forecasting: PatchTSTForPrediction → select target channel. Anomaly: PatchTSTForPrediction in reconstruction mode. Override forward/training_step/validation_step/predict to bridge HF output format to BaseModel contract. Configure_optimizers with AdamW.
  - Verify: `pytest tests/test_patchtst.py -v` passes for all 3 tasks
  - Done when: PatchTSTModel produces correct shapes and valid losses for classification `(B, 10)`, forecasting `(B, 30)`, and anomaly `(B, 48, 11)`

- [x] **T02: Register PatchTST and run on all 3 tracks** `est:1h`
  - Why: Wire into registry and produce comparative results
  - Files: `src/offshore_dl/run_experiment.py`, `scripts/run_patchtst_baseline.py`, `results/patchtst/`
  - Do: Add PatchTSTModel to MODEL_REGISTRY. Create baseline script. Run on CDF, Ganymede, 3W. Save JSON results.
  - Verify: `python scripts/run_patchtst_baseline.py` completes; result JSONs exist
  - Done when: `results/patchtst/{cdf,ganymede,3w}.json` contain fold-level metrics

## Files Likely Touched

- `src/offshore_dl/models/patchtst.py`
- `src/offshore_dl/models/__init__.py`
- `src/offshore_dl/run_experiment.py`
- `scripts/run_patchtst_baseline.py`
- `tests/test_patchtst.py`
- `results/patchtst/`
