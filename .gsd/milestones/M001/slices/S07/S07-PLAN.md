# S07: Zero-Shot Foundation Models

**Goal:** Zero-shot FMs produce forecasting and anomaly detection results without training. Chronos runs locally; TimesFM and TiRex have complete wrappers ready for Docker/GPU execution.
**Demo:** `python -m offshore_dl.run_experiment --model chronos --dataset ganymede --no-mlflow` produces forecast metrics. Results in `results/chronos/`.

## Must-Haves

- ChronosWrapper(BaseModel) for zero-shot forecasting and anomaly detection
- TimesFMWrapper and TiRexWrapper with full interface but graceful ImportError handling
- Chronos produces fold-level metrics on Ganymede and CDF (not 3W — FMs don't do classification)
- All wrappers follow BaseModel contract with training_step as no-op
- All existing tests pass + new FM tests

## Verification

- `pytest tests/test_zero_shot.py -v` — FM wrapper tests
- `pytest tests/ -v` — full suite green
- `python -m offshore_dl.run_experiment --model chronos --dataset ganymede --max-epochs 1 --no-mlflow`

## Tasks

- [x] **T01: Chronos, TimesFM, and TiRex wrappers** `est:1h30m`
  - Why: Wraps 3 zero-shot FMs behind BaseModel. Chronos works now; TimesFM/TiRex ready for GPU environments.
  - Files: `src/offshore_dl/models/chronos_wrapper.py`, `src/offshore_dl/models/timesfm_wrapper.py`, `src/offshore_dl/models/tirex_wrapper.py`, `src/offshore_dl/models/__init__.py`, `tests/test_zero_shot.py`
  - Do: ChronosWrapper: loads ChronosPipeline, predict() returns median of probabilistic samples, training_step logs warning (zero-shot). TimesFMWrapper/TiRexWrapper: same interface but raise ImportError with clear message if deps missing. All support forecasting and anomaly (via prediction error). Write tests with Chronos on tiny synthetic data.
  - Verify: `pytest tests/test_zero_shot.py -v`
  - Done when: ChronosWrapper produces valid forecasts; TimesFM/TiRex wrappers importable with clear error messages

- [x] **T02: Register FMs, run Chronos on real data** `est:1h`
  - Why: Wire into registry and produce comparative results
  - Files: `src/offshore_dl/run_experiment.py`, `scripts/run_chronos_baseline.py`, `results/chronos/`
  - Do: Register chronos (and timesfm/tirex with availability guards). Run Chronos on Ganymede and CDF. Save results. Compare to trained models.
  - Verify: `python scripts/run_chronos_baseline.py`; result JSONs exist
  - Done when: `results/chronos/{ganymede,cdf}.json` with fold-level metrics

## Files Likely Touched

- `src/offshore_dl/models/chronos_wrapper.py`
- `src/offshore_dl/models/timesfm_wrapper.py`
- `src/offshore_dl/models/tirex_wrapper.py`
- `src/offshore_dl/models/__init__.py`
- `src/offshore_dl/run_experiment.py`
- `scripts/run_chronos_baseline.py`
- `tests/test_zero_shot.py`
- `results/chronos/`
