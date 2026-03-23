---
estimated_steps: 8
estimated_files: 4
---

# T01: Fix TimesFM and TiRex wrappers + update deps and tests

**Slice:** S02 — TimesFM & TiRex — Zero-Shot FMs in Docker
**Milestone:** M002

## Description

Both FM wrappers are broken. TiRex uses the wrong package (`tirex_forecasting`), wrong model ID (`servicenow/tirex-35m`), and wrong API (`TiRexPipeline.from_pretrained`). TimesFM's `forward()` raises `NotImplementedError` and `_load_model()` doesn't set `version='pytorch'` on the checkpoint. This task rewrites both wrappers with the correct APIs, adds the packages to pyproject.toml, and adds shape tests.

## Steps

1. **Rewrite `tirex_wrapper.py`** with correct NX-AI API:
   - Change import from `from tirex_forecasting import TiRexPipeline` to `from tirex import load_model`
   - Rename `_pipeline` → `_model` throughout for clarity
   - Rename `_load_pipeline()` → `_load_model()` — call `load_model("NX-AI/TiRex")` instead of `TiRexPipeline.from_pretrained("servicenow/tirex-35m")`
   - Fix error message to say `pip install git+https://github.com/NX-AI/tirex`
   - Implement `forward()`:
     - For forecasting: extract target channel `context = x[:, :, self.target_channel]` → shape `(batch, window)`, call `quantiles, mean = self._model.forecast(context=context, prediction_length=self.horizon)`, return `mean` as tensor shape `(batch, horizon)`
     - For anomaly: loop over `self.n_vars` channels, forecast each independently, stack → `(batch, window, n_vars)` (same pattern as `chronos_wrapper.py`)
   - Add `self.target_channel = kwargs.get("target_channel", 0)` in `__init__`

2. **Implement `timesfm_wrapper.py` `forward()`** and fix `_load_model()`:
   - In `_load_model()`: add `version='pytorch'` to `TimesFmCheckpoint` constructor — this is **required** (default is `'jax'` which fails with PyTorch checkpoints)
   - Also add `backend='gpu'` to `TimesFmHparams` if CUDA is available, else `'cpu'`
   - Implement `forward()`:
     - For forecasting: extract target channel `x[:, :, self.target_channel]` → numpy via `.detach().cpu().numpy()`, build list of 1D arrays `[arr for arr in x_np]`, call `mean_forecast, full_forecast = self._model.forecast(inputs)`, return `torch.tensor(mean_forecast, dtype=torch.float32)` shape `(batch, horizon)`
     - For anomaly: loop over channels (same as Chronos pattern), forecast each, stack → `(batch, window, n_vars)`. Note: `horizon_len` is fixed at model instantiation, so for anomaly, instantiate with `horizon_len=window_size`
   - Add `self.target_channel = kwargs.get("target_channel", 0)` in `__init__`

3. **Update `pyproject.toml`** — add to `[fm]` extras:
   - `"timesfm>=1.3.0",`
   - `"tirex @ git+https://github.com/NX-AI/tirex",`

4. **Add shape tests in `tests/test_zero_shot.py`**:
   - `TestTimesFMWrapper` class (following `TestChronosWrapper` pattern):
     - `test_classification_raises` — ValueError for classification task
     - `test_forecasting_forward_shape` — skip if not `is_available()`, create model, assert output shape `(batch, horizon)`
     - `test_anomaly_forward_shape` — skip if not available, assert `(batch, window, n_vars)`
     - `test_training_step_warns` — warns "zero-shot"
     - `test_configure_optimizers` — returns SGD
   - `TestTiRexWrapper` class (same pattern):
     - Same 5 tests adapted for TiRex

## Must-Haves

- [ ] TiRex import is `from tirex import load_model` (NOT `tirex_forecasting`)
- [ ] TiRex model ID is `"NX-AI/TiRex"` (NOT `servicenow/tirex-35m`)
- [ ] TiRex uses `load_model()` (NOT `from_pretrained`)
- [ ] TiRex `forecast()` unpacks as `quantiles, mean = model.forecast(context=..., prediction_length=...)` (order matters)
- [ ] TimesFM `forward()` converts tensors to list of numpy arrays before calling `model.forecast()`
- [ ] TimesFM `_load_model()` passes `version='pytorch'` on `TimesFmCheckpoint`
- [ ] TimesFM `forecast()` unpacks as `mean_forecast, full_forecast = model.forecast(inputs)` (opposite order from TiRex)
- [ ] pyproject.toml `[fm]` extras include both packages
- [ ] All existing tests in `test_zero_shot.py` still pass
- [ ] New shape tests skip when deps not installed locally

## Verification

```bash
# No syntax errors in wrappers
python -c "from offshore_dl.models.tirex_wrapper import TiRexWrapper; from offshore_dl.models.timesfm_wrapper import TimesFMWrapper; print('imports OK')"

# All tests pass (new shape tests skip locally since deps aren't installed)
pytest tests/test_zero_shot.py -v

# pyproject.toml has both FM deps
grep -E 'timesfm|tirex' pyproject.toml

# Wrappers have no NotImplementedError in forward()
! grep -n 'NotImplementedError' src/offshore_dl/models/timesfm_wrapper.py
! grep -n 'NotImplementedError' src/offshore_dl/models/tirex_wrapper.py
```

## Observability Impact

- **Signals changed:** Both wrappers now log model load events via `logger.info()` (module-level loggers `offshore_dl.models.tirex_wrapper` and `offshore_dl.models.timesfm_wrapper`). These appear in Docker stdout during inference runs.
- **Inspection:** `python -c "from offshore_dl.models.tirex_wrapper import is_available; print(is_available())"` — quick check if TiRex is importable in current env. Same for `timesfm_wrapper`.
- **Failure state:** If `tirex` or `timesfm` package is missing, constructing the wrapper raises `ImportError` with install instructions. If `forward()` gets an unsupported task string, it raises `ValueError`. Both are caught by existing test harness.
- **Diagnostics for future agents:** Run `pytest tests/test_zero_shot.py -v` — shape tests skip with reason when deps are unavailable; `PASSED` when deps are installed (Docker). No `NotImplementedError` should remain in either wrapper.

## Inputs

- `src/offshore_dl/models/tirex_wrapper.py` — broken wrapper to rewrite (wrong import `tirex_forecasting`, wrong model ID, wrong API)
- `src/offshore_dl/models/timesfm_wrapper.py` — stub wrapper with `NotImplementedError` in `forward()` and missing `version='pytorch'`
- `src/offshore_dl/models/chronos_wrapper.py` — reference implementation showing correct patterns for forecasting/anomaly forward()
- `tests/test_zero_shot.py` — existing tests to extend (has `TestChronosWrapper` as template pattern)
- `pyproject.toml` — needs FM deps added to `[fm]` extras
- S02-RESEARCH "Correct APIs" section documents the verified API signatures:
  - TimesFM: `timesfm.TimesFmHparams(backend=, per_core_batch_size=, horizon_len=, context_len=)`, `TimesFmCheckpoint(version='pytorch', huggingface_repo_id=)`, `model.forecast(inputs_list) → (mean, full)`
  - TiRex: `from tirex import load_model`, `load_model("NX-AI/TiRex")`, `model.forecast(context=tensor, prediction_length=N) → (quantiles, mean)`

## Expected Output

- `src/offshore_dl/models/tirex_wrapper.py` — fully rewritten with correct NX-AI API; `forward()` implements forecasting and anomaly tasks
- `src/offshore_dl/models/timesfm_wrapper.py` — `forward()` implemented; `_load_model()` fixed with `version='pytorch'`
- `pyproject.toml` — `[fm]` extras has `timesfm>=1.3.0` and `tirex @ git+...`
- `tests/test_zero_shot.py` — `TestTimesFMWrapper` and `TestTiRexWrapper` classes added with shape tests (skip when unavailable)
