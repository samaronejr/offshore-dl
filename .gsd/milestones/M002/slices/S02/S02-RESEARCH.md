# S02: TimesFM & TiRex — Zero-Shot FMs in Docker — Research

**Date:** 2026-03-15
**Scope:** R004 (PARTIAL→PASS), R002 (CDF anomaly for remaining FMs), R003 (Ganymede forecasting for remaining FMs)

## Summary

Both FM wrappers were written against incorrect or preliminary API information and will produce `ImportError` or `NotImplementedError` when run. The TiRex wrapper references a nonexistent package and wrong HF repo; the TimesFM wrapper's `forward()` is a stub that raises `NotImplementedError`. Neither is installed in the Docker image. These are the two tasks that define this slice: fix the wrappers and install the packages in Docker, then run both FMs and collect result JSONs.

**Good news:** The RTX 3090 (compute capability 8.6) satisfies TiRex's ≥8.0 CUDA requirement. `timesfm==1.3.0` installs cleanly in Python 3.11 with pure PyTorch deps — no JAX. TiRex installs from GitHub source. Neither needs a new Docker image from scratch — the existing `offshore-dl:train` base is sufficient with two extra `pip install` calls during the run or in a rebuilt image.

**Recommendation:** Rebuild the Docker image to bake both FMs in at build time (clean, reproducible), then run each FM in a single Docker invocation per track. The run scripts follow the `run_chronos_baseline.py` pattern exactly.

## Recommendation

Two tasks, run sequentially:

1. **Fix wrappers + update Dockerfile** — rewrite `tirex_wrapper.py` with the correct NX-AI API; implement `timesfm_wrapper.py`'s `forward()` method; add `timesfm==1.3.0` and `git+https://github.com/NX-AI/tirex` to `pyproject.toml [fm]` extras and Dockerfile
2. **Run scripts + DVC wiring** — create `scripts/run_timesfm_baseline.py` and `scripts/run_tirex_baseline.py` following Chronos script pattern; add `infer_timesfm` and `infer_tirex` DVC stages; add both models to MODEL_REGISTRY

Build order: fix first (nothing runs until deps are right), run second.

## Implementation Landscape

### Key Files

- `src/offshore_dl/models/timesfm_wrapper.py` — **Must implement `forward()`**. The existing class structure is correct but `forward()` raises `NotImplementedError`. Fix: call `self._load_model()`, convert `x[:, :, 0]` (target channel) to list of numpy arrays, call `self._model.forecast(inputs_list)`, return mean as torch.Tensor of shape `(batch, horizon)`. The `_load_model()` method is already right — checkpoint ref `google/timesfm-2.0-200m-pytorch` and class instantiation match 1.3.0 API, except `version='pytorch'` must be set on `TimesFmCheckpoint`.

- `src/offshore_dl/models/tirex_wrapper.py` — **Must be rewritten entirely**. Wrong import (`tirex_forecasting` → `tirex`), wrong model ID (`servicenow/tirex-35m` → `NX-AI/TiRex`), wrong factory (`TiRexPipeline.from_pretrained` → `load_model`), wrong forecast API (no `from_pretrained` — `load_model("NX-AI/TiRex")` and then `model.forecast(context=tensor, prediction_length=N)` → returns `(quantiles, mean)` where mean is `(batch, horizon)`).

- `pyproject.toml` `[fm]` extras — **Add two entries**: `timesfm>=1.3.0` and `tirex @ git+https://github.com/NX-AI/tirex`

- `docker/Dockerfile` — **Train stage `pip install` line** already installs `.[fm,dev]`; adding timesfm and tirex to `[fm]` extras covers the Dockerfile automatically. Image must be rebuilt after this change.

- `scripts/run_chronos_baseline.py` — **Template to follow**. Create `run_timesfm_baseline.py` and `run_tirex_baseline.py` following identical structure: `run_ganymede()` (forecasting task), `run_cdf()` (anomaly task), `_zero_shot_evaluate()` helper, `main()` writing JSONs to `results/timesfm/` and `results/tirex/`.

- `src/offshore_dl/run_experiment.py` — `MODEL_REGISTRY` currently has no `timesfm` or `tirex` keys. Add both so `--model timesfm` works via CLI. Import from wrappers with graceful fallback.

- `dvc.yaml` — Add `infer_timesfm` and `infer_tirex` stages (deps: wrapper + script; outs: `results/timesfm/` and `results/tirex/`). Update `compare` stage deps to include both new result dirs.

- `tests/test_zero_shot.py` — Existing unavailability tests will auto-skip once FMs are installed. Should add shape tests for TimesFM and TiRex when available — follow the `TestChronosWrapper` pattern.

### Correct APIs (authoritative — verified in container)

**TimesFM 1.3.0:**
```python
import timesfm  # prints "Loaded PyTorch TimesFM..." on Python 3.11
hparams = timesfm.TimesFmHparams(
    backend='gpu',           # 'cpu' or 'gpu'
    per_core_batch_size=32,
    horizon_len=30,          # sets output forecast length
    context_len=512,         # max context accepted
)
checkpoint = timesfm.TimesFmCheckpoint(
    version='pytorch',       # MUST set this for PyTorch path (default is 'jax')
    huggingface_repo_id='google/timesfm-2.0-200m-pytorch',
)
model = timesfm.TimesFm(hparams=hparams, checkpoint=checkpoint)

# forecast() input: list of 1D numpy arrays (one per time series in batch)
import numpy as np
inputs = [arr for arr in x_np]  # x_np shape (batch, window)
mean_forecast, full_forecast = model.forecast(inputs)
# mean_forecast shape: (batch, horizon_len)
# full_forecast shape: (batch, horizon_len, 1 + n_quantiles)
```

**TiRex (NX-AI, GitHub only):**
```python
from tirex import load_model, ForecastModel  # NOT tirex_forecasting.TiRexPipeline
model: ForecastModel = load_model("NX-AI/TiRex")  # NOT servicenow/tirex-35m

# forecast() input: torch.Tensor shape (batch, context_len) — univariate batched
context = x[:, :, 0]  # extract target channel → (batch, window)
quantiles, mean = model.forecast(context=context, prediction_length=horizon)
# mean shape: (batch, prediction_length)
# quantiles shape: (batch, prediction_length, n_quantiles)
```

### Build Order

1. **Fix `tirex_wrapper.py` first** — it's the most broken; wrong import means the whole module errors at import time. Fix import, model ID, factory, and forecast call.
2. **Implement `timesfm_wrapper.py` `forward()`** — simpler; the class skeleton is correct; just need to convert tensors→numpy, call `model.forecast()`, handle list output.
3. **Update `pyproject.toml` `[fm]`** — add both packages.
4. **Rebuild Docker image** — `docker build -t offshore-dl:train -f docker/Dockerfile .` (TiRex clones from GitHub; adds ~2-3 min to build time, ~400MB to image size).
5. **Smoke test in container** — `docker run --rm --gpus all offshore-dl:train python -c "import timesfm; from tirex import load_model; print('both OK')"` before writing run scripts.
6. **Create run scripts** — `run_timesfm_baseline.py` and `run_tirex_baseline.py`.
7. **Update MODEL_REGISTRY** in `run_experiment.py`.
8. **Update `dvc.yaml`** — add two new inference stages and update compare deps.
9. **Run in Docker with GPU** — collect `results/timesfm/{ganymede,cdf}.json` and `results/tirex/{ganymede,cdf}.json`.
10. **Add/update tests** — shape and pipeline tests for both FMs inside container.

### Verification Approach

```bash
# After Dockerfile rebuild:
docker run --rm offshore-dl:train python -c "import timesfm; from tirex import load_model; print('OK')"

# After run scripts execute:
docker run --rm --gpus all -v $(pwd)/data:/app/data:ro -v $(pwd)/results:/app/results \
  offshore-dl:train python scripts/run_timesfm_baseline.py

cat results/timesfm/ganymede.json | python3 -c \
  "import json,sys; r=json.load(sys.stdin); print(r['aggregate'])"
# expect mae_mean, rmse_mean present and finite

cat results/tirex/ganymede.json | python3 -c \
  "import json,sys; r=json.load(sys.stdin); print(r['aggregate'])"
# expect mae_mean present and finite

# 6 models now have results:
ls results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/ganymede.json  # all exist
```

## Constraints

- **TiRex has no PyPI release** — must install via `pip install git+https://github.com/NX-AI/tirex`; this requires network at Docker build time. Docker build caches layer so rebuild is fast after first pull.
- **TiRex CUDA kernels compile at first load** — first `load_model("NX-AI/TiRex")` call compiles sLSTM CUDA extensions (~30-60s); subsequent calls use cached `.so` files. The HF cache volume mount handles model weights; the compiled kernels are ephemeral per container run.
- **TimesFM `version='pytorch'` is required** — default `version='jax'` (as seen in `TimesFmCheckpoint.__init__`) will fail when the checkpoint is a PyTorch `.pt` file; must explicitly pass `version='pytorch'`.
- **Both FMs are univariate-only** — for multivariate batches `(batch, window, n_vars)`, must extract the target channel (index 0, `ALLOC_GAS_VOL_SM3`) before forecasting. For CDF anomaly, forecast each channel independently.
- **TimesFM `forecast()` takes list of numpy arrays, not tensors** — must call `.cpu().numpy()` before building the input list.
- **TiRex `forecast()` context must be 2D** — shape `(batch, context_len)` as a single tensor; it is NOT a list.
- **TiRex CUDA kernel requirement** — RTX 3090 (8.6) satisfies ≥8.0 requirement. If kernel compilation fails at first run, set env var `XLSTM_DISABLE_CUDA=1` to use PyTorch fallback (slower, experimental, may produce NaNs).
- **TimesFM `horizon_len` must match `prediction_length` at instantiation** — the hparams `horizon_len` determines the output length; cannot be overridden per-call in 1.3.0. Must create separate `TimesFm` instances for different horizons, or use the max horizon and truncate.

## Common Pitfalls

- **TiRex import name collision** — PyPI has a `tirex==0.0.2` package (Dimensionality Reduction tool, unrelated). The NX-AI TiRex installs as `tirex` too; if both are installed, the wrong one wins. Ensure only `pip install git+https://github.com/NX-AI/tirex` is used; do not `pip install tirex` from PyPI.
- **TimesFM `forecast()` returns `(mean, full)` not just mean** — `mean, full = model.forecast(inputs)` or must unpack the 2-tuple. Treating the tuple as the predictions causes shape errors downstream.
- **TiRex `forecast()` returns `(quantiles, mean)` not `(mean, quantiles)`** — opposite order from TimesFM. Use `_, mean = model.forecast(...)` or `quantiles, mean = model.forecast(...)`.
- **TimesFM model is 1.1GB in HF cache** — first Docker run without a pre-populated HF cache will download it; mount `~/.cache/huggingface` (already done in `docker_run.sh`) to avoid re-downloading.
- **TiRex compilation noise** — first run prints many CUDA compilation messages; don't mistake these for errors. Look for the actual model output.
- **`max_samples` limit in zero-shot evaluate** — the Chronos baseline script caps at 200 samples for speed. Use the same cap for TimesFM and TiRex for consistency. TimesFM batch inference is GPU-accelerated so 200 samples is fast.

## Open Risks

- **TiRex CUDA kernel compilation may fail** — if xLSTM kernel compilation fails (torch/CUDA version mismatch), the fallback (`XLSTM_DISABLE_CUDA=1`) produces "experimental" results that may be NaN. If this happens, the test criteria requires a finite result — may need to skip TiRex and document as a known limitation.
- **TimesFM memory** — 200M parameter model needs ~800MB GPU memory. RTX 3090 has 24GB so no issue. But if per-core batch size is too large, OOM is possible; default 32 is conservative.
- **GitHub availability during Dockerfile rebuild** — `pip install git+https://github.com/NX-AI/tirex` needs internet; if GitHub is unreachable, build fails. Mitigation: pre-download and cache, or use `--build-arg` with a local tarball if needed.

## Files Created/Modified (expected)

| File | Change |
|---|---|
| `src/offshore_dl/models/tirex_wrapper.py` | Full rewrite — correct import, model ID, API |
| `src/offshore_dl/models/timesfm_wrapper.py` | Implement `forward()` + fix `version='pytorch'` in checkpoint |
| `pyproject.toml` | Add `timesfm>=1.3.0` and `tirex @ git+...` to `[fm]` |
| `docker/Dockerfile` | Rebuild (no code change needed; FM extras cover it) |
| `scripts/run_timesfm_baseline.py` | New — follows `run_chronos_baseline.py` pattern |
| `scripts/run_tirex_baseline.py` | New — follows `run_chronos_baseline.py` pattern |
| `src/offshore_dl/run_experiment.py` | Add `timesfm` and `tirex` to MODEL_REGISTRY |
| `dvc.yaml` | Add `infer_timesfm` and `infer_tirex` stages; update compare deps |
| `tests/test_zero_shot.py` | Add shape tests for TimesFM and TiRex (skipped when unavailable) |

## Forward Intelligence

### What the executor should know
- Container Python is `3.11.0rc1` — this is what auto-selects the PyTorch backend when `import timesfm` is called ("Loaded PyTorch TimesFM, likely because python version is 3.11...")
- `timesfm.TimesFmCheckpoint.version` defaults to `'jax'`; this is a dataclass field, not a property — must pass `version='pytorch'` at construction time
- TiRex `model.forecast()` signature: `forecast(context, prediction_length, resample_strategy=None)` — `resample_strategy` is optional; omit it
- TiRex does NOT have `from_pretrained` — that was Chronos API; use `load_model("NX-AI/TiRex")`
- Both FMs work on univariate context — for CDF anomaly (11 channels), forecast each channel independently and stack; for Ganymede forecasting, use target channel 0 only
- The `_zero_shot_evaluate()` helper in run scripts handles batching; FMs just need their `predict(batch)` to return the right shape

### What's fragile
- TiRex first-load CUDA kernel compilation — if the Docker image has been rebuilt but the host CUDA toolkit path changed, kernel compilation may fail; `nvidia-smi` inside container is the first debug step
- TimesFM `horizon_len` is fixed at instantiation — if the eval loop tries multiple horizons from the same model instance, the output will always be `horizon_len` from hparams regardless of what the prediction_length argument says (1.3.0 doesn't support per-call horizon override in the basic API)

### Sources consulted
- `timesfm==1.3.0` introspection in container — `TimesFmHparams` and `TimesFmCheckpoint` dataclass fields, `TimesFm.forecast` signature
- GitHub NX-AI/tirex README — actual import path (`from tirex import load_model`), model ID (`NX-AI/TiRex`), forecast API (`quantiles, mean = model.forecast(context, prediction_length)`)
- Existing `run_chronos_baseline.py` — zero-shot evaluation pattern to replicate
