---
estimated_steps: 9
estimated_files: 5
---

# T02: Run scripts, DVC wiring, MODEL_REGISTRY, Docker rebuild, and GPU execution

**Slice:** S02 — TimesFM & TiRex — Zero-Shot FMs in Docker
**Milestone:** M002

## Description

With wrappers fixed (T01), this task creates the run scripts, registers both models, wires DVC stages, rebuilds the Docker image with the new FM deps, and runs both FMs on GPU to produce the actual result JSONs. After this, all 6 models have results.

## Steps

1. **Create `scripts/run_timesfm_baseline.py`** following `run_chronos_baseline.py` exactly:
   - Import `TimesFMWrapper` from `offshore_dl.models.timesfm_wrapper`
   - `run_ganymede()`: load `GanymedeDataset("configs/data/ganymede.yaml")`, `ExpandingWindowCV(n_splits=3, min_train_ratio=0.5)`, create `TimesFMWrapper(task="forecasting", n_vars=..., horizon=30, window_size=90)`, loop folds calling `_zero_shot_evaluate(model, dataset, val_idx, "forecasting", max_samples=200)`, aggregate, return dict
   - `run_cdf()`: load `CDFDataset("configs/data/cdf.yaml")`, `TemporalSplitCV(train_ratio=0.8)`, create `TimesFMWrapper(task="anomaly", n_vars=11, window_size=48)`, evaluate with `max_samples=50, batch_size=8`
   - `main()`: create `results/timesfm/`, run both, write JSONs, print summary
   - Copy `_zero_shot_evaluate()`, `_aggregate()`, and `_make_serializable()` helpers from Chronos script (identical logic)

2. **Create `scripts/run_tirex_baseline.py`** same pattern:
   - Import `TiRexWrapper` from `offshore_dl.models.tirex_wrapper`
   - Same `run_ganymede()` and `run_cdf()` structure, using `TiRexWrapper` instead
   - Results written to `results/tirex/`

3. **Add `timesfm` and `tirex` to MODEL_REGISTRY** in `src/offshore_dl/run_experiment.py`:
   - Add try/except imports at the top:
     ```python
     try:
         from offshore_dl.models.timesfm_wrapper import TimesFMWrapper
     except ImportError:
         TimesFMWrapper = None
     try:
         from offshore_dl.models.tirex_wrapper import TiRexWrapper
     except ImportError:
         TiRexWrapper = None
     ```
   - Add to MODEL_REGISTRY dict (only if not None):
     ```python
     if TimesFMWrapper is not None:
         MODEL_REGISTRY["timesfm"] = TimesFMWrapper
     if TiRexWrapper is not None:
         MODEL_REGISTRY["tirex"] = TiRexWrapper
     ```

4. **Update `dvc.yaml`** — add two inference stages after `infer_chronos`:
   ```yaml
   infer_timesfm:
     cmd: python scripts/run_timesfm_baseline.py
     deps:
       - src/offshore_dl/models/timesfm_wrapper.py
     outs:
       - results/timesfm/:
           persist: true

   infer_tirex:
     cmd: python scripts/run_tirex_baseline.py
     deps:
       - src/offshore_dl/models/tirex_wrapper.py
     outs:
       - results/tirex/:
           persist: true
   ```
   Update `compare` stage deps to include:
   ```yaml
       - results/timesfm/
       - results/tirex/
   ```

5. **Rebuild Docker image** — `docker build -t offshore-dl:train -f docker/Dockerfile .`
   - pyproject.toml changes from T01 mean `pip install -e ".[fm,dev]"` will pull `timesfm` and `tirex`
   - TiRex clones from GitHub during build (~2-3 min extra, ~400MB)

6. **Smoke test imports in container**:
   ```bash
   docker run --rm offshore-dl:train python -c "import timesfm; from tirex import load_model; print('both OK')"
   ```

7. **Run TimesFM in Docker** (GPU):
   ```bash
   docker run --rm --gpus all \
     -v $(pwd)/data:/app/data:ro \
     -v $(pwd)/results:/app/results \
     -v ${HF_CACHE_DIR:-$HOME/.cache/huggingface}:/app/.cache/huggingface \
     -e HF_TOKEN=${HF_TOKEN:-} \
     offshore-dl:train python scripts/run_timesfm_baseline.py
   ```
   - First run downloads ~1.1GB model to HF cache
   - Expected: `results/timesfm/ganymede.json` and `results/timesfm/cdf.json` with finite metrics

8. **Run TiRex in Docker** (GPU):
   ```bash
   docker run --rm --gpus all \
     -v $(pwd)/data:/app/data:ro \
     -v $(pwd)/results:/app/results \
     -v ${HF_CACHE_DIR:-$HOME/.cache/huggingface}:/app/.cache/huggingface \
     -e HF_TOKEN=${HF_TOKEN:-} \
     offshore-dl:train python scripts/run_tirex_baseline.py
   ```
   - First run compiles xLSTM CUDA kernels (~30-60s)
   - If CUDA kernel compilation fails: retry with `-e XLSTM_DISABLE_CUDA=1`
   - Expected: `results/tirex/ganymede.json` and `results/tirex/cdf.json` with finite metrics

9. **Verify all 6 models have results**:
   ```bash
   ls results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/ganymede.json
   ```

## Must-Haves

- [ ] `run_timesfm_baseline.py` follows Chronos script pattern (same structure, same helpers)
- [ ] `run_tirex_baseline.py` follows same pattern
- [ ] MODEL_REGISTRY contains all 6 models (with graceful fallback for missing deps)
- [ ] `dvc.yaml` has `infer_timesfm` and `infer_tirex` stages
- [ ] `compare` stage deps include `results/timesfm/` and `results/tirex/`
- [ ] Docker image builds with both FM deps
- [ ] `import timesfm` and `from tirex import load_model` work inside container
- [ ] `results/timesfm/ganymede.json` exists with finite MAE
- [ ] `results/tirex/ganymede.json` exists with finite MAE
- [ ] All 4 result files (2 models × 2 tracks) have finite aggregate metrics

## Verification

```bash
# All 6 models have ganymede results
ls results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/ganymede.json

# TimesFM has finite metrics
python3 -c "
import json
r = json.load(open('results/timesfm/ganymede.json'))
agg = r['aggregate']
print('TimesFM Ganymede:', agg)
assert 'mae_mean' in agg and agg['mae_mean'] == agg['mae_mean'], 'NaN detected'
"

# TiRex has finite metrics
python3 -c "
import json
r = json.load(open('results/tirex/ganymede.json'))
agg = r['aggregate']
print('TiRex Ganymede:', agg)
assert 'mae_mean' in agg and agg['mae_mean'] == agg['mae_mean'], 'NaN detected'
"

# CDF results exist too
python3 -c "import json; print('TimesFM CDF:', json.load(open('results/timesfm/cdf.json'))['aggregate'])"
python3 -c "import json; print('TiRex CDF:', json.load(open('results/tirex/cdf.json'))['aggregate'])"

# DVC stages defined
grep -c 'infer_timesfm\|infer_tirex' dvc.yaml  # expect >= 2

# MODEL_REGISTRY has all 6 (run inside container where deps are available)
docker run --rm offshore-dl:train python -c "
from offshore_dl.run_experiment import MODEL_REGISTRY
assert len(MODEL_REGISTRY) == 6, f'Expected 6, got {len(MODEL_REGISTRY)}: {list(MODEL_REGISTRY.keys())}'
print('MODEL_REGISTRY:', list(MODEL_REGISTRY.keys()))
"
```

## Observability Impact

- **New signals:** Each run script writes `results/{timesfm,tirex}/summary.json` with per-track `status`, `elapsed`, `aggregate`, and `error` fields. Per-fold MAE/RMSE logged to Docker stdout with timing.
- **Inspection:** `cat results/timesfm/summary.json | python3 -m json.tool` shows run status at a glance; same for tirex. Aggregate metrics in `ganymede.json` / `cdf.json`.
- **Failure state:** If a run fails, `summary.json` records `{"status": "error", "error": "<traceback>", "elapsed": N}` for the failed track. The other track may still succeed. TiRex CUDA kernel compilation errors are visible in Docker stdout; fallback env var `XLSTM_DISABLE_CUDA=1`.
- **MODEL_REGISTRY:** `python -c "from offshore_dl.run_experiment import MODEL_REGISTRY; print(list(MODEL_REGISTRY.keys()))"` shows registered models (4 locally, 6 in Docker).

## Inputs

- `src/offshore_dl/models/timesfm_wrapper.py` — fixed wrapper from T01 (correct `forward()` and `_load_model()`)
- `src/offshore_dl/models/tirex_wrapper.py` — fixed wrapper from T01 (correct NX-AI API)
- `pyproject.toml` — updated from T01 with FM deps in `[fm]` extras
- `scripts/run_chronos_baseline.py` — template to follow for run scripts (copy structure, change model class and output dir)
- `src/offshore_dl/run_experiment.py` — add timesfm/tirex to MODEL_REGISTRY
- `dvc.yaml` — add inference stages
- `docker/Dockerfile` — no code changes needed; rebuild picks up pyproject.toml changes
- `scripts/docker_run.sh` — reference for Docker volume mount patterns
- S01 forward intelligence: image tag is `offshore-dl:train`; Python 3.11 venv at `/opt/venv`; data mount is read-only

## Expected Output

- `scripts/run_timesfm_baseline.py` — new run script producing `results/timesfm/{ganymede,cdf}.json`
- `scripts/run_tirex_baseline.py` — new run script producing `results/tirex/{ganymede,cdf}.json`
- `src/offshore_dl/run_experiment.py` — MODEL_REGISTRY with 6 entries
- `dvc.yaml` — 2 new stages + updated compare deps
- `results/timesfm/ganymede.json` — Ganymede forecasting metrics (MAE, RMSE, R², MASE)
- `results/timesfm/cdf.json` — CDF anomaly metrics (error_mean, error_std, error_p95)
- `results/tirex/ganymede.json` — Ganymede forecasting metrics
- `results/tirex/cdf.json` — CDF anomaly metrics
- `results/timesfm/summary.json` — run summary
- `results/tirex/summary.json` — run summary
