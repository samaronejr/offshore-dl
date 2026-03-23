---
id: T02
parent: S02
milestone: M002
provides:
  - Run scripts for TimesFM and TiRex zero-shot baselines
  - MODEL_REGISTRY with all 6 models (graceful fallback)
  - DVC infer_timesfm and infer_tirex stages + compare deps
  - Docker image with TimesFM and TiRex dependencies
  - Result JSONs for both FMs on Ganymede and CDF
key_files:
  - scripts/run_timesfm_baseline.py
  - scripts/run_tirex_baseline.py
  - src/offshore_dl/run_experiment.py
  - dvc.yaml
  - pyproject.toml
  - src/offshore_dl/models/timesfm_wrapper.py
key_decisions:
  - "TiRex pip package name is tirex-ts (not tirex) — pyproject.toml uses tirex-ts @ git+https://github.com/NX-AI/tirex"
  - "TimesFM repo ID is google/timesfm-1.0-200m-pytorch (the 2.0-200m variant does not exist on HuggingFace)"
  - "HF_TOKEN required at runtime for TimesFM model download (gated repo)"
patterns_established:
  - "FM run scripts follow identical structure: _zero_shot_evaluate, _aggregate, _make_serializable helpers copied from Chronos template"
  - "summary.json written per model with status/elapsed/aggregate/error fields for observability"
observability_surfaces:
  - "results/{timesfm,tirex}/summary.json — status, elapsed, aggregate, error per track"
  - "results/{timesfm,tirex}/{ganymede,cdf}.json — per-fold and aggregate metrics"
  - "Docker stdout logs per-fold MAE/RMSE with timing"
  - "MODEL_REGISTRY introspection: python -c 'from offshore_dl.run_experiment import MODEL_REGISTRY; print(list(MODEL_REGISTRY.keys()))'"
duration: ~60min
verification_result: passed
completed_at: 2026-03-16
blocker_discovered: false
---

# T02: Run scripts, DVC wiring, MODEL_REGISTRY, Docker rebuild, and GPU execution

**Created FM run scripts, registered all 6 models, wired DVC stages, rebuilt Docker with FM deps, and produced finite result JSONs for TimesFM and TiRex on both Ganymede and CDF tracks**

## What Happened

1. Created `scripts/run_timesfm_baseline.py` and `scripts/run_tirex_baseline.py` following the Chronos script template exactly — same `_zero_shot_evaluate`, `_aggregate`, `_make_serializable` helpers.

2. Added TimesFM and TiRex to `MODEL_REGISTRY` in `run_experiment.py` with try/except import guards. Registry shows 6 models in Docker, 4-6 locally depending on deps.

3. Updated `dvc.yaml` with `infer_timesfm` and `infer_tirex` stages, and added `results/timesfm/` and `results/tirex/` to the `compare` stage deps.

4. Fixed two dependency issues during Docker build:
   - TiRex's pip package name is `tirex-ts` (not `tirex`) — updated pyproject.toml
   - TimesFM repo `google/timesfm-2.0-200m-pytorch` doesn't exist — changed to `google/timesfm-1.0-200m-pytorch`

5. Docker image rebuilt successfully with both FM deps (timesfm-1.3.0, tirex-ts-1.4.0).

6. Ran both FMs on GPU via Docker. Results:
   - TimesFM Ganymede: MAE=0.948, RMSE=1.181
   - TiRex Ganymede: MAE=0.909, RMSE=1.185
   - Both CDF tracks: error_mean ~28-32 (finite)

## Verification

- `ls results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/ganymede.json` — all 6 exist ✓
- TimesFM ganymede.json has finite mae_mean=0.948 ✓
- TiRex ganymede.json has finite mae_mean=0.909 ✓
- CDF results for both models have finite aggregate metrics ✓
- `grep -c 'infer_timesfm\|infer_tirex' dvc.yaml` → 2 ✓
- MODEL_REGISTRY has all 6 keys inside container ✓
- `docker run --rm offshore-dl:train python -c "import timesfm; from tirex import load_model; print('both OK')"` → both OK ✓
- Failure-path: wrappers raise ImportError with 'not installed' when deps missing ✓
- `pytest tests/test_zero_shot.py -v` — 13 passed, 8 skipped ✓

### Slice-level verification status (final task)

- [x] All 6 models have ganymede results
- [x] TimesFM results have finite metrics
- [x] TiRex results have finite metrics
- [x] CDF results exist for both
- [x] Tests pass (locally FMs skip)
- [x] DVC stages defined (2 matches)
- [x] MODEL_REGISTRY has all 6
- [x] Failure-path ImportError diagnostics OK
- [x] Diagnostic summary.json check — structured error state present

## Diagnostics

- Inspect results: `cat results/timesfm/summary.json | python3 -m json.tool`
- Check registry: `docker run --rm offshore-dl:train python -c "from offshore_dl.run_experiment import MODEL_REGISTRY; print(list(MODEL_REGISTRY.keys()))"`
- TiRex CUDA issues: retry with `-e XLSTM_DISABLE_CUDA=1`
- HF_TOKEN required for TimesFM model download (gated)

## Deviations

- **pyproject.toml**: Changed `tirex @` to `tirex-ts @` — TiRex metadata declares package name `tirex-ts`, not `tirex`
- **timesfm_wrapper.py**: Changed repo from `google/timesfm-2.0-200m-pytorch` to `google/timesfm-1.0-200m-pytorch` — the 2.0 variant doesn't exist on HuggingFace
- **HF_TOKEN**: Required `.env` with HF_TOKEN for gated model access — collected via secure_env_collect

## Known Issues

- TimesFM logs many "No frequency provided" warnings — cosmetic, does not affect results
- CDF anomaly results have `_std=0.0` because TemporalSplitCV produces only 1 fold

## Files Created/Modified

- `scripts/run_timesfm_baseline.py` — new: TimesFM zero-shot run script
- `scripts/run_tirex_baseline.py` — new: TiRex zero-shot run script
- `src/offshore_dl/run_experiment.py` — modified: added TimesFM/TiRex to MODEL_REGISTRY with try/except
- `dvc.yaml` — modified: added infer_timesfm, infer_tirex stages + compare deps
- `pyproject.toml` — modified: fixed tirex package name to tirex-ts
- `src/offshore_dl/models/timesfm_wrapper.py` — modified: fixed HF repo ID
- `results/timesfm/ganymede.json` — new: TimesFM Ganymede forecasting results
- `results/timesfm/cdf.json` — new: TimesFM CDF anomaly results
- `results/timesfm/summary.json` — new: TimesFM run summary
- `results/tirex/ganymede.json` — new: TiRex Ganymede forecasting results
- `results/tirex/cdf.json` — new: TiRex CDF anomaly results
- `results/tirex/summary.json` — new: TiRex run summary
- `.env` — new: HF_TOKEN for gated model access
