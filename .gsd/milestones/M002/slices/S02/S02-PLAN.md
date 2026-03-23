# S02: TimesFM & TiRex — Zero-Shot FMs in Docker

**Goal:** TimesFM and TiRex produce Ganymede forecasting and CDF anomaly results inside the Docker container; all 6 models have at least one result file.

**Demo:** `ls results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/ganymede.json` — all 6 exist with finite metrics.

## Must-Haves

- `tirex_wrapper.py` rewritten with correct NX-AI API (`from tirex import load_model`, model ID `NX-AI/TiRex`, `model.forecast(context, prediction_length)`)
- `timesfm_wrapper.py` `forward()` implemented (convert tensors→numpy lists, call `model.forecast()`, unpack 2-tuple, return tensor)
- `timesfm_wrapper.py` `_load_model()` sets `version='pytorch'` on `TimesFmCheckpoint`
- `pyproject.toml` `[fm]` extras include `timesfm>=1.3.0` and `tirex @ git+https://github.com/NX-AI/tirex`
- `scripts/run_timesfm_baseline.py` and `scripts/run_tirex_baseline.py` following `run_chronos_baseline.py` pattern
- `MODEL_REGISTRY` in `run_experiment.py` has `timesfm` and `tirex` keys
- `dvc.yaml` has `infer_timesfm` and `infer_tirex` stages; `compare` stage deps include both new result dirs
- `results/timesfm/ganymede.json` and `results/tirex/ganymede.json` exist with finite aggregate metrics
- `results/timesfm/cdf.json` and `results/tirex/cdf.json` exist with finite aggregate metrics
- Tests for TimesFM and TiRex wrapper shapes (skipped when deps unavailable)

## Proof Level

- This slice proves: integration (FMs produce real predictions inside Docker on GPU)
- Real runtime required: yes (GPU Docker container)
- Human/UAT required: no

## Verification

```bash
# All 6 models have ganymede results
ls results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/ganymede.json

# TimesFM results have finite metrics
python3 -c "import json; r=json.load(open('results/timesfm/ganymede.json')); print(r['aggregate']); assert all(v==v for v in r['aggregate'].values())"

# TiRex results have finite metrics
python3 -c "import json; r=json.load(open('results/tirex/ganymede.json')); print(r['aggregate']); assert all(v==v for v in r['aggregate'].values())"

# CDF results exist
python3 -c "import json; r=json.load(open('results/timesfm/cdf.json')); print(r['aggregate'])"
python3 -c "import json; r=json.load(open('results/tirex/cdf.json')); print(r['aggregate'])"

# Tests pass (locally — FMs skip; in Docker — shape tests run)
pytest tests/test_zero_shot.py -v

# DVC stages defined
grep -c 'infer_timesfm\|infer_tirex' dvc.yaml  # expect 2+

# MODEL_REGISTRY has all 6
python3 -c "from offshore_dl.run_experiment import MODEL_REGISTRY; assert 'timesfm' in MODEL_REGISTRY and 'tirex' in MODEL_REGISTRY; print(list(MODEL_REGISTRY.keys()))"

# Failure-path: wrappers raise ImportError with install instructions when deps missing
python3 -c "
from offshore_dl.models.timesfm_wrapper import is_available as tfm
from offshore_dl.models.tirex_wrapper import is_available as trx
if not tfm():
    try:
        from offshore_dl.models.timesfm_wrapper import TimesFMWrapper
        TimesFMWrapper(task='forecasting', n_vars=1)
    except ImportError as e:
        assert 'not installed' in str(e), f'Bad error: {e}'
        print('TimesFM ImportError OK')
if not trx():
    try:
        from offshore_dl.models.tirex_wrapper import TiRexWrapper
        TiRexWrapper(task='forecasting', n_vars=1)
    except ImportError as e:
        assert 'not installed' in str(e), f'Bad error: {e}'
        print('TiRex ImportError OK')
print('Failure-path diagnostics OK')
"

# Diagnostic: result JSONs contain structured error state when runs fail
python3 -c "
import json, sys
for model in ['timesfm', 'tirex']:
    path = f'results/{model}/summary.json'
    try:
        s = json.load(open(path))
        for track, info in s.items():
            assert 'status' in info, f'{model}/{track} missing status field'
            if info['status'] == 'error':
                assert 'error' in info, f'{model}/{track} error without message'
                print(f'WARN: {model}/{track} failed: {info[\"error\"]}')
            else:
                print(f'OK: {model}/{track} status={info[\"status\"]} elapsed={info.get(\"elapsed\",\"?\")}s')
    except FileNotFoundError:
        print(f'SKIP: {path} not found (run not executed yet)')
print('Diagnostic check OK')
"
```

## Observability / Diagnostics

- Runtime signals: run script logs per-fold MAE/RMSE with timing; JSON results in `results/{timesfm,tirex}/`
- Inspection surfaces: `cat results/timesfm/ganymede.json | python3 -c "import json,sys; print(json.load(sys.stdin)['aggregate'])"` — same for tirex
- Failure visibility: TiRex CUDA kernel compilation errors in Docker stdout; set `XLSTM_DISABLE_CUDA=1` as fallback
- Redaction constraints: HF_TOKEN passed at runtime (D#31), never in image

## Integration Closure

- Upstream surfaces consumed: `docker/Dockerfile` and `scripts/docker_run.sh` from S01; `run_chronos_baseline.py` as template; existing `BaseModel` interface
- New wiring introduced: `timesfm` and `tirex` in MODEL_REGISTRY; two DVC stages; `compare` stage deps updated
- What remains: S03 (full-scale runs), S05 (publication output refresh using these results)

## Tasks

- [x] **T01: Fix TimesFM and TiRex wrappers + update deps and tests** `est:45m`
  - Why: Both wrappers are broken — TiRex has wrong imports/API, TimesFM `forward()` is a stub. Nothing else can proceed until these produce real predictions.
  - Files: `src/offshore_dl/models/tirex_wrapper.py`, `src/offshore_dl/models/timesfm_wrapper.py`, `pyproject.toml`, `tests/test_zero_shot.py`
  - Do: (1) Rewrite `tirex_wrapper.py` — import `from tirex import load_model`, model ID `NX-AI/TiRex`, `model.forecast(context=tensor, prediction_length=N)` returning `(quantiles, mean)`; (2) Implement `timesfm_wrapper.py` `forward()` — convert `x[:,:,0]` to list of numpy arrays, call `model.forecast(inputs)`, unpack `(mean, full)` tuple, return mean as tensor; fix `_load_model()` to pass `version='pytorch'` on `TimesFmCheckpoint`; (3) Add `timesfm>=1.3.0` and `tirex @ git+https://github.com/NX-AI/tirex` to pyproject.toml `[fm]` extras; (4) Add shape tests for both wrappers in `test_zero_shot.py` (skipped when unavailable)
  - Verify: `pytest tests/test_zero_shot.py -v` — all existing tests pass, new shape tests skip (deps not installed locally); `python -c "from offshore_dl.models.tirex_wrapper import TiRexWrapper; from offshore_dl.models.timesfm_wrapper import TimesFMWrapper; print('imports OK')"` — no syntax errors
  - Done when: Both wrappers have complete `forward()` implementations with correct APIs; pyproject.toml has both FM deps; tests pass locally (with skips for unavailable FMs)

- [x] **T02: Run scripts, DVC wiring, MODEL_REGISTRY, Docker rebuild, and GPU execution** `est:1h`
  - Why: Wrappers are fixed but no run scripts exist, models aren't registered, DVC doesn't know about them, and Docker image doesn't have the deps. This task wires everything up and collects the actual result JSONs.
  - Files: `scripts/run_timesfm_baseline.py`, `scripts/run_tirex_baseline.py`, `src/offshore_dl/run_experiment.py`, `dvc.yaml`
  - Do: (1) Create `run_timesfm_baseline.py` following `run_chronos_baseline.py` pattern — `run_ganymede()` and `run_cdf()` using `TimesFMWrapper`, batch conversion to numpy lists, `max_samples=200`; (2) Create `run_tirex_baseline.py` same pattern using `TiRexWrapper`, context as 2D tensor; (3) Add `timesfm` and `tirex` to MODEL_REGISTRY in `run_experiment.py` with graceful import fallback; (4) Add `infer_timesfm` and `infer_tirex` DVC stages; add `results/timesfm/` and `results/tirex/` to `compare` stage deps; (5) Rebuild Docker image: `docker build -t offshore-dl:train -f docker/Dockerfile .`; (6) Smoke test imports in container; (7) Run both FMs via Docker on GPU to collect `results/{timesfm,tirex}/{ganymede,cdf}.json`
  - Verify: `ls results/{timesfm,tirex}/{ganymede,cdf}.json` — all 4 files exist; `python3 -c "import json; r=json.load(open('results/timesfm/ganymede.json')); assert all(v==v for v in r['aggregate'].values()); print('TimesFM OK:', r['aggregate'])"` — finite metrics; same for TiRex
  - Done when: All 6 models have result JSONs with finite metrics; Docker image contains both FM deps; DVC stages defined; MODEL_REGISTRY has all 6 entries

## Files Likely Touched

- `src/offshore_dl/models/tirex_wrapper.py`
- `src/offshore_dl/models/timesfm_wrapper.py`
- `pyproject.toml`
- `tests/test_zero_shot.py`
- `scripts/run_timesfm_baseline.py`
- `scripts/run_tirex_baseline.py`
- `src/offshore_dl/run_experiment.py`
- `dvc.yaml`
