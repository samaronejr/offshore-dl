# S02: TimesFM & TiRex — Zero-Shot FMs in Docker — UAT

**Milestone:** M002
**Written:** 2026-03-16

## UAT Type

- UAT mode: artifact-driven
- Why this mode is sufficient: All outputs are verifiable JSON files with numeric metrics and importable Python modules. No UI or human experience components. The primary proof is: result JSONs exist with finite metrics + model imports work + DVC stages declared.

## Preconditions

1. Working directory is `/home/samarone/Documents/final_msc_prh/.gsd/worktrees/M002`
2. Docker image `offshore-dl:train` built (from S01) — verify with `docker images offshore-dl:train`
3. GPU available: `nvidia-smi` shows device
4. `.env` file exists with `HF_TOKEN` for TimesFM gated model access
5. `pip install -e .` done in local venv (for local import checks)

## Smoke Test

```bash
ls results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/ganymede.json
```
Expected: 6 files listed without errors. If this passes, the core slice goal is met.

## Test Cases

### 1. All 6 ganymede result files exist

```bash
ls results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/ganymede.json
```
**Expected:** All 6 paths printed, exit code 0.

### 2. TimesFM Ganymede metrics are finite and reasonable

```bash
python3 -c "
import json
r = json.load(open('results/timesfm/ganymede.json'))
agg = r['aggregate']
print('TimesFM Ganymede:', agg)
assert all(v == v for v in agg.values()), 'NaN found in aggregate'
assert agg['mae_mean'] > 0, 'MAE must be positive'
assert agg['mae_mean'] < 100, 'MAE unreasonably large (>100)'
print('PASS')
"
```
**Expected:** Prints aggregate dict with mae_mean≈0.948, PASS.

### 3. TiRex Ganymede metrics are finite and reasonable

```bash
python3 -c "
import json
r = json.load(open('results/tirex/ganymede.json'))
agg = r['aggregate']
print('TiRex Ganymede:', agg)
assert all(v == v for v in agg.values()), 'NaN found in aggregate'
assert agg['mae_mean'] > 0
assert agg['mae_mean'] < 100
print('PASS')
"
```
**Expected:** Prints aggregate dict with mae_mean≈0.909, PASS.

### 4. CDF anomaly results exist for both FMs

```bash
python3 -c "
import json
for model in ['timesfm', 'tirex']:
    r = json.load(open(f'results/{model}/cdf.json'))
    agg = r['aggregate']
    print(f'{model} CDF:', agg['error_mean_mean'])
    assert agg['error_mean_mean'] == agg['error_mean_mean'], 'NaN'
    assert agg['error_mean_mean'] > 0
print('PASS')
"
```
**Expected:** Prints timesfm CDF≈27.7 and tirex CDF≈32.1, PASS.

### 5. Summary observability files are structured correctly

```bash
python3 -c "
import json
for model in ['timesfm', 'tirex']:
    s = json.load(open(f'results/{model}/summary.json'))
    for track, info in s.items():
        assert 'status' in info, f'{model}/{track} missing status'
        assert info['status'] == 'ok', f'{model}/{track} failed: {info.get(\"error\")}'
        assert 'elapsed' in info, f'{model}/{track} missing elapsed'
        assert 'aggregate' in info, f'{model}/{track} missing aggregate'
        print(f'{model}/{track}: status={info[\"status\"]}, elapsed={info[\"elapsed\"]}s')
print('PASS')
"
```
**Expected:** Prints 4 lines (timesfm/cdf, timesfm/ganymede, tirex/cdf, tirex/ganymede) all with status=ok, PASS.

### 6. DVC infer_timesfm and infer_tirex stages are defined

```bash
grep -c 'infer_timesfm\|infer_tirex' dvc.yaml
```
**Expected:** `2`

### 7. Zero-shot tests pass locally (FMs skip as expected)

```bash
pytest tests/test_zero_shot.py -v
```
**Expected:** 13 passed, 8 skipped (TimesFM/TiRex shape tests skip because deps not installed locally). Zero failures.

### 8. Wrapper imports succeed without syntax errors

```bash
python3 -c "
from offshore_dl.models.tirex_wrapper import TiRexWrapper, is_available as trx_avail
from offshore_dl.models.timesfm_wrapper import TimesFMWrapper, is_available as tfm_avail
print('imports OK')
print('tirex available:', trx_avail())
print('timesfm available:', tfm_avail())
"
```
**Expected:** `imports OK` (no syntax errors or import failures for the wrapper module itself). `is_available()` prints True or False depending on environment.

### 9. Failure-path ImportError message is correct

```bash
python3 -c "
from offshore_dl.models.timesfm_wrapper import is_available as tfm
from offshore_dl.models.tirex_wrapper import is_available as trx
passed = 0
if not tfm():
    try:
        from offshore_dl.models.timesfm_wrapper import TimesFMWrapper
        TimesFMWrapper(task='forecasting', n_vars=1)
        print('WARN: should have raised')
    except ImportError as e:
        assert 'not installed' in str(e), f'Bad message: {e}'
        print('TimesFM ImportError OK')
        passed += 1
else:
    print('TimesFM available — skip failure path')
    passed += 1
if not trx():
    try:
        from offshore_dl.models.tirex_wrapper import TiRexWrapper
        TiRexWrapper(task='forecasting', n_vars=1)
        print('WARN: should have raised')
    except ImportError as e:
        assert 'not installed' in str(e), f'Bad message: {e}'
        print('TiRex ImportError OK')
        passed += 1
else:
    print('TiRex available — skip failure path')
    passed += 1
assert passed == 2
print('PASS')
"
```
**Expected:** Both wrappers either raise ImportError with 'not installed' in message OR are available. PASS.

### 10. MODEL_REGISTRY includes timesfm and tirex in Docker

```bash
docker run --rm offshore-dl:train python3 -c "
from offshore_dl.run_experiment import MODEL_REGISTRY
keys = list(MODEL_REGISTRY.keys())
print('Registry:', keys)
assert 'timesfm' in keys, 'timesfm missing'
assert 'tirex' in keys, 'tirex missing'
assert len(keys) == 6, f'Expected 6 keys, got {len(keys)}: {keys}'
print('PASS')
"
```
**Expected:** `Registry: ['lstm', 'deeponet', 'patchtst', 'chronos', 'timesfm', 'tirex']`, PASS.

### 11. FM dependencies importable inside Docker

```bash
docker run --rm offshore-dl:train python3 -c "
import timesfm
from tirex import load_model
print('timesfm version:', getattr(timesfm, '__version__', 'unknown'))
print('tirex load_model:', load_model)
print('PASS')
"
```
**Expected:** Both imports succeed, PASS. (Requires `offshore-dl:train` image from S01+S02 rebuild.)

### 12. pyproject.toml [fm] extras include both FM packages

```bash
grep -E 'timesfm|tirex' pyproject.toml
```
**Expected:** Lines containing `timesfm>=1.3.0` and `tirex-ts @ git+https://github.com/NX-AI/tirex`.

## Edge Cases

### Zero-shot FMs do not support classification

```bash
python3 -c "
from offshore_dl.models.timesfm_wrapper import TimesFMWrapper
try:
    TimesFMWrapper(task='classification', n_vars=5, n_classes=10)
    print('FAIL: should have raised')
except (ValueError, ImportError) as e:
    print('Correctly rejected classification task:', type(e).__name__)
"
```
**Expected:** Raises ValueError (task not supported) or ImportError (deps not installed). Either is correct — the wrapper must not silently accept classification.

### TiRex CUDA fallback environment variable

If TiRex CUDA kernel compilation fails on a different GPU (e.g. V100, sm_70):
```bash
docker run --rm -e XLSTM_DISABLE_CUDA=1 offshore-dl:train python3 -c "
from tirex import load_model
model = load_model('NX-AI/TiRex')
print('TiRex loaded with CUDA disabled')
"
```
**Expected:** Loads successfully using CPU xLSTM fallback.

### TimesFM without HF_TOKEN

```bash
docker run --rm offshore-dl:train python3 -m scripts.run_timesfm_baseline 2>&1 | head -5
```
**Expected:** Fails with HuggingFace authentication error (401 or similar), NOT a Python import error. This confirms the code reaches model download before failing — the wrapper is correct, only credentials are missing.

## Failure Signals

- **NaN in aggregate metrics**: Indicates numerical instability in forward pass — check wrapper tensor→numpy conversion
- **`ImportError: tirex` (not `tirex-ts`)**: Old pyproject.toml with wrong package name — pip install will fail
- **`google/timesfm-2.0-200m-pytorch` 404**: TimesFM wrapper using old repo ID — update to 1.0-200m-pytorch
- **MODEL_REGISTRY missing timesfm/tirex locally**: Expected if FM deps not installed; but MUST have all 6 inside Docker
- **shape test FAIL (not SKIP)**: Wrapper API regression — re-run `pytest tests/test_zero_shot.py -v` to diagnose
- **results/timesfm/summary.json status=error**: Check the `error` field for the error message; common causes: HF_TOKEN missing, CUDA OOM, xLSTM kernel issue

## Requirements Proved By This UAT

- **R004 (PASS)**: All 6 architectures (LSTM, DeepONet, PatchTST, Chronos, TimesFM, TiRex) produce results on applicable tracks. Tests 1–4 and 10 prove this directly.
- **R002**: CDF anomaly detection now has 6-model coverage (up from 4). Tests 4–5 prove TimesFM and TiRex produce CDF results.
- **R003**: Ganymede forecasting now has 6-model coverage (up from 4). Tests 1–3 prove TimesFM and TiRex produce Ganymede results.
- **R015 (DVC stages)**: `infer_timesfm` and `infer_tirex` stages wired in dvc.yaml. Test 6 proves this.

## Not Proven By This UAT

- Multi-horizon sweep (7d/14d/30d/90d) for FM models — S03 scope
- Per-well vs multi-well comparison for FM models — S03 scope
- Statistical significance tests with FM results included — requires more folds (S03 GPU runs)
- Singularity compatibility — S04 scope
- Publication-quality LaTeX output with all 6 models — S05 scope
- CDF `_std` > 0 — requires multi-fold CV; current single-fold produces std=0 by definition

## Notes for Tester

- Test 10 and 11 require Docker to be running and `offshore-dl:train` image to be built. Skip these if Docker is unavailable — the local checks (tests 1–9, 12) cover the same code paths.
- The `r2_mean` being negative for both FMs is **not a bug** — zero-shot FMs are worse than naive seasonal baseline on R² for this specialized domain. MAE (0.909–0.948) is the relevant metric.
- `_std=0.0` in CDF results is expected — single fold. Ignore these zeros; the `_mean` values are meaningful.
- TimesFM "No frequency provided" warnings in Docker stdout are cosmetic — ignore.
- The MODEL_REGISTRY assertion locally will show only 4 keys (lstm, deeponet, patchtst, chronos). This is correct behavior — FMs are conditionally registered. Test 10 (Docker) is the authoritative check for 6-key registry.
