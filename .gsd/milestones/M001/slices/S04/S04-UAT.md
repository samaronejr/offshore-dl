# S04: LSTM Baseline — UAT

## Quick Smoke Test

### 1. LSTM tests pass
```bash
pytest tests/test_lstm.py -v
```
Expected: 16 passed

### 2. Full suite still green
```bash
pytest tests/ -v
```
Expected: 159 passed

### 3. CLI help works
```bash
python -m offshore_dl.run_experiment --help
```
Expected: Shows --model, --dataset, --max-epochs options

### 4. CLI runs on CDF (fastest)
```bash
python -m offshore_dl.run_experiment --model lstm --dataset cdf --max-epochs 2 --no-mlflow
```
Expected: Prints fold metrics with error_mean, error_p95, etc.

### 5. Check result files
```bash
ls results/lstm/
```
Expected: 3w.json, cdf.json, ganymede.json, summary.json

### 6. Verify baseline results
```bash
python -c "
import json
for name in ['3w', 'ganymede', 'cdf']:
    with open(f'results/lstm/{name}.json') as f:
        r = json.load(f)
    agg = r['aggregate']
    print(f'{name}: {[(k,round(v,4)) for k,v in agg.items() if \"_mean\" in k]}')
"
```
Expected:
- 3w: f1_macro_mean ≈ 0.18
- ganymede: mae_mean ≈ 2.57
- cdf: error_mean_mean ≈ 3699

## What to look for

- LSTM produces different output per task (logits/values/reconstruction)
- Pipeline end-to-end: config → dataset → CV → model → train → eval → JSON
- Ganymede MAE dramatically better than seasonal naive (43 → 2.57)
- 3W F1-macro beats majority baseline (0.10 → 0.18)
