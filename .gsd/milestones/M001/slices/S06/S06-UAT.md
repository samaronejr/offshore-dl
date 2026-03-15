# S06: PatchTST-FM — UAT

## Quick Smoke Test

### 1. Tests pass
```bash
pytest tests/test_patchtst.py -v
```
Expected: 13 passed

### 2. Full suite
```bash
pytest tests/ -v
```
Expected: 187 passed

### 3. CLI
```bash
python -m offshore_dl.run_experiment --model patchtst --dataset cdf --max-epochs 2 --no-mlflow
```
Expected: Prints anomaly error metrics

### 4. Results
```bash
ls results/patchtst/
```
Expected: 3w.json, cdf.json, ganymede.json
