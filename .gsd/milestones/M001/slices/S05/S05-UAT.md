# S05: Time-Dependent DeepONet — UAT

## Quick Smoke Test

### 1. DeepONet tests pass
```bash
pytest tests/test_deeponet.py -v
```
Expected: 15 passed

### 2. Full suite still green
```bash
pytest tests/ -v
```
Expected: 174 passed

### 3. CLI works with deeponet
```bash
python -m offshore_dl.run_experiment --model deeponet --dataset cdf --max-epochs 2 --no-mlflow
```
Expected: Prints fold metrics with error_mean

### 4. Check result files
```bash
ls results/deeponet/
```
Expected: 3w.json, cdf.json, ganymede.json, summary.json

## What to look for

- DeepONet converges (loss decreases across epochs)
- Produces metrics for all 3 tasks via standard pipeline
- 3W: F1-macro ≈ 0.23 (beats LSTM and naive)
- CDF: error_mean ≈ 3328 (better than LSTM 3699)
- Ganymede: MAE ≈ 7.57 (LSTM still better at 2.57 but beats naive 43)
