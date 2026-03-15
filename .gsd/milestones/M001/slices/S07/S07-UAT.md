# S07: Zero-Shot Foundation Models — UAT

## Quick Smoke Test

```bash
pytest tests/test_zero_shot.py -v         # 11 passed
pytest tests/ -v                           # 198 passed
python -m offshore_dl.run_experiment --help # shows --model chronos
ls results/chronos/                        # cdf.json, ganymede.json
```

## Key metrics
- Ganymede MAE: 0.91 (best of all models, zero training)
- CDF error_mean: 29.7 (competitive with trained models)
