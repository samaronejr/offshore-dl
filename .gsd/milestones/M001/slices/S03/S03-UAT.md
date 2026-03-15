# S03: Training Engine & Experiment Tracking — UAT

## Quick Smoke Test

### 1. All tests pass
```bash
pytest tests/test_training.py -v
```
Expected: 28 passed

### 2. Full suite still green
```bash
pytest tests/ -v
```
Expected: 143 passed

### 3. Imports work
```bash
python -c "from offshore_dl.models import BaseModel, DummyModel, model_summary; from offshore_dl.training import Trainer, ExperimentRunner, run_hpo; print('OK')"
```
Expected: OK

### 4. Model configs valid
```bash
python -c "
from offshore_dl.utils.config import load_merged_config
for name in ['lstm', 'deeponet', 'patchtst']:
    cfg = load_merged_config('configs/base.yaml', f'configs/models/{name}.yaml')
    print(f'{name}: {cfg.model.name}, search_space keys: {list(cfg.model.optuna_search_space.keys())}')
"
```
Expected: Each model config loads with valid search space

## What to look for

- DummyModel produces valid losses for all 3 task types
- Trainer.fit() completes train/val loop with gradient clipping and early stopping
- Checkpoint save/load round-trips correctly (same predictions before/after)
- ExperimentRunner produces per-fold metrics dicts
- MLflow directory populated after test_mlflow_logging test
- Optuna convergence callback stops when improvement plateaus
