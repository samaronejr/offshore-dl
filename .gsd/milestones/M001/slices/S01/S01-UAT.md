# S01: Scaffold, Configs & Data Pipeline — UAT

## Quick Smoke Test

Run these commands from the project root. All should succeed.

### 1. Package installs
```bash
pip install -e ".[dev]"
```

### 2. All tests pass
```bash
pytest tests/ -v
```
Expected: 65 passed

### 3. Dataset check script
```bash
python -m offshore_dl.data.check
```
Expected: "All 3 datasets OK" with summaries for ThreeW, CDF, Ganymede

### 4. Config loading
```bash
python -c "
from offshore_dl.utils.config import load_merged_config
cfg = load_merged_config('configs/base.yaml', 'configs/data/3w.yaml')
print(f'seed={cfg.seed}, dataset={cfg.data.name}, classes={cfg.data.n_classes}')
"
```
Expected: `seed=42, dataset=3w, classes=10`

### 5. Docker build (if Docker available)
```bash
docker build -f docker/Dockerfile -t offshore-dl .
```
Expected: Image builds successfully

## What to look for

- All 3 datasets produce tensors with no NaN
- ThreeW labels are integers 0-9 (not 101+)
- CDF has 11 sensor columns (not 12 — dropped all-NaN Poly Eff Dev)
- Ganymede multi-well mode has 7 wells
- Configs resolve interpolations correctly (paths match actual data locations)
