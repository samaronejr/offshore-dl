---
estimated_steps: 8
estimated_files: 11
---

# T01: Package scaffold, config system, and reproducibility module

**Slice:** S01 — Scaffold, Configs & Data Pipeline
**Milestone:** M001

## Description

Create the installable Python package structure (`src/offshore_dl/`), hierarchical YAML config system via OmegaConf, deterministic seed module, and `BaseDataset` ABC. This is the foundation every other task and slice depends on.

## Steps

1. Create `pyproject.toml` with src-layout, package metadata, dependencies (torch, numpy, pandas, pyarrow, scikit-learn, omegaconf, mlflow, optuna, pytest, matplotlib, seaborn, properscoring). Use `[project.optional-dependencies]` for FM-specific deps.
2. Create directory structure: `src/offshore_dl/{__init__,data/{__init__,base},utils/{__init__,config,reproducibility},models/{__init__},training/{__init__},evaluation/{__init__}}`.
3. Implement `src/offshore_dl/utils/reproducibility.py`: `set_global_seed(seed)` locking random, numpy, torch, CUDA, cuDNN deterministic, CUBLAS workspace config.
4. Implement `src/offshore_dl/utils/config.py`: `load_config(base_path, overrides=None)` using OmegaConf to load and merge YAML files. Support CLI overrides via OmegaConf.from_dotlist.
5. Create `configs/base.yaml` with all sections: seed, device, paths (raw_data, processed_data, splits), mlflow (tracking_uri, experiment_prefix), optuna (storage, n_trials, convergence params).
6. Create `configs/data/3w.yaml`, `configs/data/ganymede.yaml`, `configs/data/cdf.yaml` with dataset-specific parameters (column names, window sizes, forecast horizons, file paths).
7. Implement `src/offshore_dl/data/base.py`: `BaseDataset(ABC, torch.utils.data.Dataset)` with abstract `__getitem__`, `__len__`, and concrete `get_metadata()` method.
8. Write tests: `tests/conftest.py` (shared fixtures), `tests/test_config.py` (load, merge, override), `tests/test_reproducibility.py` (seed determinism across calls). Run `pip install -e .` and verify all tests pass.

## Must-Haves

- [ ] `pip install -e .` succeeds without errors
- [ ] `from offshore_dl.utils.config import load_config` works
- [ ] `from offshore_dl.utils.reproducibility import set_global_seed` works
- [ ] `from offshore_dl.data.base import BaseDataset` works
- [ ] `load_config("configs/base.yaml")` returns config with `seed=42`
- [ ] Two calls to `set_global_seed(42); torch.randn(5)` produce identical tensors
- [ ] `pytest tests/test_config.py tests/test_reproducibility.py -v` passes

## Verification

- `pip install -e . && python -c "from offshore_dl.utils.config import load_config; cfg = load_config('configs/base.yaml'); assert cfg.seed == 42; print('config OK')"`
- `pytest tests/test_config.py tests/test_reproducibility.py -v --tb=short`

## Inputs

- `IMPLEMENTATION_PLAN.md` — Phase 0 (Steps 0.1–0.3) specifies exact structure, dependencies, config schema, and seed implementation
- `data/raw/` — exists, confirms path conventions

## Expected Output

- `pyproject.toml` — installable package definition
- `src/offshore_dl/` — package with data, utils, models, training, evaluation submodules
- `configs/base.yaml`, `configs/data/*.yaml` — hierarchical YAML configs
- `tests/conftest.py`, `tests/test_config.py`, `tests/test_reproducibility.py` — passing tests
