# S01: Scaffold, Configs & Data Pipeline

**Goal:** Establish the installable package, config system, reproducibility foundation, and all three dataset implementations (3W, CDF, Ganymede) with config-driven DataLoader factory and Docker image.
**Demo:** `pip install -e .` succeeds; loading any of the 3 datasets returns standardized PyTorch tensors; `docker build` produces a working GPU-ready image.

## Must-Haves

- `pip install -e .` installs `offshore_dl` package without errors
- `from offshore_dl.data import ThreeWDataset, CDFDataset, GanymedeDataset` imports work
- All 3 datasets produce `(tensor, label/target, metadata)` tuples from real raw data
- `OmegaConf.load("configs/base.yaml")` produces valid config with all required sections
- `set_global_seed(42)` produces deterministic PyTorch output across calls
- `docker build -f docker/Dockerfile .` succeeds
- All tests in `tests/` pass: transforms, datasets, config, reproducibility

## Proof Level

- This slice proves: integration
- Real runtime required: yes — real raw data must load into real tensors
- Human/UAT required: no

## Verification

- `cd /home/samarone/Documents/final_msc_prh && pip install -e . && python -c "from offshore_dl.data import ThreeWDataset, CDFDataset, GanymedeDataset; print('OK')"`
- `pytest tests/ -v --tb=short` — all tests pass
- `python -c "from offshore_dl.utils.reproducibility import set_global_seed; set_global_seed(42); import torch; print(torch.randn(3));"` — deterministic output
- `docker build -f docker/Dockerfile -t offshore-dl .` — image builds (CPU-only build verification; GPU test deferred to remote)

## Observability / Diagnostics

- Runtime signals: Python `logging` module with structured messages for data loading stages (rows loaded, shape, missing %, time elapsed)
- Inspection surfaces: `python -m offshore_dl.data.check` script that validates all 3 datasets can load and prints summary stats
- Failure visibility: Clear error messages with dataset name, file path, and expected vs actual shape on load failure
- Redaction constraints: none (no secrets in data pipeline)

## Integration Closure

- Upstream surfaces consumed: none (first slice)
- New wiring introduced: `src/offshore_dl/` package with `data`, `utils` submodules; `configs/` YAML hierarchy; `docker/` build files
- What remains before the milestone is truly usable end-to-end: CV splits (S02), training engine (S03), model implementations (S04-S07), reporting (S08)

## Tasks

- [ ] **T01: Package scaffold, config system, and reproducibility module** `est:1h`
  - Why: Every other task and slice depends on the package structure, importable modules, config loading, and deterministic seeds. Nothing can begin without this.
  - Files: `pyproject.toml`, `src/offshore_dl/__init__.py`, `src/offshore_dl/utils/config.py`, `src/offshore_dl/utils/reproducibility.py`, `configs/base.yaml`, `configs/data/3w.yaml`, `configs/data/ganymede.yaml`, `configs/data/cdf.yaml`
  - Do: Create src-layout package structure with all `__init__.py` files. Implement OmegaConf config loader with merge logic (base + data + model overrides). Implement `set_global_seed()` covering random, numpy, torch, CUDA, cuDNN, CUBLAS. Create `BaseDataset` ABC in `src/offshore_dl/data/base.py`. Create all YAML config files with real values (paths, seeds, dataset-specific params like window sizes, column names). Set up pytest with `conftest.py`. Write tests for config loading and seed determinism.
  - Verify: `pip install -e . && python -c "from offshore_dl.utils.config import load_config; cfg = load_config('configs/base.yaml'); print(cfg.seed)"` prints `42`. `pytest tests/test_config.py tests/test_reproducibility.py -v` passes.
  - Done when: Package installs, config loads with merge logic, seed determinism verified by test, BaseDataset ABC importable.

- [ ] **T02: 3W data transforms, preprocessing, and dataset** `est:1.5h`
  - Why: 3W is the largest and most complex dataset (10 classes, 2228 parquet instances, 27+ sensor columns, sliding window segmentation). Establishes the transform pattern all datasets follow.
  - Files: `src/offshore_dl/data/transforms.py`, `src/offshore_dl/data/preprocess_3w.py`, `src/offshore_dl/data/datasets.py`, `tests/test_transforms.py`, `tests/test_datasets.py`
  - Do: Implement pure stateless transforms: `detect_frozen_values`, `causal_forward_fill`, `compute_zscore_stats`, `apply_zscore`, `sliding_window_segmentation`, `compute_class_weights`. Build 3W preprocessing pipeline that reads raw parquets, applies transforms, saves processed parquets. Implement `ThreeWDataset(BaseDataset)` with lazy loading from processed parquets, `__getitem__` returning `(tensor[w, n_vars], label: int, metadata: dict)`. Write transform unit tests with synthetic data (causality checks, frozen detection, window counts). Write dataset tests loading real 3W data (at least one instance per class).
  - Verify: `pytest tests/test_transforms.py tests/test_datasets.py -v -k "3w or transform"` passes. `python -c "from offshore_dl.data.datasets import ThreeWDataset; ds = ThreeWDataset('configs/data/3w.yaml'); print(len(ds), ds[0][0].shape)"` prints valid count and shape.
  - Done when: 3W raw data loads through preprocessing pipeline into ThreeWDataset returning correct tensor shapes; all transform tests pass including causality checks.

- [ ] **T03: CDF data preprocessing and dataset** `est:45m`
  - Why: CDF is the unsupervised anomaly track — different from 3W (no labels, hourly compressor data, reconstruction-error oriented). Small dataset (4.4k rows) needs careful handling.
  - Files: `src/offshore_dl/data/preprocess_cdf.py`, `src/offshore_dl/data/datasets.py` (add CDFDataset), `tests/test_datasets.py` (add CDF tests)
  - Do: Implement CDF-specific preprocessing: drop 100%-missing column (Poly Eff Dev), handle timestamp parsing, sliding window segmentation for reconstruction targets (input window → same window as target for autoencoder-style training, or input → next-step prediction). Implement `CDFDataset(BaseDataset)` with `__getitem__` returning `(input_tensor[w, n_vars], target_tensor[w_or_h, n_vars], metadata: dict)`. No label column — target is the signal itself for reconstruction error. Write tests loading real CDF data, verifying shapes and no NaN leakage.
  - Verify: `pytest tests/test_datasets.py -v -k "cdf"` passes. `python -c "from offshore_dl.data.datasets import CDFDataset; ds = CDFDataset('configs/data/cdf.yaml'); print(len(ds), ds[0][0].shape, ds[0][1].shape)"` prints valid shapes.
  - Done when: CDF data loads through preprocessing into CDFDataset; reconstruction target shapes are correct; dropped column verified absent.

- [ ] **T04: Ganymede data preprocessing and dataset** `est:1h`
  - Why: Ganymede is the forecasting track — multi-well daily gas production. Different preprocessing (EMA features, shutdown detection, rate of change, log transforms) and different output shape (input window → forecast horizon target).
  - Files: `src/offshore_dl/data/preprocess_ganymede.py`, `src/offshore_dl/data/datasets.py` (add GanymedeDataset), `tests/test_transforms.py` (add Ganymede transform tests), `tests/test_datasets.py` (add Ganymede tests)
  - Do: Implement Ganymede transforms: `detect_shutdowns`, `compute_ema_features`, `compute_rate_of_change`, `compute_derived_ratios`, `log_transform`. Build preprocessing pipeline reading cleaned CSV, applying transforms, saving processed parquets per well. Implement `GanymedeDataset(BaseDataset)` with configurable forecast horizon, `__getitem__` returning `(input_tensor[w, n_vars], target_tensor[h], metadata: dict)`. Support both per-well and multi-well modes. Write tests: shutdown detection logic, EMA correctness, dataset shape verification on real data, no temporal leakage (input strictly before target).
  - Verify: `pytest tests/test_transforms.py tests/test_datasets.py -v -k "ganymede or shutdown or ema"` passes. `python -c "from offshore_dl.data.datasets import GanymedeDataset; ds = GanymedeDataset('configs/data/ganymede.yaml'); print(len(ds), ds[0][0].shape, ds[0][1].shape)"` prints valid shapes with horizon matching config.
  - Done when: Ganymede data loads through preprocessing into GanymedeDataset; per-well and multi-well modes both work; forecast horizon matches config; no temporal leakage.

- [ ] **T05: DataLoader factory, Docker image, and integration verification** `est:1h`
  - Why: Closes the slice — proves all 3 datasets work through the DataLoader with batching, proves Docker builds, proves the whole data pipeline is functional end-to-end.
  - Files: `src/offshore_dl/data/dataloaders.py`, `src/offshore_dl/data/check.py`, `docker/Dockerfile`, `docker/docker-compose.yml`, `docker/.env.template`, `tests/test_integration.py`
  - Do: Implement `BalancedBatchSampler` for anomaly detection (ensures class diversity per batch). Implement `create_dataloader()` factory with GPU-optimized defaults (pin_memory, prefetch, persistent_workers). Create `check.py` diagnostic script that loads all 3 datasets and prints summary stats. Write multi-stage Dockerfile (base: nvidia/cuda + Python + PyTorch; train: adds FM deps, copies code). Write docker-compose.yml with train + mlflow services. Write integration test that creates DataLoader for each dataset, iterates one batch, verifies tensor shapes and dtypes.
  - Verify: `pytest tests/test_integration.py -v` passes. `python -m offshore_dl.data.check` prints summary for all 3 datasets. `docker build -f docker/Dockerfile -t offshore-dl .` succeeds.
  - Done when: All 3 datasets iterate through DataLoader producing correct batch shapes; BalancedBatchSampler produces class-diverse batches; Docker image builds; check script runs without errors.

## Files Likely Touched

- `pyproject.toml`
- `src/offshore_dl/__init__.py`
- `src/offshore_dl/data/__init__.py`, `base.py`, `transforms.py`, `datasets.py`, `dataloaders.py`, `check.py`
- `src/offshore_dl/data/preprocess_3w.py`, `preprocess_cdf.py`, `preprocess_ganymede.py`
- `src/offshore_dl/utils/__init__.py`, `config.py`, `reproducibility.py`
- `configs/base.yaml`, `configs/data/3w.yaml`, `configs/data/ganymede.yaml`, `configs/data/cdf.yaml`
- `docker/Dockerfile`, `docker/docker-compose.yml`, `docker/.env.template`
- `tests/conftest.py`, `test_config.py`, `test_reproducibility.py`, `test_transforms.py`, `test_datasets.py`, `test_integration.py`
