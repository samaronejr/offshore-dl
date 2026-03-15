---
estimated_steps: 7
estimated_files: 5
---

# T02: 3W data transforms, preprocessing, and dataset

**Slice:** S01 — Scaffold, Configs & Data Pipeline
**Milestone:** M001

## Description

Implement pure stateless transform functions, the 3W preprocessing pipeline, and `ThreeWDataset` that loads real 3W parquet data into standardized PyTorch tensors with sliding window segmentation. Establishes the transform pattern used by all datasets.

## Steps

1. Implement transform functions in `src/offshore_dl/data/transforms.py`: `detect_frozen_values(df, window)`, `causal_forward_fill(df, limit_seconds)`, `compute_zscore_stats(df_train)`, `apply_zscore(df, stats)`, `sliding_window_segmentation(df, w, s, label_col)`, `compute_class_weights(labels)`. Each function is stateless: DataFrame/array in → DataFrame/array out.
2. Implement `src/offshore_dl/data/preprocess_3w.py`: `preprocess_3w(config)` reads raw parquets from `data/raw/3w/`, applies detect_frozen_values + causal_forward_fill, saves cleaned instances to `data/processed/3w/`. Logs stats (frozen %, NaN %, class distribution) via Python logging.
3. Implement `ThreeWDataset` in `src/offshore_dl/data/datasets.py`: takes config (or path to processed data + window params), builds index of all instances with metadata (class, well_id, source_type), implements `__getitem__` returning `(tensor[w, n_vars], label: int, metadata: dict)`. Uses lazy loading from parquet with optional in-memory caching.
4. Handle the 3W column set: 27 sensor variables (ABER-CKGL through T-TPT), plus `class`, `state`, `timestamp` columns. Sensor columns become the feature tensor; `class` is the label; `timestamp` and well_id go in metadata.
5. Write `tests/test_transforms.py`: test `detect_frozen_values` (constant → NaN, varying → unchanged), `causal_forward_fill` (gap < limit → filled, gap > limit → NaN), `compute_zscore_stats` + `apply_zscore` (result mean≈0 std≈1), `sliding_window_segmentation` (correct count, labels consistent), `compute_class_weights` (inverse frequency).
6. Write `tests/test_datasets.py` (3W section): load ThreeWDataset with real data, verify `__len__` > 0, verify tensor shape `(w, n_vars)`, verify label is int in 0-9, verify no NaN in output tensors.
7. Run preprocessing on real 3W data and verify end-to-end flow.

## Must-Haves

- [ ] All transform functions are pure and stateless (no side effects, no internal state)
- [ ] `ThreeWDataset.__getitem__` returns `(Tensor[w, n_vars], int, dict)`
- [ ] Preprocessing handles all 10 classes (0-9) from raw parquets
- [ ] `pytest tests/test_transforms.py -v` passes (synthetic data tests)
- [ ] `pytest tests/test_datasets.py -v -k "3w"` passes (real data test)
- [ ] No transform leaks future information (causal_forward_fill is strictly causal)

## Verification

- `pytest tests/test_transforms.py tests/test_datasets.py -v -k "3w or transform" --tb=short`
- `python -c "from offshore_dl.data.datasets import ThreeWDataset; ds = ThreeWDataset('configs/data/3w.yaml'); print(f'len={len(ds)}, shape={ds[0][0].shape}, label={ds[0][1]}')"`

## Inputs

- `src/offshore_dl/data/base.py` — BaseDataset ABC from T01
- `configs/data/3w.yaml` — dataset config from T01
- `data/raw/3w/` — 10 class folders with parquet files (2,228 instances, 27 sensor columns + class/state/timestamp)
- `IMPLEMENTATION_PLAN.md` — Phase 1 Steps 1.3–1.4, 1.6 for transform specs and test requirements

## Expected Output

- `src/offshore_dl/data/transforms.py` — pure transform functions (6+ functions)
- `src/offshore_dl/data/preprocess_3w.py` — 3W preprocessing pipeline
- `src/offshore_dl/data/datasets.py` — ThreeWDataset implementation
- `tests/test_transforms.py` — transform unit tests
- `tests/test_datasets.py` — dataset integration tests (3W section)
- `data/processed/3w/` — preprocessed parquet files (gitignored)
