---
estimated_steps: 5
estimated_files: 4
---

# T03: CDF data preprocessing and dataset

**Slice:** S01 — Scaffold, Configs & Data Pipeline
**Milestone:** M001

## Description

Implement CDF-specific preprocessing and `CDFDataset` for the unsupervised anomaly discovery track. CDF data is a single compressor's hourly sensor readings (4,367 rows, 12 variables) with no labels — the "target" for training is the signal itself (reconstruction or next-step prediction error).

## Steps

1. Implement `src/offshore_dl/data/preprocess_cdf.py`: read CSV from `data/raw/CogniteDataFusion/`, parse timestamps, drop 100%-missing column ("PH (CBM) 1st Stage Poly Eff Dev"), rename columns to clean short names, save processed parquet to `data/processed/cdf/`. Log stats: date range, rows, columns retained, missing % per column.
2. Implement `CDFDataset` in `src/offshore_dl/data/datasets.py`: takes config, loads processed parquet, creates sliding windows. Two modes configurable via YAML: (a) reconstruction mode — `__getitem__` returns `(input[w, n_vars], target[w, n_vars], metadata)` where input == target (autoencoder); (b) prediction mode — returns `(input[w, n_vars], target[h, n_vars], metadata)` where target is the next h timesteps. No label column. Metadata includes timestamp range and well_id.
3. Handle the small data regime: window stride should be configurable (default stride=1 for maximum overlap to generate more training samples from 4.4k rows). Add config param for train/val temporal split ratio.
4. Write tests in `tests/test_datasets.py` (CDF section): verify dataset length matches expected window count, verify tensor shapes for both reconstruction and prediction modes, verify the dropped column is absent, verify no NaN in output tensors.
5. Run preprocessing on real CDF data and verify end-to-end.

## Must-Haves

- [ ] 100%-missing column (Poly Eff Dev) is dropped during preprocessing
- [ ] `CDFDataset.__getitem__` returns `(Tensor, Tensor, dict)` — no label int
- [ ] Both reconstruction and prediction modes produce correct shapes
- [ ] `pytest tests/test_datasets.py -v -k "cdf"` passes
- [ ] Processed parquet has clean column names and no all-NaN columns

## Verification

- `pytest tests/test_datasets.py -v -k "cdf" --tb=short`
- `python -c "from offshore_dl.data.datasets import CDFDataset; ds = CDFDataset('configs/data/cdf.yaml'); print(f'len={len(ds)}, input={ds[0][0].shape}, target={ds[0][1].shape}')"`

## Inputs

- `src/offshore_dl/data/base.py` — BaseDataset ABC from T01
- `src/offshore_dl/data/transforms.py` — shared transforms (zscore) from T02
- `configs/data/cdf.yaml` — dataset config from T01
- `data/raw/CogniteDataFusion/23-KA-9101_2019-09-01_2020-03-01_1h.csv` — raw CDF data (4,367 rows, 14 columns including timestamp and well_id)

## Expected Output

- `src/offshore_dl/data/preprocess_cdf.py` — CDF preprocessing pipeline
- `src/offshore_dl/data/datasets.py` — CDFDataset added to existing file
- `tests/test_datasets.py` — CDF tests added
- `data/processed/cdf/` — preprocessed parquet (gitignored)
