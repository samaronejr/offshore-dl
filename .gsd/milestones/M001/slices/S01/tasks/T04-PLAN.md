---
estimated_steps: 7
estimated_files: 5
---

# T04: Ganymede data preprocessing and dataset

**Slice:** S01 — Scaffold, Configs & Data Pipeline
**Milestone:** M001

## Description

Implement Ganymede-specific transforms, preprocessing pipeline, and `GanymedeDataset` for the gas production forecasting track. 7 wells, ~49k daily rows (1995–2016), multi-horizon forecasting with per-well and multi-well modes.

## Steps

1. Implement Ganymede-specific transforms in `src/offshore_dl/data/transforms.py` (append to existing): `detect_shutdowns(df, zero_days_threshold)`, `compute_ema_features(df, windows)`, `compute_rate_of_change(df, cols)`, `compute_derived_ratios(df)`, `log_transform(df, cols, eps)`.
2. Implement `src/offshore_dl/data/preprocess_ganymede.py`: read cleaned CSV from `data/raw/NSTA_datasets/cleaned/`, parse DAYTIME as datetime index, handle per-well processing (each well gets its own time series), apply transforms: detect_shutdowns → compute_ema_features → compute_rate_of_change → compute_derived_ratios → log_transform(gas_rate). Save per-well parquets to `data/processed/ganymede/`. Handle 100%-missing columns (ALLOC_H2O_VOL_M3, ALLOC_OIL_VOL_SM3, WATER_CUT, and their unit variants) — drop them.
3. Implement `GanymedeDataset` in `src/offshore_dl/data/datasets.py`: configurable forecast horizon (7, 14, 30, 90 days), input window size, target column (ALLOC_GAS_VOL_SM3 or ALLOC_GAS_VOL_MMSCF). Two modes: per-well (single well's data) and multi-well (all wells concatenated with well_id in metadata). `__getitem__` returns `(input_tensor[w, n_vars], target_tensor[h], metadata: dict)`.
4. Ensure temporal integrity: input window ends strictly before target window starts. Gap configurable (default 0 — no gap, forecast starts at next timestep after input).
5. Write transform tests in `tests/test_transforms.py` (Ganymede section): `detect_shutdowns` (3+ zero days → flagged, 1 zero day → not), `compute_ema_features` (EMA values reasonable), `log_transform` (x=0 → log(eps), x>0 → correct).
6. Write dataset tests in `tests/test_datasets.py` (Ganymede section): verify per-well mode loads single well, multi-well mode loads all wells, tensor shapes match config, no temporal overlap between input and target, forecast horizon matches config.
7. Run preprocessing and verify on real Ganymede data.

## Must-Haves

- [ ] All 100%-missing columns are dropped (no all-NaN columns in processed data)
- [ ] `GanymedeDataset.__getitem__` returns `(Tensor[w, n_vars], Tensor[h], dict)`
- [ ] Per-well mode: dataset contains only one well's data
- [ ] Multi-well mode: dataset contains all 7 wells' data
- [ ] Forecast horizon in output matches config value
- [ ] No temporal overlap between input window and target window
- [ ] `pytest tests/ -v -k "ganymede or shutdown or ema"` passes

## Verification

- `pytest tests/test_transforms.py tests/test_datasets.py -v -k "ganymede or shutdown or ema" --tb=short`
- `python -c "from offshore_dl.data.datasets import GanymedeDataset; ds = GanymedeDataset('configs/data/ganymede.yaml'); print(f'len={len(ds)}, input={ds[0][0].shape}, target={ds[0][1].shape}')"`
- Verify multi-well: `python -c "from offshore_dl.data.datasets import GanymedeDataset; ds = GanymedeDataset('configs/data/ganymede.yaml', mode='multi_well'); print(f'len={len(ds)}')"`

## Inputs

- `src/offshore_dl/data/base.py` — BaseDataset ABC from T01
- `src/offshore_dl/data/transforms.py` — shared transforms from T02, extended here with Ganymede-specific ones
- `configs/data/ganymede.yaml` — dataset config from T01
- `data/raw/NSTA_datasets/cleaned/DC_COP_SNS Field GANYMEDE.csv` — 49,356 rows, 25 columns, 7 wells

## Expected Output

- `src/offshore_dl/data/transforms.py` — Ganymede-specific transforms appended
- `src/offshore_dl/data/preprocess_ganymede.py` — Ganymede preprocessing pipeline
- `src/offshore_dl/data/datasets.py` — GanymedeDataset added
- `tests/test_transforms.py` — Ganymede transform tests added
- `tests/test_datasets.py` — Ganymede dataset tests added
- `data/processed/ganymede/` — per-well preprocessed parquets (gitignored)
