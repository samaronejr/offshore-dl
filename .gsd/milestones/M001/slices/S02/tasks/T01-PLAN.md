---
estimated_steps: 8
estimated_files: 3
---

# T01: CV split strategies and leakage guard

**Slice:** S02 — Cross-Validation, Metrics & Naive Baselines
**Milestone:** M001

## Description

Implement cross-validation strategies for all 3 tracks and a leakage guard that validates split integrity. This is the foundation that every model evaluation depends on — wrong splits invalidate all downstream results.

## Steps

1. Create `src/offshore_dl/evaluation/cv.py` with `BaseCVStrategy` ABC defining `get_splits(n_samples) → list[(np.ndarray, np.ndarray)]` interface.
2. Implement `StratifiedGroupKFoldCV`: reads `folds_clf_02.csv`, parses class_id from instance path, maps fold assignments to dataset sample indices via ThreeWDataset metadata. Returns 5 train/val splits. Handles the fact that each instance maps to multiple sliding windows (same class_id, same instance_id → same fold).
3. Implement `ExpandingWindowCV`: takes total number of timesteps, `min_train_ratio` (default 0.5), `n_splits` (default 5), `gap` (default 0). Produces expanding training windows where each fold adds a block to training and validates on the next block. All train timestamps < all val timestamps guaranteed by construction.
4. Implement `TemporalSplitCV`: single train/val split by temporal ratio (default 0.8/0.2). Returns 1 split. Simplest strategy for CDF's small dataset.
5. Implement `LeakageGuard` with two checks: `check_temporal(train_timestamps, val_timestamps)` → raises if any train timestamp ≥ any val timestamp; `check_group(train_groups, val_groups)` → raises if any group appears in both. Both return detailed violation info on failure.
6. Implement `FoldNormalizer`: takes train indices, computes z-score stats from train data, applies to both train and val. Wraps `compute_zscore_stats()` and `apply_zscore()` from S01 transforms.
7. Write `tests/test_cv.py`: test each strategy produces correct number of splits, correct sizes, no overlap between train/val indices, temporal ordering (expanding window), group separation (3W folds), FoldNormalizer doesn't leak stats, LeakageGuard catches injected violations.
8. Export all classes from `src/offshore_dl/evaluation/__init__.py`.

## Must-Haves

- [ ] `StratifiedGroupKFoldCV` produces 5 splits from folds_clf_02.csv where no instance_id appears in both train and val
- [ ] `ExpandingWindowCV` produces n splits where all train indices < all val indices
- [ ] `TemporalSplitCV` produces 1 split with ~80/20 ratio
- [ ] `LeakageGuard.check_temporal()` catches temporal violations
- [ ] `LeakageGuard.check_group()` catches group violations
- [ ] `FoldNormalizer` computes stats from train only, applies to both partitions
- [ ] `pytest tests/test_cv.py -v` passes

## Verification

- `pytest tests/test_cv.py -v --tb=short` — all tests pass
- No temporal leakage in expanding window splits (checked programmatically in tests)
- No instance leakage in 3W folds (checked programmatically in tests)

## Inputs

- `data/raw/3w/folds/folds_clf_02.csv` — 166 instances, columns: instancia, fold, is_ova
- `src/offshore_dl/data/datasets.py` — ThreeWDataset, CDFDataset, GanymedeDataset from S01
- `src/offshore_dl/data/transforms.py` — `compute_zscore_stats()`, `apply_zscore()` from S01

## Expected Output

- `src/offshore_dl/evaluation/cv.py` — BaseCVStrategy, StratifiedGroupKFoldCV, ExpandingWindowCV, TemporalSplitCV, LeakageGuard, FoldNormalizer
- `tests/test_cv.py` — CV strategy and leakage guard tests
- `src/offshore_dl/evaluation/__init__.py` — updated exports
