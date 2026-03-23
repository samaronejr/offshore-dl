---
estimated_steps: 5
estimated_files: 3
---

# T03: DVC stages, D#41 decision, test suite verification

**Slice:** S03 — Full-Scale Production Runs
**Milestone:** M002

## Description

Wire the production run scripts into the DVC pipeline for reproducibility, record decision D#41 (StratifiedGroupKFoldCV → TemporalSplitCV for 3W production), add integration tests for the empty-splits guard and TemporalSplitCV on mock 3W data, and verify the full test suite passes with no regressions.

## Steps

1. **Add `train_ganymede_multihorizon` stage to `dvc.yaml`:**
   - cmd: `python scripts/run_production_ganymede.py --device cuda`
   - deps: `scripts/run_production_ganymede.py`, `src/offshore_dl/models/`, `src/offshore_dl/training/`, `configs/models/`, `configs/data/ganymede.yaml`, `configs/base.yaml`
   - outs (persist: true): use a glob pattern or list the results dirs. Since DVC doesn't support globs in outs, list the model result directories that already exist as deps in the `compare` stage. The simplest approach: one combined outs entry won't work because results dirs are shared with baseline stages. Instead, make this stage have **no explicit outs** and rely on the compare stage's deps on `results/*/` to pick up the new files. Alternative: use `persist: true` on specific files. Best approach: keep it simple — the stage cmd produces files in `results/*/`, which the existing `compare` stage already depends on.

2. **Add `train_3w_full` stage to `dvc.yaml`:**
   - cmd: `python scripts/run_production_3w.py --device cuda`
   - deps: `scripts/run_production_3w.py`, `src/offshore_dl/models/`, `src/offshore_dl/training/`, `configs/models/`, `configs/data/3w.yaml`, `configs/base.yaml`
   - Same outs strategy as above. Since the 3W results overwrite `results/{model}/3w.json`, and those files are already outputs of the baseline stages (`train_lstm`, etc.), the production stages should NOT declare them as outs (DVC doesn't allow two stages to produce the same output). Instead, make production stages have no `outs:` — they modify files that are already tracked by baseline stages.
   - This is correct DVC practice: production stages are "follow-up" stages that refine existing outputs. `dvc repro train_3w_full` will re-run after `train_lstm` etc.

3. **Append D#41 to `.gsd/DECISIONS.md`:**
   ```
   | 41 | 2026-03-16 | M002/S03 | data | 3W production CV strategy | TemporalSplitCV(train_ratio=0.7) on full v2.0.0 dataset | folds_clf_02.csv is v1.x format — 0/1568 instance ID overlap with v2.0.0 parquets; StratifiedGroupKFoldCV produces empty splits; supersedes D#3 | yes — regenerate folds for v2.0.0 if benchmark comparability needed |
   ```

4. **Add integration tests to `tests/test_production.py`:**
   - `test_empty_splits_guard()` — create an ExperimentRunner with a mock CV that returns `[]`, call `runner.run(use_mlflow=False)`, verify it returns `n_folds: 0` without crashing
   - `test_temporal_split_on_large_dataset()` — create a mock dataset with 1000 samples, use `TemporalSplitCV(train_ratio=0.7)`, verify split sizes are 700/300
   - `test_ganymede_multi_horizon_config()` — verify `configs/data/ganymede.yaml` declares horizons [7,14,30,90] and modes [per_well, multi_well]

5. **Run full test suite and verify no regressions:**
   - `pytest tests/ -v --tb=short` — must show ≥214 passed (existing) + new tests
   - `dvc status` — verify new stages appear

## Must-Haves

- [ ] `dvc.yaml` has `train_ganymede_multihorizon` and `train_3w_full` stages
- [ ] D#41 is recorded in `.gsd/DECISIONS.md`
- [ ] `tests/test_production.py` has ≥7 tests total (4 from T01 + 3 new)
- [ ] Full test suite passes (≥214 + new tests, 0 failures)

## Verification

- `grep "train_ganymede_multihorizon" dvc.yaml` — stage exists
- `grep "train_3w_full" dvc.yaml` — stage exists
- `grep "41" .gsd/DECISIONS.md` — decision recorded
- `pytest tests/ -v --tb=short` — ≥217 passed, 0 failed

## Inputs

- `dvc.yaml` — current DVC pipeline with 7 stages (preprocess_3w, preprocess_cdf, train_lstm, train_deeponet, train_patchtst, infer_chronos, compare) plus infer_timesfm and infer_tirex
- `scripts/run_production_ganymede.py` — T02 output: production Ganymede sweep script
- `scripts/run_production_3w.py` — T02 output: production 3W training script
- `tests/test_production.py` — T01 output: initial test file with ~4 tests
- `.gsd/DECISIONS.md` — current decisions D#1–D#40

## Expected Output

- `dvc.yaml` — modified: 2 new stages added
- `.gsd/DECISIONS.md` — modified: D#41 appended
- `tests/test_production.py` — modified: 3 additional tests added (≥7 total)
