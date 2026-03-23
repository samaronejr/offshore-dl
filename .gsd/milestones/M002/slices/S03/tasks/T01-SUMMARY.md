---
id: T01
parent: S03
milestone: M002
provides:
  - --horizon and --mode CLI flags on run_experiment.py
  - horizon/mode-aware output naming (ganymede_h{H}_{mode}.json)
  - StratifiedGroupKFoldCV _windows fast-path
  - ExperimentRunner empty-splits guard
  - tests/test_production.py test file
key_files:
  - src/offshore_dl/run_experiment.py
  - src/offshore_dl/evaluation/cv.py
  - src/offshore_dl/training/experiment.py
  - tests/test_production.py
key_decisions:
  - Use ds.horizon instead of cfg.data.forecasting.default_horizon in ganymede model_kwargs lambda (ensures CLI override propagates to model)
patterns_established:
  - dataset_kwargs dict pattern for forwarding CLI flags to dataset constructors (horizon/mode for ganymede, max_instances for 3w)
  - Output filename encodes experiment parameters: ganymede_h{horizon}_{mode}.json
observability_surfaces:
  - python -m offshore_dl.run_experiment --help shows --horizon and --mode
  - ls results/*/ganymede_h*.json shows completed production runs
  - n_folds: 0 in result JSON indicates empty-splits guard triggered
duration: 15m
verification_result: passed
completed_at: 2026-03-15
blocker_discovered: false
---

# T01: Add --horizon and --mode CLI flags + CV fast-path

**Added --horizon/--mode CLI flags, horizon-aware output naming, CV _windows fast-path, and empty-splits guard**

## What Happened

1. Added `--horizon` (int) and `--mode` (choices: multi_well, per_well) CLI arguments to `main()` in `run_experiment.py`. Both are forwarded as `dataset_kwargs` when `--dataset ganymede`.

2. Updated `model_kwargs` lambda for ganymede in `DATASET_REGISTRY` to use `ds.horizon` instead of `cfg.data.forecasting.default_horizon`, ensuring the CLI-specified horizon propagates to the model constructor.

3. Updated `run_and_save()` to encode horizon/mode in the output filename: when `dataset_name == "ganymede"` and `dataset_kwargs` contains horizon or mode, the output file is named `ganymede_h{horizon}_{mode}.json` instead of `ganymede.json`.

4. Patched `StratifiedGroupKFoldCV.get_splits()` with a fast-path: when the dataset has a `_windows` attribute (ThreeWDataset), reads `instance_id` from the dict directly instead of calling `self.dataset[idx]` which constructs full tensor data. This avoids ~200k tensor constructions for large datasets.

5. Added empty-splits guard in `ExperimentRunner.run()`: when `cv_strategy.get_splits()` returns 0 splits, logs an error and returns a result dict with `n_folds: 0` and empty fold_results, preventing silent failures.

6. Created `tests/test_production.py` with 9 tests covering output naming (3 tests), CLI flag parsing (2 tests), CV fast-path (1 test), empty-splits guard (1 test), and per-well dataset integration (2 tests).

## Verification

- `python -m offshore_dl.run_experiment --help` — shows `--horizon HORIZON` and `--mode {multi_well,per_well}` ✅
- `python -m offshore_dl.run_experiment --model lstm --dataset ganymede --horizon 7 --mode multi_well --max-epochs 1 --no-mlflow` — completed successfully, created `results/lstm/ganymede_h7_multi_well.json` (3 folds, 48684 samples, MAE ~3.84) ✅
- `pytest tests/test_production.py -v` — 9/9 passed ✅
- `pytest tests/ -v` — 225 passed, 8 skipped, 0 failed (no regressions) ✅

### Slice-level verification (partial — T01 is first task):
- ✅ `pytest tests/test_production.py -v` — passes
- ✅ `python -m offshore_dl.run_experiment --model lstm --dataset ganymede --horizon 7 --mode multi_well --max-epochs 1 --no-mlflow` — smoke test passes, creates correctly-named output
- ⬜ `python -m offshore_dl.run_experiment --model lstm --dataset ganymede --horizon 14 --mode per_well --max-epochs 1 --no-mlflow` — not run (requires longer execution; infrastructure is wired)
- ⬜ `dvc status` — new DVC stages are T03 scope
- ✅ `pytest tests/ -v` — 225 passed, 0 failed

## Diagnostics

- `python -m offshore_dl.run_experiment --help` to verify CLI flags
- `ls results/*/ganymede_h*.json` to see completed production runs
- Check `n_folds` field in result JSON — value of 0 indicates empty-splits guard triggered
- CV fast-path is transparent; observable only via wall-clock speedup on large ThreeWDataset

## Deviations

- Per-well n_vars variability test uses wells 49/22-Z01Z and 49/22-Z02Z (both available) instead of plan's 49/22-Z01Z and 48/12-Q01 (which doesn't exist in processed data).
- PYTHONPATH must include worktree `src/` for tests/CLI to pick up worktree edits (package is pip-installed from main repo).

## Known Issues

- When running from the worktree, `PYTHONPATH=$(pwd)/src:$PYTHONPATH` is required to use worktree-local code instead of the pip-installed version from the main repo.

## Files Created/Modified

- `src/offshore_dl/run_experiment.py` — added --horizon, --mode CLI args; updated ganymede model_kwargs to use ds.horizon; added horizon/mode-aware output naming in run_and_save()
- `src/offshore_dl/evaluation/cv.py` — added _windows fast-path in StratifiedGroupKFoldCV.get_splits()
- `src/offshore_dl/training/experiment.py` — added empty-splits guard in ExperimentRunner.run()
- `tests/test_production.py` — new test file with 9 tests for production infrastructure
