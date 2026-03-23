---
estimated_steps: 6
estimated_files: 4
---

# T01: Add --horizon and --mode CLI flags + CV fast-path

**Slice:** S03 — Full-Scale Production Runs
**Milestone:** M002

## Description

The CLI (`run_experiment.py`) has no way to parameterise Ganymede's forecast horizon or well mode. The DATASET_REGISTRY always creates a 30-day multi_well dataset. This task adds `--horizon` and `--mode` flags, updates the output naming to encode both parameters, patches `StratifiedGroupKFoldCV.get_splits()` for performance on large datasets, adds an empty-splits guard to `ExperimentRunner.run()`, and writes the initial test file for the slice.

## Steps

1. **Add CLI flags to `main()` in `run_experiment.py`:**
   - Add `--horizon` (type=int, default=None, help="Forecast horizon in days (Ganymede only)")
   - Add `--mode` (type=str, default=None, choices=["multi_well", "per_well"], help="Ganymede well mode")
   - In `main()`, add horizon/mode to `ds_kwargs` when dataset is "ganymede" (same pattern as `--max-instances` for 3w)

2. **Update `build_experiment()` to forward horizon/mode to GanymedeDataset:**
   - When `dataset_name == "ganymede"` and `dataset_kwargs` contains `horizon` or `mode`, pass them as constructor kwargs to `GanymedeDataset`
   - Currently: `dataset = ds_class(ds_entry["config"], **extra_ds_kwargs)` — this already works if ds_kwargs contains `horizon`/`mode` since GanymedeDataset accepts them. Just ensure the CLI flags get into `ds_kwargs`.
   - Update `model_kwargs` lambda for ganymede to use `ds.horizon` instead of `cfg.data.forecasting.default_horizon` (since GanymedeDataset stores the resolved horizon as `self.horizon`)
   - For per_well mode, `n_vars` will differ per well — the existing `ds[0][0].shape[-1]` pattern already handles this correctly.

3. **Update `run_and_save()` output path for multi-horizon/mode naming:**
   - After computing `out_path = Path(output_dir) / model_name / f"{dataset_name}.json"`, add logic: if `dataset_name == "ganymede"` and `dataset_kwargs` contains horizon or mode, change filename to `ganymede_h{horizon}_{mode}.json`
   - Extract horizon from `dataset_kwargs.get("horizon", 30)` and mode from `dataset_kwargs.get("mode", "multi_well")`
   - The `dataset_kwargs` parameter is already accepted by `run_and_save()` — just need to use it for path generation

4. **Patch `StratifiedGroupKFoldCV.get_splits()` fast-path in `cv.py`:**
   - Replace the loop body `_, _, meta = self.dataset[idx]` (line ~100) with a fast-path:
     ```python
     if hasattr(self.dataset, "_windows"):
         instance_id = self.dataset._windows[idx].get("instance_id", "")
     else:
         _, _, meta = self.dataset[idx]
         instance_id = meta.get("instance_id", "")
     ```
   - This avoids loading full tensor data for 200k windows — `_windows[idx]` is a dict lookup, no parquet I/O

5. **Add empty-splits guard in `ExperimentRunner.run()` in `experiment.py`:**
   - After `splits = self.cv_strategy.get_splits(len(self.dataset))`, add:
     ```python
     if len(splits) == 0:
         logger.error("CV strategy produced 0 splits — check fold/data compatibility")
         return {
             "fold_results": [],
             "aggregate": {},
             "cost": {},
             "experiment_name": experiment_name or "unknown",
             "n_folds": 0,
         }
     ```
   - This prevents a silent empty result when folds_clf_02.csv doesn't match v2.0.0 instance IDs

6. **Write `tests/test_production.py`:**
   - `test_ganymede_output_naming()` — import `run_and_save` or test the path logic directly: verify that dataset_kwargs with horizon=7, mode="multi_well" produces filename `ganymede_h7_multi_well.json`
   - `test_ganymede_per_well_creates_dataset()` — verify `GanymedeDataset("configs/data/ganymede.yaml", mode="per_well", well_name="49/22-Z01Z")` loads successfully and has >0 samples
   - `test_ganymede_per_well_n_vars_varies()` — load two different wells, check n_vars differs (49/22-Z01Z has 48 vs others with 63)
   - `test_cli_horizon_flag_exists()` — parse args with `--horizon 7 --mode multi_well` and verify they're captured
   - `test_stratified_cv_fast_path()` — create a mock dataset with `_windows` attribute, verify get_splits uses it without calling `__getitem__`

## Must-Haves

- [ ] `--horizon` and `--mode` flags accepted by CLI and forwarded through `build_experiment()` → `GanymedeDataset`
- [ ] Output file named `ganymede_h{horizon}_{mode}.json` when horizon/mode are specified
- [ ] `StratifiedGroupKFoldCV.get_splits()` uses `_windows` fast-path when available
- [ ] `ExperimentRunner.run()` returns gracefully when CV produces 0 splits
- [ ] `tests/test_production.py` passes with all tests green

## Verification

- `python -m offshore_dl.run_experiment --help` shows `--horizon` and `--mode` options
- `python -m offshore_dl.run_experiment --model lstm --dataset ganymede --horizon 7 --mode multi_well --max-epochs 1 --no-mlflow && test -f results/lstm/ganymede_h7_multi_well.json`
- `pytest tests/test_production.py -v` — all tests pass

## Inputs

- `src/offshore_dl/run_experiment.py` — current CLI with `--model`, `--dataset`, `--max-epochs`, `--device`, `--max-instances` flags; `build_experiment()` already accepts `dataset_kwargs` dict; `DATASET_REGISTRY["ganymede"]` currently hardcodes horizon from config
- `src/offshore_dl/evaluation/cv.py` — `StratifiedGroupKFoldCV.get_splits()` iterates `self.dataset[idx]` for every sample to get `instance_id` from metadata dict
- `src/offshore_dl/training/experiment.py` — `ExperimentRunner.run()` calls `self.cv_strategy.get_splits(len(self.dataset))` without checking for empty result
- `src/offshore_dl/data/datasets.py` — `GanymedeDataset.__init__` already accepts `mode`, `well_name`, `horizon` kwargs; `ThreeWDataset._windows[idx]` stores `instance_id` as a dict key — no tensor construction needed

## Expected Output

- `src/offshore_dl/run_experiment.py` — modified with `--horizon`, `--mode` CLI args; updated `build_experiment()` and `run_and_save()` for horizon/mode-aware output naming
- `src/offshore_dl/evaluation/cv.py` — `StratifiedGroupKFoldCV.get_splits()` uses `_windows` fast-path
- `src/offshore_dl/training/experiment.py` — empty-splits guard in `ExperimentRunner.run()`
- `tests/test_production.py` — new test file with ≥4 tests covering CLI flags, output naming, per-well datasets, CV fast-path

## Observability Impact

- **New CLI flags visible in `--help`:** `--horizon` and `--mode` flags appear in `python -m offshore_dl.run_experiment --help` output.
- **Output file naming encodes parameters:** Result files at `results/{model}/ganymede_h{horizon}_{mode}.json` make it possible to inspect which horizon/mode combinations have completed via `ls results/*/ganymede_h*.json`.
- **Empty-splits guard logging:** When CV produces 0 splits, `ExperimentRunner.run()` logs `ERROR: CV strategy produced 0 splits` and returns a result dict with `n_folds: 0` — inspectable in JSON output.
- **CV fast-path is transparent:** No new log line, but performance improvement (~200k fewer `__getitem__` calls) is observable via wall-clock time reduction in `StratifiedGroupKFoldCV` info log.
- **Failure state:** If a production run fails due to incompatible folds, the empty-splits guard prevents a silent empty result — the error is logged and the result JSON contains `n_folds: 0`.
