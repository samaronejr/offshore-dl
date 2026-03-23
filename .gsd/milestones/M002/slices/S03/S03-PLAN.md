# S03: Full-Scale Production Runs

**Goal:** All trained models (LSTM, DeepONet, PatchTST) and zero-shot FMs (Chronos, TimesFM, TiRex) run with multi-horizon sweeps (7d/14d/30d/90d), both Ganymede modes (per_well, multi_well), and full 3W training with the complete dataset using TemporalSplitCV.

**Demo:** `ls results/lstm/ganymede_h*.json` shows 8 files (4 horizons × 2 modes); `python3 -c "import json; r=json.load(open('results/lstm/3w.json')); print(r['n_folds'])"` shows TemporalSplitCV on full dataset; all 6 models have multi-horizon Ganymede results.

## Must-Haves

- `run_experiment.py` accepts `--horizon` and `--mode` flags that propagate to `GanymedeDataset`
- Output naming follows `ganymede_h{horizon}_{mode}.json` pattern for multi-horizon/mode runs
- `StratifiedGroupKFoldCV.get_splits()` uses `_windows` fast-path (avoids 200k dataset indexing)
- `ExperimentRunner.run()` guards against empty CV splits with a clear error
- `scripts/run_production_ganymede.py` sweeps all 6 models × 4 horizons × 2 modes
- `scripts/run_production_3w.py` trains LSTM/DeepONet/PatchTST on full 3W dataset with TemporalSplitCV
- D#41 recorded: 3W production uses TemporalSplitCV (folds_clf_02.csv incompatible with v2.0.0)

## Proof Level

- This slice proves: operational
- Real runtime required: yes (production scripts are Docker-invokable; local smoke tests verify the wiring)
- Human/UAT required: no

## Verification

- `pytest tests/test_production.py -v` — multi-horizon output naming, per-well n_vars variability, CLI horizon/mode flags
- `python -m offshore_dl.run_experiment --model lstm --dataset ganymede --horizon 7 --mode multi_well --max-epochs 1 --no-mlflow` — horizon flag smoke test (exits 0, creates `results/lstm/ganymede_h7_multi_well.json`)
- `python -m offshore_dl.run_experiment --model lstm --dataset ganymede --horizon 14 --mode per_well --max-epochs 1 --no-mlflow` — per-well mode smoke test
- `dvc status` — new stages `train_ganymede_multihorizon` and `train_3w_full` exist
- `pytest tests/ -v` — all existing tests still pass (≥214 passed)

## Observability / Diagnostics

- Runtime signals: per-model per-horizon JSON result files in `results/{model}/ganymede_h{H}_{mode}.json`; summary JSON with status/elapsed/errors per run
- Inspection surfaces: `ls results/*/ganymede_h*.json` to see which runs completed; `cat results/*/summary_production.json` for batch status
- Failure visibility: production scripts log errors per run with traceback; partial results are saved even if later runs fail
- Redaction constraints: none

## Integration Closure

- Upstream surfaces consumed: `run_experiment.py` CLI and `build_experiment()` API; `GanymedeDataset` mode/horizon kwargs; `ThreeWDataset._windows` metadata; `ExperimentRunner.run()`; `docker_run.sh` from S01
- New wiring introduced: `--horizon`/`--mode` CLI flags in `run_experiment.py`; horizon+mode encoding in output paths; `run_production_ganymede.py` and `run_production_3w.py` orchestration scripts
- What remains before the milestone is truly usable end-to-end: S05 updates `compare.py` to read multi-horizon naming; S04 verifies Singularity compatibility

## Tasks

- [x] **T01: Add --horizon and --mode CLI flags + CV fast-path** `est:1h`
  - Why: The CLI has no way to parameterise horizon or Ganymede mode. Without these flags, production sweep scripts cannot invoke per-horizon/per-mode experiments. The StratifiedGroupKFoldCV fast-path prevents a ~200k iteration performance bug, and the empty-splits guard prevents silent failures.
  - Files: `src/offshore_dl/run_experiment.py`, `src/offshore_dl/evaluation/cv.py`, `src/offshore_dl/training/experiment.py`, `tests/test_production.py`
  - Do: (1) Add `--horizon` (int) and `--mode` (str, choices=multi_well/per_well) args to `main()`; forward them as `dataset_kwargs` to `build_experiment()`. (2) In `build_experiment()`, when dataset is "ganymede", extract `horizon` and `mode` from `dataset_kwargs` and pass to `GanymedeDataset()`. (3) Update `run_and_save()` output path: if dataset is "ganymede" and horizon/mode are specified, save as `ganymede_h{horizon}_{mode}.json` instead of `ganymede.json`. (4) In `StratifiedGroupKFoldCV.get_splits()`, replace `_, _, meta = self.dataset[idx]` with `meta = {"instance_id": self.dataset._windows[idx].get("instance_id", "")}` when `hasattr(self.dataset, "_windows")`. (5) In `ExperimentRunner.run()`, add a guard after `splits = self.cv_strategy.get_splits(...)`: if `len(splits) == 0`, log an error and return a result dict with empty fold_results and NaN aggregate. (6) Write `tests/test_production.py` with tests for: multi-horizon output naming logic, per-well dataset creation, CLI flag parsing.
  - Verify: `python -m offshore_dl.run_experiment --model lstm --dataset ganymede --horizon 7 --mode multi_well --max-epochs 1 --no-mlflow && ls results/lstm/ganymede_h7_multi_well.json` and `pytest tests/test_production.py -v`
  - Done when: `--horizon 7 --mode multi_well` produces `results/lstm/ganymede_h7_multi_well.json`; `--mode per_well` produces per-well results; `pytest tests/test_production.py` passes

- [x] **T02: Write production sweep scripts for Ganymede and 3W** `est:1h`
  - Why: The production parameter space (6 models × 4 horizons × 2 modes for Ganymede, 3 models × full dataset for 3W) needs orchestration scripts that are Docker-invokable via `docker_run.sh`.
  - Files: `scripts/run_production_ganymede.py`, `scripts/run_production_3w.py`
  - Do: (1) Write `scripts/run_production_ganymede.py` that iterates: trained models (lstm, deeponet, patchtst) with `run_and_save()` at full epochs (max_epochs from config), and zero-shot FMs (chronos, timesfm, tirex) with direct instantiation — all 6 models × 4 horizons (7,14,30,90) × 2 modes (multi_well, per_well). For per_well mode, iterate over all 7 wells from config. Save to `results/{model}/ganymede_h{horizon}_{mode}.json`. Also overwrite legacy `results/{model}/ganymede.json` with the h30 multi_well result. Log summary with status/elapsed/errors. (2) Write `scripts/run_production_3w.py` that runs LSTM/DeepONet/PatchTST on full 3W (no `max_instances_per_class`), TemporalSplitCV(train_ratio=0.7), max_epochs=100, batch_size=128. Both scripts accept `--device` and `--max-epochs` overrides for smoke testing. (3) For FM per-well runs, create a new model instance per horizon since `horizon` is a constructor arg. (4) Handle per-well n_vars variability by reading `ds[0][0].shape[-1]` per dataset instantiation.
  - Verify: `python scripts/run_production_ganymede.py --max-epochs 1 --device cpu 2>&1 | head -50` runs without errors for at least the first model/horizon combination; `python scripts/run_production_3w.py --max-epochs 1 --device cpu 2>&1 | head -30` starts training
  - Done when: Both scripts execute without import errors; `run_production_ganymede.py --max-epochs 1` produces at least one `ganymede_h*_*.json` file; `run_production_3w.py --max-epochs 1` produces a `3w.json` with TemporalSplitCV fold results

- [x] **T03: DVC stages, D#41 decision, test suite verification** `est:30m`
  - Why: DVC pipeline must reflect the new production stages for reproducibility (R006, R015). Decision D#41 must be recorded to document the StratifiedGroupKFoldCV→TemporalSplitCV switch for 3W. All existing tests must still pass after the changes.
  - Files: `dvc.yaml`, `.gsd/DECISIONS.md`, `tests/test_production.py`
  - Do: (1) Add `train_ganymede_multihorizon` stage to `dvc.yaml` — cmd: `python scripts/run_production_ganymede.py --device cuda`, deps on the script + all model source files + configs, outs `results/*/ganymede_h*.json` with `persist: true`. (2) Add `train_3w_full` stage — cmd: `python scripts/run_production_3w.py --device cuda`, deps on script + model files + 3w config, outs `results/*/3w.json` with `persist: true`. (3) Append D#41 to `.gsd/DECISIONS.md`. (4) Add additional tests to `tests/test_production.py`: verify TemporalSplitCV produces non-empty splits on a mock dataset sized like 3W, verify the empty-splits guard in ExperimentRunner returns gracefully. (5) Run full test suite.
  - Verify: `dvc status` shows new stages; `grep "D#41" .gsd/DECISIONS.md`; `pytest tests/ -v` (≥214 passed)
  - Done when: `dvc.yaml` has both new stages; D#41 is recorded; full test suite passes with no regressions

## Files Likely Touched

- `src/offshore_dl/run_experiment.py`
- `src/offshore_dl/evaluation/cv.py`
- `src/offshore_dl/training/experiment.py`
- `scripts/run_production_ganymede.py`
- `scripts/run_production_3w.py`
- `tests/test_production.py`
- `dvc.yaml`
- `.gsd/DECISIONS.md`
