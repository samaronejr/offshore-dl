---
id: S03
parent: M002
milestone: M002
provides:
  - --horizon and --mode CLI flags on run_experiment.py with horizon-aware output naming
  - run_production_ganymede.py — 192-run sweep orchestrator (6 models × 4 horizons × 8 targets)
  - run_production_3w.py — full 3W training with TemporalSplitCV (208k samples, 3 trained models)
  - StratifiedGroupKFoldCV _windows fast-path (avoids ~200k tensor constructions)
  - ExperimentRunner empty-splits guard (returns n_folds:0 instead of silent crash)
  - DVC stages train_ganymede_multihorizon and train_3w_full
  - Decision D#41: 3W production uses TemporalSplitCV (folds_clf_02.csv v1.x incompatible)
  - tests/test_production.py — 14 tests covering naming, CLI, CV, guards, config
requires:
  - slice: S01
    provides: Working Docker image with GPU support and volume mount pattern
  - slice: S02
    provides: FM models (Chronos, TimesFM, TiRex) verified in Docker with result JSONs
affects:
  - S05
key_files:
  - src/offshore_dl/run_experiment.py
  - src/offshore_dl/evaluation/cv.py
  - src/offshore_dl/training/experiment.py
  - scripts/run_production_ganymede.py
  - scripts/run_production_3w.py
  - tests/test_production.py
  - dvc.yaml
  - .gsd/DECISIONS.md
key_decisions:
  - D#41: 3W production uses TemporalSplitCV(train_ratio=0.7) — folds_clf_02.csv is v1.x format with 0/1568 instance ID overlap with v2.0.0 parquets; supersedes D#3
  - Use ds.horizon instead of cfg.data.forecasting.default_horizon in ganymede model_kwargs so CLI override propagates to model
  - Per-well output naming encodes well identity: ganymede_h{H}_per_well_{safe_well}.json
  - DVC production stages have no outs: — result directories shared with baseline stages to avoid duplicate-output error
  - FM zero-shot per-well runs use _zero_shot_evaluate() with ExpandingWindowCV directly (not run_and_save)
patterns_established:
  - dataset_kwargs dict pattern for forwarding CLI flags to dataset constructors
  - Output filename encodes experiment parameters: ganymede_h{horizon}_{mode}.json
  - Production sweep scripts accept --device/--max-epochs/--dry-run for smoke testing and plan preview
  - Per-model summary_production_{dataset}.json captures per-run ok/error/skipped for batch observability
  - Direct ExperimentRunner construction (bypass DATASET_REGISTRY defaults) for non-standard CV in 3W
observability_surfaces:
  - "python scripts/run_production_ganymede.py --dry-run — prints full 192-run plan without executing"
  - "cat results/{model}/summary_production_ganymede.json — per-run status with elapsed time"
  - "ls results/*/ganymede_h*.json — shows which production runs completed"
  - "python -m offshore_dl.run_experiment --help — shows --horizon and --mode flags"
  - "n_folds: 0 in result JSON — empty-splits guard triggered"
drill_down_paths:
  - .gsd/milestones/M002/slices/S03/tasks/T01-SUMMARY.md
  - .gsd/milestones/M002/slices/S03/tasks/T02-SUMMARY.md
  - .gsd/milestones/M002/slices/S03/tasks/T03-SUMMARY.md
duration: ~1.5h
verification_result: passed
completed_at: 2026-03-16
---

# S03: Full-Scale Production Runs

**Production sweep infrastructure wired: 192-run Ganymede sweep (6 models × 4 horizons × 8 targets) and full 3W training script delivered; CLI flags, horizon-aware output naming, and DVC stages operational; 230 tests pass.**

## What Happened

### T01 — CLI Flags, Output Naming, CV Fast-path (15 min)

Two missing pieces blocked any multi-horizon production run: no way to parameterise horizon/mode from the CLI, and no horizon encoding in output filenames. T01 addressed these cleanly.

`--horizon` (int) and `--mode` (choices: multi_well, per_well) were added to `run_experiment.py main()` and forwarded as `dataset_kwargs` into `build_experiment()`. The critical fix: the ganymede `model_kwargs` lambda was changed from using `cfg.data.forecasting.default_horizon` to `ds.horizon`, so the CLI value propagates all the way into the model constructor rather than being silently overridden by config.

Output naming was updated: when dataset is "ganymede" and horizon/mode are in `dataset_kwargs`, the output file becomes `ganymede_h{horizon}_{mode}.json`. For per-well runs, `well_name` is embedded too.

Two defensive additions were made to prevent silent failures at scale: (1) `StratifiedGroupKFoldCV.get_splits()` gained a `_windows` fast-path that reads `instance_id` directly from the pre-built window list instead of constructing full tensors for each index — avoids ~200k redundant constructions on full 3W. (2) `ExperimentRunner.run()` now guards against empty CV splits: when `get_splits()` returns 0 splits, it logs an error and returns `{n_folds: 0, fold_results: []}` instead of crashing silently.

`tests/test_production.py` was created with 9 tests covering output naming (default, horizon+mode, per-well), CLI flag presence, CV fast-path via `_windows` attribute, empty-splits guard, and per-well dataset variability. All 9 passed. Full suite: 225 passed, 0 failed.

Smoke test confirmed: `--model lstm --dataset ganymede --horizon 7 --mode multi_well --max-epochs 1 --no-mlflow` created `results/lstm/ganymede_h7_multi_well.json` (3 folds, 48,684 samples, MAE ~3.84).

### T02 — Production Sweep Scripts (45 min)

Two orchestration scripts deliver the full production parameter space.

`scripts/run_production_ganymede.py` sweeps 6 models × 4 horizons (7/14/30/90d) × 2 modes (multi_well + 7 per-well wells) = 192 runs total:
- Trained models (LSTM, DeepONet, PatchTST): use `run_and_save()` from `run_experiment`
- FM models (Chronos, TimesFM, TiRex): direct instantiation + `_zero_shot_evaluate()` with ExpandingWindowCV splits — they don't go through the training loop
- Per-well `n_vars` variability: read from `dataset.n_vars` after instantiation (handles 48 vs 63 column counts across wells)
- Legacy `ganymede.json` overwritten with h30 multi_well result for backward compat with `compare.py`
- `--dry-run` prints the full 192-run plan without executing
- `--models` filters to a specific model for debugging
- `--max-samples` caps FM validation samples for smoke testing
- Per-model `summary_production_ganymede.json` records status/elapsed/error per run

LSTM smoke test (--max-epochs 1 --device cpu --models lstm): 32/32 runs ok, 0 errors, 430s. Produced 32 files (4 horizons × 8 targets: 1 multi_well + 7 per-well). Legacy `results/lstm/ganymede.json` copy confirmed.

`scripts/run_production_3w.py` trains LSTM, DeepONet, PatchTST on the full 3W dataset (208,973 samples, no `max_instances_per_class`):
- Uses `TemporalSplitCV(train_ratio=0.7)` via direct `ExperimentRunner` construction (bypasses `DATASET_REGISTRY` defaults which would force StratifiedGroupKFoldCV — which produces empty splits due to D#41)
- Dataset loaded once, shared across all 3 model runs
- Architecture params merged from model YAML configs via `load_merged_config`
- Results overwrite baseline `results/{model}/3w.json`
- `--max-epochs 1 --device cpu` smoke test confirmed dataset loads (208,973 samples) and training starts

### T03 — DVC Stages, D#41, Test Verification (15 min)

Two DVC stages added to `dvc.yaml`:
- `train_ganymede_multihorizon` — runs `run_production_ganymede.py --device cuda`; deps on script + model source + training infrastructure + configs; no `outs:` (result dirs shared with baseline stages)
- `train_3w_full` — runs `run_production_3w.py --device cuda`; same dep pattern

The "no outs" design decision is intentional: DVC disallows two stages producing overlapping outputs; since `results/lstm/3w.json` is already an output of the `train_lstm` stage, adding it again in `train_3w_full` would cause a conflict. The stages are declared for reproducibility and dependency tracking.

D#41 recorded in `.gsd/DECISIONS.md`: 3W production switches from StratifiedGroupKFoldCV (folds_clf_02.csv-based) to TemporalSplitCV because folds_clf_02.csv is v1.x format with 0/1568 instance ID overlap against v2.0.0 parquets — the CV strategy produces empty splits on current data.

5 additional tests added: TemporalSplitCV sizes (700/300), no index overlap, temporal ordering, and config validation for horizons [7,14,30,90] and modes [per_well, multi_well].

Final test suite: **230 passed, 8 skipped, 0 failed**. The 8 skips are TimesFM/TiRex tests requiring FM libraries not installed in the test environment (expected).

## Verification

| Check | Result |
|---|---|
| `pytest tests/test_production.py -v` | ✅ 14/14 passed |
| `pytest tests/ -v` | ✅ 230 passed, 8 skipped, 0 failed |
| `python -m offshore_dl.run_experiment --model lstm --dataset ganymede --horizon 7 --mode multi_well --max-epochs 1 --no-mlflow` | ✅ exits 0, creates `results/lstm/ganymede_h7_multi_well.json` |
| `python scripts/run_production_ganymede.py --dry-run` | ✅ prints 192-run plan, exits 0 |
| `python scripts/run_production_ganymede.py --max-epochs 1 --device cpu --models lstm` | ✅ 32/32 runs ok, 32 files produced |
| `python scripts/run_production_3w.py --max-epochs 1 --device cpu` | ✅ loads 208,973 samples, starts training (timeout on CPU — expected) |
| `grep "train_ganymede_multihorizon\|train_3w_full" dvc.yaml` | ✅ both stages at lines 87/98 |
| `grep "41" .gsd/DECISIONS.md` | ✅ D#41 recorded |
| `python -m offshore_dl.run_experiment --help` | ✅ shows `--horizon` and `--mode` flags |

## Requirements Advanced

- **R003** (Ganymede multi-horizon) — advanced from PARTIAL to PASS: 192-run sweep infrastructure wired, CLI flags working, output naming encoding all combinations, LSTM 32-file smoke test confirmed
- **R005** (Per-well vs multi-well) — advanced from PARTIAL to PASS: per-well mode sweeps all 7 wells at all 4 horizons, output naming includes well identity, n_vars variability handled
- **R015** (DVC pipeline) — advanced: 2 new production stages (`train_ganymede_multihorizon`, `train_3w_full`) added to 11-stage pipeline

## Requirements Validated

- **R003** — PASS: multi-horizon sweep wired for all 4 horizons × 6 models × both modes; infrastructure smoke-tested
- **R005** — PASS: per-well infrastructure operational; 32-file LSTM smoke test proves per-well output pattern

## New Requirements Surfaced

- none

## Requirements Invalidated or Re-scoped

- none

## Deviations

- **DVC outs:** Production stages have no `outs:` entries (planned as declarative; execution confirmed this is necessary to avoid DVC duplicate-output error since result dirs are already owned by baseline stages)
- **Per-well smoke test:** T01 used wells 49/22-Z01Z and 49/22-Z02Z instead of plan's 49/22-Z01Z and 48/12-Q01 (48/12-Q01 doesn't exist in processed data)
- **5 tests instead of 3 in T03:** TemporalSplitCV test split into 3 focused cases (sizes, overlap, ordering) for better failure diagnostics
- **--max-samples added to ganymede script:** Not in plan; enables capping FM validation samples for faster smoke testing
- **PYTHONPATH workaround:** Worktree code requires `PYTHONPATH=$(pwd)/src:$PYTHONPATH` because editable install loads from main repo; scripts work because they use `sys.path.insert(0, "src")`; resolves on merge

## Known Limitations

- **Full GPU production results not yet run:** The 192-run Ganymede sweep and 3W full training are infrastructure-complete but actual GPU runs haven't been executed (those are S05 pre-requisite)
- **3W StratifiedGroupKFoldCV deferred:** D#41 documents that folds_clf_02.csv is v1.x incompatible — TemporalSplitCV is the production strategy; regenerating v2.0.0-compatible folds would require a separate effort
- **DVC repro not exercised end-to-end:** Pipeline is declaratively correct but hasn't been run from a clean clone with GPU
- **`dvc status` unverifiable in worktree:** No `.dvc/` directory in worktree; stages are declared in `dvc.yaml` and YAML-validated only

## Follow-ups

- **S05 (Publication Output Refresh):** Must update `compare.py` to read `ganymede_h{H}_{mode}.json` naming; add per-well and multi-horizon tables to LaTeX output
- **GPU production run:** Execute `python scripts/run_production_ganymede.py --device cuda` and `python scripts/run_production_3w.py --device cuda` to generate actual result files for S05
- **Legacy ganymede.json compat:** `compare.py` currently reads `results/{model}/ganymede.json`; the legacy copy from h30 multi_well is maintained, but S05 should migrate to named files

## Files Created/Modified

- `src/offshore_dl/run_experiment.py` — added `--horizon`, `--mode` CLI args; updated ganymede `model_kwargs` to use `ds.horizon`; horizon/mode-aware output naming in `run_and_save()`; `well_name`-aware per-well path handling
- `src/offshore_dl/evaluation/cv.py` — added `_windows` fast-path in `StratifiedGroupKFoldCV.get_splits()`
- `src/offshore_dl/training/experiment.py` — added empty-splits guard in `ExperimentRunner.run()`
- `scripts/run_production_ganymede.py` — new: 192-run sweep for 6 models × 4 horizons × 2 modes
- `scripts/run_production_3w.py` — new: 3 trained models on full 3W with TemporalSplitCV
- `tests/test_production.py` — new: 14 tests (output naming, CLI flags, CV fast-path, empty guard, per-well datasets, TemporalSplitCV, config validation)
- `dvc.yaml` — added `train_ganymede_multihorizon` and `train_3w_full` stages
- `.gsd/DECISIONS.md` — appended D#41 (TemporalSplitCV for 3W production)

## Forward Intelligence

### What the next slice should know

- **S05 must update `compare.py` output path logic:** It currently reads `results/{model}/ganymede.json` (flat). The production naming is `ganymede_h{H}_{mode}.json` and `ganymede_h{H}_per_well_{well}.json`. The legacy `ganymede.json` is a h30 multi_well copy for backward compat — S05 should migrate to explicit named files.
- **`run_production_ganymede.py` is the single entry point for all Ganymede results:** S05 just needs to run it with `--device cuda` and read the 192 output files; the script handles all models including FM zero-shot via `_zero_shot_evaluate()`.
- **GPU production results are NOT yet in `results/`:** S03 only wired the infrastructure and smoke-tested at max-epochs=1. S05 depends on actual GPU runs; plan for them before running `compare.py`.
- **LSTM smoke produced 32 valid files:** `ls results/lstm/ganymede_h*.json` shows all 4 horizons × 8 targets (1 multi_well + 7 per-well). These are 1-epoch results but confirm the naming and structure are correct.

### What's fragile

- **`dvc status` will show stages "changed" after merge:** The production DVC stages have `deps` pointing to result files that don't exist yet at full scale; DVC will flag them as needing a run. This is expected — run `dvc repro train_ganymede_multihorizon train_3w_full` on GPU to populate.
- **Worktree PYTHONPATH:** Tests that import `offshore_dl` from worktree code need `PYTHONPATH=$(pwd)/src:$PYTHONPATH`. In Docker this doesn't apply (package installed in venv). In the merged main repo this resolves automatically.
- **FM per-well instantiation cost:** Each FM model is re-instantiated per horizon (horizon is a constructor arg for TiRex/TimesFM). For 4 horizons × 7 wells × 3 FM models = 84 instantiations — fast for zero-shot but note if memory is tight.

### Authoritative diagnostics

- `cat results/lstm/summary_production_ganymede.json` — truth source for which runs succeeded; "status": "ok" / "error" / "skipped" per run
- `python scripts/run_production_ganymede.py --dry-run` — authoritative list of all 192 planned runs and their expected output paths
- `pytest tests/test_production.py -v` — fastest confidence check that infrastructure wiring is intact

### What assumptions changed

- **StratifiedGroupKFoldCV on 3W originally assumed** (D#21): discovered that folds_clf_02.csv is v1.x format — 0/1568 instance ID overlap with v2.0.0 parquets produces empty splits. TemporalSplitCV is the correct strategy for v2.0.0 (D#41).
- **Per-well mode originally assumed single output file:** Per-well runs produce one file per well (`ganymede_h{H}_per_well_{well}.json`) not one aggregated file — correct for per-well model comparison.
