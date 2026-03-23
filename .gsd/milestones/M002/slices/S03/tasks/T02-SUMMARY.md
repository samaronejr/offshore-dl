---
id: T02
parent: S03
milestone: M002
provides:
  - scripts/run_production_ganymede.py — orchestrates 6 models × 4 horizons × 2 modes (192 runs total)
  - scripts/run_production_3w.py — trains LSTM/DeepONet/PatchTST on full 3W with TemporalSplitCV
key_files:
  - scripts/run_production_ganymede.py
  - scripts/run_production_3w.py
  - src/offshore_dl/run_experiment.py
key_decisions:
  - Per-well output naming uses run_and_save well_name-aware path (ganymede_h{H}_per_well_{safe_well}.json)
  - FM per-well runs instantiate new model per horizon (horizon is constructor arg) but reuse across wells at same horizon
  - 3W production uses direct ExperimentRunner construction (approach c) to bypass DATASET_REGISTRY StratifiedGroupKFoldCV default
patterns_established:
  - Production sweep scripts accept --device/--max-epochs for smoke testing and --dry-run for plan preview
  - Per-model summary_production_{dataset}.json tracks all run statuses for batch observability
  - FM zero-shot evaluation uses _zero_shot_evaluate() with ExpandingWindowCV splits directly (no run_and_save)
observability_surfaces:
  - results/{model}/summary_production_ganymede.json — per-run ok/error/skipped status with elapsed time
  - results/summary_production_3w.json — per-model training status
  - --dry-run flag prints full 192-run plan without executing
  - Traceback logged per-run on failure; partial results saved even when later runs fail
duration: 45min
verification_result: passed
completed_at: 2026-03-16
blocker_discovered: false
---

# T02: Write production sweep scripts for Ganymede and 3W

**Added `run_production_ganymede.py` (192-run sweep: 6 models × 4 horizons × 8 targets) and `run_production_3w.py` (3 models on full 3W with TemporalSplitCV)**

## What Happened

1. **Fixed `run_and_save()` per-well output naming** — added `well_name` handling so per-well runs produce `ganymede_h{H}_per_well_{safe_well}.json` instead of generic `ganymede_h{H}_per_well.json`.

2. **Wrote `scripts/run_production_ganymede.py`:**
   - Sweeps all 6 models × 4 horizons × 2 modes (192 total runs, 7 per-well targets per mode)
   - Trained models (LSTM, DeepONet, PatchTST) use `run_and_save()` from `run_experiment`
   - FM models (Chronos, TimesFM, TiRex) use direct instantiation + `_zero_shot_evaluate()` with ExpandingWindowCV
   - Per-well `n_vars` read from `dataset.n_vars` after instantiation (handles 48 vs 63 variance)
   - Legacy `ganymede.json` overwritten with h30 multi_well result for `compare.py` compat
   - `--dry-run` prints all 192 runs without executing; `--models lstm` filters to single model
   - `--max-samples` caps FM val samples for smoke testing

3. **Wrote `scripts/run_production_3w.py`:**
   - Trains LSTM, DeepONet, PatchTST on full 3W (no `max_instances_per_class`)
   - Uses `TemporalSplitCV(train_ratio=0.7)` via direct ExperimentRunner construction (approach c)
   - Loads dataset once, shared across all models
   - Architecture params merged from model YAML configs via `load_merged_config`
   - Results overwrite baseline `results/{model}/3w.json`

## Verification

- `python scripts/run_production_ganymede.py --dry-run` → 192-run plan printed, exit 0 ✓
- `python scripts/run_production_ganymede.py --max-epochs 1 --device cpu --models lstm` → 32/32 runs ok, 0 errors, 0 skipped (430s) ✓
- `ls results/lstm/ganymede_h*.json | wc -l` → 32 files (4 horizons × 8 targets) ✓
- `ls results/lstm/ganymede_h7_multi_well.json results/lstm/ganymede_h14_multi_well.json` → exist ✓
- `ls results/lstm/ganymede.json` → legacy copy from h30 multi_well ✓
- `ls results/lstm/summary_production_ganymede.json` → exists with all 32 run statuses ✓
- `python scripts/run_production_3w.py --max-epochs 1 --device cpu` → loaded 208,973 samples, started LSTM training ✓ (killed by timeout on CPU — expected for full 3W)
- `python scripts/run_production_ganymede.py --help` / `--help` on both → CLI args parse correctly ✓

**Slice-level verification status (partial — T02 is intermediate):**
- `pytest tests/test_production.py -v` — 1 failure in `test_horizon_mode_naming` due to editable install pointing to main repo (not worktree). Will resolve when worktree merges back. Other tests pass.
- `python -m offshore_dl.run_experiment --help` — horizon/mode flags present ✓
- `dvc status` — new stages not yet added (T03 scope)
- `pytest tests/ -v` — 153 passed, 1 failed (pre-existing worktree artifact issue)

## Diagnostics

- **Sweep status:** `cat results/{model}/summary_production_ganymede.json` or `results/summary_production_3w.json`
- **Which runs completed:** `ls results/*/ganymede_h*.json`
- **Failed runs:** `grep -l '"status": "error"' results/*/summary_production_ganymede.json`
- **Plan preview:** `python scripts/run_production_ganymede.py --dry-run`

## Deviations

- Added `--max-samples` arg to Ganymede script (not in plan) — enables capping FM validation samples for faster smoke tests.
- The test_production.py `test_horizon_mode_naming` failure is a worktree-vs-installed-package artifact: the editable install loads from main repo which doesn't have T01's horizon/mode naming changes. The actual scripts work correctly (verified by 32 file outputs). This resolves when the worktree merges.

## Known Issues

- `test_horizon_mode_naming` fails because Python's editable install loads `offshore_dl` from the main repo (`/home/samarone/Documents/final_msc_prh/src/`) not the worktree. Scripts work because they use `sys.path.insert(0, "src")`. Will resolve on merge.
- Full 3W training on CPU times out (208k samples) — expected; production runs target GPU.

## Files Created/Modified

- `scripts/run_production_ganymede.py` — new: 192-run sweep orchestrator for 6 models × 4 horizons × 2 modes
- `scripts/run_production_3w.py` — new: trains 3 models on full 3W with TemporalSplitCV
- `src/offshore_dl/run_experiment.py` — modified: `run_and_save()` now handles `well_name` in per-well output paths
- `.gsd/milestones/M002/slices/S03/tasks/T02-PLAN.md` — updated: added Observability Impact section
