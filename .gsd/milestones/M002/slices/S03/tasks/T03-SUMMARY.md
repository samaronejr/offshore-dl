---
id: T03
parent: S03
milestone: M002
provides:
  - DVC stages train_ganymede_multihorizon and train_3w_full for reproducible production sweeps
  - Decision D#41 documenting StratifiedGroupKFoldCV → TemporalSplitCV switch for 3W production
  - 5 new integration tests (TemporalSplitCV sizes/overlap/ordering, config horizons/modes)
key_files:
  - dvc.yaml
  - .gsd/DECISIONS.md
  - tests/test_production.py
key_decisions:
  - "D#41: 3W production uses TemporalSplitCV(train_ratio=0.7) — folds_clf_02.csv is v1.x format with 0/1568 instance ID overlap with v2.0.0 parquets"
patterns_established:
  - "Production DVC stages have no outs: since result directories are already tracked by baseline stages (avoids DVC duplicate output error)"
observability_surfaces:
  - "`python -c \"import yaml; print(list(yaml.safe_load(open('dvc.yaml'))['stages'].keys()))\"` — verify all 11 stages present"
  - "`grep '41' .gsd/DECISIONS.md` — verify D#41 recorded"
  - "`pytest tests/test_production.py -v` — 14 tests total (9 from T01 + 5 new)"
duration: 15m
verification_result: passed
completed_at: 2026-03-16
blocker_discovered: false
---

# T03: DVC stages, D#41 decision, test suite verification

**Added DVC stages for production sweeps, recorded D#41 (TemporalSplitCV for 3W), and verified full test suite passes (230 passed, 0 failed)**

## What Happened

1. Added `train_ganymede_multihorizon` stage to `dvc.yaml` — cmd runs `run_production_ganymede.py --device cuda`, depends on the sweep script, all model source, training infrastructure, and config files. No `outs:` declared because result directories (`results/lstm/`, etc.) are already outputs of the baseline training stages; DVC disallows two stages producing the same output.

2. Added `train_3w_full` stage to `dvc.yaml` — same pattern: cmd runs `run_production_3w.py --device cuda`, depends on script + models + training + configs. No `outs:` for the same reason (results overwrite baseline `3w.json` files).

3. Appended D#41 to `.gsd/DECISIONS.md` documenting the StratifiedGroupKFoldCV → TemporalSplitCV switch for 3W production. This supersedes D#3 (which chose folds_clf_02.csv) because that file is v1.x format with zero instance ID overlap against v2.0.0 parquets.

4. Added 5 new tests to `tests/test_production.py`:
   - `TestTemporalSplitOnLargeDataset::test_temporal_split_sizes_700_300` — 1000 samples → 700/300
   - `TestTemporalSplitOnLargeDataset::test_temporal_split_no_overlap` — no train/val index overlap
   - `TestTemporalSplitOnLargeDataset::test_temporal_split_ordering` — all train indices precede val
   - `TestGanymedeMultiHorizonConfig::test_ganymede_config_horizons` — [7,14,30,90] in config
   - `TestGanymedeMultiHorizonConfig::test_ganymede_config_modes` — per_well + multi_well in config

5. Full test suite: **230 passed, 8 skipped, 0 failed** (exceeds ≥217 target). The 8 skips are TimesFM/TiRex tests that require those FM libraries (not installed locally; expected).

## Verification

- `grep "train_ganymede_multihorizon" dvc.yaml` — ✅ stage exists at line 87
- `grep "train_3w_full" dvc.yaml` — ✅ stage exists at line 98
- `grep "41" .gsd/DECISIONS.md` — ✅ D#41 recorded
- `pytest tests/test_production.py -v` — ✅ 14 passed (9 T01 + 5 new)
- `pytest tests/ -v` — ✅ 230 passed, 8 skipped, 0 failed
- DVC YAML validates: `python -c "import yaml; ..."` confirms 11 stages including both new ones
- `dvc status` cannot run (no `.dvc/` directory initialized in worktree) — stages are correctly declared in `dvc.yaml` and YAML parses cleanly

### Slice-level verification status (T03 = final task of S03):
- ✅ `pytest tests/test_production.py -v` — 14 passed
- ⚠️ `python -m offshore_dl.run_experiment --model lstm --dataset ganymede --horizon 7 ...` — requires PYTHONPATH override in worktree; works with `PYTHONPATH=$(pwd)/src:$PYTHONPATH`
- ✅ `dvc.yaml` has both new stages
- ✅ `pytest tests/ -v` — 230 passed, 0 failed

## Diagnostics

- `python -c "import yaml; print(list(yaml.safe_load(open('dvc.yaml'))['stages'].keys()))"` — lists all 11 DVC stages
- `pytest tests/test_production.py -v` — runs all 14 production tests
- `grep -n "train_ganymede_multihorizon\|train_3w_full" dvc.yaml` — shows stage locations

## Deviations

- DVC stages have no `outs:` entries (plan considered this and chose the "no outs" approach since result dirs are shared with baseline stages)
- `dvc status` verification skipped — no `.dvc/` directory in worktree; pipeline defined declaratively in `dvc.yaml`
- Added 5 new tests instead of 3: split the TemporalSplitCV test into 3 focused tests (sizes, overlap, ordering) for better failure diagnostics

## Known Issues

- 3 tests in `test_production.py` (horizon_mode_naming, per_well_mode_naming, fast_path_uses_windows_attr) require `PYTHONPATH=$(pwd)/src` to pick up worktree-local code instead of pip-installed version from main repo (known from T01)

## Files Created/Modified

- `dvc.yaml` — added `train_ganymede_multihorizon` and `train_3w_full` stages (no outs)
- `.gsd/DECISIONS.md` — appended D#41 (TemporalSplitCV for 3W production)
- `tests/test_production.py` — added 5 new tests (TemporalSplitCV split verification, config validation)
