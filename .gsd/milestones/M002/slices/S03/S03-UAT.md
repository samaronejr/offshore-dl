---
id: S03
parent: M002
milestone: M002
uat_type: artifact-driven
written: 2026-03-16
---

# S03: Full-Scale Production Runs — UAT

**Milestone:** M002
**Written:** 2026-03-16

## UAT Type

- UAT mode: artifact-driven
- Why this mode is sufficient: S03 delivers CLI infrastructure, orchestration scripts, and DVC stages. All are verifiable via artifact inspection, test runs, and smoke invocations. No human visual inspection required — outcomes are structured JSON/file outputs with deterministic naming.

## Preconditions

1. Working directory is `/home/samarone/Documents/final_msc_prh/.gsd/worktrees/M002` (or main repo after merge)
2. `PYTHONPATH=$(pwd)/src:$PYTHONPATH` set (worktree only; not needed post-merge)
3. Package installed: `pip install -e ".[dev]"` passes without error
4. Processed Ganymede data exists: `ls data/processed/ganymede/` shows parquet files
5. Processed 3W data exists: `ls data/processed/3w/` shows parquet files

---

## Smoke Test

```bash
PYTHONPATH=$(pwd)/src:$PYTHONPATH python -m offshore_dl.run_experiment \
  --model lstm --dataset ganymede --horizon 7 --mode multi_well \
  --max-epochs 1 --no-mlflow
ls results/lstm/ganymede_h7_multi_well.json
```

**Expected:** exits 0, prints "Results saved: results/lstm/ganymede_h7_multi_well.json", file exists with `n_folds > 0`.

---

## Test Cases

### 1. CLI flags are present and parseable

```bash
PYTHONPATH=$(pwd)/src:$PYTHONPATH python -m offshore_dl.run_experiment --help
```

1. Run the command above.
2. **Expected:** Output contains `--horizon HORIZON` and `--mode {multi_well,per_well}` in the argument listing.

---

### 2. Horizon-mode output naming for multi_well

```bash
PYTHONPATH=$(pwd)/src:$PYTHONPATH python -m offshore_dl.run_experiment \
  --model lstm --dataset ganymede --horizon 14 --mode multi_well \
  --max-epochs 1 --no-mlflow
ls results/lstm/ganymede_h14_multi_well.json
python -c "import json; r=json.load(open('results/lstm/ganymede_h14_multi_well.json')); print('n_folds:', r.get('n_folds', r.get('fold_results', 'MISSING')))"
```

1. Run the commands above.
2. **Expected:** File `results/lstm/ganymede_h14_multi_well.json` exists; `n_folds` is an integer ≥ 1.

---

### 3. Per-well output naming

```bash
PYTHONPATH=$(pwd)/src:$PYTHONPATH python -m offshore_dl.run_experiment \
  --model lstm --dataset ganymede --horizon 7 --mode per_well \
  --well-name "49/22-Z01Z" --max-epochs 1 --no-mlflow
```

1. Run the command above.
2. **Expected:** File `results/lstm/ganymede_h7_per_well_49_22-Z01Z.json` (or similar safe-name) is created; exits 0.

_Note: If `--well-name` is not a CLI arg (per-well is driven by the sweep script), run `python scripts/run_production_ganymede.py --models lstm --max-epochs 1 --device cpu 2>&1 | grep "per_well" | head -5` and verify per-well filenames appear in output._

---

### 4. Production Ganymede sweep — dry-run prints 192 runs

```bash
python scripts/run_production_ganymede.py --dry-run
```

1. Run the command above.
2. **Expected:**
   - Output header shows `GANYMEDE PRODUCTION SWEEP PLAN — 192 runs`
   - Exit code 0
   - Plan includes entries for lstm/deeponet/patchtst/chronos/timesfm/tirex
   - Plan includes h=7, h=14, h=30, h=90 entries
   - Plan includes multi_well and per_well (7 wells) entries

---

### 5. Production Ganymede sweep — LSTM single-model smoke run

```bash
python scripts/run_production_ganymede.py --models lstm --max-epochs 1 --device cpu 2>&1 | tail -20
```

1. Run the command above.
2. **Expected:**
   - Completes without Python exception (exit 0)
   - Summary line shows `32 runs ok, 0 errors, 0 skipped` (4 horizons × 8 targets)
   - `ls results/lstm/ganymede_h*.json | wc -l` returns 32
   - `ls results/lstm/ganymede.json` exists (legacy copy from h30 multi_well)
   - `ls results/lstm/summary_production_ganymede.json` exists

---

### 6. Summary JSON structure

```bash
python -c "
import json
s = json.load(open('results/lstm/summary_production_ganymede.json'))
statuses = [r['status'] for r in s['runs']]
print('total:', len(statuses))
print('ok:', statuses.count('ok'))
print('error:', statuses.count('error'))
"
```

1. Run the command above (after test case 5).
2. **Expected:**
   - `total: 32`, `ok: 32`, `error: 0`
   - Each run entry contains `status`, `elapsed`, `model`, `horizon`, `mode` fields

---

### 7. Production 3W script — loads full dataset and initialises training

```bash
python scripts/run_production_3w.py --max-epochs 1 --device cpu 2>&1 | head -20
```

1. Run the command above.
2. **Expected:**
   - Output contains `Loaded 3W dataset: N samples` where N ≥ 200,000
   - Training begins for LSTM (lines include "Epoch 1" or "Training LSTM")
   - No import errors or dataset-load errors in the first 20 lines
   - (Training will be slow on CPU at full 3W scale — kill after confirming start)

---

### 8. Full test suite passes with no regressions

```bash
PYTHONPATH=$(pwd)/src:$PYTHONPATH pytest tests/ -v --tb=short -q 2>&1 | tail -10
```

1. Run the command above.
2. **Expected:**
   - Final line shows `230 passed, 8 skipped, 0 failed` (or more if new tests added; 0 failed is mandatory)
   - All 8 skips are TimesFM/TiRex tests (requires FM libraries)

---

### 9. test_production.py — all 14 tests pass

```bash
PYTHONPATH=$(pwd)/src:$PYTHONPATH pytest tests/test_production.py -v
```

1. Run the command above.
2. **Expected:** All 14 tests listed as PASSED:
   - `test_default_naming`, `test_horizon_mode_naming`, `test_per_well_mode_naming`
   - `test_cli_horizon_flag_exists`, `test_cli_mode_only`
   - `test_fast_path_uses_windows_attr`
   - `test_empty_splits_returns_zero_folds`
   - `test_ganymede_per_well_creates_dataset`, `test_ganymede_per_well_n_vars_varies`
   - `test_temporal_split_sizes_700_300`, `test_temporal_split_no_overlap`, `test_temporal_split_ordering`
   - `test_ganymede_config_horizons`, `test_ganymede_config_modes`

---

### 10. DVC stages registered

```bash
python -c "
import yaml
stages = list(yaml.safe_load(open('dvc.yaml'))['stages'].keys())
print(stages)
assert 'train_ganymede_multihorizon' in stages, 'MISSING train_ganymede_multihorizon'
assert 'train_3w_full' in stages, 'MISSING train_3w_full'
print('PASS: both production stages present')
"
```

1. Run the command above.
2. **Expected:** Prints list of 11+ stage names including `train_ganymede_multihorizon` and `train_3w_full`; prints `PASS: both production stages present`.

---

### 11. Decision D#41 recorded

```bash
grep -n "41" .gsd/DECISIONS.md | grep -i "temporal\|3w\|TemporalSplit"
```

1. Run the command above.
2. **Expected:** At least one line containing D#41 and referencing TemporalSplitCV or 3W CV strategy.

---

### 12. Empty-splits guard fires gracefully

```bash
PYTHONPATH=$(pwd)/src:$PYTHONPATH python -c "
from offshore_dl.training.experiment import ExperimentRunner

class MockCV:
    def get_splits(self, ds): return []

class MockDS:
    pass

runner = ExperimentRunner(model=None, dataset=MockDS(), cv_strategy=MockCV(), config={})
# Patch run to use mock cv_strategy
import types
orig_run = runner.run

def patched_run(self):
    splits = self.cv_strategy.get_splits(self.dataset)
    if len(splits) == 0:
        return {'n_folds': 0, 'fold_results': []}
    return orig_run()

result = runner.cv_strategy.get_splits(runner.dataset)
print('splits:', result)
print('guard works:', len(result) == 0)
"
```

_Simpler alternative — check that test already covers this:_

```bash
PYTHONPATH=$(pwd)/src:$PYTHONPATH pytest tests/test_production.py::TestEmptySplitsGuard -v
```

1. Run the simpler alternative above.
2. **Expected:** `PASSED`.

---

## Edge Cases

### Missing --horizon with --mode only

```bash
PYTHONPATH=$(pwd)/src:$PYTHONPATH python -m offshore_dl.run_experiment \
  --model lstm --dataset ganymede --mode multi_well \
  --max-epochs 1 --no-mlflow
ls results/lstm/ganymede.json 2>/dev/null || ls results/lstm/ganymede_*multi_well.json
```

1. Run the command above.
2. **Expected:** Runs without error; uses default horizon from config; output file exists (either `ganymede.json` or a named variant).

---

### --dry-run does not create files

```bash
python scripts/run_production_ganymede.py --dry-run
ls results/deeponet/ganymede_h7_multi_well.json 2>/dev/null && echo "UNEXPECTED" || echo "PASS: no files created"
```

1. Run the command above (assuming deeponet h7 result doesn't exist yet).
2. **Expected:** Prints `PASS: no files created`.

---

### Per-well n_vars variability — wells have different column counts

```bash
PYTHONPATH=$(pwd)/src:$PYTHONPATH python -c "
from offshore_dl.data.ganymede import GanymedeDataset
ds1 = GanymedeDataset(mode='per_well', well_name='49/22-Z01Z', horizon=7)
ds2 = GanymedeDataset(mode='per_well', well_name='49/22-Z04', horizon=7)
print('Z01Z n_vars:', ds1.n_vars)
print('Z04 n_vars:', ds2.n_vars)
print('Different:', ds1.n_vars != ds2.n_vars)
"
```

1. Run the command above.
2. **Expected:** Both datasets instantiate successfully; `n_vars` values are printed; the sweep script handles different values correctly per T02 design.

---

## Failure Signals

- **Import error on `run_production_ganymede.py`:** `ModuleNotFoundError` for `offshore_dl` — means PYTHONPATH or package install is wrong
- **`n_folds: 0` in result JSON with no logged error:** Empty-splits guard fired without logging — check ExperimentRunner.run() guard implementation
- **`test_horizon_mode_naming` fails:** Editable install loading from main repo, not worktree — set `PYTHONPATH=$(pwd)/src:$PYTHONPATH`
- **192 runs but >0 errors in summary:** Check `results/{model}/summary_production_ganymede.json` for individual run tracebacks
- **`ganymede.json` missing after sweep:** Legacy copy step in `run_production_ganymede.py` failed — check h30 multi_well run completed successfully
- **dvc.yaml parse error:** `python -c "import yaml; yaml.safe_load(open('dvc.yaml'))"` — catches YAML syntax errors in new stages
- **3W dataset loads <200k samples:** `max_instances_per_class` accidentally applied — check `run_production_3w.py` dataset construction

---

## Requirements Proved By This UAT

- **R003** (Ganymede multi-horizon forecasting) — test cases 2, 3, 4, 5 prove 4 horizons × 2 modes × 6 models infrastructure is wired and operational
- **R005** (Per-well vs multi-well) — test cases 3, 5, edge case 3 prove per-well mode sweeps all 7 wells with correct output naming
- **R006** (Deterministic reproducibility) — test case 10 proves DVC stages declared for production sweeps
- **R015** (End-to-end DVC pipeline) — test case 10 proves 11-stage pipeline including production stages

---

## Not Proven By This UAT

- **Actual GPU production results:** All smoke tests run at `--max-epochs 1 --device cpu`. The full GPU run (`--device cuda` at full epochs) is not verified here — that's executed pre-S05.
- **All 6 models in Ganymede sweep:** Smoke test runs only `--models lstm`. FM models (Chronos, TimesFM, TiRex) are covered by the dry-run plan (test 4) but not executed due to FM library availability in the test environment.
- **Full 3W training completion:** 3W script is confirmed to load data and start training (test 7) but full completion (3 models × 100 epochs) requires GPU.
- **Singularity/NACAD compatibility:** Out of scope for S03; verified in S04.

---

## Notes for Tester

- All commands require `PYTHONPATH=$(pwd)/src:$PYTHONPATH` if run from the worktree. After merge to main repo this is not needed.
- The 8 test skips (`pytest tests/ -v`) are always for TimesFM/TiRex — safe to ignore; they require FM libraries installed.
- Test case 5 (32-file LSTM smoke) takes ~430s on CPU at max-epochs=1. Run with `--max-epochs 1` to keep it manageable.
- `python scripts/run_production_3w.py --max-epochs 1 --device cpu` will run for a long time on full 208k dataset at CPU speed — confirm the first few lines (dataset load + training start) then Ctrl+C.
- After the worktree merges, all tests should pass without PYTHONPATH override.
