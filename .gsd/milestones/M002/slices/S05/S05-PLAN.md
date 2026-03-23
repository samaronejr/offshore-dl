# S05: Publication Output Refresh

**Goal:** Regenerate all publication LaTeX tables with production results from all 6 models, including new multi-horizon and per-well comparison tables, with statistically significant p-values (Friedman p<0.05 on Ganymede).

**Demo:** `python -m offshore_dl.analysis.compare --results-dir results --output-dir reports` produces 7 files in `reports/`: the 3 existing track tables (now with 6 models), 2 new tables (multi-horizon, per-well), an updated summary, and a corrected `statistical_tests.json` with boolean `significant` fields and Friedman p<0.05 on Ganymede.

## Must-Haves

- `ALL_MODELS` includes all 6 architectures (lstm, deeponet, patchtst, chronos, timesfm, tirex)
- CDF table displays `error_mean` column correctly (not `error`)
- `statistical_tests.json` has boolean `significant` fields (not string `"False"`)
- Ganymede Friedman test yields p<0.05 (with 6 models providing enough statistical power)
- `reports/ganymede_multihorizon_comparison.tex` exists with 4 horizon columns (7d/14d/30d/90d)
- `reports/ganymede_perwell_comparison.tex` exists showing per-well vs multi-well MAE
- Both new tables degrade gracefully when only LSTM has h* files
- All existing tests pass plus new tests for 6-model registry, bool significant, and new tables

## Proof Level

- This slice proves: final-assembly (publication output from all prior slices)
- Real runtime required: no (reads JSON files only — no GPU, no FM deps)
- Human/UAT required: yes (LaTeX visual inspection in COPPE template by advisor)

## Verification

```bash
# Run the comparison pipeline
PYTHONPATH=src:$PYTHONPATH python -m offshore_dl.analysis.compare --results-dir results --output-dir reports

# Verify 6-model output in existing tables
grep -E "timesfm|tirex" reports/ganymede_comparison.tex   # must appear
grep -E "timesfm|tirex" reports/cdf_comparison.tex        # must appear

# Verify Friedman significance (bool, not string)
python3 -c "import json; t=json.load(open('reports/statistical_tests.json')); f=t['ganymede']['friedman']; assert isinstance(f['significant'], bool); assert f['p_value'] < 0.05; print('OK: p=', f['p_value'], 'significant=', f['significant'])"

# Verify CDF column fix
grep -i "error mean" reports/cdf_comparison.tex   # header must say "Error Mean"
grep -v "—" reports/cdf_comparison.tex | grep -i "error"  # cells must have values, not dashes

# Verify new tables exist and have content
test -f reports/ganymede_multihorizon_comparison.tex
test -f reports/ganymede_perwell_comparison.tex
grep -E "7d|14d|30d|90d" reports/ganymede_multihorizon_comparison.tex

# Run test suite
PYTHONPATH=src:$PYTHONPATH pytest tests/test_analysis.py -v
# Expected: all tests pass (16 existing updated + new)

# Full suite smoke check
PYTHONPATH=src:$PYTHONPATH pytest tests/ -v --tb=short 2>&1 | tail -5

# Diagnostic: verify failure-path outputs and structured error state
python3 -c "
import json
t = json.load(open('reports/statistical_tests.json'))
# 3W and CDF should report insufficient_folds (graceful failure, not crash)
for track in ['3w', 'cdf']:
    status = t.get(track, {}).get('status', 'has_tests')
    print(f'{track}: status={status}')
# Ganymede must have full test results
g = t['ganymede']
assert 'wilcoxon_pairwise' in g, 'Missing wilcoxon tests'
assert 'friedman' in g, 'Missing friedman test'
print(f'ganymede: {g[\"n_models\"]} models, friedman p={g[\"friedman\"][\"p_value\"]:.4f}')
"
```

## Observability / Diagnostics

- Runtime signals: `logger.info` messages per output file generated; `logger.warning` for missing h* files per model
- Inspection surfaces: `reports/statistical_tests.json` — machine-readable statistical results; `reports/comparison_summary.md` — human-readable overview
- Failure visibility: missing result files produce `WARNING` logs (not crashes); `n_folds: 0` in result JSON means empty CV splits

## Integration Closure

- Upstream surfaces consumed: `results/{model}/{track}.json` from S01–S04; `results/{model}/ganymede_h{H}_{mode}.json` from S03 (LSTM only currently)
- New wiring introduced: `load_multihorizon_results()` and `load_perwell_results()` read S03's horizon-aware filenames; two new LaTeX generators added to `main()`
- What remains before the milestone is truly usable end-to-end: GPU production runs of `run_production_ganymede.py --device cuda` for non-LSTM models (populates the h* files), then re-run `compare.py` to regenerate tables with full data

## Tasks

- [x] **T01: Fix 3 bugs in compare.py and expand to 6-model comparison** `est:30m`
  - Why: The existing pipeline excludes TimesFM and TiRex from all tables, corrupts CDF metric keys, and serializes booleans as strings — all three bugs must be fixed before new features or before the pipeline produces correct publication output
  - Files: `src/offshore_dl/analysis/compare.py`, `tests/test_analysis.py`
  - Do: (1) Change `ALL_MODELS` to include `"timesfm"` and `"tirex"`; (2) Fix `k.replace("_mean", "")` → `k[:-5]` after the `endswith("_mean")` guard; (3) Remove `default=str` from `json.dumps` call in `main()`; (4) Update test assertions for 6-model registry; (5) Add test for `isinstance(significant, bool)` in statistical_tests.json
  - Verify: `PYTHONPATH=src:$PYTHONPATH python -m offshore_dl.analysis.compare --results-dir results --output-dir reports` succeeds; `grep -E "timesfm|tirex" reports/ganymede_comparison.tex` finds matches; `python3 -c "import json; t=json.load(open('reports/statistical_tests.json')); assert isinstance(t['ganymede']['friedman']['significant'], bool); assert t['ganymede']['friedman']['p_value'] < 0.05"` exits 0; `PYTHONPATH=src:$PYTHONPATH pytest tests/test_analysis.py -v` all pass
  - Done when: All 3 existing track tables include 6 models; Friedman p<0.05; `significant` is bool; CDF Error Mean column has values (not dashes); all tests pass

- [x] **T02: Add multi-horizon and per-well comparison tables** `est:45m`
  - Why: The milestone requires multi-horizon analysis (7d/14d/30d/90d) and per-well vs multi-well comparison tables for the dissertation; these are new table generators that read the h*-named result files from S03
  - Files: `src/offshore_dl/analysis/compare.py`, `tests/test_analysis.py`
  - Do: (1) Add `load_multihorizon_results()` — reads `ganymede_h{H}_multi_well.json` for all models/horizons with Path.exists() guards and logger.warning for missing files; (2) Add `generate_multihorizon_table()` — COPPE LaTeX format, rows=models, cols=horizons, bold best per column, includes seasonal naive baseline row; (3) Add `load_perwell_results()` — reads `ganymede_h30_per_well_{well}.json` for models that have them; (4) Add `generate_perwell_table()` — rows=wells, columns=model MAE (multi_well vs per_well), omit columns for models without per_well data; (5) Wire both into `main()` after existing track tables; (6) Add tests: multihorizon loader with synthetic files, perwell loader with synthetic files, table generation assertions, graceful degradation when files missing
  - Verify: `PYTHONPATH=src:$PYTHONPATH python -m offshore_dl.analysis.compare --results-dir results --output-dir reports` produces `reports/ganymede_multihorizon_comparison.tex` and `reports/ganymede_perwell_comparison.tex`; `grep -E "7d|14d|30d|90d" reports/ganymede_multihorizon_comparison.tex` finds all 4 horizons; `PYTHONPATH=src:$PYTHONPATH pytest tests/test_analysis.py -v` all pass; `PYTHONPATH=src:$PYTHONPATH pytest tests/ -v --tb=short 2>&1 | tail -5` shows 0 failures
  - Done when: Both new `.tex` files exist with correct COPPE formatting; multi-horizon table has 4 horizon columns; per-well table shows wells as rows; tests cover new loaders and generators; full test suite passes

## Files Likely Touched

- `src/offshore_dl/analysis/compare.py`
- `tests/test_analysis.py`
- `reports/ganymede_comparison.tex` (regenerated)
- `reports/cdf_comparison.tex` (regenerated)
- `reports/3w_comparison.tex` (regenerated)
- `reports/statistical_tests.json` (regenerated)
- `reports/comparison_summary.md` (regenerated)
- `reports/ganymede_multihorizon_comparison.tex` (new)
- `reports/ganymede_perwell_comparison.tex` (new)
