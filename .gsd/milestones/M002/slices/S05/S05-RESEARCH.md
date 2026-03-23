# S05: Publication Output Refresh — Research

**Date:** 2026-03-16
**Slice risk:** low
**Depends on:** S02, S03

## Summary

S05 is a targeted update to `src/offshore_dl/analysis/compare.py` plus three new output
generators for multi-horizon and per-well tables. The core work is well-scoped: one file
owns everything, the patterns are established, and the required result files already exist
on disk from S02 and S03.

There are three bugs to fix alongside the feature additions: `ALL_MODELS` omits
`timesfm`/`tirex` (so those two models never appear in any table today); the `all_metrics`
dict strips the wrong suffix from compound keys like `error_mean_mean` (producing `"error"`
instead of `"error_mean"`); and the `significant` field in `statistical_tests.json` is
serialised as the string `"False"` instead of a JSON boolean. Fixing the first bug alone
will push the Ganymede Friedman test to p = 0.038 (< 0.05), satisfying the "statistically
significant comparison" milestone success criterion.

The multi-horizon and per-well tables are additive: new loader functions read the
`ganymede_h{H}_{mode}.json` files produced by `run_production_ganymede.py`. For the
present state of results only LSTM has a full 32-file sweep from S03's smoke test; other
models only have the legacy flat `ganymede.json`. The loaders must be tolerant: present
what's available, fall back gracefully for missing files, and emit a clear log warning so
the gap is visible. The existing `reports/` structure stays intact — new `.tex` files are
additive only.

## Recommendation

Make four targeted changes to `compare.py`, add two new table generators, and wire them
into `main()`. Do not restructure the existing loaders or comparison logic — the current
design is clean and the tests cover it. Run `python -m offshore_dl.analysis.compare` to
regenerate all `reports/` artefacts and verify the output visually. Update
`tests/test_analysis.py` with assertions for the new tables and for the 6-model registry.

## Implementation Landscape

### Key Files

- `src/offshore_dl/analysis/compare.py` — the only file that changes; contains `ALL_MODELS`,
  `load_all_results()`, `build_comparison_table()`, `run_statistical_tests()`,
  `generate_latex_table()`, and `main()`. ~300 lines.

- `tests/test_analysis.py` — 16 passing tests that cover the existing 4-model behaviour.
  Three tests need updating after `ALL_MODELS` expands to 6 (`test_load_all_results`,
  `test_chronos_missing_3w`), and new tests are needed for the multi-horizon and per-well
  functions plus the bool-significant fix. Current pass rate: 16/16.

- `reports/` — output directory; currently holds 5 files from the CPU baseline run
  (`3w_comparison.tex`, `ganymede_comparison.tex`, `cdf_comparison.tex`,
  `comparison_summary.md`, `statistical_tests.json`). S05 adds two new `.tex` files.

- `results/{model}/` — input files. What exists on disk right now:
  - LSTM: `3w.json`, `cdf.json`, `ganymede.json` + full 32-file sweep
    (`ganymede_h{7,14,30,90}_{multi_well,per_well_*}.json`)
  - DeepONet, PatchTST: `3w.json`, `cdf.json`, `ganymede.json` (no h* files)
  - Chronos, TimesFM, TiRex: `cdf.json`, `ganymede.json` (no 3w, no h* files)
  - `results/baselines/`: three naive baseline JSONs (already loaded correctly)

### Concrete Changes Required

**Change 1 — Expand `ALL_MODELS` (1 line)**

```python
# Before
ALL_MODELS = ["lstm", "deeponet", "patchtst", "chronos"]
# After
ALL_MODELS = ["lstm", "deeponet", "patchtst", "chronos", "timesfm", "tirex"]
```

Effect: all four functions that iterate `ALL_MODELS` immediately include the two FMs.
With 6 models on Ganymede, the Friedman test yields p = 0.038 (verified locally). The
`run_statistical_tests()` loop already handles models gracefully when their fold count
is < 2.

**Change 2 — Fix `all_metrics` suffix-strip bug in `build_comparison_table()` (~3 lines)**

```python
# Before (strips ALL occurrences of _mean — breaks error_mean_mean → "error")
clean_key = k.replace("_mean", "")

# After (strips only the trailing _mean suffix)
clean_key = k[:-5]  # safe because we already checked k.endswith("_mean")
```

Effect: CDF tables now display `error_mean`, `error_p50`, `error_p95` correctly instead
of `error`, `error_p50`, `error_p95` (where only the first column was wrong). The primary
metric extraction via `get_metric_value()` was never affected by this bug — only the
display columns in the table.

**Change 3 — Fix `significant` serialisation bug in `run_statistical_tests()` (0 code changes needed)**

The bug is in `main()` JSON serialisation: `json.dumps(test_results, indent=2, default=str)`
— the `default=str` coerces `True`/`False` booleans to string representations when they
appear as values. Fix: drop `default=str` and replace the `"significant": bool` field
with a proper Python bool (it already is a bool — the `default=str` converter is what
corrupts it). Alternatively, cast: `"significant": bool(p_value < 0.05)` already produces
a bool; the fix is in the `json.dumps` call:

```python
# Before
json_path.write_text(json.dumps(test_results, indent=2, default=str))
# After
json_path.write_text(json.dumps(test_results, indent=2))
```

Any non-serialisable types (none exist in the test results dict) would surface as a
`TypeError` which is preferable to silent string coercion.

**Change 4 — Add `load_multihorizon_results()` (new function, ~35 lines)**

Loads `results/{model}/ganymede_h{H}_multi_well.json` for all models and horizons.
Returns a nested dict `{model: {horizon: result_dict}}`. Uses `Path.glob` to discover
available files without requiring a complete matrix — logs a `WARNING` for missing
combinations so the gap is visible but not fatal.

Pattern to follow: mirrors `load_all_results()` structure; use `get_metric_value()` for
extraction (no new logic needed).

**Change 5 — Add `generate_multihorizon_table()` (new function, ~60 lines)**

Generates a COPPE-format LaTeX table: rows = models, columns = horizons (7d / 14d / 30d /
90d), cell value = MAE. Bold the best model per column (horizon). Includes a text row
for the seasonal naive baseline (MAE ≈ 43).

Output file: `reports/ganymede_multihorizon_comparison.tex`

**Change 6 — Add `load_perwell_results()` and `generate_perwell_table()` (new functions, ~70 lines total)**

`load_perwell_results()` loads all `ganymede_h30_per_well_{well}.json` files for models
that have them, returns `{model: {well: result_dict}}`. H30 is chosen as the canonical
horizon for per-well vs multi-well comparison (the representative mid-range horizon; also
the source of the legacy `ganymede.json` copy).

`generate_perwell_table()` generates a LaTeX table: rows = wells, columns = models
(multi_well MAE vs per_well MAE for each model that has per_well results). For models
without per_well results, the column is omitted. This makes the table gracefully degrade
when only LSTM has per_well data.

Output file: `reports/ganymede_perwell_comparison.tex`

**Change 7 — Update `main()` (~10 lines)**

Wire the new table generators after the existing track tables. Add log messages per new
output file. The new functions produce their own `.tex` files independently of the
existing flow.

### Build Order

1. Fix `ALL_MODELS` — immediately enables 6-model comparison and Friedman p < 0.05
2. Fix `all_metrics` strip bug — unblocks correct CDF column display
3. Fix `default=str` — fixes `statistical_tests.json` serialisation
4. Add `load_multihorizon_results()` + `generate_multihorizon_table()`
5. Add `load_perwell_results()` + `generate_perwell_table()`
6. Update `main()` to call new generators
7. Update `tests/test_analysis.py` with new assertions
8. Run `python -m offshore_dl.analysis.compare` and verify outputs

Steps 1–3 are independent one-liners. Steps 4–6 build on each other in that order.
Step 7 is best done in parallel with steps 4–6 (write the test, then implement).

### Verification Approach

```bash
# Run the comparison pipeline
PYTHONPATH=src:$PYTHONPATH python -m offshore_dl.analysis.compare --results-dir results --output-dir reports

# Verify 6-model output
grep -E "timesfm|tirex" reports/ganymede_comparison.tex   # must appear
grep -E "timesfm|tirex" reports/cdf_comparison.tex        # must appear

# Verify Friedman significance
python3 -c "import json; t=json.load(open('reports/statistical_tests.json')); f=t['ganymede']['friedman']; print(f['p_value'], f['significant'])"
# Expected: 0.0382 True  (bool, not string)

# Verify new tables exist
ls reports/ganymede_multihorizon_comparison.tex   # new
ls reports/ganymede_perwell_comparison.tex        # new

# Verify multi-horizon table has all 4 horizon columns
grep -E "7d|14d|30d|90d" reports/ganymede_multihorizon_comparison.tex

# Verify all_metrics bug fix (error_mean should appear, not "error")
grep "error_mean" reports/cdf_comparison.tex   # column header must say "Error Mean"

# Run test suite
PYTHONPATH=src:$PYTHONPATH pytest tests/test_analysis.py -v
# Expected: all tests pass (16 existing + new)

# Full suite smoke check
PYTHONPATH=src:$PYTHONPATH pytest tests/ -v --tb=short 2>&1 | tail -5
```

## Constraints

- `compare.py` runs locally (Python 3.13, no FM deps needed — it only reads JSON files)
- No new dependencies required — `scipy`, `numpy`, `pathlib` are all already in use
- Multi-horizon and per-well tables must degrade gracefully when only LSTM has h* files;
  the GPU production runs haven't happened for other models yet
- COPPE LaTeX output must use `\toprule` / `\midrule` / `\bottomrule` (booktabs), `\textbf{}`
  for best values, `\label{tab:...}` and `\caption{...}` — match the existing pattern in
  `generate_latex_table()`
- Horizon 30d is the canonical horizon for per-well comparison (matches legacy `ganymede.json`)

## Common Pitfalls

- **`k.replace("_mean", "")`** — replaces all occurrences; use `k[:-5]` after the
  `k.endswith("_mean")` guard instead. Already identified as the root cause of the CDF
  column display bug.

- **`json.dumps(..., default=str)` corrupts booleans** — Python's `json` module serialises
  `bool` correctly without `default=str`; the `default=str` was added defensively but
  corrupts booleans by converting `False` → `"False"`. Drop it; if a non-serialisable
  object surfaces, the `TypeError` is more useful than silent string coercion.

- **`significant` field in Wilcoxon pairwise already returns bool** — the value
  `p_value < 0.05` is a Python bool; it's the `default=str` serialiser that breaks it,
  not the comparison itself. No change needed in `run_statistical_tests()`.

- **Missing h* files for non-LSTM models** — `load_multihorizon_results()` must not crash
  when `ganymede_h7_multi_well.json` doesn't exist for deeponet/patchtst/chronos/timesfm/tirex.
  Use `path.exists()` check and `logger.warning()` for each missing file. The table will
  show only LSTM rows for multi-horizon until GPU production runs complete.

- **Per-well H30 naming** — files are `ganymede_h30_per_well_49_22-Z01Z.json` (safe well
  names with `/` replaced by `_`). The reverse mapping (safe → display) is not needed
  for the table; use the safe name directly.

- **`statistical_tests.json` `significant` field type test** — update or add a test that
  asserts `isinstance(sig, bool)` after the fix; without this the regression is invisible
  (the file looks correct to the human eye).
