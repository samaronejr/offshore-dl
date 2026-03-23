---
estimated_steps: 8
estimated_files: 2
---

# T02: Add multi-horizon and per-well comparison tables

**Slice:** S05 — Publication Output Refresh
**Milestone:** M002

## Description

Add two new LaTeX table generators to `compare.py` that leverage the horizon-aware result files produced by S03's `run_production_ganymede.py`. These tables are required for the dissertation's multi-horizon degradation analysis and per-well vs multi-well generalization comparison.

**Multi-horizon table:** Rows = models, columns = forecast horizons (7d, 14d, 30d, 90d), cells = MAE. Shows how forecast accuracy degrades with horizon length. Currently only LSTM has h* files — other models show `—`.

**Per-well table:** Rows = wells, columns = models with multi_well MAE and per_well MAE side by side. Shows whether per-well specialization beats cross-well generalization. Only models with per_well result files get columns (currently LSTM only). Uses horizon 30d as the canonical horizon (matches legacy `ganymede.json`).

Both tables must degrade gracefully with missing files (log warnings, show `—` for missing cells).

## Steps

1. Add `load_multihorizon_results()` function to `compare.py`:
   - Signature: `def load_multihorizon_results(results_dir: Path) -> dict[str, dict[int, dict]]`
   - Iterates `ALL_MODELS`, horizons `[7, 14, 30, 90]`
   - For each, checks `results_dir / model / f"ganymede_h{h}_multi_well.json"`
   - If exists, loads and stores in `{model: {horizon: result_dict}}`
   - If missing, `logger.warning("Missing multi-horizon file: %s", path)`
   - Also loads seasonal naive baseline MAE from `results_dir / "baselines" / "ganymede_seasonal_naive_baseline.json"` for the table footer

2. Add `generate_multihorizon_table()` function:
   - Signature: `def generate_multihorizon_table(mh_results: dict, baseline_mae: float | None) -> str`
   - COPPE LaTeX format: `\begin{table}[htbp]`, `\centering`, `\caption`, `\label{tab:ganymede_multihorizon}`
   - Column spec: `l` + `rrrr` (model + 4 horizons)
   - Header row: `Model & 7d & 14d & 30d & 90d \\`
   - Data rows: one per model that has any horizon data. Cell = MAE value from `get_metric_value(result, "mae")`. Bold best value per column.
   - Baseline row below `\midrule`: `Seasonal Naive & {mae} & {mae} & {mae} & {mae}` (same value for all horizons)
   - Uses `\toprule`, `\midrule`, `\bottomrule` (booktabs)
   - Missing values shown as `—`

3. Add `load_perwell_results()` function:
   - Signature: `def load_perwell_results(results_dir: Path) -> tuple[dict[str, dict[str, dict]], dict[str, dict]]`
   - Returns: `(perwell_results, multiwell_results)` where `perwell_results = {model: {well_name: result_dict}}` and `multiwell_results = {model: result_dict}`
   - Uses horizon 30 as canonical: reads `ganymede_h30_per_well_{well}.json` files
   - Discovers well names via `Path.glob("ganymede_h30_per_well_*.json")` for each model
   - Also loads `ganymede_h30_multi_well.json` for the multi_well baseline column
   - Falls back to `ganymede.json` if `ganymede_h30_multi_well.json` doesn't exist (legacy compat)
   - `logger.warning` for models with no per_well files

4. Add `generate_perwell_table()` function:
   - Signature: `def generate_perwell_table(perwell_results: dict, multiwell_results: dict) -> str`
   - COPPE LaTeX format with `\label{tab:ganymede_perwell}`
   - Rows = wells (sorted alphabetically by safe name)
   - For each model with per_well data: two sub-columns `Multi-well MAE` and `Per-well MAE`
   - If only one model has per_well data (LSTM currently), simplify: columns are `Well & Multi-well MAE & Per-well MAE`
   - Multi-well MAE is the same for all wells (from the multi_well result)
   - Per-well MAE is from the per-well result for that specific well
   - Bold the better of multi-well vs per-well per row
   - Missing values shown as `—`

5. Wire into `main()` — after the existing LaTeX table generation loop, add:
   ```python
   # Multi-horizon comparison
   mh_results = load_multihorizon_results(Path(args.results_dir))
   # ... extract baseline MAE ...
   mh_latex = generate_multihorizon_table(mh_results, baseline_mae)
   mh_path = output_dir / "ganymede_multihorizon_comparison.tex"
   mh_path.write_text(mh_latex)
   logger.info("Multi-horizon table saved: %s", mh_path)

   # Per-well comparison
   pw_results, mw_results = load_perwell_results(Path(args.results_dir))
   pw_latex = generate_perwell_table(pw_results, mw_results)
   pw_path = output_dir / "ganymede_perwell_comparison.tex"
   pw_path.write_text(pw_latex)
   logger.info("Per-well table saved: %s", pw_path)
   ```

6. Add new multi-horizon summary section to the comparison_summary.md output in `main()`.

7. Add tests to `tests/test_analysis.py`:
   - `TestMultiHorizon` class:
     - `test_load_multihorizon_results` — calls with real results dir, verifies LSTM has entries for 4 horizons (since smoke test files exist)
     - `test_load_multihorizon_graceful_missing` — models without h* files return empty dicts, no crash
     - `test_generate_multihorizon_table` — generates LaTeX from loaded data, checks `\begin{table}`, horizon column headers, booktabs commands
   - `TestPerWell` class:
     - `test_load_perwell_results` — calls with real results dir, verifies LSTM has well entries
     - `test_load_perwell_graceful_missing` — models without per_well files return empty, no crash
     - `test_generate_perwell_table` — generates LaTeX, checks structure

8. Run full verification:
   ```bash
   PYTHONPATH=src:$PYTHONPATH python -m offshore_dl.analysis.compare --results-dir results --output-dir reports
   PYTHONPATH=src:$PYTHONPATH pytest tests/test_analysis.py -v
   PYTHONPATH=src:$PYTHONPATH pytest tests/ -v --tb=short 2>&1 | tail -5
   ```

## Must-Haves

- [ ] `load_multihorizon_results()` reads h* files and warns on missing
- [ ] `generate_multihorizon_table()` produces valid COPPE LaTeX with 4 horizon columns
- [ ] `load_perwell_results()` reads per_well files and handles missing gracefully
- [ ] `generate_perwell_table()` produces valid COPPE LaTeX with wells as rows
- [ ] Both generators wired into `main()`
- [ ] New tests cover all loaders and generators
- [ ] Full test suite passes (230+ tests, 0 failures)

## Verification

```bash
# Regenerate all reports
PYTHONPATH=src:$PYTHONPATH python -m offshore_dl.analysis.compare --results-dir results --output-dir reports

# New tables exist
test -f reports/ganymede_multihorizon_comparison.tex && echo "multihorizon OK"
test -f reports/ganymede_perwell_comparison.tex && echo "perwell OK"

# Multi-horizon has all 4 columns
grep -E "7d.*14d.*30d.*90d" reports/ganymede_multihorizon_comparison.tex

# Per-well has well names
grep -i "well" reports/ganymede_perwell_comparison.tex

# Both have COPPE formatting
grep "toprule" reports/ganymede_multihorizon_comparison.tex
grep "toprule" reports/ganymede_perwell_comparison.tex

# Tests
PYTHONPATH=src:$PYTHONPATH pytest tests/test_analysis.py -v
PYTHONPATH=src:$PYTHONPATH pytest tests/ -v --tb=short 2>&1 | tail -5
```

## Inputs

- `src/offshore_dl/analysis/compare.py` — T01's output with 6-model ALL_MODELS and 3 bug fixes applied
- `tests/test_analysis.py` — T01's output with updated 6-model tests
- `results/lstm/ganymede_h{7,14,30,90}_multi_well.json` — LSTM multi-horizon results from S03 smoke test (on disk)
- `results/lstm/ganymede_h{7,14,30,90}_per_well_{well}.json` — LSTM per-well results from S03 smoke test (28 files on disk, 7 wells × 4 horizons)
- `results/baselines/ganymede_seasonal_naive_baseline.json` — naive baseline (on disk)
- Other models only have `results/{model}/ganymede.json` (flat) — no h* files; loaders must handle this gracefully

## Expected Output

- `src/offshore_dl/analysis/compare.py` — 4 new functions added (`load_multihorizon_results`, `generate_multihorizon_table`, `load_perwell_results`, `generate_perwell_table`), `main()` updated to call them
- `tests/test_analysis.py` — 6+ new tests in `TestMultiHorizon` and `TestPerWell` classes
- `reports/ganymede_multihorizon_comparison.tex` — new COPPE LaTeX table
- `reports/ganymede_perwell_comparison.tex` — new COPPE LaTeX table
- `reports/comparison_summary.md` — updated with multi-horizon section

## Observability Impact

- **New signals:** `logger.warning` for each missing `ganymede_h{H}_multi_well.json` and `ganymede_h30_per_well_*.json` file per model (25 total for 5 models without h* files); `logger.info` for each new .tex file written
- **Inspection surfaces:** `reports/comparison_summary.md` gains multi-horizon and per-well markdown sections; `reports/ganymede_multihorizon_comparison.tex` and `reports/ganymede_perwell_comparison.tex` are inspectable LaTeX artifacts
- **Failure state visibility:** Missing h* files produce WARNING logs (not crashes); models without data are silently omitted from tables; empty per-well results produce a LaTeX comment placeholder (`% No per-well results available.`)
- **How to verify later:** `grep WARNING` in compare.py output; check that both .tex files exist and contain `\begin{table}`; run `pytest tests/test_analysis.py -k "MultiHorizon or PerWell" -v` for targeted validation
