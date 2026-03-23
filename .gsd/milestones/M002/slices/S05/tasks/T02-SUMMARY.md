---
id: T02
parent: S05
milestone: M002
provides:
  - Multi-horizon comparison table (7d/14d/30d/90d MAE) for Ganymede forecasting
  - Per-well vs multi-well comparison table (h=30d) showing specialization vs generalization
  - Updated comparison_summary.md with multi-horizon and per-well sections
key_files:
  - src/offshore_dl/analysis/compare.py
  - tests/test_analysis.py
  - reports/ganymede_multihorizon_comparison.tex
  - reports/ganymede_perwell_comparison.tex
  - reports/comparison_summary.md
key_decisions:
  - Used em-dash (---) in LaTeX cells for missing values instead of \textemdash for simpler source
  - Single-model per-well layout (Well / Multi-well MAE / Per-well MAE) when only one model has per_well data; multi-model layout with \multicolumn headers when multiple models have data
  - load_baseline_mae() extracted as separate helper rather than inlined in main() for testability
  - Canonical horizon h=30 for per-well comparison (matches legacy ganymede.json evaluation)
patterns_established:
  - Horizon-aware file naming: ganymede_h{H}_{mode}.json (multi_well or per_well_{well})
  - Per-well well name extraction via stem[len(prefix):] after glob discovery
  - Graceful degradation pattern: log warning + skip missing files, never crash
observability_surfaces:
  - logger.warning for each missing h* file per model (20 warnings expected for 5 models × 4 horizons)
  - logger.warning for models without per-well files (5 warnings expected)
  - logger.info for each output file written (2 new: multihorizon + perwell tables)
  - reports/comparison_summary.md multi-horizon and per-well sections for human inspection
duration: 15m
verification_result: passed
completed_at: 2026-03-16
blocker_discovered: false
---

# T02: Add multi-horizon and per-well comparison tables

**Added 4 new functions (load_multihorizon_results, generate_multihorizon_table, load_perwell_results, generate_perwell_table) producing two new COPPE LaTeX tables for the dissertation's horizon degradation and per-well generalization analysis**

## What Happened

Implemented the full plan:
1. `load_multihorizon_results()` iterates ALL_MODELS × [7,14,30,90] horizons, reads `ganymede_h{h}_multi_well.json` files, warns on missing. Currently only LSTM has data → other models absent from dict.
2. `load_baseline_mae()` reads seasonal naive baseline for the table footer.
3. `generate_multihorizon_table()` produces COPPE LaTeX with `lrrrr` column spec, booktabs, bold best per column, and a `\midrule`-separated baseline row.
4. `load_perwell_results()` discovers per-well files via glob, extracts well names from filenames. Falls back from `ganymede_h30_multi_well.json` to `ganymede.json` for the multi-well baseline.
5. `generate_perwell_table()` produces simplified single-model layout (currently LSTM only). Bolds the better of multi-well vs per-well per row. Ready for multi-model layout when other models get per-well runs.
6. Both wired into `main()` after existing LaTeX loop.
7. `comparison_summary.md` updated with markdown tables for multi-horizon and per-well sections.
8. 12 new tests in TestMultiHorizon (6) and TestPerWell (6) classes.

## Verification

All checks passed:
- **Report generation**: `python -m offshore_dl.analysis.compare --results-dir results --output-dir reports` succeeded
- **File existence**: `reports/ganymede_multihorizon_comparison.tex` ✓, `reports/ganymede_perwell_comparison.tex` ✓
- **Horizon columns**: `grep "7d.*14d.*30d.*90d"` matched header row
- **Well names**: Z01Z through Z08 present in per-well table
- **COPPE formatting**: `\toprule`, `\midrule`, `\bottomrule` in both tables
- **Graceful degradation**: 20 WARNING logs for missing h* files (5 models × 4 horizons), 5 WARNING logs for missing per-well files — no crashes
- **Test suite**: 31/31 test_analysis.py tests pass; 245/245 full suite pass, 0 failures
- **Slice-level checks**: timesfm/tirex in ganymede + cdf tables ✓; Friedman p=0.038 (significant=True, bool) ✓; CDF Error Mean column ✓; failure-path diagnostics (insufficient_folds) ✓

## Diagnostics

- **Inspect multi-horizon table**: `cat reports/ganymede_multihorizon_comparison.tex`
- **Inspect per-well table**: `cat reports/ganymede_perwell_comparison.tex`
- **Check warnings for missing files**: Run compare.py and grep for `WARNING` — expected 25 warnings total for models without h* files
- **Human-readable overview**: `cat reports/comparison_summary.md` — includes multi-horizon and per-well markdown sections
- **Per-well insight**: 5 of 7 wells show per-well MAE beating multi-well MAE (Z02Z is the exception at 6.39 vs 3.32)

## Deviations

- Added `load_baseline_mae()` as a separate helper (plan had it inline in step 2/5) — cleaner API and independently testable
- Added `HORIZONS = [7, 14, 30, 90]` module-level constant (not in plan but consistent with `ALL_MODELS`/`ALL_TRACKS` pattern)
- Used `---` (three dashes) for missing LaTeX cells instead of `—` (em-dash character) — renders identically in LaTeX and avoids Unicode encoding issues

## Known Issues

- Only LSTM has multi-horizon and per-well data — other models show `---` or are absent from tables. This is expected until GPU production runs populate h* files for other models.
- Multi-horizon baseline row shows same MAE for all horizons (seasonal naive is horizon-independent) — could be misleading; advisor should review.

## Files Created/Modified

- `src/offshore_dl/analysis/compare.py` — Added HORIZONS constant, 4 new functions (load_multihorizon_results, load_baseline_mae, generate_multihorizon_table, load_perwell_results, generate_perwell_table), updated main() with multi-horizon/per-well generation and expanded summary sections
- `tests/test_analysis.py` — Added 12 new tests in TestMultiHorizon (6) and TestPerWell (6) classes, updated imports
- `reports/ganymede_multihorizon_comparison.tex` — New COPPE LaTeX table (regenerated)
- `reports/ganymede_perwell_comparison.tex` — New COPPE LaTeX table (regenerated)
- `reports/comparison_summary.md` — Updated with multi-horizon and per-well sections (regenerated)
