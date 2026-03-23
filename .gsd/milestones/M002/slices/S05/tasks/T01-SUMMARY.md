---
id: T01
parent: S05
milestone: M002
provides:
  - 6-model comparison pipeline (ALL_MODELS includes timesfm + tirex)
  - Correct CDF error_mean metric extraction (key stripping fix)
  - JSON-serializable statistical test output (bool significant fields)
  - Regenerated reports with 6 models and Friedman p=0.038
key_files:
  - src/offshore_dl/analysis/compare.py
  - tests/test_analysis.py
  - reports/ganymede_comparison.tex
  - reports/cdf_comparison.tex
  - reports/statistical_tests.json
key_decisions:
  - Wrapped numpy.bool_ in bool() for JSON serialization instead of using default=str
patterns_established:
  - Use k[:-5] instead of k.replace("_mean", "") when stripping suffixes inside endswith guards
observability_surfaces:
  - reports/statistical_tests.json — machine-readable test results with native bool significant fields
  - reports/comparison_summary.md — human-readable overview
  - logger.info per output file generated; status=insufficient_folds for tracks without fold data
duration: 10m
verification_result: passed
completed_at: 2026-03-16
blocker_discovered: false
---

# T01: Fix 3 bugs in compare.py and expand to 6-model comparison

**Fixed ALL_MODELS (4→6), CDF key stripping bug, and numpy.bool_ serialization — Friedman p=0.038 achieved**

## What Happened

Applied 3 planned bug fixes plus one additional fix discovered during execution:

1. **ALL_MODELS expanded** — added `"timesfm"` and `"tirex"` to the model registry, enabling 6-model tables and statistical tests.

2. **Key stripping fix** — replaced `k.replace("_mean", "")` with `k[:-5]` inside the `endswith("_mean")` guard. This fixes CDF's `error_mean_mean` key being incorrectly stripped to `"error"` instead of `"error_mean"`.

3. **`default=str` removed** — removed the `default=str` kwarg from `json.dumps` in `main()`. This kwarg was masking a deeper issue: scipy returns `numpy.bool_` from comparison operators, which isn't JSON-serializable. The `default=str` silently converted these to strings `"True"`/`"False"`.

4. **numpy.bool_ → bool() wrapping** (unplanned fix) — added `bool()` wrapping around `p_value < 0.05` in both Wilcoxon and Friedman result dicts. Without this, removing `default=str` caused a `TypeError: Object of type bool_ is not JSON serializable`. This is the correct fix: cast at the source rather than masking at serialization.

Updated tests: added timesfm/tirex to `test_load_all_results`, added `test_timesfm_missing_3w` and `test_tirex_missing_3w`, and added `test_significant_is_bool` for JSON round-trip verification. 19 tests pass (was 16).

## Verification

All task-level checks pass:
- `grep -E "timesfm|tirex" reports/ganymede_comparison.tex` → both models present ✓
- `grep -E "timesfm|tirex" reports/cdf_comparison.tex` → both models present ✓
- `python3 -c "...assert isinstance(f['significant'], bool); assert f['p_value'] < 0.05..."` → OK: p=0.0382, significant=True ✓
- `grep -i "error mean" reports/cdf_comparison.tex` → header says "Error Mean" ✓
- `pytest tests/test_analysis.py -v` → 19 passed ✓

Slice-level verification (intermediate — T02 not yet done):
- V1 6-model ganymede: PASS ✓
- V2 6-model cdf: PASS ✓
- V3 Friedman bool+sig: PASS ✓
- V4 CDF error_mean header: PASS ✓
- V5 new tables exist: FAIL (expected — T02 scope)
- V6 diagnostic check: PASS ✓

## Diagnostics

- `reports/statistical_tests.json` — inspect `ganymede.friedman.p_value` and `ganymede.friedman.significant` for the key milestone metric
- Tracks with insufficient fold data report `status: insufficient_folds` (3W, CDF) rather than crashing
- `reports/comparison_summary.md` — human-readable summary of all 6 models across all tracks

## Deviations

- **Added `bool()` wrapping to Wilcoxon and Friedman significant fields** — the plan specified only removing `default=str`, but scipy's `numpy.bool_` is not JSON-serializable. Wrapping in `bool()` at the source is the correct fix, producing native Python booleans that survive `json.dumps` without a fallback serializer.

## Known Issues

None.

## Files Created/Modified

- `src/offshore_dl/analysis/compare.py` — 3 planned fixes + bool() wrapping for numpy.bool_ (5 edits total)
- `tests/test_analysis.py` — 3 new tests (timesfm_missing_3w, tirex_missing_3w, significant_is_bool), 1 updated test
- `reports/ganymede_comparison.tex` — regenerated with 6 models
- `reports/cdf_comparison.tex` — regenerated with 6 models and correct Error Mean column
- `reports/3w_comparison.tex` — regenerated (unchanged content, FMs have no 3W results)
- `reports/statistical_tests.json` — regenerated with boolean significant fields and Friedman p=0.038
- `reports/comparison_summary.md` — regenerated with 6-model summaries
- `.gsd/milestones/M002/slices/S05/tasks/T01-PLAN.md` — added Observability Impact section
- `.gsd/milestones/M002/slices/S05/S05-PLAN.md` — T01 marked done, added diagnostic verification step
- `.gsd/STATE.md` — next action updated to T02
