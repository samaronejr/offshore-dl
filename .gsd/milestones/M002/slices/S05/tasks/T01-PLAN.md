---
estimated_steps: 6
estimated_files: 2
---

# T01: Fix 3 bugs in compare.py and expand to 6-model comparison

**Slice:** S05 — Publication Output Refresh
**Milestone:** M002

## Description

Three bugs in `src/offshore_dl/analysis/compare.py` prevent correct publication output:

1. **`ALL_MODELS` excludes TimesFM and TiRex** — only 4 models appear in tables. Adding the two FMs to the list immediately enables 6-model Friedman test, which yields p=0.038 (< 0.05) — the milestone's key success criterion.

2. **`all_metrics` key stripping bug** — line in `build_comparison_table()` uses `k.replace("_mean", "")` which replaces ALL occurrences. For keys like `error_mean_mean`, this produces `"error"` instead of `"error_mean"`. The CDF table shows `Error Mean` in the header but `—` in cells because the key doesn't match. Fix: use `k[:-5]` (strip only the trailing `_mean` suffix).

3. **`default=str` in `json.dumps` corrupts booleans** — the `json.dumps(test_results, indent=2, default=str)` call converts Python `True`/`False` to string `"True"`/`"False"` in the JSON output. Fix: remove `default=str`.

## Steps

1. Open `src/offshore_dl/analysis/compare.py` and change line:
   ```python
   ALL_MODELS = ["lstm", "deeponet", "patchtst", "chronos"]
   ```
   to:
   ```python
   ALL_MODELS = ["lstm", "deeponet", "patchtst", "chronos", "timesfm", "tirex"]
   ```

2. In `build_comparison_table()`, find the line inside the `for k, v in agg.items():` loop:
   ```python
   clean_key = k.replace("_mean", "")
   ```
   Change it to:
   ```python
   clean_key = k[:-5]  # strip trailing "_mean" only
   ```
   This is safe because the line is inside an `if k.endswith("_mean")` guard.

3. In `main()`, find:
   ```python
   json_path.write_text(json.dumps(test_results, indent=2, default=str))
   ```
   Change to:
   ```python
   json_path.write_text(json.dumps(test_results, indent=2))
   ```

4. In `tests/test_analysis.py`, update `test_load_all_results` to assert `"timesfm"` and `"tirex"` are in results.

5. In `tests/test_analysis.py`, update `test_chronos_missing_3w` to also verify timesfm and tirex are missing from 3W (they are zero-shot FMs that don't do classification).

6. Add a new test `test_significant_is_bool` in `TestStatisticalTests` that:
   - Runs `load_all_results()` → `run_statistical_tests()`
   - Serializes via `json.dumps(test_results, indent=2)` (no `default=str`)
   - Deserializes and checks that every `significant` field is a Python bool

## Must-Haves

- [ ] `ALL_MODELS` contains exactly `["lstm", "deeponet", "patchtst", "chronos", "timesfm", "tirex"]`
- [ ] `k.replace("_mean", "")` replaced with `k[:-5]`
- [ ] `default=str` removed from `json.dumps` call
- [ ] Tests updated and all pass
- [ ] Ganymede Friedman p < 0.05 after regeneration

## Verification

```bash
# Apply fixes and regenerate
PYTHONPATH=src:$PYTHONPATH python -m offshore_dl.analysis.compare --results-dir results --output-dir reports

# 6-model output in tables
grep -E "timesfm|tirex" reports/ganymede_comparison.tex
grep -E "timesfm|tirex" reports/cdf_comparison.tex

# Friedman significance with boolean type
python3 -c "
import json
t = json.load(open('reports/statistical_tests.json'))
f = t['ganymede']['friedman']
assert isinstance(f['significant'], bool), f'significant is {type(f[\"significant\"])}, expected bool'
assert f['p_value'] < 0.05, f'p_value={f[\"p_value\"]} >= 0.05'
print(f'OK: p={f[\"p_value\"]:.4f}, significant={f[\"significant\"]}')
"

# CDF error_mean column now has values
grep -i "error mean" reports/cdf_comparison.tex

# Run tests
PYTHONPATH=src:$PYTHONPATH pytest tests/test_analysis.py -v
```

## Inputs

- `src/offshore_dl/analysis/compare.py` — current file with 3 bugs (ALL_MODELS has 4 entries, replace bug, default=str)
- `tests/test_analysis.py` — 16 existing tests that pass
- `results/{timesfm,tirex}/{ganymede,cdf}.json` — FM result files from S02 (already on disk)
- `results/{lstm,deeponet,patchtst,chronos}/{ganymede,cdf,3w}.json` — trained model results (on disk)
- `results/baselines/` — 3 naive baseline JSONs (on disk)

## Expected Output

- `src/offshore_dl/analysis/compare.py` — 3 bugs fixed (ALL_MODELS expanded, key strip fixed, default=str removed)
- `tests/test_analysis.py` — updated + new tests (should be 18+ passing)
- `reports/ganymede_comparison.tex` — regenerated with 6 models
- `reports/cdf_comparison.tex` — regenerated with 6 models and correct Error Mean column
- `reports/3w_comparison.tex` — regenerated (unchanged content — FMs have no 3W results)
- `reports/statistical_tests.json` — regenerated with boolean significant fields and Friedman p<0.05
- `reports/comparison_summary.md` — regenerated with 6-model summaries

## Observability Impact

- **`reports/statistical_tests.json`** — machine-readable JSON with per-track test results; `significant` fields are now native booleans (not strings), enabling downstream tooling to parse without type coercion
- **`logger.info` per output file** — each generated file emits an INFO log line confirming write path; missing result files emit `logger.warning` (graceful degradation, not crash)
- **Failure inspection:** if a model's result JSON is missing, the model is silently skipped from tables (no crash); `n_folds: 0` in result JSON indicates empty CV splits; `status: insufficient_folds` in statistical_tests.json indicates a track lacked enough fold data for testing
