---
id: S05-UAT
parent: S05
milestone: M002
written: 2026-03-16
---

# S05: Publication Output Refresh — UAT

**Milestone:** M002
**Written:** 2026-03-16

## UAT Type

- UAT mode: artifact-driven + human-experience
- Why this mode is sufficient: S05 is a data-processing pipeline (reads JSONs, writes TeX). All logic is exercised by running `compare.py` and inspecting the output files. The human-experience component (LaTeX visual inspection in COPPE template) is explicitly called out as a separate UAT item for the dissertation advisor.

## Preconditions

1. Working directory is the M002 worktree root: `/home/samarone/Documents/final_msc_prh/.gsd/worktrees/M002`
2. `results/` contains at minimum:
   - `results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/ganymede.json` (6 files)
   - `results/{lstm,deeponet,patchtst,chronos,timesfm,tirex}/cdf.json` (6 files)
   - `results/{lstm,deeponet,patchtst}/3w.json` (3 files — FMs have no 3W results)
   - `results/lstm/ganymede_h{7,14,30,90}_multi_well.json` (4 files)
   - `results/lstm/ganymede_h30_per_well_*.json` (7 files, one per well)
   - `results/baselines/ganymede_baseline.json`
3. Python environment: `PYTHONPATH=src:$PYTHONPATH` set
4. Reports directory exists: `reports/` (auto-created by `compare.py` if missing)

## Smoke Test

```bash
PYTHONPATH=src:$PYTHONPATH python -m offshore_dl.analysis.compare --results-dir results --output-dir reports 2>&1 | grep -E "Written|ERROR|Traceback"
```
Expected: `Written reports/ganymede_comparison.tex`, `Written reports/cdf_comparison.tex`, `Written reports/3w_comparison.tex`, `Written reports/ganymede_multihorizon_comparison.tex`, `Written reports/ganymede_perwell_comparison.tex`, `Written reports/comparison_summary.md` — no ERROR or Traceback lines.

---

## Test Cases

### 1. Six-Model Registry and Output Files

Verify all 6 models appear in the correct track tables.

```bash
# All 6 models in ganymede table
grep -E "lstm|deeponet|patchtst|chronos|timesfm|tirex" reports/ganymede_comparison.tex | wc -l
```
1. Count result.
2. **Expected:** 6 lines (one data row per model).

```bash
grep -E "timesfm|tirex" reports/ganymede_comparison.tex
```
3. **Expected:** Two lines, each beginning with `    timesfm` or `    tirex`, containing MAE and other metric columns.

```bash
grep -E "timesfm|tirex" reports/cdf_comparison.tex
```
4. **Expected:** Two lines with TimesFM Error Mean ≈27.70, TiRex Error Mean ≈32.10.

```bash
grep -E "timesfm|tirex" reports/3w_comparison.tex
```
5. **Expected:** Zero lines — FMs (TimesFM, TiRex, Chronos) do not run 3W classification.

---

### 2. CDF Error Mean Column Correctness

Verify the CDF column header and cell values are correct (not blank dashes from the previous bug).

```bash
grep -i "error mean" reports/cdf_comparison.tex
```
1. **Expected:** One line: `    Model & Error Mean $\downarrow$ & Error P50 & Error P95 \\`

```bash
grep "timesfm" reports/cdf_comparison.tex
```
2. **Expected:** `    timesfm & 27.7000 & ...` — numeric value in Error Mean column, not `---`.

```bash
grep "tirex" reports/cdf_comparison.tex
```
3. **Expected:** `    tirex & 32.0965 & ...` — numeric value in Error Mean column, not `---`.

---

### 3. Statistical Tests — Boolean Significant Field and Friedman p<0.05

```bash
python3 -c "
import json
t = json.load(open('reports/statistical_tests.json'))
f = t['ganymede']['friedman']
assert isinstance(f['significant'], bool), f'significant is {type(f[\"significant\"])}, expected bool'
assert f['p_value'] < 0.05, f'p={f[\"p_value\"]} >= 0.05, not significant'
print(f'OK: p={f[\"p_value\"]:.4f}, significant={f[\"significant\"]}')
"
```
1. **Expected:** `OK: p=0.0382, significant=True` (exits 0, no AssertionError).

```bash
python3 -c "
import json
t = json.load(open('reports/statistical_tests.json'))
for track in ['3w', 'cdf']:
    s = t.get(track, {}).get('status')
    assert s == 'insufficient_folds', f'{track}: expected insufficient_folds, got {s}'
    print(f'{track}: status={s} OK')
"
```
2. **Expected:** Both `3w: status=insufficient_folds OK` and `cdf: status=insufficient_folds OK` — no crash, correct graceful failure state.

---

### 4. Multi-Horizon Table — Existence, Headers, and LSTM Data

```bash
test -f reports/ganymede_multihorizon_comparison.tex && echo EXISTS
```
1. **Expected:** `EXISTS`

```bash
grep -E "7d|14d|30d|90d" reports/ganymede_multihorizon_comparison.tex
```
2. **Expected:** At least one line containing all four horizon labels (the header row).

```bash
grep "lstm" reports/ganymede_multihorizon_comparison.tex
```
3. **Expected:** One data row with four numeric MAE values and at least one `\textbf{}` (LSTM is the only model with data, so it wins all columns).

```bash
grep "Seasonal Naive" reports/ganymede_multihorizon_comparison.tex
```
4. **Expected:** One baseline row showing MAE ≈43.03 repeated across all four horizon columns.

```bash
grep -E "\\\\toprule|\\\\midrule|\\\\bottomrule" reports/ganymede_multihorizon_comparison.tex | wc -l
```
5. **Expected:** 3 lines (COPPE booktabs format requires exactly toprule + midrule (at least one) + bottomrule).

---

### 5. Per-Well Table — Existence, Wells, and Specialization vs Generalization

```bash
test -f reports/ganymede_perwell_comparison.tex && echo EXISTS
```
1. **Expected:** `EXISTS`

```bash
grep -E "Z01Z|Z02Z|Z04|Z05Z|Z06|Z07|Z08" reports/ganymede_perwell_comparison.tex | wc -l
```
2. **Expected:** 7 lines (one per well — all Ganymede wells present).

```bash
grep "Z02Z" reports/ganymede_perwell_comparison.tex
```
3. **Expected:** Row where Multi-well MAE is bolded (Z02Z is the exception where per-well MAE > multi-well MAE: ~6.39 vs 3.32). Multi-well value should have `\textbf{}`.

```bash
grep "Z01Z" reports/ganymede_perwell_comparison.tex
```
4. **Expected:** Row where Per-well MAE is bolded (Z01Z benefits from specialization: ~0.31 vs 3.32 multi-well).

---

### 6. Test Suite — All Tests Pass

```bash
PYTHONPATH=src:$PYTHONPATH pytest tests/test_analysis.py -v 2>&1 | tail -5
```
1. **Expected:** `31 passed` in the final summary line. No failures or errors.

```bash
PYTHONPATH=src:$PYTHONPATH pytest tests/ --tb=short 2>&1 | tail -3
```
2. **Expected:** `245 passed` (or higher if new tests added), `0 failed`. Skips are acceptable (FM library availability).

---

### 7. Comparison Summary — Human-Readable Overview

```bash
grep -E "Multi-Horizon|Per-Well" reports/comparison_summary.md
```
1. **Expected:** Two section headers confirming both new sections exist in the markdown summary.

```bash
grep -E "7d|14d|30d|90d" reports/comparison_summary.md
```
2. **Expected:** Horizon columns appear in the multi-horizon markdown table.

---

### 8. Human UAT — LaTeX Visual Inspection (Advisor)

*This test case requires human review and cannot be automated.*

1. Copy all 7 files from `reports/` into the COPPE/UFRJ LaTeX dissertation template.
2. Compile with `pdflatex` (or `xelatex`).
3. **Expected:** All tables render without LaTeX errors. Verify:
   - `ganymede_comparison.tex`: 6 model rows, best value bolded per column, booktabs rules
   - `cdf_comparison.tex`: 6 model rows, "Error Mean" column has numeric values (not blank), booktabs rules
   - `3w_comparison.tex`: 3 model rows (FMs absent), booktabs rules
   - `ganymede_multihorizon_comparison.tex`: 4 horizon columns (7d/14d/30d/90d), LSTM row with values, `---` cells for other models, Seasonal Naive baseline row below midrule
   - `ganymede_perwell_comparison.tex`: 7 well rows, two MAE columns, bold on best per row
   - `comparison_summary.md`: renders in dissertation appendix or supplement
4. Gut-check: Does LSTM multi-horizon MAE show ≈3.3–4.1 across horizons? Does per-well show >70% of wells benefitting from specialization?

---

## Edge Cases

### Missing h* Files for Non-LSTM Models

```bash
# Confirm 25 WARNING lines for missing horizon files (5 non-LSTM models × 5 horizon/mode combos)
PYTHONPATH=src:$PYTHONPATH python -m offshore_dl.analysis.compare --results-dir results --output-dir reports 2>&1 | grep -c "WARNING"
```
**Expected:** 25 (approximately — varies if some warning types differ). Zero crashes. Table still generated with `---` for missing model rows.

### Statistical Tests JSON Round-Trip

```bash
python3 -c "
import json
raw = open('reports/statistical_tests.json').read()
t = json.loads(raw)
f = t['ganymede']['friedman']
# Verify the file on disk contains literal 'true' (JSON bool), not '\"True\"' (string)
assert '\"True\"' not in raw, 'significant is a string, not a bool'
assert 'true' in raw or 'false' in raw, 'No JSON bool literals found'
print('JSON booleans confirmed')
"
```
**Expected:** `JSON booleans confirmed` — the raw JSON file contains `true` (JSON boolean literal), not `"True"` (string).

### Re-Run Idempotency

```bash
PYTHONPATH=src:$PYTHONPATH python -m offshore_dl.analysis.compare --results-dir results --output-dir reports 2>&1 | grep -c "Written"
```
Run twice. **Expected:** Same output both times (6 `Written` lines each). No state accumulation between runs.

---

## Failure Signals

- `ModuleNotFoundError: No module named 'offshore_dl'` — PYTHONPATH not set; add `PYTHONPATH=src:$PYTHONPATH`
- `KeyError: 'ganymede'` in statistical_tests.json check — pipeline crashed before producing output; run compare.py and check stderr for Traceback
- `significant is <class 'str'>` in bool assertion — the `bool()` wrapping was not applied; check D#45 fix in compare.py
- `0 lines` from `grep -E "timesfm|tirex" reports/ganymede_comparison.tex` — ALL_MODELS expansion was not applied or result files are missing
- `error` (not `error_mean`) in CDF table header — key stripping bug regressed; check k[:-5] fix in compare.py
- `ganymede_multihorizon_comparison.tex: No such file or directory` — T02 functions not wired into main(); check compare.py
- `0 lines` from `grep -E "Z01Z|Z02Z" reports/ganymede_perwell_comparison.tex` — per-well JSON files not present; verify `results/lstm/ganymede_h30_per_well_*.json` exists
- `pytest: 245 failed` or test count regression — check for import errors or broken fixtures in test_analysis.py

---

## Requirements Proved By This UAT

- **R011** (Publication-Quality COPPE LaTeX Reporting) — Tests 1–7 confirm 7 correctly formatted COPPE LaTeX/report files are produced. Human UAT (Test 8) confirms visual rendering in template.
- **R018** (Statistical Significance Testing) — Test 3 proves Friedman p<0.05, `significant` is native Python bool, and graceful failure for insufficient-fold tracks.

## Not Proven By This UAT

- **GPU production runs for non-LSTM models** — multi-horizon and per-well tables show `---` for 5 of 6 models until `run_production_ganymede.py --device cuda` is executed for those models. This UAT confirms the infrastructure is correct, not that it has full data.
- **LaTeX compilation in the actual COPPE template** — Test 8 requires human action; cannot be automated here.
- **Singularity/NACAD path** — `compare.py` has no container dependency; but HPC integration is S04 scope.
- **DVC `dvc repro` end-to-end** — not run as part of S05 verification (needs GPU for training stages); deferred per R015 notes.

## Notes for Tester

- When checking per-well table, Z02Z showing multi-well MAE bolded is **correct** — it is the one well where per-well specialization hurts (MAE goes from 3.32 to 6.39). This reflects that Z02Z may have insufficient training data for a well-specific model.
- Multi-horizon baseline row showing identical MAE (43.03) for all four horizons is **correct** — seasonal naive is horizon-independent.
- The 25 WARNING log lines about missing h* files are **expected and correct**. They indicate missing production GPU results, not code bugs.
- `8 skipped` in the full test suite is expected — these are FM library integration tests that require GPU/FM dependencies not present in the local Python 3.13 environment.
- After full GPU production runs populate the remaining h* files, re-run `compare.py` — no code changes needed. Tables auto-populate from the new JSON files.
