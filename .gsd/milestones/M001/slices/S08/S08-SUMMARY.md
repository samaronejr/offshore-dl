---
id: S08
parent: M001
provides:
  - Comparative analysis module loading all results automatically
  - Ranked comparison tables per track (3W, Ganymede, CDF)
  - Statistical significance tests (Wilcoxon, Friedman)
  - LaTeX tables in COPPE format with bold best values
  - DVC pipeline (dvc.yaml) for end-to-end reproducibility
  - Reports: markdown summary, LaTeX tables, statistical test JSON
requires:
  - slice: S04
    provides: LSTM results
  - slice: S05
    provides: DeepONet results
  - slice: S06
    provides: PatchTST results
  - slice: S07
    provides: Chronos results
affects: []
key_files:
  - src/offshore_dl/analysis/compare.py
  - dvc.yaml
  - reports/comparison_summary.md
  - reports/ganymede_comparison.tex
  - reports/3w_comparison.tex
  - reports/cdf_comparison.tex
key_decisions:
  - "Statistical tests need more folds for significance — CPU baselines have only 1-3 folds"
  - "LaTeX tables bold the best value per metric column"
  - "DVC pipeline covers preprocess→train→infer→compare"
drill_down_paths: []
duration: ~1h
verification_result: pass
completed_at: 2026-03-16T00:30:00Z
---

# S08: Comparative Analysis & Publication Output

**Full comparison pipeline: ranked tables, Wilcoxon/Friedman tests, COPPE LaTeX tables, DVC pipeline; 214 tests pass. Milestone M001 complete.**

## Final Rankings

| 3W Classification (F1↑) | Ganymede Forecasting (MAE↓) | CDF Anomaly (error↓) |
|---|---|---|
| 1. DeepONet 0.23 | 1. Chronos 0.91 | 1. PatchTST 14.0 |
| 2. LSTM 0.18 | 2. PatchTST 1.11 | 2. Chronos 29.7 |
| 3. PatchTST 0.12 | 3. LSTM 2.57 | 3. DeepONet 3328 |
| — | 4. DeepONet 7.57 | 4. LSTM 3699 |

## Files Created

- `src/offshore_dl/analysis/compare.py` — full comparison pipeline
- `dvc.yaml` — DVC pipeline definition
- `reports/*.tex` — LaTeX tables
- `reports/comparison_summary.md` — Markdown summary
- `reports/statistical_tests.json` — Test results
- `tests/test_analysis.py` — 16 tests
