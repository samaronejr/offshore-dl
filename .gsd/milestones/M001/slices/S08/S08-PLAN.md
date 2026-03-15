# S08: Comparative Analysis & Publication Output

**Goal:** Comparative tables, statistical tests, and LaTeX output ready for dissertation chapter.
**Demo:** `python -m offshore_dl.analysis.compare` loads all results, prints ranked comparison tables, runs Wilcoxon/Friedman tests, generates LaTeX tables.

## Must-Haves

- Comparison module loads all model results from `results/` automatically
- Ranked tables per track (3W, Ganymede, CDF) with all models
- Statistical significance tests (Wilcoxon pairwise, Friedman multi-model) where fold data available
- LaTeX table generation matching COPPE format
- DVC pipeline definition (`dvc.yaml`) for end-to-end reproducibility
- All existing tests pass + analysis tests

## Verification

- `pytest tests/test_analysis.py -v`
- `pytest tests/ -v` — full suite green
- `python -m offshore_dl.analysis.compare` produces comparison tables and LaTeX files

## Tasks

- [x] **T01: Comparison module with ranked tables and statistical tests** `est:1h30m`
  - Why: Core analysis that compares all models — the dissertation's central output
  - Files: `src/offshore_dl/analysis/__init__.py`, `src/offshore_dl/analysis/compare.py`, `tests/test_analysis.py`
  - Do: Build compare.py that loads all results/*.json, ranks models per track, computes pairwise Wilcoxon and multi-model Friedman tests across folds, generates formatted comparison tables (console + LaTeX). Handle models with different fold counts gracefully.
  - Verify: `pytest tests/test_analysis.py -v`
  - Done when: Comparison tables printed with model rankings and p-values

- [x] **T02: LaTeX generation and DVC pipeline** `est:1h`
  - Why: Publication-ready output and reproducibility pipeline
  - Files: `src/offshore_dl/analysis/latex_tables.py`, `dvc.yaml`, `reports/`
  - Do: Generate LaTeX tables in COPPE format. Write DVC pipeline stages covering data→preprocess→train→evaluate→report. Save LaTeX and markdown reports to `reports/`.
  - Verify: LaTeX files compile (or at least well-formed); `dvc.yaml` exists with correct stages
  - Done when: `reports/` contains LaTeX tables and summary markdown; `dvc.yaml` defines the full pipeline

## Files Likely Touched

- `src/offshore_dl/analysis/compare.py`
- `src/offshore_dl/analysis/latex_tables.py`
- `src/offshore_dl/analysis/__init__.py`
- `tests/test_analysis.py`
- `dvc.yaml`
- `reports/`
