# Todo 2 quality-gate cleanup/split plan

Baseline evidence captured before edits:
- Behavior lock: `.omo/evidence/task-2-fkmad-a1-concrete-campaign-20260619-quality-baseline-pytest.txt` (`21 passed`).
- Pure LOC before: `.omo/evidence/task-2-fkmad-a1-concrete-campaign-20260619-quality-loc-before.txt` (`fkmad_confirmatory_evidence.py=483`, `test_fkmad_confirmatory_evidence.py=386`).
- Ruff before: `.omo/evidence/task-2-fkmad-a1-concrete-campaign-20260619-quality-ruff-before.txt` (`E701` in `fkmad_a1_decision.py`).

## Files and slop categories

### `src/offshore_dl/analysis/fkmad_a1_decision.py`
- Categories: excessive complexity/style (`E701` one-line branches), warning-band LOC (`249` pure LOC).
- Action: expand the three one-line branches only; do not change A1-vs-A0 decision semantics.
- Risk: low; no algorithm or public CLI change.

### `src/offshore_dl/analysis/fkmad_confirmatory_evidence.py`
- Categories: oversized module, mixed responsibilities (path/provenance IO, confusion metrics, seed validation, promotion gate, report rendering/writing).
- Split responsibilities:
  1. `fkmad_confirmatory_paths.py`: report constants, JSON/provenance IO, report-stem validation, canonical seed paths, baseline lookup.
  2. `fkmad_confirmatory_metrics.py`: per-class confusion derivation, Normal↔Hydrate counts, numeric aggregate stats.
  3. `fkmad_confirmatory_gate.py`: `PromotionGate`, split metadata extraction, seed-artifact validation, pre-fix promotion decision.
  4. `fkmad_confirmatory_report.py`: confirmatory report assembly, Markdown rendering, JSON/Markdown writing.
  5. Keep `fkmad_confirmatory_evidence.py` as a compatibility facade re-exporting the existing public API.
- Risk: medium; import graph changes but behavior is locked by focused tests and public imports remain stable.

### `tests/test_fkmad_confirmatory_evidence.py`
- Categories: oversized test module, mixed behavior clusters (fixtures, confusion metrics, report gate/write, CLI/script smoke checks).
- Split responsibilities:
  1. `tests/fkmad_confirmatory_fixtures.py`: shared synthetic source/baseline/confusion/seed artifact builders.
  2. `tests/test_fkmad_confirmatory_metrics.py`: confusion/per-class and Normal↔Hydrate helper tests.
  3. `tests/test_fkmad_confirmatory_cli.py`: report-stem CLI validation and fixed-param submit/dry-run checks.
  4. Keep `tests/test_fkmad_confirmatory_evidence.py` focused on build/write report behavior and gate outcomes.
- Risk: medium; pytest collection changes, but tests remain real behavior assertions.

## Order
1. Fix `fkmad_a1_decision.py` E701 style without semantic changes.
2. Extract confirmatory source modules by cohesive responsibility and replace original with re-export facade.
3. Split oversized tests into focused modules sharing fixture builders.
4. Run ruff, focused pytest, pure LOC measurement, manual weak-HPO CLI QA, slop-review/adversarial coverage, and cleanup receipt.

## Safety constraints
- Preserve `offshore_dl.analysis.fkmad_confirmatory_evidence` public imports and script compatibility.
- Preserve pre-fix `PromotionGate` behavior; A1 comparator remains additional.
- Do not touch README/dissertation/headline claims or add dependencies.
- Stage/commit only scoped source/test/evidence files.
