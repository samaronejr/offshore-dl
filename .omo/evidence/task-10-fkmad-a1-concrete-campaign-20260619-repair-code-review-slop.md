# Task 10 repair code-review / slop review

Status: PASS_WITH_MITIGATIONS
Reviewer: delegated repair executor
Scope reviewed:
- src/offshore_dl/analysis/fkmad_a1_common.py
- src/offshore_dl/analysis/fkmad_a1_confirmatory.py
- src/offshore_dl/analysis/fkmad_a1_decision.py
- src/offshore_dl/analysis/fkmad_a1_report.py
- tests/test_fkmad_a1_report.py
- reports/fkmad_improvement/fkmad_a1_norm_gate_final_status.{json,md}

## Required perspectives

### programming skill perspective
- Finding: product modules used `typing.Any` / `dict[str, Any]` across JSON boundaries.
  - Disposition: MITIGATED.
  - Repair: added JSON boundary aliases (`JsonScalar`, `JsonValue`, `JsonObject`, `JsonMapping`) plus `load_json_object()` with recursive JSON-shape parsing; moved A0 loading to that boundary; changed A1 decision/report/confirmatory functions to accept typed mappings; retained frozen dataclasses for `A0Status`, `DecisionInputError`, and `SmokeProvenanceRecord`.
  - Evidence: `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-typed-boundary-scan.txt` shows no `typing.Any` / `dict[str, Any]` in the four flagged product modules; `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-no-excuse.txt` shows no no-excuse violations.
- Finding: boundary parsing could become false confidence if JSON is just loaded as an object.
  - Disposition: MITIGATED.
  - Repair: `load_json_object()` now rejects non-object and non-JSON-shaped data before internal decision logic.

### remove-ai-slops perspective
- Obvious comments: PASS. No obvious comments or section-divider noise added.
- Over-defensive code: PASS. Provenance validation is at a file/evidence boundary and names concrete fields (`campaign`, `job_id`, `array_task`, terminal `COMPLETED` / `0:0`), not blanket defensive guessing.
- Excessive complexity: PASS. Touched product modules remain under 250 pure LOC (97/184/149/197) and no god function was introduced.
- Needless abstraction: PASS_WITH_RISK. `Json*` aliases and `_as_mapping()` are used by multiple touched modules to remove `Any`; `SmokeProvenanceRecord` is a small typed value object for a real boundary. No speculative dependency or framework was added.
- Boundary violations: PASS. Report provenance now derives from content-validated evidence under `.omo/evidence` and does not submit jobs, run Todo 8/9, or update README/dissertation.
- Dead code: PASS. No obsolete fallback function/list remains; source scan confirms no hardcoded fallback IDs or task-7 path list in `fkmad_a1_report.py`.
- Duplication: PASS_WITH_RISK. `_as_mapping()` exists in two modules to keep scope small and avoid a broader shared utility migration; acceptable for this repair slice.
- Performance equivalences: N/A. No performance rewrite attempted.
- Missing tests: MITIGATED. Added a failing-first regression for missing provenance artifacts rendering `None`/empty paths instead of credible metadata.
- Oversized modules: PASS. LOC artifact shows all touched product modules below 250 pure LOC.

## Overfit/slop criteria review
- Tautological tests: PASS. The new provenance test drives the public `decide()` path and asserts observable final report provenance behavior, not a private helper return tailored to implementation.
- Implementation-mirroring tests: PASS_WITH_NOTE. The static `Any` scan is compliance evidence, not the only correctness test; the behavioral pytest and final CLI command remain the main acceptance checks.
- Deletion-only tests: PASS. No tests merely assert that text was deleted; the new test asserts fail-closed provenance output.
- Unnecessary extraction/normalization: PASS. Extraction is limited to typed JSON aliases, `load_json_object()`, and one provenance record dataclass required by the gate blocker.
- False-confidence paths: PASS. Evidence includes red-first failure, targeted pytest, ruff, format check, compileall, no-excuse, LOC, JSON/report content checks, and smoke-rejection CLI regeneration.

## Campaign outcome / claim boundary
- Final decision remains exactly `reject_after_smoke`.
- Smoke rejection reason remains `missing hpo.best_params.input_norm_mode`.
- Smoke result SHA remains `6f583aa7d146d5dd0c0502f627369359410210a6f979d0e3d1a00364a4f6c530`.
- No README/dissertation updates, Todo 8/Todo 9 runs, HPC submissions, or model-improvement claims were made.

## Evidence reviewed
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-failing-first.txt`
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-pytest.txt`
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-ruff.txt`
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-ruff-format.txt`
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-compileall.txt`
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-no-excuse.txt`
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-loc.txt`
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-hygiene.txt`
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-json-report-checks.txt`
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-report-command.txt`
- `.omo/evidence/task-10-fkmad-a1-concrete-campaign-20260619-repair-typecheck.txt`

Remaining risk: upstream confirmatory helper modules outside this repair scope still contain legacy `Any` annotations; this repair removed the gate-blocking `Any` propagation from the four flagged A1 product modules only.
