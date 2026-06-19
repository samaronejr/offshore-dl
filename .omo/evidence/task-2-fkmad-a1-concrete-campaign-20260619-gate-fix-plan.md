# Todo 2 gate-fix remediation plan

## Verifier blockers read
- `programming_no_excuse_failure`: `tests/test_fkmad_a1_decision.py` has raw `-> dict` helper returns in `_hpo_payload`, `_confirm_payload`, and `_run_cli`.
- `functional_acceptance_failure`: `confirmatory-promotion` promoted a report whose embedded existing confirmatory gate had `decision=unstable_candidate` / `passes_gate=false` and invalid seed evidence.

## Scope guard
- Touch only `src/offshore_dl/analysis/fkmad_a1_decision.py`, `tests/test_fkmad_a1_decision.py`, and required `.omo/evidence/task-2-fkmad-a1-concrete-campaign-20260619-gate-fix-*` artifacts.
- Do not touch model files or unrelated dirty worktree changes.

## Fix plan
1. Capture baseline focused pytest output before edits.
2. Add a regression test proving a numerically strong confirmatory report cannot promote when the existing confirmatory gate fails (`passes_gate=false` or non-promotable decision) and seed rows include invalid evidence.
3. Run the new regression before production fix and record failing-first output.
4. Fix test helper raw-dict returns with `TypedDict` aliases for payload/result shapes.
5. Add minimal A1 confirmatory guard: respect the report's existing `gate.passes_gate` and promotable `gate.decision`; include explicit failed-threshold reasons for existing gate failure/invalid seed rows.
6. Run required pytest, ruff, no-excuse, LOC, weak-HPO CLI QA, invalid-confirmatory CLI QA, adversarial notes, cleanup, then commit only scoped changes/artifacts.
