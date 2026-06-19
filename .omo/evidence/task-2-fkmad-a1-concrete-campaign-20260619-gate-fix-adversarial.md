# Todo 2 gate-fix adversarial QA

- malformed_input: covered by focused test suite and CLI JSON parsing path; invalid/non-object JSON still raises `DecisionInputError` at `_load_json` before a decision can be written.
- stale_state: used current workspace files plus fresh baseline/after pytest artifacts for this run; did not trust prior verifier claims without rerunning the targeted suite.
- dirty_worktree: pre-existing dirty worktree was inspected; scoped edits were limited to `src/offshore_dl/analysis/fkmad_a1_decision.py`, `tests/test_fkmad_a1_decision.py`, and gate-fix evidence artifacts. No model/config/HPO files were touched.
- generated/stale artifacts: all gate-fix artifacts use the `task-2-fkmad-a1-concrete-campaign-20260619-gate-fix-*` prefix from this run; manual QA wrote fresh temporary inputs before cleanup.
- long_commands: required long pytest/ruff/no-excuse commands were run directly with `tee` evidence and pipefail where command status mattered.
- flaky_tests: targeted pytest suite passed after the fix (`22 passed`); regression was run alone before and after production fix to prove red/green behavior.
- misleading_success_output: manual invalid-confirmatory QA parsed the output JSON and asserted `decision != promote_candidate` plus explicit gate/invalid-seed reasons, not just CLI exit 0.
- prompt injection: N/A; no untrusted prompt-like content was executed as instructions, only JSON metrics/reports were parsed.
- cancel/resume: N/A; no cancellation or resumable external workflow was active for this local fix.
- repeated interruptions: N/A; this was a single uninterrupted local edit-test-verify loop.
