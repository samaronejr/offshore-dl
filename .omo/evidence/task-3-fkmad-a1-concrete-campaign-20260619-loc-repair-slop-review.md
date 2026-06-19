# Todo 3 FK-MAD LOC repair slop/adversarial review

## Scope reviewed
- `src/offshore_dl/models/fkmad.py`
- `src/offshore_dl/models/fkmad_gating.py`
- `tests/test_fkmad.py` (verification target only; not edited)

## remove-ai-slops categories
- Oversized module: **fixed**. `fkmad.py` went from 266 to 239 pure LOC; new `fkmad_gating.py` is 48 pure LOC; `tests/test_fkmad.py` remains 242 pure LOC.
- Excessive complexity: **no new excessive complexity**. Moved existing mode `match` and gated-sharpening math into focused functions/classes; no deeper nesting or long branching added.
- Needless abstraction: **acceptable**. `fkmad_gating.py` owns a real cohesive responsibility: FK-MAD gating and input-normalization mechanics. It is not a generic `utils.py`/`helpers.py` dump.
- Dead code: **none found**. Imported `GatedSharpeningTemperature` preserves the existing `from offshore_dl.models.fkmad import GatedSharpeningTemperature` API used by tests.
- Duplication: **reduced/preserved**. The normalization blend expression has one implementation in `apply_input_norm_mode`; no copy-paste branches added.
- Behavior coverage: **covered** by baseline and post-edit `tests/test_fkmad.py` plus manual tensor QA for default/instance parity, off, gated, shape, and invalid mode.

## UltraQA adversarial classes
- malformed_input: **covered** by invalid `input_norm_mode="bad-mode"` in tests and manual QA; it still raises a `ValueError` containing `input_norm_mode`.
- dirty_worktree: **covered** by `task-3-fkmad-a1-concrete-campaign-20260619-loc-repair-dirty-scope.txt`; unrelated Todo 2/other dirty files were not staged or edited.
- misleading_success_output: **mitigated** by tee'd artifacts with exact command output, not inferred pass claims.
- flaky_tests: **mitigated** by deterministic seeds in `tests/test_fkmad.py` and manual QA; CUDA/mamba warnings are external deprecation warnings, not test failures.
- stale_state/generated artifacts: **mitigated** with `PYTHONDONTWRITEBYTECODE=1`, no generated code committed, and `.omo/tmp/task-3-loc-repair*` cleanup recorded.
- long_commands: **acceptable**. Commands are explicit and tee to durable evidence paths; no command relies on hidden shell state.
- prompt injection: **N/A**. No untrusted prompt/document content was executed; repo files were inspected as code/evidence only.
- cancel/resume: **N/A**. No cancellation or resume event occurred during this repair.
- repeated interruptions: **N/A**. Work ran in one continuous local edit-test-verify loop.

## Programming post-write self-review
- Single responsibility: **pass**. `fkmad.py` owns FK-MAD architecture; `fkmad_gating.py` owns FK-MAD gating/normalization mechanics.
- Boundary purity: **pass**. No new external input boundary or raw dict signature introduced.
- Variant discrimination: **pass**. Mode handling uses `match` with `assert_never`.
- Escape hatches: **pass**. No `Any`, `cast`, or ignore comments introduced.
- Defensive layer: **pass**. One internal assertion protects the invariant that gated mode has a gate parameter; public mode validation remains in `FKMADModel`.
- Helpers for one-off: **pass**. Extracted functions remove logic from an oversized module and are the model's stable normalization/gating seam.
- Tests: **pass**. Reverting the split or changing behavior would fail `tests/test_fkmad.py` and/or manual tensor QA.

## Result
Final status: CLEAN. The independent review blocker (pure LOC >250 in `fkmad.py`) is repaired while preserving Todo 3 behavior.
