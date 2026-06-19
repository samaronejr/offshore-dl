# Todo 4 repair slop/programming review

## Scope reviewed
Aggregate Todo 4 final diff against `1265c80a362329a61e44150535ead68f95cc5513^` is limited to:
- `configs/models/fkmad.yaml`
- `configs/models/fkmad_hpo.yaml`
- `src/offshore_dl/analysis/fkmad_a1_decision.py`
- `tests/test_fkmad_a1_decision.py`
- `tests/test_fkmad_hpo_refinement.py`

Corrective commit also restores `scripts/run_optuna_hpo.py` to its pre-rejected state to remove rejected protocol/routing/result-path/storage/CLI hunks. The aggregate final diff no longer changes the HPO monolith.

## remove-ai-slops / programming categories

| Category | Review result |
| --- | --- |
| Scope drift | PASS. Rejected `run_optuna_hpo.py` changes for 3W preprocessing-profile routing, result-directory behavior, storage scoping, and random_forest CLI rejection were reverted out of the aggregate final diff. |
| Unsupported suppressions | PASS. The rejected `SIZE_OK` header and added broad `noqa` suppressions were removed with the HPO script revert. No new checker suppression was added in the repair diff. |
| `Any` usage | PASS for repair-introduced code. `tests/test_fkmad_hpo_refinement.py` no longer imports/uses `Any`; the new missing-param helper uses `Mapping` aliases instead of `dict[str, Any]`. Pre-existing `Any` annotations in the A1 decision module remain outside this narrow repair. |
| Oversized module handling | PASS. `scripts/run_optuna_hpo.py` remains a pre-existing oversized monolith, but the repair leaves no aggregate Todo 4 diff in that file and does not claim a no-excuse LOC pass for it. Final aggregate Python files are 250/85/208 pure LOC. |
| Behavior coverage | PASS. Tests cover config choices, HPO final `best_kwargs`, fixed-param `best_kwargs`, and missing candidate param rejection. Manual QA independently asserts the same paths and prints `PASS_TODO4_REPAIR_MANUAL_QA`. |
| Dead code | PASS. Removed unrelated tests for regularization/search controls that are not part of Todo 4. No new unused imports after ruff. |
| Needless abstraction | PASS. No new module or helper abstraction was introduced after parent inspection showed existing final-eval best-param routing already exists. |
| Duplication | PASS. Test fixture duplication is intentionally local to a single focused test; no production duplication added. |
| Performance equivalence | N/A. No algorithmic/performance change; only config metadata, decision validation, and tests remain in aggregate diff. |
| Skipped issues | Pre-existing `scripts/run_optuna_hpo.py` size/no-excuse violations are skipped because the repair removes Todo 4's net changes to that file; splitting the full HPO monolith would exceed Todo 4 scope and risk unrelated protocol changes. |

## UltraQA adversarial classes

| Class | Status | Evidence/reason |
| --- | --- | --- |
| malformed_input | PASS | `.omo/evidence/task-4-fkmad-a1-concrete-campaign-20260619-repair-failure.txt` asserts `missing_a1_candidate_param` for a high-metric source missing `hpo.best_params.input_norm_mode`. |
| stale_state | PASS | Baseline and after-test commands reloaded configs/code from disk; manual QA imports current modules and checks source text. |
| dirty_worktree | WARNING/PASS | Repo has extensive unrelated dirty/untracked state from prior tasks. Repair scoped artifacts and staged paths only use Todo 4 allowed files/evidence. |
| generated/stale artifacts | PASS | Pytest used `PYTHONDONTWRITEBYTECODE=1` and no cacheprovider. Compileall output is recorded; generated pycache is not staged. `.omo/tmp/task-4-repair*` cleanup is recorded separately. |
| long_commands | PASS | Required pytest/compileall/ruff/no-excuse commands completed and are teed to durable evidence files. |
| flaky_tests | PASS | Focused after suite passed once: 26 passed, 8 third-party mamba warnings. No retry was required. |
| misleading_success_output | PASS | Manual QA prints `PASS_TODO4_REPAIR_MANUAL_QA` only after assertions for config choices, final/fixed best kwargs, result metadata source shape, and missing-param rejection pass. |
| prompt_injection | N/A | Only local repo/evidence artifacts were used; no external untrusted instructions were executed. |
| cancel/resume | N/A | No resumable external workflow/cancel path was used in this local repair. |
| repeated_interruptions | N/A | Commands completed normally without interruption recovery. |

## Quality gate evidence
- Baseline pytest: `.omo/evidence/task-4-fkmad-a1-concrete-campaign-20260619-repair-baseline-pytest.txt`
- Baseline rejected diff: `.omo/evidence/task-4-fkmad-a1-concrete-campaign-20260619-repair-baseline-diff.txt`
- After pytest: `.omo/evidence/task-4-fkmad-a1-concrete-campaign-20260619-repair-pytest-after.txt`
- Compileall: `.omo/evidence/task-4-fkmad-a1-concrete-campaign-20260619-repair-compileall.txt`
- Ruff: `.omo/evidence/task-4-fkmad-a1-concrete-campaign-20260619-repair-ruff-after.txt`
- No-excuse: `.omo/evidence/task-4-fkmad-a1-concrete-campaign-20260619-repair-no-excuse.txt`
- LOC: `.omo/evidence/task-4-fkmad-a1-concrete-campaign-20260619-repair-loc.txt`

Final status: CLEAN for Todo 4 repair scope.
