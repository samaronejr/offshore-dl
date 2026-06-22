# fkmad-a3-single-branch-error-slice-campaign-20260620 - Work Plan

## TL;DR (For humans)

**What you'll get:** A conservative FK-MAD A3 campaign that formally rejects the failed A2 dual-branch smoke and then tries to improve the validated single-branch model with safer tuning around the current A0/A1 path. The plan ends in a smoke gate, a full HPO gate, and five-seed confirmation before any improvement claim.

**Why this approach:** A1 was close but did not beat confirmed A0; A2 passed metadata checks but collapsed in macro-F1 and AUC-PR. The best next bet is therefore not another preprocessing branch, but a controlled single-branch retune of capacity, regularization, sharpening, and error-slice diagnostics.

**What it will NOT do:** It will not launch full A2 HPO, use the A2 dual-branch profile, change the 3W classification protocol, or update README/dissertation claims from smoke evidence.

**Effort:** Large
**Risk:** Medium - the code surface is smaller than A2, but HPC time is still meaningful and the promotion bar is above a strong A0 confirmatory result.
**Decisions to sanity-check:** A3 smoke is an infrastructure/disaster gate, not a promotion gate; promotion requires full HPO qualification plus five-seed confirmation.

Your next move: run this plan with `$omo:start-work .omo/plans/fkmad-a3-single-branch-error-slice-campaign-20260620.md` when you want execution. Full execution detail follows below.

---

> TL;DR (machine): Large/medium-risk FK-MAD A3 single-branch error-slice retune; reject A2, constrain A3 to validated 3W classification, run smoke/full/confirmatory gates, no claims before validation.

## Scope
### Must have
- Freeze A2 as `reject_after_smoke` using the synced strict smoke result `results/hpo/3w/fkmad-a2-dual-branch-smoke-strict-20260620T160127Z/a2_dual_branch_raw_plus_preprocessed/fkmad.json` and summary `results/hpo/3w/fkmad-a2-dual-branch-smoke-strict-20260620T160127Z/a2_dual_branch_raw_plus_preprocessed/summary.json`.
- Preserve the useful A2 hardening: HPO artifacts must continue recording `hpo.best_params.input_norm_mode`, `hpo.best_params.branch_mode` when applicable, `best_kwargs.branch_mode`, and model-shape metadata when profiles change input shape.
- Keep A3 single-branch: `branch_mode=single`, no `PREPROCESSING_PROFILE=a2_dual_branch_raw_plus_preprocessed`, and no raw-plus-preprocessed input shape.
- Keep 3W FK-MAD classification-only scope, macro-F1 primary metric, existing stratified-group holdout/CV, and CE default unless a later explicit plan changes loss.
- Use A0 confirmatory as the promotion comparator: mean macro-F1 `0.959583`, std `0.000890`, promotion floor `0.961364`, AUC-PR mean `0.954331`, Normal-Hydrate mean `415.2`.
- Treat A1 as a close rejected comparator: smoke macro-F1 `0.957995`, AUC-PR `0.952469`, and Normal-Hydrate errors from `reports/fkmad_improvement/fkmad_a1_norm_gate_metadata_repair_smoke_status.json`.
- A3 search axes are bounded to existing/small FK-MAD levers: `input_norm_mode` limited to `instance` and `gated`, `d_model` preferably `256` with optional `128` only as a resource-control ablation, `d_state` in `16/32`, `n_mamba_layers` in `2/3`, `n_fourier_freqs` in `8..16`, `fourier_rank` in `32/64`, `gamma_z_init` around `1.5..3.5`, `dropout` around `0.20..0.40`, `lr` around `8e-4..2.5e-3`, and optional `weight_decay` only if HPO wiring already supports it or is added with tests.
- Add or reuse an A3 decision/report artifact under `reports/fkmad_improvement/` that reports macro-F1, weighted-F1, accuracy, AUC-PR, EDR, CV mean/std, per-class metrics when available, and Normal-Hydrate diagnostics.
- Use distinct campaign IDs:
  - Smoke: `fkmad-a3-single-branch-smoke-20260620`
  - Full HPO: `fkmad-a3-single-branch-full-20260620`
  - Confirmation: `fkmad-a3-single-branch-confirm-20260620`

### Must NOT have (guardrails, anti-slop, scope boundaries)
- Do not submit full A2 HPO or reinterpret A2 as inconclusive; A2 is rejected unless a future separate plan reopens it with new evidence.
- Do not use `a2_dual_branch_raw_plus_preprocessed` or any dual-branch input profile in A3.
- Do not change dataset split rules, holdout ratio, grouping, class labels, task type, primary metric, or claim boundary.
- Do not add forecasting/regression/anomaly support to FK-MAD.
- Do not update README, dissertation text, or headline claims unless A3 reaches five-seed promotion and a separate evidence-update plan is approved.
- Do not stage or commit unrelated `.omo`, `logs`, `results`, or report artifacts from earlier campaigns.

## Verification strategy
> Zero human intervention - all verification is agent-executed.
- Test decision: tests-after plus CLI/manual QA surfaces. Add focused tests only for new A3 decision/reporting or HPO-search wiring; do not add broad speculative tests.
- Evidence: `.omo/evidence/task-<N>-fkmad-a3-single-branch-error-slice-campaign-20260620.<ext>`, plus final evidence under `.omo/evidence/final-fkmad-a3-single-branch-error-slice-campaign-20260620/`.
- Before any HPC submission: run focused pytest for FK-MAD/HPO validators, `ruff check` on changed Python files, `python -m compileall` on changed Python modules/scripts, and submitter `DRY_RUN=1`.
- Matching surface/manual QA: drive the CLI validator/report command on both the real A2 rejection artifact and a deliberately bad synthetic artifact; drive the SLURM submitter in dry-run before any real submission.

## Execution strategy
### Parallel execution waves
- Wave 0: freeze A2 rejection and baseline ledger.
- Wave 1: implement or tighten A3 decision/reporting and constrained single-branch HPO wiring.
- Wave 2: local validation plus dry-run smoke command.
- Wave 3: HPC smoke; full HPO only if smoke passes the A3 smoke gate.
- Wave 4: five-seed confirmation only if full HPO qualifies; final report and claim-boundary lock.

### Dependency matrix
| Todo | Depends on | Blocks | Can parallelize with |
| --- | --- | --- | --- |
| 1 | none | 2, 6, 8 | none |
| 2 | 1 | 5, 6, 8 | 3 after ledger paths exist |
| 3 | 1 | 4, 5 | 2 |
| 4 | 3 | 5 | none |
| 5 | 2, 4 | 6 | none |
| 6 | 5 | 7 | none |
| 7 | 6 | 8 | none |
| 8 | 6 rejection path or 7 confirmation path | final verification | none |

## Todos
> Implementation + Test = ONE todo. Never separate.
<!-- APPEND TASK BATCHES BELOW THIS LINE WITH edit/apply_patch - never rewrite the headers above. -->
- [x] 1. Freeze A2 rejection and A3 baseline ledger
  What to do / Must NOT do: Keep `reports/fkmad_improvement/fkmad_a2_dual_branch_smoke_final_status.json` and `.md` as the authoritative A2 smoke decision, then create `reports/fkmad_improvement/fkmad_a3_single_branch_campaign_plan.json` and `.md` with A0/A1/A2 comparator metrics and A3 campaign IDs. Must NOT label A2 as promotable or submit full A2 HPO.
  Parallelization: Wave 0 | Blocked by: none | Blocks: Todos 2, 6, 8
  References (executor has NO interview context - be exhaustive): `reports/fkmad_improvement/fkmad_a2_dual_branch_smoke_final_status.json`; `results/hpo/3w/fkmad-a2-dual-branch-smoke-strict-20260620T160127Z/a2_dual_branch_raw_plus_preprocessed/fkmad.json`; `results/hpo/3w/fkmad-a2-dual-branch-smoke-strict-20260620T160127Z/a2_dual_branch_raw_plus_preprocessed/summary.json`; `reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json`; `reports/fkmad_improvement/fkmad_a1_norm_gate_metadata_repair_smoke_status.json`.
  Acceptance criteria (agent-executable): A2 final status JSON has `decision=reject_after_smoke`, `full_hpo_submitted=false`, `strict_validator_status=ok`, `metrics.f1_macro=0.7395421604356155`, and failed thresholds including F1/AUC below A0. A3 plan ledger has smoke/full/confirm campaign IDs and A0/A1/A2 comparator values.
  QA scenarios (name the exact tool + invocation): happy: `python - <<'PY' | tee .omo/evidence/task-1-fkmad-a3-single-branch-error-slice-campaign-20260620.txt
import json
from pathlib import Path
p=Path('reports/fkmad_improvement/fkmad_a2_dual_branch_smoke_final_status.json')
d=json.loads(p.read_text())
assert d['decision']=='reject_after_smoke'
assert d['full_hpo_submitted'] is False
assert d['strict_validator_status']=='ok'
assert d['metrics']['f1_macro'] < d['thresholds']['a0_confirmatory_f1_macro_mean']
assert d['metrics']['auc_pr'] < d['thresholds']['a0_confirmatory_auc_pr_mean']
print('APPROVE_A2_REJECTION_LEDGER')
PY`; failure: create `.omo/tmp/a3-bad-a2.json` with `decision=promote_candidate` and assert the same checker fails, recording output to `.omo/evidence/task-1-fkmad-a3-single-branch-error-slice-campaign-20260620-failure.txt`.
  Commit: Y | `docs(fkmad): reject A2 smoke before A3 retune`

- [x] 2. Add an A3 single-branch decision/report gate
  What to do / Must NOT do: Add or extend the FK-MAD analysis report surface so A3 can decide `reject_after_smoke`, `qualify_for_full_hpo`, `reject_after_hpo`, `qualify_for_confirmation`, `promote_candidate`, `unstable_candidate`, or `reject_candidate`. The gate must compare to A0 confirmatory metrics and report weighted-F1, CV stds, AUC-PR, and Normal-Hydrate diagnostics. Must NOT reuse A1 decision names in a way that implies A1 promotion.
  Parallelization: Wave 1 | Blocked by: Todo 1 | Blocks: Todos 5, 6, 8
  References (executor has NO interview context - be exhaustive): `src/offshore_dl/analysis/fkmad_a1_decision.py`; `src/offshore_dl/analysis/fkmad_confirmatory_evidence.py`; `scripts/validate_hpo_3w_results.py`; `reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json`; A2 final status from Todo 1.
  Acceptance criteria (agent-executable): Focused pytest covers A2 rejection, A3 smoke disaster rejection, A3 full-HPO qualification, A3 confirmation promotion, and missing AUC/Normal-Hydrate evidence. CLI happy and failure paths write JSON and Markdown reports under `reports/fkmad_improvement/` or `.omo/tmp/`.
  QA scenarios (name the exact tool + invocation): happy: `PYTHONPATH=src python -m offshore_dl.analysis.fkmad_a3_decision --mode smoke-rejection --source-result results/hpo/3w/fkmad-a2-dual-branch-smoke-strict-20260620T160127Z/a2_dual_branch_raw_plus_preprocessed/fkmad.json --a0-final-status reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json --output .omo/tmp/a3-smoke-decision.json --write-report | tee .omo/evidence/task-2-fkmad-a3-single-branch-error-slice-campaign-20260620.txt`; failure: run the same CLI against a synthetic result missing `test_metrics.auc_pr` and require a non-promoting decision plus explicit missing-evidence reason.
  Commit: Y | `feat(fkmad): gate A3 decisions against confirmed A0`

- [x] 3. Constrain A3 HPO to the validated single-branch path
  What to do / Must NOT do: Add an A3 HPO config/profile or submitter mode that forces `branch_mode=single`, blocks `a2_dual_branch_raw_plus_preprocessed`, keeps default 3W classification preprocessing, and narrows FK-MAD HPO to safe A0/A1 knobs. If weight decay is added to HPO, add explicit persistence/validator tests. Must NOT change default FK-MAD behavior for ordinary runs.
  Parallelization: Wave 1 | Blocked by: Todo 1 | Blocks: Todos 4, 5
  References (executor has NO interview context - be exhaustive): `configs/models/fkmad.yaml`; `configs/models/fkmad_hpo.yaml`; `scripts/run_optuna_hpo.py`; `scripts/submit_hpo_3w_array.sh`; `src/offshore_dl/models/fkmad.py`; `src/offshore_dl/models/fkmad_projection.py`; `tests/test_fkmad_hpo_refinement.py`; `tests/test_hpo_validator_shape_gate.py`.
  Acceptance criteria (agent-executable): Dry-run command for A3 prints a single-branch/default preprocessing invocation; result validator command requires `input_norm_mode`; no dry-run command contains `a2_dual_branch_raw_plus_preprocessed`; tests prove omitted `branch_mode`/explicit `single` remains A0-compatible.
  QA scenarios (name the exact tool + invocation): happy: `DRY_RUN=1 CAMPAIGN_ID=fkmad-a3-single-branch-smoke-20260620 N_TRIALS=2 TRIAL_FOLDS=2 FINAL_EVAL=1 MAX_PARALLEL=1 bash scripts/submit_hpo_3w_array.sh | tee .omo/evidence/task-3-fkmad-a3-single-branch-error-slice-campaign-20260620-dryrun.txt`; failure: `PREPROCESSING_PROFILE=a2_dual_branch_raw_plus_preprocessed` with the A3 mode must fail locally or be rejected by the A3 preflight, with output in `.omo/evidence/task-3-fkmad-a3-single-branch-error-slice-campaign-20260620-failure.txt`.
  Commit: Y | `chore(fkmad): constrain A3 HPO to single branch`

- [x] 4. Run local preflight and validator manual QA
  What to do / Must NOT do: Run focused tests, ruff, compileall, `bash -n`, validator help, A3 decision happy/failure CLI, and submitter dry-run. Must NOT submit SLURM jobs until this todo passes.
  Parallelization: Wave 2 | Blocked by: Todo 3 | Blocks: Todo 5
  References (executor has NO interview context - be exhaustive): changed files from Todos 2-3; `tests/test_fkmad.py`; `tests/test_fkmad_hpo_refinement.py`; `tests/test_hpo_validator_shape_gate.py`; new A3 tests.
  Acceptance criteria (agent-executable): Focused pytest exits 0; ruff exits 0 on changed Python files; compileall exits 0; `bash -n scripts/submit_hpo_3w_array.sh` exits 0; A3 decision CLI handles real A2 and synthetic bad input.
  QA scenarios (name the exact tool + invocation): happy: `PYTHONPATH=src pytest tests/test_fkmad.py tests/test_fkmad_hpo_refinement.py tests/test_hpo_validator_shape_gate.py tests/test_fkmad_a3_decision.py -q | tee .omo/evidence/task-4-fkmad-a3-single-branch-error-slice-campaign-20260620-pytest.txt`; failure: run A3 decision CLI on a malformed JSON and require explicit failure/non-promoting output in `.omo/evidence/task-4-fkmad-a3-single-branch-error-slice-campaign-20260620-failure.txt`.
  Commit: N | local gate only

- [x] 5. Submit and validate A3 smoke only
  What to do / Must NOT do: Submit fkmad-only smoke with `N_TRIALS=2`, `TRIAL_FOLDS=2`, `FINAL_EVAL=1`, `MAX_PARALLEL=1`, campaign `fkmad-a3-single-branch-smoke-20260620`, and no A2 preprocessing profile. Sync result/logs after completion and run strict validator plus A3 smoke decision. Must NOT submit full HPO until smoke is terminal and validated.
  Parallelization: Wave 3 | Blocked by: Todo 4 | Blocks: Todo 6
  References (executor has NO interview context - be exhaustive): `scripts/submit_hpo_3w_array.sh`; `scripts/validate_hpo_3w_results.py`; `reports/fkmad_improvement/fkmad_a2_dual_branch_smoke_final_status.json`; A3 decision CLI from Todo 2.
  Acceptance criteria (agent-executable): SLURM job reaches `COMPLETED|0:0`; validator exits 0 with `--require-best-param input_norm_mode --write-summary`; A3 smoke decision is `qualify_for_full_hpo` only if macro-F1 >= `0.94`, AUC-PR >= `0.94`, CV aggregate exists, and Normal-Hydrate diagnostics exist; otherwise report `reject_after_smoke` and stop.
  QA scenarios (name the exact tool + invocation): happy: `python scripts/validate_hpo_3w_results.py --campaign-id fkmad-a3-single-branch-smoke-20260620 --output-dir results/hpo --models fkmad --require-best-param input_norm_mode --write-summary | tee .omo/evidence/task-5-fkmad-a3-single-branch-error-slice-campaign-20260620-validator.txt`; failure: point the A3 smoke decision at the A2 result and require `reject_after_smoke` in `.omo/evidence/task-5-fkmad-a3-single-branch-error-slice-campaign-20260620-a2-rejection-check.txt`.
  Commit: Y | `evidence(fkmad): record A3 smoke gate`

- [x] 6. Submit full A3 HPO only if smoke qualifies
  What to do / Must NOT do: If Todo 5 returns `qualify_for_full_hpo`, submit full HPO with campaign `fkmad-a3-single-branch-full-20260620`, enough trials to test the narrowed search without a runaway campaign, and the same strict validator. If smoke rejects, write final rejection and skip this todo. Must NOT lower the promotion thresholds after seeing results.
  Parallelization: Wave 3 | Blocked by: Todo 5 qualification | Blocks: Todo 7 or Todo 8 rejection
  References (executor has NO interview context - be exhaustive): A3 smoke decision report; `scripts/submit_hpo_3w_array.sh`; `scripts/validate_hpo_3w_results.py`; A0/A1/A2 reports.
  Acceptance criteria (agent-executable): Full HPO validator exits 0; A3 HPO decision returns `qualify_for_confirmation` only if held-out macro-F1 >= `0.961364`, AUC-PR >= `0.954331`, CV macro-F1 mean >= A0 HPO reference if available, CV macro-F1 std <= `0.02`, and Normal-Hydrate errors <= `415.2` or explicitly reported as a blocking failure.
  QA scenarios (name the exact tool + invocation): happy: `python scripts/validate_hpo_3w_results.py --campaign-id fkmad-a3-single-branch-full-20260620 --output-dir results/hpo --models fkmad --require-best-param input_norm_mode --write-summary | tee .omo/evidence/task-6-fkmad-a3-single-branch-error-slice-campaign-20260620-validator.txt`; failure: run A3 HPO decision against the A1 smoke status/result and require non-qualification because it does not beat A0 thresholds.
  Commit: Y | `evidence(fkmad): record A3 full HPO gate`

- [ ] 7. Run five-seed A3 confirmation only if full HPO qualifies
  Status: skipped because Todo 6 gate-confirmed `reject_after_hpo`; confirmation was not allowed or submitted.
  What to do / Must NOT do: Use the existing fixed-parameter confirmation infrastructure with seeds `41,42,73,104,137`, source result from A3 full HPO, and report stem `fkmad_a3_single_branch_multiseed`. Must NOT run confirmation from smoke or non-qualified full HPO.
  Parallelization: Wave 4 | Blocked by: Todo 6 qualification | Blocks: Todo 8
  References (executor has NO interview context - be exhaustive): `scripts/run_fkmad_fixed_params_eval.py`; `scripts/validate_fkmad_confirmatory_results.py`; `src/offshore_dl/analysis/fkmad_confirmatory_evidence.py`; prior A0 confirmatory reports.
  Acceptance criteria (agent-executable): Five seed artifacts validate; final A3 decision promotes only if mean macro-F1 >= `0.961364`, at least 4/5 seeds beat A0 mean `0.959583`, no seed is below A0 mean by more than `0.005`, mean AUC-PR >= `0.954331`, Normal-Hydrate mean <= `415.2`, and existing confirmatory promotion gate passes.
  QA scenarios (name the exact tool + invocation): happy: `python scripts/validate_fkmad_confirmatory_results.py --campaign-id fkmad-a3-single-branch-confirm-20260620 --source-result results/hpo/3w/fkmad-a3-single-branch-full-20260620/fkmad.json --report-stem fkmad_a3_single_branch_multiseed | tee .omo/evidence/task-7-fkmad-a3-single-branch-error-slice-campaign-20260620-validator.txt`; failure: remove one synthetic seed or AUC field under `.omo/tmp/` and require validation/decision to reject.
  Commit: Y | `evidence(fkmad): record A3 multiseed confirmation`

- [ ] 8. Write final A3 decision and claim-boundary report
  What to do / Must NOT do: Produce `reports/fkmad_improvement/fkmad_a3_single_branch_final_status.json` and `.md`, summarize smoke/full/confirmation path, academic metrics, failed thresholds or promotion reasons, and explicit claim boundary. Must NOT update README/dissertation claims unless the decision is `promote_candidate` and a separate plan is created.
  Parallelization: Wave 4 | Blocked by: Todo 6 rejection path or Todo 7 confirmation | Blocks: final verification
  References (executor has NO interview context - be exhaustive): all A3 reports/logs/results from Todos 5-7; `reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json`; `reports/fkmad_improvement/fkmad_a1_norm_gate_metadata_repair_smoke_status.json`; `reports/fkmad_improvement/fkmad_a2_dual_branch_smoke_final_status.json`.
  Acceptance criteria (agent-executable): Final JSON includes `decision`, `metrics`, `cv_aggregate`, `normal_hydrate_errors`, `thresholds`, `source_paths`, `full_hpo_submitted`, `confirmation_submitted`, and `claim_boundary`. Markdown names whether A3 rejects/promotes and why.
  QA scenarios (name the exact tool + invocation): happy: `python - <<'PY' | tee .omo/evidence/task-8-fkmad-a3-single-branch-error-slice-campaign-20260620.txt
import json
from pathlib import Path
p=Path('reports/fkmad_improvement/fkmad_a3_single_branch_final_status.json')
d=json.loads(p.read_text())
assert d['decision'] in ('reject_after_smoke', 'reject_after_hpo', 'promote_candidate', 'unstable_candidate', 'reject_candidate')
assert d['claim_boundary']['readme_dissertation_claims'] in ('blocked', 'separate_plan_required')
print('APPROVE_A3_FINAL_STATUS')
PY`; failure: a final JSON with `decision=promote_candidate` but missing confirmation evidence must fail the checker.
  Commit: Y | `docs(fkmad): freeze A3 single-branch campaign decision`

## Final verification wave
> Runs in parallel after ALL todos. ALL must APPROVE. Surface results and wait for the user's explicit okay before declaring complete.
- [ ] F1. Plan compliance audit: verify all A3 artifacts stay classification-only, single-branch, no A2 preprocessing profile, no README/dissertation edits, and no full HPO submitted after a rejected smoke.
- [ ] F2. Code quality review: review changed source/config/test/reporting files for protocol drift, broad refactors, missing metadata persistence, and stale claim risks.
- [ ] F3. Real manual QA: run the A3 decision CLI on real A2 rejection, synthetic bad smoke, and any real A3 result; run the HPO submitter dry-run; run validator help and strict validation commands.
- [ ] F4. Scope fidelity: compare final changed/staged/untracked paths against the Todo 1 dirty-worktree baseline and reject unrelated README, dissertation, forecasting, anomaly, unrelated `logs`, unrelated `results`, `.omo/tmp`, or stale monitor files.

## Commit strategy
- Commit small, evidence-backed slices after Todos 1, 2-3, 5, 6, 7, and 8 only if their acceptance criteria pass.
- Use Lore-compatible commit messages with `Constraint`, `Rejected`, `Confidence`, `Scope-risk`, `Directive`, `Tested`, and `Not-tested` trailers where they add context.
- Do not commit `.omo/tmp`, unreviewed partial SLURM logs, unrelated legacy evidence, or README/dissertation claim edits.

## Success criteria
- A2 is durably rejected and no full A2 HPO is launched.
- A3 remains single-branch/default 3W classification with no protocol drift.
- A3 smoke either rejects early or qualifies for full HPO with clear metrics and metadata.
- A3 full HPO either rejects or qualifies for five-seed confirmation against the A0 promotion floor.
- A3 promotion, if any, is based on five valid seeds and reports macro-F1 mean/std/median/min/max, weighted-F1 where available, accuracy mean/std, AUC-PR mean/std, CV mean/std, EDR, per-class/Normal-Hydrate diagnostics, source paths, and claim boundary.
- No README/dissertation improvement claim is made before separate evidence-update review.
