# FK-MAD A3 single-branch final status

Decision: `reject_after_hpo`.

A3 is rejected after full HPO. The retry job `8087_0` for `fkmad-a3-single-branch-full-20260620` completed with exit code `0:0`, and the validator status is `ok` with `trials=47`, `best_value=0.955530978489905`, and `test_f1=0.9609400072493388`. The gate still rejects the candidate because held-out macro-F1 is below the A0 promotion floor.

No five-seed confirmation was allowed or submitted. No README or dissertation claims are allowed from this evidence.

## Path Summary

| Stage | Status |
|---|---|
| A0 confirmatory | `promote_candidate` |
| A1 norm-gate smoke | `reject_after_smoke` |
| A2 dual-branch smoke | `reject_after_smoke` |
| A3 single-branch smoke | `qualify_for_full_hpo` |
| A3 full HPO | `reject_after_hpo` |
| A3 five-seed confirmation | `not_submitted` |

## Academic Metrics

| Metric | Value |
|---|---:|
| Held-out macro-F1 | 0.960940007249339 |
| Held-out weighted-F1 | 0.966059545641341 |
| Held-out AUC-PR | 0.962526872859593 |
| Held-out accuracy | 0.965915933999759 |
| Held-out EDR | 0.993827160493827 |
| CV macro-F1 mean | 0.949549438332885 |
| CV macro-F1 std | 0.011931941861142 |
| CV AUC-PR mean | 0.965828839792055 |
| CV AUC-PR std | 0.010595823565882 |

## Gate Results

| Criterion | Observed | Threshold | Result | Margin |
|---|---:|---:|---|---:|
| held_out_f1_macro_at_or_above_promotion_floor | 0.960940007249339 | 0.961364081316809 | fail | -0.000424074067471 |
| held_out_auc_pr_at_or_above_a0_mean | 0.962526872859593 | 0.954330771030573 | pass | 0.008196101829020 |
| normal_hydrate_bidirectional_errors_at_or_below_a0_mean | 397 | 415.199999999999989 | pass | 18.199999999999989 |
| cv_f1_macro_mean_at_or_above_a0_reference_cv | 0.949549438332885 | 0.934195659803227 | pass | 0.015353778529658 |
| cv_f1_macro_std_at_or_below_a3_max | 0.011931941861142 | 0.020000000000000 | pass | 0.008068058138858 |

Failed threshold: `f1_macro_below_a0_promotion_floor`.

The controlling failure is held-out macro-F1: `0.960940007249339 < 0.961364081316809`. AUC-PR passed: `0.962526872859593 >= 0.954330771030573`. Normal-Hydrate bidirectional errors passed: `397 <= 415.2`.

## Normal-Hydrate Diagnostics

| Diagnostic | Value |
|---|---:|
| Normal as Hydrate | 393 |
| Hydrate as Normal | 4 |
| Bidirectional errors | 397 |
| A0 confirmatory mean threshold | 415.2 |
| Normal to Hydrate rate | 0.059917670376582 |
| Hydrate to Normal rate | 0.001072098633074 |

## HPO Evidence

- Full campaign: `fkmad-a3-single-branch-full-20260620`
- Retry job: `8087_0`, terminal state `COMPLETED`, exit code `0:0`
- Validator status: `ok`
- Trials: `47`
- Best value: `0.955530978489905`
- Best branch mode: `single`
- Best input norm mode: `gated`
- Preprocessing profile: `A0_current_baseline`

## Source Evidence

| Evidence | Path |
|---|---|
| Active plan | `.omo/plans/fkmad-a3-single-branch-error-slice-campaign-20260620.md` |
| A3 campaign plan | `reports/fkmad_improvement/fkmad_a3_single_branch_campaign_plan.json` |
| A3 smoke status | `reports/fkmad_improvement/fkmad_a3_single_branch_smoke_status.json` |
| A3 full result | `results/hpo/3w/fkmad-a3-single-branch-full-20260620/fkmad.json` |
| A3 full summary | `results/hpo/3w/fkmad-a3-single-branch-full-20260620/summary.json` |
| Todo 6 decision | `.omo/evidence/task-6-fkmad-a3-single-branch-error-slice-campaign-20260620-decision.json` |
| Todo 6 gate review | `.omo/evidence/task-6-fkmad-a3-single-branch-error-slice-campaign-20260620-gate-review.md` |
| A0 final status | `reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json` |
| A1 smoke status | `reports/fkmad_improvement/fkmad_a1_norm_gate_metadata_repair_smoke_status.json` |
| A2 final status | `reports/fkmad_improvement/fkmad_a2_dual_branch_smoke_final_status.json` |

## Claim Boundary

This final status is 3W FK-MAD A3 single-branch classification decision evidence only. It rejects A3 after full HPO and blocks promotion claims, README/dissertation claims, forecasting claims, anomaly claims, and protocol-change claims. Any future claim update requires separate planning and cannot use this evidence as a promotion result because five-seed confirmation was not run.
