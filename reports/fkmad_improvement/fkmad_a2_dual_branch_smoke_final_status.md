# FK-MAD A2 dual-branch smoke final status

Decision: `reject_after_smoke`.

A2 is a no-go after strict smoke validation. The strict validator status is `ok`, but the observed smoke metrics fall below the confirmed A0 comparator, so full A2 HPO remains blocked and was not submitted.

## Source Evidence

| Evidence | Path |
|---|---|
| A2 smoke result | `results/hpo/3w/fkmad-a2-dual-branch-smoke-strict-20260620T160127Z/a2_dual_branch_raw_plus_preprocessed/fkmad.json` |
| A2 strict summary | `results/hpo/3w/fkmad-a2-dual-branch-smoke-strict-20260620T160127Z/a2_dual_branch_raw_plus_preprocessed/summary.json` |
| A0 confirmatory status | `reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json` |
| A1 smoke status | `reports/fkmad_improvement/fkmad_a1_norm_gate_metadata_repair_smoke_status.json` |

## Smoke Decision Table

| Metric | A2 smoke | Comparator | Result |
|---|---:|---:|---|
| Held-out Macro-F1 | 0.739542160435615 | A0 mean 0.959583464056618; A1 smoke 0.957994623083556 | fail |
| Held-out AUC-PR | 0.752851754357606 | A0 mean 0.954330771030573; A1 smoke 0.952469177624895 | fail |
| Held-out Weighted-F1 | 0.813070725396102 | report only | diagnostic |
| Held-out Accuracy | 0.824087679152114 | A0 mean 0.964899433939540; A1 smoke 0.963675779838613 | fail |
| EDR | 0.851851851851852 | report only | diagnostic |

## CV Aggregate

- CV Macro-F1 mean/std: `0.722462654159344 +/- 0.017290194551700`
- CV AUC-PR mean/std: `0.740748741808160 +/- 0.022399409688820`
- CV Weighted-F1 mean/std: `0.816756848541746 +/- 0.014659308923237`

## Normal-Hydrate Diagnostics

- Normal as Hydrate: `396`
- Hydrate as Normal: `0`
- Bidirectional errors: `396`
- A0 confirmatory mean: `415.2`
- A1 smoke bidirectional errors: `400`

## Metadata Evidence

- `hpo.best_params.branch_mode`: `raw_plus_preprocessed`
- `hpo.best_params.input_norm_mode`: `instance`
- `best_kwargs.branch_mode`: `raw_plus_preprocessed`
- `best_kwargs.n_vars`: `54`
- `model_shape_metadata.n_vars`: `54`
- `preprocessing_profile`: `a2_dual_branch_raw_plus_preprocessed`

## Failed Thresholds

- `smoke_f1_below_a0_confirmatory_mean`
- `smoke_auc_pr_below_a0_confirmatory_mean`
- `cv_f1_macro_mean_below_a0_confirmatory_mean`
- `cv_auc_pr_mean_below_a0_confirmatory_mean`

## Claim Boundary

This status freezes only the A2 dual-branch smoke decision. It is comparator-only, 3W classification-only evidence. It does not make README/dissertation updates, forecasting claims, anomaly claims, protocol-change claims, or promotion claims. It also does not authorize full A2 HPO.

Next campaign ledger: `reports/fkmad_improvement/fkmad_a3_single_branch_campaign_plan.json`
