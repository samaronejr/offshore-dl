# Campaigns and provenance

The [claim ledger](../reports/dissertation_claim_ledger_2026-05.md) controls what may be said about a result. The [table pack](../reports/dissertation_final_tables_2026-05.md) records what was measured. Keep both when citing a value.

## Which version produced the evidence?

| Reference | Scope |
| --- | --- |
| `v1.0.0` · `6b5908a` | Historical release identity. Use the tag, not the current branch, to inspect that code. |
| `dissertation-evidence-2026-05` · `e580cce` | May freeze. [Bundle contents](../reports/dissertation_evidence_bundle_manifest_2026-05.md) and [external inventory](../reports/dissertation_external_archive_manifest_2026-05.md) describe different storage scopes. |
| July 2026 · `c7f96d4..55b2a37` | [23 source repairs](../reports/verified_theory_implementation_errors.md). `release_status=source_only`, `benchmark_rerun_performed=false`, `rerun_required=true`, `performance_status=unknown`, `promotion_allowed=false`. |
| September 2026 · `fhpo-20260925T071101Z` and `fzs-20260924T043001Z` | Forecasting accounting: 3 accepted tuned cells, 1 refusal and 4 infeasible exclusions. Producer `3b685403`, evaluator `9d4084a5`, publication `fbad29de`. Inspect the original `reports/forecasting_hpo/fhpo-20260925T071101Z/` at that revision. A publication commit is not its producer. |

`results/pre_fix/` is audit history. `results/post_fix/` identifies an earlier repair epoch, not automatic acceptance under later validators. Preserve checksums and producing revisions even where a later report supersedes an interpretation.

## Comparison rules

- **3W.** Stage 1 uses 720-step windows grouped by instance. Stage 2 changes features or windows. Compare held-out macro-F1 only within a matched protocol. `C-3W-S1-001` and `C-3W-S1-002` are `pending_rerun`. A fixed-parameter seed study is not HPO. The FK-MAD A0 campaign exists (`C-3W-FKMAD-A0-001=provenance_only`); the original promotion decision is invalid (`C-3W-FKMAD-A0-006=invalid`). Seed variability is not fold dispersion.
- **Forecasting.** Record dataset, wells, horizon, train pool, evaluation track and mask. A0 uses global train-fitted z-scores; A1 uses train-only clipping and robust scaling, A2 fits robust transforms per well on training data, and A3 uses nonnegative `log1p` targets. Invert predictions for physical-scale comparisons. Log error, physical MAE/RMSE and MASE are not interchangeable. Preserve the naive denominator, productive population and [sparse exclusions](../reports/dissertation_sparse_exclusions_2026-05.csv). See the [forecasting audit](../reports/forecasting_performance_audit/forecasting_comparability_ledger.md).
- **CDF.** Keep trained reconstruction and foundation one-step forecast errors separate. These measure different residuals, not supervised fault-detection accuracy. Consult the [CDF summary](../reports/cdf_post_fix_summary_2026-05.json) and claim-specific statuses before using the numbers.

## Open boundaries

| Question | What remains unresolved |
| --- | --- |
| Can a campaign restart or run on a shared GPU? | The original task-13 storage helper is missing. Stage 1 segmented restart and dependent Stage 2 shared/GPU admission remain unaccepted. The fixed CPU path is separate. |
| Which legacy results are eligible? | Checkpoint 9, including R31–R33, leaves identity, claim tuples, aggregation and concurrent publication alternatives undecided. Historical screening and launch tooling is not a new policy. |
| Do the old numbers reproduce? | Real weights, original inputs, cache identities and complete runtime evidence need separate verification. Synthetic replay, frozen-trace agreement and scientific acceptance are distinct. The [M4 candidate](../reports/rrv1/m4-schema-v3-dry-run-candidate.json) is exploratory, not permission to launch. |

[Campaign contracts](campaigns.md) · [CI boundaries](CI.md) · [Archived decisions and source maps](archive/README.md)
