# Reports and evidence

Start with the [claim ledger](dissertation_claim_ledger_2026-05.md), then check the [dissertation tables](dissertation_final_tables_2026-05.md) and [July source repairs](verified_theory_implementation_errors.md).

[3W studies](fkmad_improvement/) · [Forecasting audit](forecasting_performance_audit/) · [CDF](cdf_post_fix_summary_2026-05.json) · [RRV1](rrv1/) · [Results](../results/README.md)

> [!NOTE]
> The July repairs did not rerun the benchmark. The ledger controls eligibility even when an older report names a winner.

## Current report status

| File | Status | Notes |
|------|--------|-------|
| `dissertation_results_2026-05.tex` / `dissertation_results_2026-05.pdf` | Historical compiled snapshot | Retained without regeneration; affected claims are controlled by the updated ledger and cannot be promoted. |
| `dissertation_result_manifest_2026-05.md` | Historical May-15 manifest | Superseded by `dissertation_claim_ledger_2026-05.md` and `dissertation_final_tables_2026-05.md`; retained for audit lineage. |
| `dissertation_claim_ledger_2026-05.md` | Current claim-control ledger | Machine-parseable authority for quarantine/preservation, audit IDs A1-A7/B1-B9, rerun gates, and protected endpoint hashes. |
| `dissertation_final_tables_2026-05.md` | Historical table pack | Generated/authored snapshot retained unchanged; consult claim statuses before reuse. |
| `dissertation_results_narrative_2026-05.md` | Historical narrative guide | Retained unchanged; affected winner/performance prose is superseded by claim-control statuses. |
| `dissertation_prose_audit_2026-05.md` | Current prose-audit ledger | Disposes stale/ambiguous manuscript text against the current claim ledger. |
| `dissertation_evidence_bundle_manifest_2026-05.md` | Current evidence bundle manifest | SHA256 and contents policy for the compact dissertation evidence bundle under `dist/`. |
| `dissertation_external_archive_manifest_2026-05.md` | Current external archive manifest | Destination, sizes, and checksums for the compact bundle and full forecasting archive copied outside the working tree. |
| `cdf_post_fix_summary_2026-05.json` | Preserved artifact; mixed claim status | Foundation held-out point-error evidence and semantic separation are unaffected; trained winner/CV claims are pending rerun. |
| `statistical_tests_nested.json` | Current for Ganymede and CDF post-fix roots | CDF uses separated trained reconstruction and foundation forecast groups; 3W Stage 2 is not pooled. |
| `forecasting_borda.json` | Historical diagnostic | Artifact retained unchanged; all MAE/MASE/R2_prod Borda winner claims are pending repaired-protocol rerun/recomputation. |
| `forecast_mase_repair_smoke_20260610T144402Z/a0_vs_a1_decision.md` | Historical ablation decision; pending rerun | Retained as prior A0/A1 evidence, but not promotable after full-pool fit, missingness, and observed/productive-mask R2 repairs. |
| `forecasting_performance_audit/forecasting_hpc_sync_summary.md` | Current forecasting provenance summary | Documents jobs `30271`/`30272`, local sync size, coverage, sparse exclusions, and key artifact hashes. |
| `forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt` | Current result-tree checksum manifest | SHA256 manifest for the synced `results/post_fix/` tree; the large JSON tree itself is not intended for Git. |
| `verified_theory_implementation_errors.md` | Current validity guard for July 2026 implementation repairs | Lists completed source fixes, affected and unaffected result families, and the rerun matrix. No generated artifacts were changed and no reruns were launched by that repair pass. |
| `all_results.tex` / `all_results.pdf` | Historical aggregate | Retained, but not the current CDF-gated dissertation snapshot. |
| `audit_fix_report.md` | Current audit-history documentation | Describes code fixes, not new benchmark rankings. |
| `post_merge_audit_log.md` | Historical rerun log | Useful for provenance, not a current leaderboard. |
| `baseline_results_report.md` | Historical | Pre-HPO/pre-fix baseline snapshot. |

## Current result sources for regenerated reports

“Source” below means a retained input location, not current claim-grade
performance evidence. Machine statuses in the claim ledger control promotion.

- 3W Stage 1 HPO headline: `results/hpo/3w/3w-hpo-latest-20260510T180941Z/summary.json` (available on HPC).
- 3W Stage 2 follow-ups: `results/stage2_3w/3w-stage2-20260513T192623Z/` (available on HPC; separate family).
- Forecasting post-fix campaign: `results/post_fix/<model>/{ganymede,spe_berg,volve,inner_mongolia}*.json` plus aggregate CSVs under `results/post_fix/` (available on HPC and synced locally for the 2026-05-27 audit).
- Forecasting MASE repair ablation: `results/post_fix/forecast_mase_repair_smoke_20260610T144402Z/forecasting_summary.csv` plus the lightweight A0-vs-A1 decision report under `reports/forecast_mase_repair_smoke_20260610T144402Z/`.
- CDF post-fix anomaly detection: `results/post_fix/<model>/cdf.json` from HPC job `28934`.

## Statistical tests

`statistical_tests_nested.json` was regenerated from `OFFSHORE_DL_RESULTS_DIR=results/post_fix`. It includes:

1. Ganymede post-fix forecasting fold tests.
2. CDF trained reconstruction tests over `error_mean` / `error_p50`.
3. CDF foundation forecast tests over `forecast_error_mean` / `forecast_error_p50`.

It intentionally does not create one pooled trained-vs-foundation CDF ranking. Stage 2 3W variants also remain separate from Stage 1.

## Preparing a new report

1. Match the campaign ID, producing revision, population and target scale.
2. Verify the [forecasting manifest](forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt) against its original inputs.
3. Use a fresh output directory and retain validation receipts. Never regenerate the frozen dissertation files in place.

| Analysis | Entry point |
| --- | --- |
| Classification metrics | [Academic summaries](readme_academic_metrics_20260615.md) |
| Forecasting | [Aggregation](../scripts/aggregate_forecasting_results.py) · [comparability](forecasting_performance_audit/forecasting_comparability_ledger.md) |
| Residual statistics | [Statistical tests](../scripts/run_statistical_tests.py) |
| Campaign review | [Protocols and provenance](../docs/CAMPAIGNS_AND_PROVENANCE.md) |

Use the [evidence bundle inventory](dissertation_evidence_bundle_manifest_2026-05.md) to distinguish tracked files from [external assets](dissertation_external_archive_manifest_2026-05.md).


## Caveats for writing dissertation text

- Treat `pre_fix/` outputs as audit history, not current benchmark evidence.
- Apply `verified_theory_implementation_errors.md` before reusing July 2026
  affected families. Source repairs were made and locally verified, but affected
  generated benchmark artifacts still need rerun or recomputation before
  corrected-implementation claims.
- State that 3W uses macro-F1 as the primary classification metric.
- Keep Stage 1 and Stage 2 3W results in separate tables.
- For forecasting, do not name a current winner. Historical Borda and Ganymede
  orderings are `pending_rerun`; performance is unknown under the repaired
  protocol.
- For the historical MASE-repair ablation, promote neither A0 nor
  `A1_missing_robust`; retain the old mixed/track-specific decision only as
  provenance pending repaired rerun.
- Treat sparse h90 per-well exclusions as data-coverage caveats, not failed compute: Inner Mongolia `57-14X`/`57-15X`, SPE Berg `well_11`/`well_2`, and Volve `NO_15_9-F-5_AH`.
- For CDF, compare trained reconstruction rows separately from foundation forecast rows.
- Use R² and R²_prod as diagnostics because they remain unstable across wells.
- Preserve foundation CDF held-out point-error evidence only within its
  foundation-only semantic group; trained CDF winner/CV claims remain pending.
- Known F4 provenance gap: the Todo-1 start-of-campaign protected-root receipt
  was never created and cannot be recovered from Git. Endpoint hashes do not
  prove the earlier interval; this limitation must not be replaced by a
  fabricated baseline.
