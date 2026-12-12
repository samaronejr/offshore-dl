# Reports and evidence

For the final post-defense dissertation tables, manuscript text, and recalculation supplement, see [samaronejr/msc-thesis](https://github.com/samaronejr/msc-thesis). The files in this directory preserve the **earlier May 2026 dissertation freeze** (`dissertation-evidence-2026-05`), the **July 2026 theory and implementation repair guard** ([verified_theory_implementation_errors.md](verified_theory_implementation_errors.md)), and the **RRV1 / forecasting audit records**.

Subdirectories: [fkmad_improvement/](fkmad_improvement/) · [forecasting_performance_audit/](forecasting_performance_audit/) · [rrv1/](rrv1/) · [Results](../results/README.md)

> [!NOTE]
> The May 2026 dissertation reports below predate both the July 2026 code repairs and the final December 2026 post-defense manuscript in `samaronejr/msc-thesis`. In addition, all CDF anomaly-detection experiments referenced in May 2026 files were subsequently abandoned. Consult [dissertation_claim_ledger_2026-05.md](dissertation_claim_ledger_2026-05.md) and [docs/CAMPAIGNS_AND_PROVENANCE.md](../docs/CAMPAIGNS_AND_PROVENANCE.md) before reusing any file here.

## Inventory of tracked reports

| File | Status | Notes |
| --- | --- | --- |
| `dissertation_results_2026-05.tex` / `.pdf` | Historical May 2026 snapshot | Retained unchanged; superseded by the final dissertation in `samaronejr/msc-thesis` and gated by the claim ledger. |
| `dissertation_result_manifest_2026-05.md` | Historical May 15 manifest | Earlier manifest superseded by `dissertation_claim_ledger_2026-05.md` and `dissertation_final_tables_2026-05.md`. |
| `dissertation_claim_ledger_2026-05.md` | May 2026 claim-control ledger | Machine-parseable record of quarantine/preservation states, audit IDs A1-A7/B1-B9, rerun gates, and protected endpoint hashes. |
| `dissertation_final_tables_2026-05.md` | Historical May 2026 table pack | Preserved snapshot from the May freeze; check claim statuses and `samaronejr/msc-thesis` for final numbers. |
| `dissertation_results_narrative_2026-05.md` | Historical narrative | Earlier draft notes retained unchanged; superseded by the final manuscript. |
| `dissertation_prose_audit_2026-05.md` | May 2026 prose-audit ledger | Disposes older draft claims against the May claim ledger. |
| `dissertation_evidence_bundle_manifest_2026-05.md` | Evidence bundle manifest | SHA-256 inventory for the compact May evidence bundle under `dist/`. |
| `dissertation_external_archive_manifest_2026-05.md` | External archive manifest | Paths, sizes, and checksums for the compact bundle and full May forecasting archive copied outside the tree. |
| `cdf_post_fix_summary_2026-05.json` | Historical (abandoned track) | Retained from May 2026 before CDF experiments were abandoned; keeps trained reconstruction and foundation 1-step errors separate. |
| `statistical_tests_nested.json` | May 2026 post-fix tests | Generated from `OFFSHORE_DL_RESULTS_DIR=results/post_fix` covering Ganymede folds and separated legacy CDF groups (excluding Stage 2 3W). |
| `forecasting_borda.json` | Historical diagnostic | Preserved unchanged; Borda rankings predate the July 2026 repairs. |
| `forecast_mase_repair_smoke_20260610T144402Z/a0_vs_a1_decision.md` | Historical June ablation | Retained as earlier A0/A1 provenance pending repaired reruns. |
| `forecasting_performance_audit/forecasting_hpc_sync_summary.md` | Forecasting sync summary | Documents HPC jobs `30271`/`30272`, local sync size, coverage, sparse exclusions, and artifact hashes. |
| `forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt` | Result-tree SHA-256 manifest | Checksums for the synced `results/post_fix/` JSON tree (which stays out of Git). |
| `verified_theory_implementation_errors.md` | July 2026 repair guard | Lists all 23 July source fixes, affected result families, and rerun requirements (no benchmark reruns were executed in that pass). |
| `all_results.tex` / `.pdf` | Historical aggregate | Early pre-freeze aggregate retained for lineage. |
| `audit_fix_report.md` | Audit fix log | Documents code fixes applied during earlier audits. |
| `post_merge_audit_log.md` | Historical rerun log | Provenance log of earlier post-merge checks. |
| `baseline_results_report.md` | Historical baseline | Pre-HPO / pre-fix baseline snapshot. |

## Retained result input paths (May-June 2026)

These paths identify archived inputs from the May-June 2026 campaigns (check the claim ledger and `samaronejr/msc-thesis` for current status):

- 3W Stage 1 HPO (May freeze): `results/hpo/3w/3w-hpo-latest-20260510T180941Z/summary.json` (HPC-backed).
- 3W Stage 2 follow-ups: `results/stage2_3w/3w-stage2-20260513T192623Z/` (HPC-backed, separate window/feature family).
- Forecasting post-fix campaign: `results/post_fix/<model>/{ganymede,spe_berg,volve,inner_mongolia}*.json` and summary CSVs under `results/post_fix/`.
- Forecasting MASE repair smoke ablation: `results/post_fix/forecast_mase_repair_smoke_20260610T144402Z/forecasting_summary.csv`.
- Legacy CDF anomaly detection (abandoned): `results/post_fix/<model>/cdf.json` (HPC job `28934`).

## Generating new reports

1. Match the campaign ID, producing commit, well/instance population, and target scale.
2. Verify [forecasting_post_fix_sha256_manifest.txt](forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt) against original files before aggregating older runs.
3. Write new reports into a fresh directory and keep validation receipts; leave frozen May 2026 snapshots untouched.

Analysis entry points: [readme_academic_metrics_20260615.md](readme_academic_metrics_20260615.md) · [aggregate_forecasting_results.py](../scripts/aggregate_forecasting_results.py) · [forecasting_comparability_ledger.md](forecasting_performance_audit/forecasting_comparability_ledger.md) · [run_statistical_tests.py](../scripts/run_statistical_tests.py) · [docs/CAMPAIGNS_AND_PROVENANCE.md](../docs/CAMPAIGNS_AND_PROVENANCE.md)

## Known historical caveats

- `results/pre_fix/` files record pre-repair runs and are excluded from the final forecasting campaign.
- Apply [verified_theory_implementation_errors.md](verified_theory_implementation_errors.md) before reusing any May/June 2026 result family affected by the July repairs.
- Sparse 90-day per-well exclusions in the May 2026 multi-field audit reflect data coverage (Inner Mongolia `57-14X`/`57-15X`, SPE Berg `well_11`/`well_2`, Volve `NO_15_9-F-5_AH`).
- R² and R²_prod are volatile across wells and serve as diagnostics alongside MAE/RMSE/MASE.
- Known F4 provenance gap: the Todo-1 start-of-campaign protected-root receipt was never generated and cannot be reconstructed from Git; endpoint hashes cover only the post-campaign state.
