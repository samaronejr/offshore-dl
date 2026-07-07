# reports/

Result tables, statistical tests, and analysis reports. Current dissertation-facing artifacts are CDF-gated. Historical/pre-fix outputs are retained only for audit lineage.

## Current report status

| File | Status | Notes |
|------|--------|-------|
| `dissertation_results_2026-05.tex` / `dissertation_results_2026-05.pdf` | Current compiled snapshot | Regenerated from `dissertation_final_tables_2026-05.md` for the final dissertation evidence freeze; compiled with Tectonic on 2026-05-28. |
| `dissertation_result_manifest_2026-05.md` | Historical May-15 manifest | Superseded by `dissertation_claim_ledger_2026-05.md` and `dissertation_final_tables_2026-05.md`; retained for audit lineage. |
| `dissertation_claim_ledger_2026-05.md` | Current claim-control ledger | Maps dissertation-facing claims to metric, source artifact, commit, caveat, and status. |
| `dissertation_final_tables_2026-05.md` | Current final table pack | Source-backed T1-T7 markdown tables for classification, forecasting, sparse exclusions, and CDF. |
| `dissertation_results_narrative_2026-05.md` | Current narrative guide | Metric-specific prose guidance, conclusion wording, do-not-write list, and threats to validity. |
| `dissertation_prose_audit_2026-05.md` | Current prose-audit ledger | Disposes stale/ambiguous manuscript text against the current claim ledger. |
| `dissertation_evidence_bundle_manifest_2026-05.md` | Current evidence bundle manifest | SHA256 and contents policy for the compact dissertation evidence bundle under `dist/`. |
| `dissertation_external_archive_manifest_2026-05.md` | Current external archive manifest | Destination, sizes, and checksums for the compact bundle and full forecasting archive copied outside the working tree. |
| `cdf_post_fix_summary_2026-05.json` | Current CDF summary | Compact post-fix CDF summary from HPC job `28934`. |
| `statistical_tests_nested.json` | Current for Ganymede and CDF post-fix roots | CDF uses separated trained reconstruction and foundation forecast groups; 3W Stage 2 is not pooled. |
| `forecasting_borda.json` | Current full post-fix forecasting diagnostic | Regenerated from `results/post_fix` on HPC across Ganymede, SPE Berg, Volve, and Inner Mongolia; lower Borda score is better. |
| `forecast_mase_repair_smoke_20260610T144402Z/a0_vs_a1_decision.md` | Current MASE-repair ablation decision | Documents the repaired train-only MASE denominator evidence and rejects `A1_missing_robust` as a global forecasting default because the Ganymede productive-filtered and Volve all-period diagnostics are mixed/regressive. |
| `forecasting_performance_audit/forecasting_hpc_sync_summary.md` | Current forecasting provenance summary | Documents jobs `30271`/`30272`, local sync size, coverage, sparse exclusions, and key artifact hashes. |
| `forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt` | Current result-tree checksum manifest | SHA256 manifest for the synced `results/post_fix/` tree; the large JSON tree itself is not intended for Git. |
| `verified_theory_implementation_errors.md` | Current validity guard for July 2026 implementation repairs | Lists completed source fixes, affected and unaffected result families, and the rerun matrix. No generated artifacts were changed and no reruns were launched by that repair pass. |
| `all_results.tex` / `all_results.pdf` | Historical aggregate | Retained, but not the current CDF-gated dissertation snapshot. |
| `audit_fix_report.md` | Current audit-history documentation | Describes code fixes, not new benchmark rankings. |
| `post_merge_audit_log.md` | Historical rerun log | Useful for provenance, not a current leaderboard. |
| `baseline_results_report.md` | Historical | Pre-HPO/pre-fix baseline snapshot. |

## Current result sources for regenerated reports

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

## Regenerating

```bash
# CDF rerun on HPC
sbatch scripts/slurm_rerun_cdf.sh

# Statistical tests from explicit post-fix root
OFFSHORE_DL_RESULTS_DIR=results/post_fix python scripts/run_statistical_tests.py

# Forecasting aggregate/Borda from explicit post-fix root
OFFSHORE_DL_RESULTS_DIR=results/post_fix python scripts/aggregate_forecasting_results.py

# Compile dissertation snapshot
tectonic reports/dissertation_results_2026-05.tex
```

## Caveats for writing dissertation text

- Treat `pre_fix/` outputs as audit history, not current benchmark evidence.
- Apply `verified_theory_implementation_errors.md` before reusing July 2026
  affected families. Source repairs were made and locally verified, but affected
  generated benchmark artifacts still need rerun or recomputation before
  corrected-implementation claims.
- State that 3W uses macro-F1 as the primary classification metric.
- Keep Stage 1 and Stage 2 3W results in separate tables.
- For forecasting, name the metric before naming a winner: TiRex leads cross-dataset MAE and R²_prod Borda diagnostics, while PatchTST/LSTM/TCN are strongest by MASE Borda after the full post-fix sync.
- For the MASE-repair ablation, do not promote `A1_missing_robust` globally; keep A0 as the conservative default and describe A1 as mixed/track-specific.
- Treat sparse h90 per-well exclusions as data-coverage caveats, not failed compute: Inner Mongolia `57-14X`/`57-15X`, SPE Berg `well_11`/`well_2`, and Volve `NO_15_9-F-5_AH`.
- For CDF, compare trained reconstruction rows separately from foundation forecast rows.
- Use R² and R²_prod as diagnostics because they remain unstable across wells.
