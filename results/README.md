# Results

Check the producing commit, evaluation protocol, and [docs/CAMPAIGNS_AND_PROVENANCE.md](../docs/CAMPAIGNS_AND_PROVENANCE.md) before quoting any stored file here. For the final post-defense dissertation tables, see [samaronejr/msc-thesis](https://github.com/samaronejr/msc-thesis); for May 2026 claim statuses, see [dissertation_claim_ledger_2026-05.md](../reports/dissertation_claim_ledger_2026-05.md).

| Subdirectory | Contents | Usage |
| --- | --- | --- |
| [pre_fix/](pre_fix/) | Pre-repair historical runs | Audit lineage only; excluded from the final dissertation forecasting campaign. |
| [post_fix/](post_fix/) | Tracked CSV summaries ([forecasting_summary.csv](post_fix/forecasting_summary.csv), [MAE](post_fix/forecasting_summary_wide_mae.csv), [productive R²](post_fix/forecasting_summary_wide_r2_prod.csv)); full per-run JSONs stay local/gitignored | Verify checksums in [forecasting_post_fix_sha256_manifest.txt](../reports/forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt) and account for the July 2026 source repairs in [verified_theory_implementation_errors.md](../reports/verified_theory_implementation_errors.md). |
| `hpo/` | Local or HPC Optuna trial logs and final evaluations | Verify final-fit status and run [validate_hpo_3w_results.py](../scripts/validate_hpo_3w_results.py) before comparing cohorts. |
| `stage2_3w/` & campaign directories | Feature/window follow-ups, fixed-parameter runs, and campaign receipts | Keep separate from 720-step Stage 1 HPO runs. |

## Comparison guidelines

- **3W classification:** Report macro-F1 with window length, feature bank, split, mixed vs. real-only subset, and window vs. file-level decision stated explicitly.
- **Production forecasting:** Keep physical and logarithmic scales, pooled and per-well splits, raw and projected outputs, and window-weighted vs. equal-well MASE aggregations separate. Check sparse long-horizon exclusions in [forecasting_coverage_report.md](../reports/forecasting_performance_audit/forecasting_coverage_report.md).
- **CDF anomaly detection (abandoned):** Historical `cdf.json` files and [cdf_post_fix_summary_2026-05.json](../reports/cdf_post_fix_summary_2026-05.json) belong to a discontinued track excluded from the final dissertation and remain only for provenance.

Direct any new run to a dedicated output directory (`--results-dir`, `OFFSHORE_DL_RESULTS_DIR`, or `--output-dir`) rather than writing into existing historical folders.

Related guides: [docs/CAMPAIGNS_AND_PROVENANCE.md](../docs/CAMPAIGNS_AND_PROVENANCE.md) · [reports/README.md](../reports/README.md)
