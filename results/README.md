# Results

A result path indicates where a file was written. To decide whether a value supports a claim, check its producing revision, cohort and [claim status](../reports/dissertation_claim_ledger_2026-05.md).

| Location | What is available | How to use it |
| --- | --- | --- |
| [pre_fix/](pre_fix/) | Historical outputs before validity repairs | Audit and lineage only. Do not fill gaps in current tables with these files. |
| [post_fix/](post_fix/) | Tracked [forecast rows](post_fix/forecasting_summary.csv), [MAE](post_fix/forecasting_summary_wide_mae.csv) and [productive R²](post_fix/forecasting_summary_wide_r2_prod.csv) summaries. Detailed runs may be local only. | Check [manifest hashes](../reports/forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt) and the later [July repairs](../reports/verified_theory_implementation_errors.md). |
| `hpo/` | Local or cluster trial histories and final evaluations | A completed trial is not a held-out benchmark. Check final-fit status and the [validator](../scripts/validate_hpo_3w_results.py). |
| `stage2_3w/` and campaign-specific roots | Feature or window variants, fixed runs and campaign receipts | Match identities and grants. Never pool them with Stage 1 HPO. |

## Reading a comparison

- **3W:** use macro-F1. Hold window, features, split and population fixed. The [historical tables](../reports/dissertation_final_tables_2026-05.md) separate Stage 1 and Stage 2. The old Hydra–ROCKET memory failure and collapsed raw variants are not successful baselines.
- **Forecasting:** distinguish physical from log targets, pooled from per-well results, and observed from productive masks. Check the naive denominator before reusing MASE. The [coverage audit](../reports/forecasting_performance_audit/forecasting_coverage_report.md) records sparse long-horizon cases.
- **CDF:** the [summary](../reports/cdf_post_fix_summary_2026-05.json) separates trained reconstruction and one-step prediction errors. Pre-fix zero-gap CV is not valid evidence for the later temporal protocol.

Use a new output directory for new runs. Where supported, set `--results-dir` or `OFFSHORE_DL_RESULTS_DIR` for production and `--output-dir` for HPO. Never overwrite a sealed cohort to update a table.

[Campaigns and provenance](../docs/CAMPAIGNS_AND_PROVENANCE.md) · [Reports](../reports/README.md)
