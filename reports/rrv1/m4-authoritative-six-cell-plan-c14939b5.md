# Authoritative M4 six-cell canary plan — main@c14939b5

Owner-ratified. Source ledger `reports/rrv1_canary_evidence_20260814.md`.
Source `c14939b5d28db26ceed456b6c66a38cb988e57a3` · tree `9862b4207bde4988e0480a94d9e732396985ac81`.

| # | Cell | Family | Dataset | Model | Task | h | Well mode | Well |
|---|---|---|---|---|---|---|---|---|
| 1 | `FC-1` | `canary_fc` | ganymede | lstm | forecasting | 7 | multi_well | — |
| 2 | `FC-2` | `canary_fc` | ganymede | lstm | forecasting | 7 | per_well | 49/22-Z01Z |
| 3 | `FC-3` | `canary_fc` | volve | lstm | forecasting | 7 | multi_well | — |
| 4 | `3W-1` | `canary_3w` | 3w | random_forest | classification | — | na | — |
| 5 | `3W-2` | `canary_3w` | 3w | convtimenet | classification | — | na | — |
| 6 | `CDF-1` | `canary_cdf` | cdf | lstm | anomaly | — | na | — |

Three independent manifests: **A** `canary_fc` (FC-1..3), **B** `canary_3w`
(3W-1..2), **C** `canary_cdf` (CDF-1). Families are never combined.

Execution gate order is **operational fail-fast**, not a scientific dependency.
A later cell begins only after the previous reaches
`execution_state=completed_unvalidated` and `validation_state=complete`.

**Withdrawn prior order** (3W Stage-1 → 3W Stage-2 → Ganymede → Volve → CDF →
FK-MAD): no `3w_stage2` family exists, Ganymede/Volve are `canary_fc` cells not
families, and FK-MAD confirmation is not an M4 canary.

**Excluded:** 3w_stage1 HPO · 3w_ensemble/"Stage-2" · fkmad_confirm · Optuna HPO
· forecasting aggregation · FK-MAD multi-seed · any promotion validator.

`owner_authorized=true` · `m4_launch_authorized=false` · `effective=false` ·
`promotion_allowed=false`
