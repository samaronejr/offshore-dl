# Forecasting Claim Status: Historical versus Current

Plan: `forecasting-preprocessing-audit`, todo 5 (Phase 1).
Companion: `reports/forecasting_repair/forecasting_audit_spec.md`.

Scope: every `C-FC-*` claim id recorded in `reports/dissertation_claim_ledger_2026-05.md`.
Nine ids exist, and all nine appear below exactly once.

Sources, quoted rather than reinterpreted:

- `reports/dissertation_claim_ledger_2026-05.md` (claim validity index, historical value
  table, and the release and writing rules).
- `reports/README.md` (current validity guidance for forecasting reporting).
- `results/README.md` (post-fix campaign status and promotion flag).

**Repaired-protocol performance is UNKNOWN pending rerun.** The ledger records
`performance_status = unknown`, `benchmark_rerun_performed = false`, and
`promotion_allowed = false` at the source-only endpoint. Rule 2 of its release and writing
rules states plainly that no affected claim is current, verified, or promotable at that
endpoint. Nothing in this table changes a historical status, re-ranks a historical
ordering, or names a current forecasting winner. Where a repaired-protocol value is not
known, the current status stays `unknown`.

## Status vocabulary (from the ledger)

| Machine status | Meaning |
| --- | --- |
| `pending_rerun` | Historical value is retained, but corrected-protocol evidence requires a rerun and regenerated validator approval. |
| `provenance_only` | The artifact/existence fact is retained, but its values or completeness cannot be promoted scientifically. |
| `preserved` | Dependency audit found no repaired-semantic dependency; the explicit rationale limits the preserved scope. |

## Claim table

| Claim ID | Historical claim or recorded value | Historical source | `historical_status` | `current_status` | Evidence bucket | Non-promotion rationale (ledger text) |
| --- | --- | --- | --- | --- | --- | --- |
| `C-FC-GAN-001` | TiRex MAE 0.3620, RMSE 1.2481, R2 0.3537 were reported as Ganymede leaders. | Historical post-fix forecasting aggregate. | `pending_rerun` | `unknown` (repaired-protocol performance not known; `promotion_allowed=false`) | `historical` | "Keep Ganymede MAE/RMSE/R2 winner values as historical provenance only." Rerun requirement: "Rerun with full-pool final fit, observed raw-target masks, productive-state provenance, and explicit missingness." Audit dependencies B2, B7, B9. |
| `C-FC-GAN-002` | LSTM 0.0228 and TCN 0.0234 were reported as leading grouped MASE values. | Historical post-fix forecasting aggregate. | `pending_rerun` | `unknown` (repaired-protocol performance not known; `promotion_allowed=false`) | `historical` | "Keep Ganymede grouped MASE ordering as historical provenance only." Rerun requirement: "Regenerate train-only MASE provenance and repaired model artifacts before comparison." Audit dependencies A5, B2, B9. |
| `C-FC-FULL-001` | 2,737 aggregate rows across seven models, four horizons, and two well modes were recorded. | Historical sync summary and CSV. | `provenance_only` | `unknown` (existence fact retained; values and completeness not promotable) | `historical` | "Preserve the existence and archived row-count facts, not their claim-grade performance meaning." Rerun requirement: "Rerun affected dataset/model cells and pass regenerated schema, target, selection, missingness, and final-fit validators." Audit dependencies B2, B3, B4, B8, B9. |
| `C-FC-FULL-002` | 28/28 multi-well artifacts were recorded for each of four datasets. | Historical sync summary. | `pending_rerun` | `unknown` (repaired-protocol completeness not known; `promotion_allowed=false`) | `historical` | "Keep the old 28/28 counts as historical artifact inventory, not repaired-protocol completeness." Rerun requirement: "Regenerate coverage from exact well identities and repaired preprocessing/missingness manifests." Audit dependencies B3, B4, B8, B9. |
| `C-FC-BORDA-001` | Historical MAE Borda: TiRex 1.660, Chronos-2 2.212, TimesFM 3.230. | `reports/forecasting_borda.json`. | `pending_rerun` | `unknown` (ordering not re-derived here; `promotion_allowed=false`) | `historical` | "Keep MAE Borda ordering as historical provenance only." Rerun requirement: "Recompute only from regenerated raw-target, exact-well, missingness-aware, full-pool artifacts." Audit dependencies B2, B3, B8, B9. |
| `C-FC-BORDA-002` | Historical R2_prod Borda: TiRex 2.588, Chronos-2 3.077, TimesFM 3.442. | `reports/forecasting_borda.json`. | `pending_rerun` | `unknown` (ordering not re-derived here; `promotion_allowed=false`) | `historical` | "Keep R2_prod Borda ordering as historical provenance only." Rerun requirement: "Recompute only from valid observed/productive-mask R2 with verified mask hashes and regenerated artifacts." Audit dependencies B2, B3, B7, B8, B9. |
| `C-FC-BORDA-003` | Historical MASE Borda: PatchTST 2.619, LSTM 3.171, TCN 3.427. | `reports/forecasting_borda.json`. | `pending_rerun` | `unknown` (ordering not re-derived here; `promotion_allowed=false`) | `historical` | "Keep MASE Borda ordering as historical provenance only." Rerun requirement: "Recompute from regenerated artifacts with consistent train-only MASE provenance." Audit dependencies A5, B2, B3, B8, B9. |
| `C-FC-SPARSE-001` | Missing h90 rows were recorded for Inner Mongolia 57-14X/57-15X, SPE Berg well_11/well_2, and Volve NO_15_9-F-5_AH. | Historical coverage audit. | `pending_rerun` | `unknown` (classification as exclusions not re-audited here) | `historical` | "Preserve the named missing-file observations, but quarantine the interpretation as policy exclusions." Rerun requirement: "Re-audit against exact selected-well identities and repaired missingness manifests before classification as exclusions." Audit dependencies B8, B9. |
| `C-FC-ARTIFACT-001` | External-archive and checksum-manifest existence and archive policy. | `reports/dissertation_external_archive_manifest_2026-05.md` and `reports/forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt`. | `preserved` (`promotion_allowed = true`, existence scope only) | `preserved`, existence scope only; dependent performance metrics remain `unknown` | `historical` | Ledger unaffected rationale: "Artifact bytes, manifest presence, and archive policy do not assert that dependent performance metrics satisfy repaired semantics." Rerun requirement: "None for the existence claim; metric use remains governed by the affected claim rows." |

Row count: 9. That's every `C-FC-*` id in the ledger, and no id appears twice.

## Reporting constraints carried forward

From `reports/README.md`:

- For forecasting, do not name a current winner. The historical Borda and Ganymede
  orderings are `pending_rerun`, and performance is unknown under the repaired protocol.
- For the historical MASE-repair ablation, promote neither A0 nor `A1_missing_robust`.
  Retain the old mixed, track-specific decision only as provenance pending repaired rerun.
- Treat sparse h90 per-well exclusions as data-coverage caveats, not failed compute:
  Inner Mongolia `57-14X`/`57-15X`, SPE Berg `well_11`/`well_2`, and Volve
  `NO_15_9-F-5_AH`.
- `reports/forecasting_borda.json` is a historical diagnostic. The artifact is retained
  unchanged, and all MAE/MASE/R2_prod Borda winner claims are pending repaired-protocol
  rerun or recomputation.

From `results/README.md`: `C-FC-FULL-001=provenance_only`, `C-FC-FULL-002=pending_rerun`,
`C-FC-BORDA-001=pending_rerun`, `C-FC-BORDA-002=pending_rerun`,
`C-FC-BORDA-003=pending_rerun`, `C-FC-SPARSE-001=pending_rerun`,
`promotion_allowed=false`.

From the ledger's release and writing rules: affected values may be quoted only as
historical values under their machine status. Rule 4 does not permit the phrase
"best model" is not permitted without a dataset family, metric, benchmark family, and promotable status. No
such promotable status exists for any forecasting claim here, so a best model is not named
and a current winner is not declared anywhere in this table.

## What this table does not do

- It doesn't promote or re-rank any historical result.
- It does not declare a current forecasting winner or a current best model.
- It doesn't compute or quote a new performance number. Every value above is a quoted
  historical record under its machine status.
- It doesn't treat the historical A0 versus A1 ablation as a current finding.
