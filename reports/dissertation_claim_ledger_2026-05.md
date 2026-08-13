# Dissertation Claim Ledger — 2026-05

Historical evidence revision: `44402db9fc6eef8bc731c57445bbb9c8f07b5319`
Source-contract repair endpoint: `55b2a37b43763f3d1248b6ea3ccd41297a661c03`

Purpose: map every dissertation-facing benchmark claim to its source, protocol
dependency, and validity status. Historical values remain visible as provenance;
this ledger does not regenerate them or assert replacement performance.

## Source-only release metadata

| Field | Value |
| --- | --- |
| `source_fix_range` | `c7f96d41f72bffd239963c9238e0d410fb5b58b4..55b2a37b43763f3d1248b6ea3ccd41297a661c03` |
| `source_fix_commit_count` | `23` |
| `release_status` | `source_only` |
| `rerun_required` | `true` |
| `performance_status` | `unknown` |
| `benchmark_rerun_performed` | `false` |
| `promotion_allowed` | `false` |

Commits after this endpoint are Final-Verification-Wave remediation, not source fixes.
The source-only release gate validates repaired contracts and synthetic flows;
it is not a benchmark, HPO, HPC, GPU, production, or SLURM rerun. Affected
claims cannot be promoted until the applicable artifacts are regenerated under
the repaired protocol and their regenerated validators pass. No performance
improvement is known or claimed.

## Status vocabulary

| Machine status | Meaning |
| --- | --- |
| `pending_rerun` | Historical value is retained, but corrected-protocol evidence requires a rerun and regenerated validator approval. |
| `invalid` | Old artifact cannot support the claim because its protocol violates a repaired contract. |
| `historical` | Audit lineage only; not current benchmark evidence. |
| `provenance_only` | The artifact/existence fact is retained, but its values or completeness cannot be promoted scientifically. |
| `preserved` | Dependency audit found no repaired-semantic dependency; the explicit rationale limits the preserved scope. |

## Claim validity index

| Claim ID | Machine status | Promotion allowed | Audit dependencies | Old evidence disposition | Rerun requirement | Unaffected rationale |
| --- | --- | --- | --- | --- | --- | --- |
| `C-3W-S1-001` | `pending_rerun` | `false` | A1, A3, A4, B2, B6, B9 | Keep the reported RF Stage-1 ranking as historical provenance only. | Rerun all Stage-1 members with complete v2 HPO evidence, repaired full-pool fit, score-based AUC-PR, and missingness contract; regenerated validators must pass. | — |
| `C-3W-S1-002` | `pending_rerun` | `false` | A1, A3, A4, B2, B6, B9 | Keep the comparative Stage-1 values as historical provenance only. | Same repaired Stage-1 rerun and validation as C-3W-S1-001. | — |
| `C-3W-S2-001` | `pending_rerun` | `false` | B9 | Keep the Stage-2 window360 RF value as historical provenance only. | Rerun the affected Stage-2 feature path with explicit missingness indicators and regenerated validation. | — |
| `C-3W-S2-002` | `preserved` | `true` | none | Retain the reporting-boundary rule. | None; this is a protocol-separation statement, not a performance result. | The repairs do not change that Stage 1 and Stage 2 use different experimental questions and must remain separate. |
| `C-3W-S2-003` | `historical` | `false` | none | Retain failed/collapsed rows as audit lineage. | None unless those experiments are intentionally redesigned. | — |
| `C-3W-FKMAD-A0-001` | `provenance_only` | `false` | B2, B5, B6, B9 | Preserve campaign, seed, and artifact-existence facts only. | Regenerate A0 under the repaired final-fit, metric, and missingness contracts before any metric promotion. | — |
| `C-3W-FKMAD-A0-002` | `pending_rerun` | `false` | B2, B9 | Keep held-out macro-F1, weighted-F1, and accuracy values as historical provenance. | Rerun all five seeds with full-pool final fit and explicit missingness; regenerated confirmatory validator must pass. | — |
| `C-3W-FKMAD-A0-003` | `pending_rerun` | `false` | B6, B9 | Keep held-out AUC-PR values as historical provenance; do not interpret them as repaired score-only macro AUC-PR. | Rerun with declared class labels, aligned scores, `auc_pr_valid_class_count`, and missingness contract. | — |
| `C-3W-FKMAD-A0-004` | `pending_rerun` | `false` | B5, B9 | Keep held-out EDR values as historical provenance; do not interpret them as repaired event-key EDR. | Rerun with stable instance IDs and event key `(instance_id, true_non_normal_class)`. | — |
| `C-3W-FKMAD-A0-005` | `pending_rerun` | `false` | A2, A7, B5, B6 | Keep CV means and fold-std values as historical provenance only. | Regenerate with full fold coverage, nullable singleton dispersion, explicit descriptive-ddof metadata, event EDR, and score AUC-PR. | — |
| `C-3W-FKMAD-A0-006` | `invalid` | `false` | A2, A7, B2, B5, B6, B9 | The old `promote_candidate`, delta, and promotion-gate conclusion is void for current promotion. | Re-run all five seeds and pass regenerated A0 validators before any new promotion decision. | — |
| `C-3W-ENS-001` | `invalid` | `false` | B1 | Existing `stacking_rf` held-out evidence is invalid because the old stacker fit held-out labels. | Regenerate exact aligned OOF member artifacts and fit the frozen stacker only on training-pool OOF labels. | — |
| `C-3W-ENS-002` | `invalid` | `false` | B1, B2, B9 | Existing deep-ensemble performance claims are invalid/pending because old member and final-fit evidence does not satisfy the repaired protocol. | Rerun exact four-member OOF production and regenerated ensemble validation. | — |
| `C-FC-GAN-001` | `pending_rerun` | `false` | B2, B7, B9 | Keep Ganymede MAE/RMSE/R2 winner values as historical provenance only. | Rerun with full-pool final fit, observed raw-target masks, productive-state provenance, and explicit missingness. | — |
| `C-FC-GAN-002` | `pending_rerun` | `false` | A5, B2, B9 | Keep Ganymede grouped MASE ordering as historical provenance only. | Regenerate train-only MASE provenance and repaired model artifacts before comparison. | — |
| `C-FC-FULL-001` | `provenance_only` | `false` | B2, B3, B4, B8, B9 | Preserve the existence and archived row-count facts, not their claim-grade performance meaning. | Rerun affected dataset/model cells and pass regenerated schema, target, selection, missingness, and final-fit validators. | — |
| `C-FC-FULL-002` | `pending_rerun` | `false` | B3, B4, B8, B9 | Keep the old 28/28 counts as historical artifact inventory, not repaired-protocol completeness. | Regenerate coverage from exact well identities and repaired preprocessing/missingness manifests. | — |
| `C-FC-BORDA-001` | `pending_rerun` | `false` | B2, B3, B8, B9 | Keep MAE Borda ordering as historical provenance only. | Recompute only from regenerated raw-target, exact-well, missingness-aware, full-pool artifacts. | — |
| `C-FC-BORDA-002` | `pending_rerun` | `false` | B2, B3, B7, B8, B9 | Keep R2_prod Borda ordering as historical provenance only. | Recompute only from valid observed/productive-mask R2 with verified mask hashes and regenerated artifacts. | — |
| `C-FC-BORDA-003` | `pending_rerun` | `false` | A5, B2, B3, B8, B9 | Keep MASE Borda ordering as historical provenance only. | Recompute from regenerated artifacts with consistent train-only MASE provenance. | — |
| `C-FC-SPARSE-001` | `pending_rerun` | `false` | B8, B9 | Preserve the named missing-file observations, but quarantine the interpretation as policy exclusions. | Re-audit against exact selected-well identities and repaired missingness manifests before classification as exclusions. | — |
| `C-FC-ARTIFACT-001` | `preserved` | `true` | none | Preserve external-archive and checksum-manifest existence only. | None for the existence claim; metric use remains governed by the affected claim rows. | Artifact bytes, manifest presence, and archive policy do not assert that dependent performance metrics satisfy repaired semantics. |
| `C-CDF-001` | `preserved` | `true` | none | Preserve reconstruction-versus-forecast semantic separation. | None for the separation claim. | The source repairs do not make reconstruction error comparable to one-step foundation forecast error; keeping the two families separate remains necessary. |
| `C-CDF-002` | `pending_rerun` | `false` | A2, A7, B2 | Keep trained reconstruction values and the old winner statement as historical provenance only. | Rerun trained CDF models with repaired full-pool final fit and regenerate CV dispersion before ranking. | — |
| `C-CDF-003` | `preserved` | `true` | none | Preserve the foundation CDF held-out point-error comparison only; no old CV-dispersion or R2 claim is preserved. | None for held-out `forecast_error_*`; any future R2/productive or CV-dispersion claim requires repaired validation. | Foundation CDF models perform no trainable final fit, B9 governs 3W and four forecasting datasets rather than CDF, and this claim uses held-out point errors rather than R2 or fold dispersion. |
| `C-HPO-001` | `historical` | `false` | A1, A3, A4 | Old “30 completed trials” and objective-selection statements are historical and non-claim-grade. | Regenerate v2 artifacts with declared objective validity, complete trial CV summaries, and invocation-aware state counts. | — |
| `C-HPO-002` | `historical` | `false` | A2, A5, A7 | Old trial-level CV means/stds are historical because coverage, provenance, and dispersion definitions were incomplete. | Regenerate full fold coverage and metric provenance under the v2 aggregate contract. | — |
| `C-HPO-003` | `historical` | `false` | A3, A6 | Old compact best-trial/campaign summaries are historical pointers, not independently verified claim evidence. | Regenerate hash-linked summaries and pass source-reopening integrity validation. | — |
| `C-HIST-001` | `historical` | `false` | none | Keep `results/pre_fix/` as audit history only. | Explicit revalidation required for any future use. | — |
| `C-HIST-002` | `historical` | `false` | A5 | Keep old MASE/grouped-MASE values as audit history. | Regenerate with explicit consistent denominator provenance. | — |
| `C-HIST-003` | `historical` | `false` | none | Keep old CDF zero-gap CV artifacts as audit history. | Use a newly regenerated strict-gap campaign for any new claim. | — |

## Historical claim values

The following rows retain the original numbers and wording for traceability. The
machine status in the claim validity index above is authoritative if this table
uses historical natural-language labels.

| Claim ID | Historical claim or recorded value | Historical source | Machine status |
| --- | --- | --- | --- |
| `C-3W-S1-001` | RF macro-F1 0.968972 and accuracy 0.970228 were reported as the strongest Stage-1 720-window result. | Historical HPO summary on HPC. | `pending_rerun` |
| `C-3W-S1-002` | DeepONet 0.962579, MambaSL 0.962185, and LSTM 0.960046 macro-F1 were reported below RF. | Historical HPO summary on HPC. | `pending_rerun` |
| `C-3W-S2-001` | `window360_rf` macro-F1 0.987797 and accuracy 0.991537. | Historical Stage-2 campaign. | `pending_rerun` |
| `C-3W-FKMAD-A0-001` | Five seeds 41, 42, 73, 104, 137 and A0 artifact paths exist. | `results/hpo/3w/fkmad-a0-confirm-20260611T050343Z/`. | `provenance_only` |
| `C-3W-FKMAD-A0-002` | Held-out macro-F1 0.959583 ± 0.000890; weighted-F1 0.965075 ± 0.001237; accuracy 0.964899 ± 0.001237. | Historical FK-MAD A0 reports. | `pending_rerun` |
| `C-3W-FKMAD-A0-003` | Held-out AUC-PR 0.954331 ± 0.003087. | Historical FK-MAD A0 reports. | `pending_rerun` |
| `C-3W-FKMAD-A0-004` | Held-out EDR 0.992593 ± 0.001691. | Historical FK-MAD A0 reports. | `pending_rerun` |
| `C-3W-FKMAD-A0-005` | Historical CV means and fold standard deviations, including AUC-PR 0.964086 / 0.012381 and EDR 0.994199 / 0.003335. | Historical FK-MAD A0 reports. | `pending_rerun` |
| `C-3W-FKMAD-A0-006` | Historical decision `promote_candidate` and reported deltas. | Historical FK-MAD A0 final-status report. | `invalid` |
| `C-FC-GAN-001` | TiRex MAE 0.3620, RMSE 1.2481, R2 0.3537 were reported as Ganymede leaders. | Historical post-fix forecasting aggregate. | `pending_rerun` |
| `C-FC-GAN-002` | LSTM 0.0228 and TCN 0.0234 were reported as leading grouped MASE values. | Historical post-fix forecasting aggregate. | `pending_rerun` |
| `C-FC-FULL-001` | 2,737 aggregate rows across seven models, four horizons, and two well modes were recorded. | Historical sync summary and CSV. | `provenance_only` |
| `C-FC-FULL-002` | 28/28 multi-well artifacts were recorded for each of four datasets. | Historical sync summary. | `pending_rerun` |
| `C-FC-BORDA-001` | Historical MAE Borda: TiRex 1.660, Chronos-2 2.212, TimesFM 3.230. | `reports/forecasting_borda.json`. | `pending_rerun` |
| `C-FC-BORDA-002` | Historical R2_prod Borda: TiRex 2.588, Chronos-2 3.077, TimesFM 3.442. | `reports/forecasting_borda.json`. | `pending_rerun` |
| `C-FC-BORDA-003` | Historical MASE Borda: PatchTST 2.619, LSTM 3.171, TCN 3.427. | `reports/forecasting_borda.json`. | `pending_rerun` |
| `C-FC-SPARSE-001` | Missing h90 rows were recorded for Inner Mongolia 57-14X/57-15X, SPE Berg well_11/well_2, and Volve NO_15_9-F-5_AH. | Historical coverage audit. | `pending_rerun` |
| `C-CDF-001` | Trained reconstruction and foundation forecast errors use non-comparable anomaly semantics. | CDF summary methodology. | `preserved` |
| `C-CDF-002` | LSTM error_mean 0.005878 was historically the lowest trained reconstruction row. | `reports/cdf_post_fix_summary_2026-05.json`. | `pending_rerun` |
| `C-CDF-003` | Chronos held-out foundation forecast errors were historically lowest within the foundation-only table. | `reports/cdf_post_fix_summary_2026-05.json`. | `preserved` |

## Audit issue disposition map

| Issue ID | Source fix commit | Focused test | Affected claim family | Disposition |
| --- | --- | --- | --- | --- |
| `A1` | `3719f6b4ab344b9d4dbf3ffecfe7a32e03cb0a79` | `tests/test_optuna_aggregate_objective.py`; `tests/test_loss_and_metric_edge_cases.py` | HPO-selected winners and Stage-1 ranking | Historical objectives do not select repaired-protocol winners; rerun required. |
| `A2` | `29c51b345331531b438138db7193778e5e879228` | `tests/test_fold_aggregation.py` | CV coverage, FK-MAD A0 dispersion, trained CDF CV | Historical fold summaries require regeneration. |
| `A3` | `9f1c702a984c002f8c5dcddc91579aa6159ac91c` | `tests/test_hpo_result_schema.py`; `tests/test_hpo_artifact_pipeline.py` | HPO completeness and 30-trial claims | Legacy artifacts are non-claim-grade and non-skippable; rerun required. |
| `A4` | `fc6b07e6c39eda883f45c8af02eceaaa5fd10609` | `tests/test_optuna_state_accounting.py` | HPO trial-state/completion counts | Old counts are historical; regenerated invocation-aware counts required. |
| `A5` | `3f294bdadd9409659bd144f3d5f1c3146fa996a8` | `tests/test_trial_metric_provenance.py` | MASE HPO selection and MASE rankings | Old metric values are detached from complete provenance; rerun/recompute required. |
| `A6` | `c13cdea442caf945aba6b61dc4ca7041e3894ff3` | `tests/test_hpo_summary_integrity.py` | HPO campaign/best-trial summaries | Historical pointers retained; regenerated hash-linked summaries required. |
| `A7` | `29c51b345331531b438138db7193778e5e879228` | `tests/test_fold_aggregation.py` | All CV fold-dispersion claims | Old std fields are historical; regenerate with explicit population fold-score semantics. |
| `B1` | `edbbe606d5e7eb4d221e8ef252b080b970c9b597` | `tests/test_ensemble_3w.py`; `tests/test_3w_ensemble_pipeline.py` | `stacking_rf` and deep ensemble | Invalid held-out evidence; exact OOF rerun required. |
| `B2` | `59d2646f428cc495bf3531a78ad004c852b4efbb` | `tests/test_final_retraining.py` | Trainable Stage-1, FK-MAD A0, forecasting, trained CDF | Historical final-fit performance; full-pool fixed-budget rerun required. |
| `B3` | `3898e90fa52c7668783949918bd9e73e35f9f3bc` | `tests/test_forecasting_target_scale.py` | Volve/Inner Mongolia and aggregate forecasting | Historical target-scale performance; raw-physical-target rerun required. |
| `B4` | `54c61135e2fe0c1c2d5cfb2f2e6ec34af7849743` | `tests/test_forecasting_preprocessing_contract.py` | SPE-BERG/Volve reproducibility and aggregate completeness | Artifact existence retained; repaired manifest-backed rerun required. |
| `B5` | `616727157a17ca5c06010157a8f5f4e813f6c281` | `tests/test_event_detection_rate.py` | All EDR claims, including FK-MAD A0 | Historical EDR quarantined; event-key rerun required. |
| `B6` | `4bbf981d61bc1902fac5a56e8a4ec61002009ef9` | `tests/test_auc_pr_contract.py`; `tests/test_auc_pr_model_constructor_contract.py` | All classification AUC-PR claims | Historical AUC-PR quarantined; declared-label score rerun required. |
| `B7` | `be6441de9c5222c7875f50b26a69f7c6c0ea19cf` | `tests/test_forecasting_r2_contract.py` | Overall/productive R2 and R2 Borda | Historical R2 quarantined; observed/productive-mask rerun required. |
| `B8` | `91e62019906533161397402445d7cbd2869eb6b5` | `tests/test_forecasting_well_selection.py` | Per-well coverage and sparse exclusions | File observations retained; exact-well interpretation requires re-audit/rerun. |
| `B9` | `713c6c2ffe510d63c014bbb9d0ef6a54b05be858` | `tests/test_missingness_contract.py`; `tests/test_feature_checkpoint_compatibility.py` | 3W and forecasting performance families | Historical performance quarantined; missingness-aware rerun required. |

## Protected artifact baselines

These hashes were captured at the source-repair endpoint before Todo 21 edits.
They protect selected generated artifacts against this authored-document task;
they are not a substitute for the missing Todo-1 start-of-campaign
protected-root receipt.

| Path | SHA256 |
| --- | --- |
| reports/cdf_post_fix_summary_2026-05.json | `ac9e041f7e1b9f2ba8eea211bb38f45a7029beabcbfc55871b6b04e9617546da` |
| reports/forecasting_borda.json | `07d22f9cdff72849ffdd4ec775b4b7686833ba14a56a8782ac291e5aa41bfdc5` |
| reports/forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt | `b5481cdd7f2c5eddf9e61e270f70489b42fce317a9f48ebd1e73eb7d8cc4c3f7` |
| results/post_fix/forecasting_summary.csv | `4205912a1dd450723e2900eb9bd3a22b19e9b33a607f27714098d66b7f001779` |

## Release and writing rules

1. Affected values may be quoted only as historical values under their machine status.
2. No affected claim is current, verified, or promotable at this source-only endpoint.
3. Regenerated artifacts must pass their repaired validators before promotion.
4. Never write “best model” without dataset family, metric, benchmark family, and a promotable status.
5. Keep Stage 1 and Stage 2 separate and keep CDF reconstruction and foundation forecast errors separate.
6. The campaign changed source contracts and synthetic tests only: no benchmark rerun occurred and performance is unknown.
7. F4 known gap: the Todo-1 start-of-campaign protected-root provenance receipt was never created and is not recoverable from Git. Endpoint hashes cannot prove the unknown pre-capture interval.
