# Verified Audit Repairs and Historical-Evidence Validity

Status: source-only validity guard at source endpoint
`55b2a37b43763f3d1248b6ea3ccd41297a661c03`.

## Release status

| Field | Value |
| --- | --- |
| `source_fix_range` | `c7f96d41f72bffd239963c9238e0d410fb5b58b4..55b2a37b43763f3d1248b6ea3ccd41297a661c03` |
| `source_fix_commit_count` | `23` |
| `release_status` | `source_only` |
| `rerun_required` | `true` |
| `performance_status` | `unknown` |
| `benchmark_rerun_performed` | `false` |
| `promotion_allowed` | `false` |

This report records repaired source contracts and synthetic tests. It does not
rewrite generated artifacts, fabricate corrected metrics, erase historical
values, or claim a performance improvement. An affected historical claim may
be reconsidered only after its artifacts are regenerated under the repaired
protocol and the regenerated validators pass.

## Audit closure map

| Issue | Repaired source semantics | Source fix commit | Focused regression evidence | Historical-evidence disposition |
| --- | --- | --- | --- | --- |
| A1 | Optuna consumes only a fully covered finite declared objective; no loss/zero substitution. | `3719f6b4ab344b9d4dbf3ffecfe7a32e03cb0a79` | `tests/test_optuna_aggregate_objective.py`; `tests/test_loss_and_metric_edge_cases.py` | HPO-selected winners remain historical pending rerun. |
| A2 | Scalar fold aggregation records valid/invalid/missing coverage; singleton std is null. | `29c51b345331531b438138db7193778e5e879228` | `tests/test_fold_aggregation.py` | Old CV summaries and FK-MAD/CDF dispersion require regeneration. |
| A3 | Claim-grade HPO artifacts require versioned kinds and full complete-trial CV evidence. | `9f1c702a984c002f8c5dcddc91579aa6159ac91c` | `tests/test_hpo_result_schema.py`; `tests/test_hpo_artifact_pipeline.py` | Legacy completeness/skip claims are non-claim-grade. |
| A4 | Trial states are counted exactly and attributed to one invocation. | `fc6b07e6c39eda883f45c8af02eceaaa5fd10609` | `tests/test_optuna_state_accounting.py` | Old completed-trial counts are historical. |
| A5 | Trial MASE values retain definition/denominator/period provenance. | `3f294bdadd9409659bd144f3d5f1c3146fa996a8` | `tests/test_trial_metric_provenance.py` | Old MASE selection/ranking values await regeneration. |
| A6 | Compact summaries hash-link and reopen immutable source trial artifacts. | `c13cdea442caf945aba6b61dc4ca7041e3894ff3` | `tests/test_hpo_summary_integrity.py` | Old summary pointers exist but are not independently verified claim evidence. |
| A7 | CV std is explicitly population dispersion across fold scores, not a CI. | `29c51b345331531b438138db7193778e5e879228` | `tests/test_fold_aggregation.py` | Old fold-dispersion claims require regeneration. |
| B1 | The exact four-member 3W stacker fits once on aligned training-pool OOF scores only. | `edbbe606d5e7eb4d221e8ef252b080b970c9b597` | `tests/test_ensemble_3w.py`; `tests/test_3w_ensemble_pipeline.py` | Existing `stacking_rf`/deep-ensemble held-out claims are invalid until rerun. |
| B2 | Trainable final fit uses every outer-training-pool sample for a lower-median fixed epoch budget. | `59d2646f428cc495bf3531a78ad004c852b4efbb` | `tests/test_final_retraining.py` | Trainable Stage-1, FK-MAD, forecasting, and CDF performance awaits rerun. |
| B3 | Forecasting targets/metrics stay on raw physical scale; optional log1p is a separate input. | `3898e90fa52c7668783949918bd9e73e35f9f3bc` | `tests/test_forecasting_target_scale.py` | Affected Volve/Inner Mongolia and aggregate forecasting claims await rerun. |
| B4 | All four forecasting preprocessors validate complete config before I/O and emit deterministic manifests. | `54c61135e2fe0c1c2d5cfb2f2e6ec34af7849743` | `tests/test_forecasting_preprocessing_contract.py` | Old reproducibility/completeness is provenance only. |
| B5 | EDR uses event key `(instance_id, true_non_normal_class)`; class coverage is separate. | `616727157a17ca5c06010157a8f5f4e813f6c281` | `tests/test_event_detection_rate.py` | Every old EDR value, including FK-MAD A0, is pending rerun. |
| B6 | AUC-PR is score-only macro one-vs-rest over declared labels with valid-class counts. | `4bbf981d61bc1902fac5a56e8a4ec61002009ef9` | `tests/test_auc_pr_contract.py`; `tests/test_auc_pr_model_constructor_contract.py` | Every old classification AUC-PR value is pending rerun. |
| B7 | Overall/productive R2 use observed raw targets and verified productive-mask provenance; undefined is null. | `be6441de9c5222c7875f50b26a69f7c6c0ea19cf` | `tests/test_forecasting_r2_contract.py` | Old R2/R2_prod values and Borda rankings are pending rerun. |
| B8 | Per-well mode requires one exact known well and binds metadata, filename, and split identity. | `91e62019906533161397402445d7cbd2869eb6b5` | `tests/test_forecasting_well_selection.py` | Sparse/per-well interpretations await exact-well re-audit/rerun. |
| B9 | Absent, missing, measured-zero, and unobserved-target states remain distinct end to end. | `713c6c2ffe510d63c014bbb9d0ef6a54b05be858` | `tests/test_missingness_contract.py`; `tests/test_feature_checkpoint_compatibility.py` | 3W and four-dataset forecasting performance families await missingness-aware rerun. |

The two final commits `a6a19a9101b1125c7f0cce5a03ca96903085f438`
and `864b300a9428deb9169e53ebcf2ed90cd4c6d9e1` close integration regressions
without changing the scientific dispositions above.

## Affected historical families

| Family | Machine status | Why affected | Required before promotion |
| --- | --- | --- | --- |
| 3W Stage-1 winner/comparative claims | `pending_rerun` | A1/A3/A4 objective/completeness and B2/B6/B9 final-fit/metric/input semantics changed. | Complete repaired Stage-1 rerun and regenerated validator approval. |
| FK-MAD A0 artifact existence | `provenance_only` | Campaign and five-seed files can exist while dependent metrics are non-promotable. | Existence remains citable; all performance requires repaired five-seed rerun. |
| FK-MAD A0 F1/accuracy | `pending_rerun` | B2 full-pool fit and B9 missingness can affect values. | Repaired five-seed rerun and confirmatory gate. |
| FK-MAD A0 AUC-PR | `pending_rerun` | B6 requires aligned scores, declared labels, and `auc_pr_valid_class_count`. | Repaired score-based rerun. |
| FK-MAD A0 EDR | `pending_rerun` | B5 requires identifiable event keys. | Repaired event-aware rerun. |
| FK-MAD A0 CV means/dispersion | `pending_rerun` | A2/A7 require explicit fold coverage and descriptive nullable dispersion. | Regenerated full-coverage CV summaries. |
| FK-MAD A0 `promote_candidate`/delta conclusion | `invalid` | It combines affected final-fit, metric, missingness, and dispersion evidence. | A new decision only after all regenerated validators pass. |
| `stacking_rf` and deep ensemble | `invalid` | B1 old stacker used held-out labels and lacked exact OOF membership. | Exact four-member OOF rerun and ensemble validator approval. |
| Ganymede winner/MASE/R2 | `pending_rerun` | A5 and B2/B7/B9 affect final fit, MASE provenance, masks, and inputs. | Regenerated repaired-protocol artifacts. |
| Full forecasting performance/completeness/Borda | `pending_rerun` or `provenance_only` | B2/B3/B4/B7/B8/B9 affect target, input, well, R2, final fit, and coverage meaning. | Rerun affected cells, rebuild summaries, pass regenerated validators. |
| Sparse h90 per-well interpretation | `pending_rerun` | B8/B9 can change selected population and exclusion classification. | Exact-well/missingness re-audit. |
| CDF trained winner/CV dispersion | `pending_rerun` | B2 changes trainable final fit; A2/A7 change CV dispersion. | Repaired trained-model rerun and CV regeneration. |
| HPO trial/completeness/summary claims | `historical` | A1-A7 changed objectives, coverage, schema, states, provenance, summary integrity, and dispersion. | Claim-grade v2 regeneration and validation. |

## Explicitly preserved claims

| Claim family | Machine status | Unaffected rationale |
| --- | --- | --- |
| CDF reconstruction-versus-foundation semantic separation (`C-CDF-001`) | `preserved` | None of the repairs makes reconstruction error comparable to one-step forecast error; reporting them separately remains a methodology requirement. |
| Foundation CDF held-out point-error comparison (`C-CDF-003`) | `preserved` | These zero-shot rows have no trainable final fit, their claim basis is held-out `forecast_error_*` rather than R2/productive masks or fold dispersion, and B9 governs 3W plus the four forecasting datasets rather than CDF. Old foundation CV-dispersion claims are not preserved. |
| Forecasting artifact/checksum/archive existence (`C-FC-ARTIFACT-001`) | `preserved` | File and checksum-manifest existence is provenance, not a claim that metric semantics or winners are valid. |
| Stage-1/Stage-2 separation | `preserved` | Distinct experimental questions still cannot be pooled even though affected performance rows await rerun. |
| Historical run/job/artifact identifiers | `preserved` | Existence facts identify provenance and do not promote corrected performance. |

## Promotion prohibition

For every affected family:

1. retain old artifacts and numbers as history;
2. do not label them current, verified, corrected, or claim-grade;
3. rerun under the repaired protocol;
4. regenerate summaries/validators rather than editing old bytes;
5. permit promotion only after all applicable regenerated validators pass.

The repaired source contracts predict neither the direction nor magnitude of a
future metric change. Performance remains unknown.

## Source-only verification boundary

The integrated gate is a regression comparison, not “all tests green.” Two
environmental collection errors are pre-existing and explicitly excluded:

- `tests/test_patchtst.py`: installed `transformers` lacks
  `PatchTSTForClassification`;
- `tests/test_fkmad.py`: `selective_scan_cuda` has a PyTorch/CUDA ABI symbol
  mismatch.

The permitted suite excludes those collection blockers and requires the sorted
`FAILED` node-ID set to introduce zero failures relative to the stored
`4bbf981` baseline. These exclusions are environment limitations, not passing
results.

## Known F4 provenance gap

The Todo-1 start-of-campaign protected-root provenance receipt was never
created and is not recoverable from Git, as documented in
`task-1-protected-root-receipt-recovery.md`. Current endpoint hashes can prove
selected files were unchanged during Todo 21, but cannot retroactively prove
the unknown pre-capture interval. No baseline is fabricated to hide that gap.
