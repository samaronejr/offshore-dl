# rrv1 Discovery D-3, D-7, and D-8

This fragment audits the merged tree at campaign SHA
`c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86`. The authoritative PR #8
changed-file inventory was obtained with:

```bash
git -C /home/samarone/Documents/final_msc_prh-rrv1-main diff --stat \
  d8a0a4fa9ac3f5fa1049768b7c09b84d4e1b35ec..c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86
git -C /home/samarone/Documents/final_msc_prh-rrv1-main diff --name-status \
  d8a0a4fa9ac3f5fa1049768b7c09b84d4e1b35ec..c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86
```

The audit uses source and regression tests, not historical performance values.
The merged validity guard itself says the repair is source-only, no benchmark
rerun occurred, and promotion is prohibited
(`reports/verified_theory_implementation_errors.md:6-22`).

## 🏷️ D-3 — Canonical A/B audit-label mapping

The canonical definitions are the merged PR #8 closure map
(`reports/verified_theory_implementation_errors.md:24-43`). Full pytest node
IDs below make the file-level evidence in that map executable and
unambiguous.

| Label | One-line definition | Canonical source (file:line) | Regression test node ID(s) that cover it |
| --- | --- | --- | --- |
| A1 | Optuna accepts only a finite declared objective with complete planned-fold coverage; it never substitutes loss or zero. | `reports/verified_theory_implementation_errors.md:28` | `tests/test_optuna_aggregate_objective.py::test_aggregate_only_unrepresentable_declared_mean_prunes_cleanly` (`tests/test_optuna_aggregate_objective.py:104`); `tests/test_optuna_aggregate_objective.py::test_aggregate_only_objective_prunes_partial_coverage_as_one_of_two` (`tests/test_optuna_aggregate_objective.py:138`); `tests/test_loss_and_metric_edge_cases.py::test_invalid_objective_intermediate_prunes_without_reporting` (`tests/test_loss_and_metric_edge_cases.py:117`) |
| A2 | Scalar fold aggregates record valid, invalid, missing, expected, and coverage fields; singleton dispersion is null. | `reports/verified_theory_implementation_errors.md:29` | `tests/test_fold_aggregation.py::test_fold_aggregation_contract_counts_missing_invalid_and_single_value` (`tests/test_fold_aggregation.py:74`) |
| A3 | Claim-grade HPO outputs require versioned result kinds plus complete per-trial CV evidence. | `reports/verified_theory_implementation_errors.md:30` | `tests/test_hpo_result_schema.py::test_hpo_result_contract_pins_exact_kinds_statuses_and_versions` (`tests/test_hpo_result_schema.py:94`); `tests/test_hpo_artifact_pipeline.py::test_complete_trial_contract_rejects_malformed_or_partial_coverage` (`tests/test_hpo_artifact_pipeline.py:211`) |
| A4 | Trial-state counts are exact and scoped to one invocation, including resumed/foreign trials. | `reports/verified_theory_implementation_errors.md:31` | `tests/test_optuna_state_accounting.py::test_resumed_generic_hpo_counts_only_current_invocation_as_started` (`tests/test_optuna_state_accounting.py:168`); `tests/test_optuna_state_accounting.py::test_trial_state_accounting_partitions_all_states_and_foreign_trials` (`tests/test_optuna_state_accounting.py:232`) |
| A5 | Trial MASE retains its definition, denominator source, and period provenance. | `reports/verified_theory_implementation_errors.md:32` | `tests/test_trial_metric_provenance.py::test_consistent_mase_provenance_survives_sqlite_reload` (`tests/test_trial_metric_provenance.py:210`); `tests/test_trial_metric_provenance.py::test_primary_mase_rejects_each_inconsistent_provenance_dimension` (`tests/test_trial_metric_provenance.py:341`) |
| A6 | Compact HPO summaries hash-link to and reopen immutable source trial artifacts. | `reports/verified_theory_implementation_errors.md:33` | `tests/test_hpo_summary_integrity.py::test_valid_v2_model_artifact_produces_compact_reference` (`tests/test_hpo_summary_integrity.py:98`); `tests/test_hpo_summary_integrity.py::test_reference_resolves_relative_path_and_trials_pointer` (`tests/test_hpo_summary_integrity.py:128`) |
| A7 | CV standard deviation is population dispersion (`ddof=0`) across fold scores, not a standard error or confidence interval. | `reports/verified_theory_implementation_errors.md:34` | `tests/test_fold_aggregation.py::test_fold_aggregation_contract_emits_flat_complete_metric_family` (`tests/test_fold_aggregation.py:45-71`); `tests/test_fold_aggregation.py::test_cv_dispersion_ddof_requires_actual_integer` (`tests/test_fold_aggregation.py:300-313`) |
| B1 | The exact four-member 3W stacker is fit once, using aligned training-pool OOF scores only and never held-out labels. | `reports/verified_theory_implementation_errors.md:35` | `tests/test_3w_ensemble_pipeline.py::test_pipeline_fits_stacker_once_on_exact_oof_only` (`tests/test_3w_ensemble_pipeline.py:170`); `tests/test_3w_ensemble_pipeline.py::test_same_exact_members_feed_stacking_majority_and_soft` (`tests/test_3w_ensemble_pipeline.py:390`); `tests/test_3w_ensemble_pipeline.py::test_heldout_label_mutation_changes_only_evaluation` (`tests/test_3w_ensemble_pipeline.py:445`) |
| B2 | A trainable final fit uses every outer-training-pool sample for a lower-median fixed epoch budget. | `reports/verified_theory_implementation_errors.md:36` | `tests/test_final_retraining.py::test_fixed_epoch_budget_uses_lower_median_best_epoch_plus_one` (`tests/test_final_retraining.py:226`); `tests/test_final_retraining.py::test_final_retrain_uses_every_observed_full_pool_target_and_skips_unobserved` (`tests/test_final_retraining.py:305`) |
| B3 | Forecasting targets and metrics remain on raw physical scale; any `log1p` value is a distinct input feature. | `reports/verified_theory_implementation_errors.md:37` | `tests/test_forecasting_target_scale.py::test_base_model_training_step_uses_raw_physical_targets` (`tests/test_forecasting_target_scale.py:53`); `tests/test_forecasting_target_scale.py::test_forecasting_loss_and_metrics_stay_on_raw_scale` (`tests/test_forecasting_target_scale.py:229`) |
| B4 | All four forecasting preprocessors validate complete configuration before I/O and emit deterministic manifests. | `reports/verified_theory_implementation_errors.md:38` | `tests/test_forecasting_preprocessing_contract.py::test_checked_in_forecasting_configs_declare_every_todo13_decision` (`tests/test_forecasting_preprocessing_contract.py:63`); `tests/test_forecasting_preprocessing_contract.py::test_each_preprocessor_rejects_invalid_config_before_any_io_or_mutation` (`tests/test_forecasting_preprocessing_contract.py:152`); `tests/test_forecasting_preprocessing_contract.py::test_preprocessor_manifest_is_byte_stable_across_distinct_temp_parents` (`tests/test_forecasting_preprocessing_contract.py:200`) |
| B5 | EDR uses event key `(instance_id, true_non_normal_class)` and reports class coverage separately. | `reports/verified_theory_implementation_errors.md:39` | `tests/test_event_detection_rate.py::test_edr_counts_repeated_windows_for_one_event_once` (`tests/test_event_detection_rate.py:62`); `tests/test_event_detection_rate.py::test_edr_distinguishes_same_instance_with_different_fault_classes` (`tests/test_event_detection_rate.py:76`); `tests/test_event_detection_rate.py::test_class_detection_rate_is_separate_and_counted_without_ids` (`tests/test_event_detection_rate.py:255`) |
| B6 | Classification AUC-PR is score-only macro one-vs-rest over declared labels and carries valid-class counts. | `reports/verified_theory_implementation_errors.md:40` | `tests/test_auc_pr_contract.py::test_nonperfect_reordered_columns_match_independent_sklearn_oracle` (`tests/test_auc_pr_contract.py:68`); `tests/test_auc_pr_contract.py::test_no_eligible_classes_is_nullable_and_strict_json_is_null` (`tests/test_auc_pr_contract.py:152`); `tests/test_auc_pr_model_constructor_contract.py::test_declared_class_labels_bind_auc_pr_score_columns` (`tests/test_auc_pr_model_constructor_contract.py:153`) |
| B7 | Overall and productive R² use observed raw targets with verified productive-mask provenance; undefined values are null. | `reports/verified_theory_implementation_errors.md:41` | `tests/test_forecasting_r2_contract.py::test_observed_and_productive_metrics_use_the_declared_raw_populations` (`tests/test_forecasting_r2_contract.py:28`); `tests/test_forecasting_r2_contract.py::test_productive_r2_unavailability_never_falls_back_or_substitutes_zero` (`tests/test_forecasting_r2_contract.py:234`); `tests/test_forecasting_r2_contract.py::test_masks_identity_order_and_provenance_are_fail_closed` (`tests/test_forecasting_r2_contract.py:270`) |
| B8 | Per-well mode selects one exact known well and binds configured metadata, filename, and split identity. | `reports/verified_theory_implementation_errors.md:42` | `tests/test_forecasting_well_selection.py::test_per_well_rejects_malformed_or_unknown_selection_before_windows` (`tests/test_forecasting_well_selection.py:68`); `tests/test_forecasting_well_selection.py::test_multi_well_excludes_unconfigured_processed_population` (`tests/test_forecasting_well_selection.py:124`); `tests/test_forecasting_well_selection.py::test_shutdown_only_per_well_fails_before_candidate_windows` (`tests/test_forecasting_well_selection.py:145`) |
| B9 | Absent, missing, measured-zero, and unobserved-target states stay distinct end to end. | `reports/verified_theory_implementation_errors.md:43` | `tests/test_missingness_contract.py::test_missingness_profile_preserves_feature_states_and_target_exclusions` (`tests/test_missingness_contract.py:47`); `tests/test_missingness_contract.py::test_forecasting_preprocessor_preserves_state_before_fill` (`tests/test_missingness_contract.py:106`); `tests/test_missingness_contract.py::test_profiled_input_imputer_fits_only_explicit_training_rows` (`tests/test_missingness_contract.py:224`); `tests/test_feature_checkpoint_compatibility.py::test_observed_target_mask_excludes_unobserved_values_from_training_loss` (`tests/test_feature_checkpoint_compatibility.py:342`) |

## 🧭 D-7 — FK-MAD A0 confirmatory parameter source

**D-7 verdict — FK-MAD A0 confirmatory params come from the required
claim-grade 3W Stage-1 HPO source artifact's `hpo.best_params`, not from
checked-in fixed params. Therefore wave 3W-2 BLOCKS on wave 3W-1.**

The decisive execution chain is:

1. The evaluator requires `--source-result`; it has no checked-in-parameter
   mode (`scripts/run_fkmad_fixed_params_eval.py:176-188`).
2. `load_source_result()` assesses that file as a current 3W HPO source and
   rejects it unless the claim-grade validator passes, including required
   `input_norm_mode` in `best_params`
   (`scripts/run_fkmad_fixed_params_eval.py:39-45`).
3. `_prepare_fixed_eval()` loads the ordinary merged config only as the base,
   then passes `source_result["hpo"]["best_params"]` into
   `_apply_best_params_to_final_eval()`
   (`scripts/run_fkmad_fixed_params_eval.py:72-86`). That helper routes every
   selected HPO parameter into final model kwargs or training config
   (`scripts/run_optuna_hpo.py:582-625`).
4. Each five-seed result copies the source HPO `best_params`, records the
   source label, and runs the model with `prepared["best_kwargs"]`
   (`scripts/run_fkmad_fixed_params_eval.py:123-164`). The dry-run also prints
   the source artifact's `best_params`
   (`scripts/run_fkmad_fixed_params_eval.py:201-231`).
5. The checked-in `fkmad.yaml` does contain historical HPO-looking architecture
   and optimizer values (`configs/models/fkmad.yaml:6-26`), and the 3W registry
   provides smaller base kwargs (`scripts/run_optuna_hpo.py:680-693`), but both
   are inputs to the subsequent source-HPO override rather than the
   confirmatory parameter authority
   (`scripts/run_fkmad_fixed_params_eval.py:82-96`).

The prior campaign used
`results/hpo/3w/fkmad-improvement-20260608T145000Z/fkmad.json` as that source
artifact (`reports/fkmad_improvement/fkmad_a0_confirmatory_implementation_status.md:26-30`).
That historical path demonstrates the mechanism only: merged audit A1 says
HPO-selected winners remain historical pending rerun
(`reports/verified_theory_implementation_errors.md:28`), so it cannot make the
new repaired A0 wave independent of the repaired Stage-1 HPO wave.

### Merged-tree launcher gap

The requested shell launchers
`scripts/slurm_fkmad_fixed_params_seeds.sh` and
`scripts/submit_fkmad_fixed_params_seeds.sh` are absent and untracked at the
campaign SHA. This was checked with `git ls-files` and direct filesystem lookup.
The merged reports still list both as prior implementation files
(`reports/fkmad_improvement/fkmad_a0_confirmatory_implementation_status.md:15-18`),
and a regression test still tries to execute the submit script
(`tests/test_fkmad_confirmatory_cli.py:120-146`). Because the merged files do
not exist, they have no line-addressable source that could supply a different
parameter policy. The surviving executable contract is therefore the required
`--source-result` HPO path above.

## 🔬 D-8 — CDF zero-shot / foundation-model interference audit

**D-8 verdict — MUST_RERUN. The CDF foundation `forecast_error_*` rows cross
PR #8-modified production aggregation and serialization code, so positive
non-interference is not established. Historical artifacts may remain only as
provenance; they are not repaired-protocol rows.**

The hard semantic boundary remains intact: CDF trained models emit
reconstruction `error_*`, while foundation models are renamed to
`forecast_error_*` (`scripts/run_production_cdf.py:123-128`). The dedicated
regression test enforces that namespace separation
(`tests/test_production.py:863-881`). A rerun must not pool the two families.

### Actual CDF foundation execution path

```mermaid
flowchart LR
    accTitle: CDF Foundation Execution Path
    accDescr: The CDF production entry point creates prediction-mode windows, runs a zero-shot wrapper directly, computes anomaly forecast errors, aggregates folds, and serializes the result without using ExperimentRunner final fit.

    main["main dispatch<br/>run_production_cdf.py:329-363"]
    fm["run_fm_cdf<br/>run_production_cdf.py:182-298"]
    data["CDFDataset prediction mode<br/>datasets.py:1091-1209"]
    split["Holdout + SlidingWindowCV<br/>cv.py:566-622,655-711"]
    wrapper["Chronos / TimesFM / TiRex<br/>run_production_cdf.py:206-233"]
    metric["MetricRegistry anomaly error<br/>metrics.py:370-374,1136-1182"]
    aggregate["Fold aggregation<br/>aggregation.py:318-341"]
    serialize["Strict result serialization<br/>serialization.py:47-104"]

    main --> fm --> data --> split --> wrapper --> metric --> aggregate --> serialize
```

`main()` sends trained models through `run_trained_model()` but sends every
other model directly through `run_fm_cdf()`
(`scripts/run_production_cdf.py:339-363`). The direct foundation path creates a
prediction-mode `CDFDataset`, computes a temporal holdout and inner sliding
folds, normalizes from training indices, invokes the wrapper, computes anomaly
errors, aggregates folds, and returns test/CV payloads
(`scripts/run_production_cdf.py:182-298`).

### Changed-file versus changed-line dependency result

| Concern | PR #8 changed the file? | Changed lines on the CDF foundation path? | Dependency evidence and consequence |
| --- | --- | --- | --- |
| Production entry point | Yes: `scripts/run_production_cdf.py` is in the authoritative PR diff. | **Yes.** | `run_fm_cdf()` now calls the new shared aggregate directly at `scripts/run_production_cdf.py:235-265`; the regression suite explicitly checks `scripts.run_production_cdf` as an adapter to that contract at `tests/test_fold_aggregation.py:267-281`. |
| Nullable-metric handling and dispersion | Yes: `src/offshore_dl/evaluation/aggregation.py` was added. | **Yes.** | The aggregate now counts valid/invalid/missing values, emits coverage, makes insufficient dispersion null, and adds schema/dispersion metadata (`src/offshore_dl/evaluation/aggregation.py:262-341`). The canonical tests define singleton-null and population-`ddof=0` behavior (`tests/test_fold_aggregation.py:45-97`). This changes old foundation CV fields even when held-out point errors are finite. |
| Serialization | Yes: `src/offshore_dl/utils/serialization.py` was modified. | **Yes.** | Both per-model CDF JSON and the CDF summary cross `_make_serializable` (`scripts/run_production_cdf.py:360-391`). The repaired serializer maps non-finite floats to null and rejects unsupported/non-string-key values (`src/offshore_dl/utils/serialization.py:47-104`), unlike the old permissive conversion boundary. |
| Anomaly metric calculation | Yes: `src/offshore_dl/evaluation/metrics.py` was modified. | The file is traversed, but the changed A/B work does **not** alter the finite anomaly-error formula. | The direct calls are `scripts/run_production_cdf.py:258-282`; the current dispatch reaches `compute_anomaly()` (`src/offshore_dl/evaluation/metrics.py:282-287,370-374`). The RMSE/percentile body remains the same finite-value calculation (`src/offshore_dl/evaluation/metrics.py:1136-1182`). This narrows the interference finding but does not undo the direct aggregation/serialization changes. |
| Generic zero-shot anomaly fail-closed gate | Yes: `src/offshore_dl/training/experiment.py` was modified. | **No, not on this direct CDF FM path.** | `ExperimentRunner` now rejects zero-shot anomaly evaluation (`src/offshore_dl/training/experiment.py:643-650`), but only the trained CDF branch constructs `ExperimentRunner` (`scripts/run_production_cdf.py:131-179`). Foundation models bypass it through `run_fm_cdf()` (`scripts/run_production_cdf.py:182-298,349-358`). Thus the generic fail-closed repair is not itself the rerun reason. |
| Final-fit repair | Yes: `src/offshore_dl/training/experiment.py` and `src/offshore_dl/training/trainer.py` were modified. | **No.** | The foundation path instantiates a wrapper and calls `forward()` under `no_grad()` (`scripts/run_production_cdf.py:206-233`); it never constructs a trainer or calls fit. The wrapper classes declare `is_zero_shot=True` and implement anomaly forecasting directly (`src/offshore_dl/models/chronos_wrapper.py:26-40,82-125`; `src/offshore_dl/models/timesfm_wrapper.py:36-51,111-151`; `src/offshore_dl/models/tirex_wrapper.py:37-52,91-134`). B2 final-fit changes therefore affect trained CDF, not the foundation path. |
| CDF dataset and gap | `src/offshore_dl/data/datasets.py` and `src/offshore_dl/evaluation/cv.py` were modified elsewhere; `configs/data/cdf.yaml` was not in the PR diff. | No PR hunk changes CDF window construction or the holdout/sliding implementations used here. | CDF prediction windows still come from `CDFDataset` (`src/offshore_dl/data/datasets.py:1091-1209`). The strict raw-row policy remains in config (`configs/data/cdf.yaml:14-15,45-50`), and the FM gap regression resolves it to 47 (`tests/test_production.py:836-861`). The only `cv.py` PR hunk adds index-tuple helpers after the existing temporal holdout; the split used by CDF remains `HoldoutSplitter.split()` (`src/offshore_dl/evaluation/cv.py:655-711`) plus `SlidingWindowCV.get_splits()` (`src/offshore_dl/evaluation/cv.py:566-622`). |
| Foundation wrappers | No: `chronos_wrapper.py`, `timesfm_wrapper.py`, and `tirex_wrapper.py` are absent from the authoritative PR changed-file set. | No changed wrapper lines. | The direct path selects these wrappers at `scripts/run_production_cdf.py:206-223`; their anomaly branches still forecast the next window channel-by-channel (`src/offshore_dl/models/chronos_wrapper.py:109-125`; `src/offshore_dl/models/timesfm_wrapper.py:134-151`; `src/offshore_dl/models/tirex_wrapper.py:116-134`). |

The conservative decision rule required positive proof of non-interference for
`MAY_REMAIN_PROVENANCE_ONLY`. That standard is **not met**: PR #8 changed the
actual foundation execution entry point and replaced its old fold aggregation
with the A2/A7 nullable-dispersion contract
(`scripts/run_production_cdf.py:235-265`; `src/offshore_dl/evaluation/aggregation.py:262-341`),
then changed the serializer through which those rows are published
(`scripts/run_production_cdf.py:360-391`;
`src/offshore_dl/utils/serialization.py:47-104`). Therefore the campaign must
rerun Chronos, TimesFM, and TiRex CDF foundation cells before treating their
`forecast_error_*` rows as repaired-protocol evidence. Trained reconstruction
CDF remains a separate rerun family because B2 final fit and A2/A7 dispersion
apply there (`reports/verified_theory_implementation_errors.md:64`).
