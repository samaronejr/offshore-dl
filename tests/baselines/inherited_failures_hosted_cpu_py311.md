# Hosted CPU Python 3.11 inherited-failure rationale ledger

## Status and scope

The maintained comparator set now contains 27 nodes. The one authorized
resolution is `tests/test_sweep_utils.py::test_zero_shot_evaluate_uses_train_mase_context`:
it executed and passed in completed run `37191215380`, artifact `11300798512`,
at source `99c603294e5b645d9859ecf5d5894991e2cb4ee6`, with zero collection
errors. The original 28-node measurement and node-by-node rationale below
remain historical evidence; only that obsolete comparator entry is removed.
The PR must declare exactly `baseline-change: yes` and that single
`resolved-nodes:` entry under the existing procedure. No failure is added,
no unresolved entry removed, and neither comparator nor partition changes.

This is the authoritative rationale ledger for the first successful `hosted-cpu-py311` measurement, GitHub Actions workflow run `31823076349`, source SHA `b0a9b23b8abb3d6b740f081ded09deaef597e9e1`, and repository tree `9388aac3017f36cbf662a3246d0e9e9f797e7542`. The comparator input is [`inherited_failures_hosted_cpu_py311.txt`](./inherited_failures_hosted_cpu_py311.txt).

This baseline is a **capability/environment record, not a quality claim**. It records exactly what the hosted CPU image could execute and what remained red under that measured partition. The measurement artifact's `status=pass` means the measurement completed with valid evidence; it does not mean the selected tests passed. The campaign decision remains `promotion_allowed=false`; M4 is paused and M5-M10 remain no-go.

The evidence bundle reports 3,517 collected, 3,498 selected, 19 deselected, 3,465 passed, 28 failed, 5 skipped, 0 xfailed, 0 xpassed, 0 collection errors, and pytest exit code 1. `junit.xml` independently records `tests="3498"`, `failures="28"`, `errors="0"`, and `skipped="5"`. Each row below was classified from the recorded `pytest.log` traceback and its matching `junit.xml` failure element, not from node-name inference.

## Classification rules

- **(a) environment-class** — the hosted image, CPU capability, or installed package version causes behavior different from the environment in which the node otherwise passes.
- **(b) test-defect** — a stale or invalid fixture, mock, expectation, or test helper prevents the intended behavior from being exercised.
- **(c) true-red** — the evidence reaches a genuine source/configuration behavior gap that must remain disclosed until repaired.
- **(d) data-absence / optional-dependency** — the node fails only because an external dataset or optional dependency is absent from the hosted runner.

## Node-by-node ledger

| Node ID | Failure class | Evidence | Disposition |
| --- | --- | --- | --- |
| `tests/test_dataloaders.py::test_inner_mongolia_preprocess_uses_neutral_fill_for_leading_liquid_level` | **(b) test-defect** | `pytest.log:199-215` / JUnit: `FeatureSchemaContractError: invalid_text: data.name: expected non-empty canonical text`; the synthetic config reaches validation without `data.name`. | Add the governed dataset name to the synthetic config, then reassess the liquid-level assertion; no external dataset is read. |
| `tests/test_fkmad_confirmatory_cli.py::test_submit_fkmad_fixed_params_seeds_dry_run` | **(c) true-red** | `pytest.log:216-221` / JUnit: invoking `scripts/submit_fkmad_fixed_params_seeds.sh` exits 127; that launcher is absent at this SHA. | **KR-A1-001:** restore or implement the fixed-parameter seed launcher in a separate repair and re-run its dry-run contract. |
| `tests/test_fkmad_feature_family_variants.py::test_feature_family_markdown_states_claim_boundary` | **(c) true-red** | `pytest.log:247-260` / JUnit: `FileNotFoundError` for `configs/data/3w_multiscale.yaml` while `build_report()` resolves its registered dataset config. | Restore the registry-backed multiscale config, then regenerate and validate the report claim boundary. |
| `tests/test_fkmad_feature_family_variants.py::test_feature_family_report_keeps_wavelet_as_stage2_followup` | **(c) true-red** | `pytest.log:233-246` / JUnit: `FileNotFoundError` for `configs/data/3w_multiscale.yaml` before the Stage-2 report assertion. | Same missing-config source gap; restore the config before reassessing report semantics. |
| `tests/test_fkmad_feature_family_variants.py::test_multiscale_config_summary_derives_stacked_descriptor_rows` | **(c) true-red** | `pytest.log:222-232` / JUnit: `OmegaConf.load()` raises `FileNotFoundError` for `configs/data/3w_multiscale.yaml`. | Restore the missing config and validate the expected stacked descriptor dimensions. |
| `tests/test_fkmad_hpo_a2_metadata.py::test_fkmad_hpo_a2_routes_profile_and_records_effective_shape` | **(b) test-defect** | `pytest.log:261-277` / JUnit: `instance_ids: nonblank string instance IDs required`; the tiny dataset emits integer IDs, followed by a secondary context-manager `TypeError`. | Change the synthetic instance IDs to nonblank strings; investigate the secondary exception only if it remains. |
| `tests/test_fkmad_hpo_refinement.py::test_fkmad_run_3w_hpo_records_effective_norm_mode_when_trial_omits_it` | **(b) test-defect** | `pytest.log:278-294` / JUnit: the same canonical-instance-ID guard rejects integer IDs before the intended effective-mode assertions. | Update the stale tiny-dataset fixture to string instance IDs and rerun the focused node. |
| `tests/test_forecasting_generic_writer_r14.py::test_generic_governed_forecasting_run_and_save_uses_real_nested_holdout` | **(a) environment-class** | `pytest.log:295-318` / JUnit: model transfer raises `AssertionError: Torch not compiled with CUDA enabled`; the hosted receipt has `torch==2.5.1+cpu`, while the merged base config defaults to CUDA. | Keep visible for this hosted image; make the test's runner config explicitly CPU-bound or assign the node to a CUDA-capable partition. |
| `tests/test_forecasting_profile_integration.py::test_optuna_objective_threads_forecasting_preprocessing_profile` | **(b) test-defect** | `pytest.log:319-328` / JUnit: the test supplies `object()` as the trial, but the objective now calls `trial.set_user_attr(...)`. | Replace `object()` with a minimal valid Optuna trial double and retain the profile-routing assertion. |
| `tests/test_forecasting_target_boundaries.py::test_positive_gap_multi_horizon_two_well_boundaries_are_disjoint[ganymede]` | **(b) test-defect** | `pytest.log:329-340` / JUnit: `well_selection` rejects a non-null per-well request in `multi_well` mode before reading the synthetic `a`/`b` wells. | Align the fixture policy to `a`/`b` and make the helper omit `well_name` in multi-well mode. |
| `tests/test_forecasting_target_boundaries.py::test_positive_gap_multi_horizon_two_well_boundaries_are_disjoint[inner_mongolia]` | **(b) test-defect** | `pytest.log:365-376` / JUnit: `well_selection` reports requested `54-16X` in multi-well mode, masking the intended two-well boundary check. | Align the synthetic well policy and remove the helper's per-well argument in multi-well mode. |
| `tests/test_forecasting_target_boundaries.py::test_positive_gap_multi_horizon_two_well_boundaries_are_disjoint[spe_berg]` | **(b) test-defect** | `pytest.log:341-352` / JUnit: `well_selection` rejects requested `well_1` in multi-well mode before the synthetic wells are loaded. | Align the synthetic well policy and helper invocation, then reassess only the gap/boundary contract. |
| `tests/test_forecasting_target_boundaries.py::test_positive_gap_multi_horizon_two_well_boundaries_are_disjoint[volve]` | **(b) test-defect** | `pytest.log:353-364` / JUnit: `well_selection` rejects requested `NO_15_9-F-1_C` in multi-well mode before the boundary assertion. | Align the synthetic well policy and helper invocation; no external Volve workbook is required by this node. |
| `tests/test_forecasting_target_contract.py::test_globally_missing_target_fails_closed_when_non_strict[ganymede]` | **(b) test-defect** | `pytest.log:429-441` / JUnit: the helper passes requested `49/22-Z01Z` in multi-well mode, so well-selection validation masks the intended missing-target error. | Configure the synthetic `a` well as eligible and pass no per-well request in multi-well mode. |
| `tests/test_forecasting_target_contract.py::test_globally_missing_target_fails_closed_when_non_strict[inner_mongolia]` | **(b) test-defect** | `pytest.log:468-480` / JUnit: requested `54-16X` is rejected in multi-well mode before the synthetic `a` frame reaches target validation. | Correct the fixture policy/helper and preserve the exact missing-target message assertion. |
| `tests/test_forecasting_target_contract.py::test_globally_missing_target_fails_closed_when_non_strict[spe_berg]` | **(b) test-defect** | `pytest.log:442-454` / JUnit: requested `well_1` is rejected before the synthetic globally-missing target is examined. | Correct the fixture policy/helper; this node does not require the external SPE Berg dataset. |
| `tests/test_forecasting_target_contract.py::test_globally_missing_target_fails_closed_when_non_strict[volve]` | **(b) test-defect** | `pytest.log:455-467` / JUnit: requested `NO_15_9-F-1_C` is rejected before target-column validation. | Correct the fixture policy/helper; this node does not require the external Volve dataset. |
| `tests/test_forecasting_target_contract.py::test_missing_target_in_one_loaded_well_fails_closed_when_non_strict[ganymede]` | **(b) test-defect** | `pytest.log:377-389` / JUnit: a non-null Ganymede well request is rejected in multi-well mode before synthetic well `b` can fail the target contract. | Make `a`/`b` the synthetic eligible wells and omit the per-well request. |
| `tests/test_forecasting_target_contract.py::test_missing_target_in_one_loaded_well_fails_closed_when_non_strict[inner_mongolia]` | **(b) test-defect** | `pytest.log:416-428` / JUnit: requested `54-16X` masks the intended synthetic well-`b` target failure. | Correct the synthetic well policy/helper, then retain the exact fail-closed assertion. |
| `tests/test_forecasting_target_contract.py::test_missing_target_in_one_loaded_well_fails_closed_when_non_strict[spe_berg]` | **(b) test-defect** | `pytest.log:390-402` / JUnit: requested `well_1` is rejected before synthetic well `b` is inspected. | Correct the synthetic well policy/helper; no external workbook is needed. |
| `tests/test_forecasting_target_contract.py::test_missing_target_in_one_loaded_well_fails_closed_when_non_strict[volve]` | **(b) test-defect** | `pytest.log:403-415` / JUnit: requested `NO_15_9-F-1_C` is rejected before synthetic well `b` reaches target validation. | Correct the synthetic well policy/helper; no external workbook is needed. |
| `tests/test_missingness.py::test_threew_runner_fits_imputer_without_heldout_sentinel` | **(a) environment-class** | `pytest.log:481-501` / JUnit: model transfer raises `AssertionError: Torch not compiled with CUDA enabled`; this fixture inherits the base `device: cuda` on a `torch==2.5.1+cpu` runner. | Keep visible for this image; set the unit-test config to CPU or move the node to a CUDA-capable partition before evaluating imputer behavior. |
| `tests/test_packaging_imports.py::test_build_experiment_forwards_label_smoothing` | **(b) test-defect** | `pytest.log:502-528` / JUnit: `ConfigAttributeError: Missing key task` at `data.task`; the synthetic config defines `data: {}`. | Add `data.task: forecasting` to the synthetic config so label-smoothing forwarding is reached. |
| `tests/test_packaging_imports.py::test_patchtst_build_experiment_sanitizes_short_window_kwargs` | **(b) test-defect** | `pytest.log:529-555` / JUnit: the same empty `data` fixture raises `Missing key task` after the short-window adjustment but before runner construction. | Add the forecasting task to the fixture and preserve the PatchTST sanitization assertions. |
| `tests/test_production.py::TestEmptySplitsGuard::test_empty_splits_returns_zero_folds` | **(b) test-defect** | `pytest.log:558-582` / JUnit: `OmegaConf.select()` fails in `ExperimentRunner.__init__` because `cfg` is a bare `MagicMock`; the existing zero-split return path is never reached. | Replace the mock with a minimal valid `DictConfig`, then exercise the intended zero-split guard. |
| `tests/test_production.py::TestForecastingSlurmManifestParsing::test_empty_wells_column_does_not_shift_campaign_fields` | **(a) environment-class** | `pytest.log:583-588` / JUnit: the GPU SLURM worker exits 70 on the hosted CPU image; its exit-70 path is the `nvidia-smi` preflight, and hosted preflight records no CUDA capability. | Keep visible for this CPU image; either check `DRY_RUN` before GPU preflight or partition this GPU-worker test onto a GPU-capable runner. |
| `tests/test_sweep_utils.py::test_zero_shot_evaluate_uses_train_mase_context` | **(c) true-red** | `pytest.log:589-597` / JUnit: `_scalar_metrics` raises `ValueError: forecasting metric 'mae_reason' must be scalar` on the real forecasting metric payload. | Repair the source boundary to preserve supported scalar/provenance fields while explicitly handling non-scalar diagnostics, then revalidate MASE context. |
| `tests/test_training.py::TestExperimentRunner::test_mlflow_logging` | **(a) environment-class** | `pytest.log:598-605` / JUnit: MLflow 3.15.1 rejects the filesystem tracking backend as maintenance-only, the runner degrades without tracking, and the expected `mlruns` directory is not created. | Use a supported SQLite backend or explicitly opt into the file store under the intended MLflow pin; do not weaken the logging assertion silently. |

## Class tally

| Failure class | Count |
| --- | ---: |
| **(a) environment-class** | 4 |
| **(b) test-defect** | 19 |
| **(c) true-red** | 5 |
| **(d) data-absence / optional-dependency** | 0 |
| **Total** | **28** |

Class (d) is zero for this measured partition: preflight found no external dataset roots, but the hosted selector deselected dataset-backed scopes, and the remaining forecasting-target nodes fail on synthetic fixture well-selection before any external-data access. Optional Mamba modules were ignored and unavailable CUDA/optional-model cases were skipped or partitioned rather than recorded as class-(d) failures.

## Hosted vs local

The hosted 28-node set is **not comparable** to the provisional local 44-node measurement. The measurements used a different runner image, a different test partition (Mamba modules ignored and dataset-backed scopes deselected), and a different installed package set. Node-count or set deltas between them therefore do not establish resolutions or regressions.

The existing [`inherited_failures.txt`](./inherited_failures.txt) and [`inherited_failures.md`](./inherited_failures.md) remain **provisional local evidence only**. They must not drive the hosted blocking comparison. The original hosted measurement recorded 28 nodes; the hosted comparator uses the maintained set with only the reviewed single-node resolution described above, with per-node movement reviewed against the hosted environment and partition.
