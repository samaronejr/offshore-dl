# RRV1 M4 real-data canary evidence — 2026-08-14

## Status and scientific-use boundary

This is failure evidence from a bounded real-data canary, not benchmark-performance evidence. The only executed cell used `max_epochs=3`; that budget is canary-only and is not claim-grade. No model ranking, performance improvement, promotion, or human scientific sign-off is asserted.

The first required cell reached real-data training and held-out evaluation, then failed closed at the repaired producer→artifact contract before any result JSON was written. Per the task's explicit rule, “If you hit a genuine source bug, STOP and report it as a finding,” no later cell or negative probe was launched.

## Environment and receipt

- Worktree: `/home/samarone/Documents/final_msc_prh-rrv1-main`
- Branch: `rrv1/main-c006575a`
- Source commit: `ef3d7722eb30d1e99e58fb1e68ba352a39fc8e7f`
- Tree: `27b495703d6121f1b52e6f883431c6eec75b5e8d`
- Interpreter: `.venv/bin/python` (`Python 3.11.14`), always with `PYTHONPATH=src`
- GPU before execution: `NVIDIA GeForce RTX 3090`, 24,576 MiB total, 527 MiB used, 0% utilization
- GPU after failure: `NVIDIA GeForce RTX 3090`, 24,576 MiB total, 527 MiB used, 0% utilization
- Venue: `local`; SLURM/container/SIF fields are correctly `null`
- Forecasting campaign: `rrv1-canary-fc-20260814T053527Z`
- Receipt: `reports/rrv1_canary_receipts/rrv1-canary-fc-20260814T053527Z.json`
- Receipt lifecycle: start validated, finish validated, `exit_code=1`
- Receipt interval: `2026-08-14T05:36:22Z` to `2026-08-14T05:41:24Z`
- Explicit result root in both environment and CLI: `results/rrv1_canary`
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`; receipt records `strict_determinism=true`, seed 42, CUDA 12.4, and torch `2.5.1+cu124`

The receipt contains deterministic content hashes for the staged Ganymede and Volve processed trees and for `configs/base.yaml`, both dataset configs, and `configs/models/lstm.yaml`.

## CLI discovery before execution

All four production launchers and the receipt emitter were inspected with `--help` before execution.

- Forecasting supports `--models`, `--horizons`, `--modes`, exact `--wells`, `--max-epochs`, `--results-dir`, and `--campaign-id`.
- 3W supports `--max-epochs` and `--batch-size`, but exposes no sampling flag, seed flag, or campaign-id flag. Seed 42 is hard-coded in the launcher path.
- CDF supports `--max-epochs`, `--models`, `--results-dir`, and `--no-mlflow`, but exposes no campaign-id flag.
- Therefore, only forecasting can nest output by the requested campaign ID without a source change. No source change was permitted or made.

## Cell ledger

| # | Family/cell | Budget | Status | Artifact |
|---:|---|---|---|---|
| 1 | Forecasting — Ganymede LSTM h7 `multi_well` | 3 epochs, CUDA | **invalid** — producer result rejected before write | Expected `results/rrv1_canary/rrv1-canary-fc-20260814T053527Z/A0_current_baseline/all_period/lstm/ganymede_h7_multi_well.json`; **absent** |
| 2 | Forecasting — Ganymede LSTM h7 `per_well`, `49/22-Z01Z` | planned 3 epochs, CUDA | **blocked/not run** — source-bug stop | none |
| 3 | Forecasting — Volve LSTM h7 `multi_well` | planned 3 epochs, CUDA | **blocked/not run** — source-bug stop | none |
| 4 | 3W — `random_forest`, seed 42 | planned full-data sklearn path | **blocked/not run** — source-bug stop | none |
| 5 | 3W — `convtimenet`, seed 42 | planned bounded epochs, CUDA | **blocked/not run** — source-bug stop | none |
| 6 | CDF — LSTM | planned bounded epochs, CUDA | **blocked/not run** — source-bug stop | none |

Only one of six cells executed. Absence of the expected JSON is treated as failure, never success.

## Executed command and full error capture

```bash
PYTHONPATH=src CUBLAS_WORKSPACE_CONFIG=:4096:8 \
OFFSHORE_DL_RESULTS_DIR=results/rrv1_canary \
.venv/bin/python scripts/run_production_ganymede.py \
  --models lstm --horizons 7 --modes multi_well \
  --device cuda --no-mlflow --max-epochs 3 \
  --results-dir results/rrv1_canary \
  --campaign-id rrv1-canary-fc-20260814T053527Z
```

Full combined stdout/stderr is preserved at:

`results/rrv1_canary/_logs/fc_ganymede_multi_well.log` (154,990,106 bytes)

The unusually large log is itself a deviation: the fail-closed exception renders the complete prediction/target payload in its mismatch text.

Exact terminal exception path:

```text
Traceback (most recent call last):
  File ".../scripts/run_production_ganymede.py", line 977, in <module>
    main()
  File ".../scripts/run_production_ganymede.py", line 884, in main
    _run_trained_model(
  File ".../scripts/run_production_ganymede.py", line 198, in _run_trained_model
    complete_results = artifact.complete_result_payload(
  File ".../src/offshore_dl/data/forecasting_artifact_contract.py", line 119, in complete_result_payload
    validate_successful_result_payload(
  File ".../src/offshore_dl/data/forecasting_artifact_validation.py", line 242, in validate_successful_result_payload
    raise_artifact_mismatch(selection, "existing_artifact", expected, evidence)
  File ".../src/offshore_dl/data/forecasting_artifact_validation.py", line 46, in raise_artifact_mismatch
    raise FeatureSchemaContractError(
offshore_dl.data.feature_schema.FeatureSchemaContractError: well_selection_mismatch: ganymede.existing_artifact: expected={'well_mode': 'multi_well', 'selected_wells': ['49/22-Z01Z', '49/22-Z02Z', '49/22-Z04', '49/22-Z05Z', '49/22-Z06', '49/22-Z07', '49/22-Z08'], 'selection_fingerprint': '8e42a8ae93f290e4010082213cb6b9e69f787652dc08ec12247c647fc4098a8d'}; mismatches={... 'n_train': 38896, 'n_test': 9739, 'heldout_evidence': None, 'n_cv_folds': 3, ...}
```

## Root-cause evidence

This is a producer/validator source-contract defect, not an environment or data-availability failure.

1. Real data loaded successfully: `48684 samples, 7 wells, input=90, horizon=7, n_vars=189`.
2. Three inner folds completed, then the final model fit completed for all three configured epochs.
3. Held-out evaluation completed for 9,739 windows and logged `68173 samples`, exactly `9739 × horizon 7` observed forecast points.
4. In `ExperimentRunner.run_nested`, forecasting evaluation appends observed, flattened point values (`experiment.py:1166-1173`), concatenates them (`experiment.py:1206`), and serializes those flattened arrays as `test_predictions`/`test_targets` (`experiment.py:1374-1389`).
5. The artifact validator requires `n_test` rows and requires each prediction/target row to contain exactly `horizon` values (`forecasting_result_evidence.py:126-149,175-205`). It therefore returns `heldout_evidence=None` for the producer's flattened `68173`-element arrays.
6. A second schema mismatch is latent in CV evidence: the producer adds `observed_target_mask`, `target_observation_count`, and `target_exclusion_count` to forecasting folds (`experiment.py:1854-1865`), while the validator's exact allowed detailed-fold field sets do not include those B9 fields (`forecasting_result_evidence.py:63-82,208-264`).
7. `complete_result_payload` rejects before `atomic_write_text`, so no partial or misleading result artifact exists.

The producer already retains rectangular raw forecasting arrays for metric computation (`raw_forecasting_predictions` and `raw_forecasting_targets`), but writes the flattened observed arrays into the artifact payload. Resolving that disagreement, including the CV/B9 schema, requires a source change and focused tests; both were prohibited in this execution-only task.

## Contract-point observations from the pre-write payload

These excerpts prove that metric computation reached the repaired paths, but they are **not emitted-artifact evidence** and are not claim-grade.

```text
B3: raw target identity = allocated_gas_volume_mmscf_daily
    raw target unit = MMSCF/day
A5: mase_denominator_source = grouped_train
    mase_seasonal_period = 1
    mase_denominator_sample_size = 38896
    mase_uses_y_train = True
B7: r2_valid = True; r2_prod_valid = True
    observed_sample_count = 68173
    productive_sample_count = 9337
    production_state_source = configs/data/ganymede.yaml:data.production_state_policy
B9: fold producer fields include target_observation_count/target_exclusion_count,
    but the held-out payload exposes no target_exclusion_count and the validator
    rejects the fold fields as outside its exact schema.
```

Contract verdicts:

- **B3 raw target scale:** computation path identifies the physical Ganymede target and `MMSCF/day`, but no JSON was emitted; artifact-level verification failed.
- **A5 MASE provenance:** train-only grouped denominator fields were present pre-write (`grouped_train`, seasonal period 1, sample size 38,896, `mase_uses_y_train=True`), but no JSON was emitted.
- **B7 R²:** finite `r2`/`r2_prod` and productive-mask provenance were present pre-write; no JSON was emitted. No zero-as-unavailable behavior was observed.
- **B9 missingness:** **failed**. The producer/validator schemas disagree on fold counts, and the held-out payload lacks an explicit exclusion count.
- **B8 exact well identity:** not exercised because the preceding mandatory multi-well cell exposed the stop-level source defect. The expected percent-encoded per-well basename remains `ganymede_h7_per_well_49%2F22-Z01Z.json`; it was not produced.
- **B5/B6 3W and CDF namespace/gap/final-fit checks:** blocked because their families were not launched after the required stop.

## Negative probes

| Probe | Status | Evidence |
|---|---|---|
| Misspelled Ganymede well (`49/22-ZZZZ`) | **blocked/not run** | The explicit source-bug stop occurred first. Running another producer command would violate the stop instruction. |
| Tampered metric byte on a copied result JSON | **blocked/not run** | No original result JSON exists to copy. Fabricating an artifact solely to tamper with it would not test the real producer→artifact chain. |

Neither probe is represented as passed. Their absence is a canary-gate failure.

## Family verdicts

| Family | Verdict | Reason |
|---|---|---|
| 9b forecasting | **invalid** | First mandatory cell completed compute but failed the producer→artifact validator; no JSON was emitted; B9 is also structurally inconsistent. |
| 9a 3W | **blocked** | Not launched after the task-mandated stop on a genuine source defect. No receipt was fabricated for an unstarted family. |
| 9c CDF | **blocked** | Not launched after the task-mandated stop on a genuine source defect. No receipt was fabricated for an unstarted family. |

Overall M4 verdict: **invalid / gate closed**. M4 does not authorize M5–M7, promotion remains disallowed, and performance status remains unknown.

## Deviations and hygiene

1. Five cells and both negative probes were intentionally not run after the stop-level source defect.
2. Only the forecasting receipt exists. Creating 3W/CDF receipts after deciding not to launch those families would fabricate execution provenance, so none were created.
3. `results/rrv1_canary` is not matched by the repository's current `.gitignore`; `git check-ignore` returned no rule. Bulk result/log files must therefore be excluded by explicit-path staging rather than assumed ignored.
4. No output was written to `results/post_fix`, `results/pre_fix`, `results/hpo`, or `mlruns`.
5. No file under `src/**`, `tests/**`, `pyproject.toml`, `requirements/**`, `.github/**`, `scripts/ci/**`, `src/offshore_dl/campaigns/**`, or `tests/baselines/**` was modified.
6. No full test suite, push, amend, rebase, reset, checkout/switch, or worktree prune/remove was performed.
7. The protected tree's data were read from neither launcher nor receipt; campaigns used the staged local copy. The only protected-tree writes are the explicitly requested append-only validation notes in `.omo/notepads/.../{learnings,problems}.md`; protected `data/` was not touched.

## Required remediation before retry

Align the forecasting producer and strict artifact validator on one held-out and fold representation:

- serialize rectangular raw forecast rows for the required `n_test × horizon` evidence, while retaining observed-mask evidence for metric provenance;
- define and validate B9 held-out/fold observation and exclusion counts explicitly;
- allow exactly the governed missingness fields in detailed fold evidence, or move them into an agreed nested evidence object;
- add a focused real-shape regression test covering `n_test > 1`, `horizon > 1`, and partial observed-target masks;
- prevent contract failures from embedding complete prediction arrays in exception text.

This report does not implement that remediation because the task expressly forbids source and test changes.
