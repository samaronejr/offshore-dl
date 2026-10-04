# offshore-dl project map

Classification and forecasting are maintained in one repository. Task names in
the existing entrypoints identify the workflow; branches identify pending code
changes, and original commits/manifests identify experiments.

## Authority and working areas

The approved integration base is GitHub main
`3d2cee59ae8a06e1f4630c8508cd36174d55f03e`. The local integration branch is
`integrate/offshore-dl-consolidation-20261003`. The older local branch named
`main` remains at `1add9dfab61366e3c4038b460e1fd7b415fc8bb5`.

The integration checkout is `/home/samarone/Documents/offshore-dl-consolidation-20261003`.
The primary `/home/samarone/Documents/final_msc_prh` checkout is protected.
The forecasting-preprocessing checkout contains active, dirty work. Existing
worktrees remain preserved; their directory names are not branch authority.
See [the consolidation record](consolidation-record.md) for source disposition
and current verification rather than inferring integration from old PR status.

## Supported workflows

| Workflow | Existing entrypoints | Configuration and protocol |
| --- | --- | --- |
| 3W classification | `python -m offshore_dl --help`; `scripts/run_production_3w.py`; `scripts/run_production_3w_features.py` | `configs/data/3w.yaml`, model YAMLs, explicit feature/window variants. Standard 720-window Stage 1 and Stage 2 variants remain separate. |
| Classification HPO | `scripts/run_optuna_hpo.py`; `scripts/validate_hpo_3w_results.py`; `scripts/slurm_3w_random_forest_cpu.sh` | Ordinary and resumable Stage-1 producer APIs; RF has its separate CPU claim route. Resume requires its declared grant/checkpoint identity; full segmented launcher acceptance remains blocked in the record. |
| Stage-2 fixed CPU classification | `scripts/run_production_3w_features.py --stage2-fixed`; `scripts/validate_3w_stage2_results.py`; `scripts/submit_3w_stage2.sh` | Granted single-model RF route, deterministic cache and distinct fixed-result publication. Separate from resumable HPO; submission remains outside consolidation authorization. |
| Forecasting | `scripts/run_production_{ganymede,volve,spe_berg,inner_mongolia}.py`; generic package entrypoint | Corresponding `configs/data/*.yaml`, model YAMLs, preprocessing profile, target scale, well selection, horizon and evaluation track. |
| Forecasting HPO and audited launch planning | `scripts/run_optuna_hpo.py`; [forecasting_hpo_sd2_launch](../scripts/forecasting_hpo_sd2_launch/README.md) | Train-pool folds, MASE provenance, explicit forecasting sampler, durable batch admission and trial-owned imputer accounting. Local validators/planners and synthetic launch contracts are verified; original campaign/data/evidence pins retain their own acceptance gates. |
| Forecasting reporting | `scripts/aggregate_forecasting_results.py`; `offshore_dl.analysis.forecasting_audit` | Validate each declared evidence cohort before comparison; name the metric family and retain source identities. |
| Raw-history zero-shot forecasting | `scripts/run_zero_shot_evaluation.py`; `scripts/run_ganymede_ensemble.py`; `scripts/rescore_dl_physical.py` | Original model/evaluator pins, target-scale adapters and physical metrics. Synthetic acceptance does not certify external weights or original completed-DL numerical fidelity. |
| CDF anomaly detection | `scripts/run_production_cdf.py`; existing package entrypoint | Retained CDF configuration and distinct reconstruction/forecast-error protocols. |

These are navigation references, not authorization to run production or submit
jobs. Safe entrypoint verification uses `--help` and isolated synthetic fixtures.
See [scripts](../scripts/README.md), [configuration](../configs/README.md),
[campaign contracts](campaigns.md), [environment pins](environment.md), and
[CI partitions](ci-partitions.md).

Forecasting supports the existing A0/A1 profiles, `A2_per_well_robust`
(train-only per-well scaling and stable identity channels), and `A3_log_target`
(nonnegative log1p training targets, inverse predictions and raw-scale metrics).
Their implementation is in `data/forecasting_transforms.py`; the paired
`test_forecasting_repair_profiles_a2.py` and `test_forecasting_repair_profiles_a3.py`
exercise their separate contracts. `scripts/forecasting_repair_map.py` explicitly
describes the historical A0/A1 diagnostic boundary; it is not an A2/A3 audit.

Forecasting HPO uses its declared train-pool subset and MASE metric provenance.
Its trial-number sampler is selected only for ordinary forecasting; governed
Stage-1 classification keeps its seeded or authenticated restored TPE state.
Audited forecasting launch/batch orchestration is locally integrated and its
576 synthetic cases pass in the separate approved CPU environment. The 24
available historical checks pass; twenty original-input cases remain unrun,
so full forecasting acceptance is still blocked. Historical campaign pins do
not select a new experiment or authorize a launch. Stage-1 checkpoint/RNG
storage, trial/final replay, producer and
lineage validator are integrated. `--feature-variant` selects the declared 3W
data configuration; governed split authority remains standard-only and a missing
multiscale configuration refuses. Stage-2 shared/GPU HPO adapters and full
segmented launchers remain pending. See the consolidation record for exact
gates and external-data limitations. Existing entrypoint names remain supported.

## Experiment provenance

| Evidence family | Original identity and location | Interpretation |
| --- | --- | --- |
| May dissertation freeze | `dissertation-evidence-2026-05`; existing `reports/dissertation_*` and external archive manifests | Historical status remains governed by the existing claim ledger. |
| Forecasting closure `fhpo-20260925T071101Z` | HPO producer `3b6854032bfba763a2de7f69b56f93313ab6961f`; evaluator `9d4084a5a651251de2a927da8e07b9af61d9b5bc`; original publication on `forecasting/preprocessing-audit` at `reports/forecasting_hpo/fhpo-20260925T071101Z/` | Scoped accounting closure; publication HEAD is not the producer and does not certify independent backup completeness. |
| RRV1 M4 candidate | Existing `reports/rrv1/m4-schema-v3-dry-run-candidate.json` and its original source pins | Historical candidate provenance and policy/probe records stay unchanged; current validators are tested separately. |
| 3W Stage 1 / Stage 2 | Existing immutable grants, campaign IDs, receipts and source/configuration pins on their recorded branches | Distinct trial budgets, features/windows and fixed-config/HPO cohorts are never pooled by consolidation. |

Historical branches and reports remain accessible under their original refs.
Unintegrated capabilities and pending scientific-policy alternatives are listed
in the consolidation record. Source integration does not promote claims or
establish numerical equivalence of experiments.
