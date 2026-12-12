# Scripts

Run scripts from the repository root. Check options with `python scripts/<name>.py --help` before running Python launchers, and inspect shell scripts before invoking them because several submit Slurm jobs, publish container images, or write into shared output directories.

## By task

| Track | Scripts | Notes |
| --- | --- | --- |
| 3W classification | [run_production_3w.py](run_production_3w.py) · [run_production_3w_features.py](run_production_3w_features.py) · [ensemble_3w.py](ensemble_3w.py) | Keep 720-step Stage 1 separate from Stage 2 feature/window variants and out-of-fold ensembles. |
| 3W specialist runs | [run_fkmad_fixed_params_eval.py](run_fkmad_fixed_params_eval.py) · [extract_tirex_embeddings.py](extract_tirex_embeddings.py) · [run_tirex_rf_folds.py](run_tirex_rf_folds.py) · [run_tirex_rf_nested.py](run_tirex_rf_nested.py) | Multi-seed fixed-parameter confirmation and embedding classifiers with their own data contracts. |
| Forecasting (dissertation) | [run_production_ganymede.py](run_production_ganymede.py) · [run_production_volve.py](run_production_volve.py) | Verify well mode, horizon, target scale, and preprocessing profile. `run_ganymede_*` scripts cover ensemble, LightGBM, and Chronos fine-tuning variants. |
| Forecasting (retained fields) | [run_production_spe_berg.py](run_production_spe_berg.py) · [run_production_inner_mongolia.py](run_production_inner_mongolia.py) | Retained in codebase outside the final dissertation's Ganymede/Volve study. |
| Zero-shot forecasting | [run_zero_shot_evaluation.py](run_zero_shot_evaluation.py) · [rescore_dl_physical.py](rescore_dl_physical.py) | Requires separately authorized pretrained weights and pinned input datasets. |
| Hyperparameter search | [run_optuna_hpo.py](run_optuna_hpo.py) · [run_federated_3w_claim_pipeline.py](run_federated_3w_claim_pipeline.py) · [forecasting_hpo_sd2_launch/](forecasting_hpo_sd2_launch/README.md) | Resume studies only with matching campaign, grant, budget, and storage identities. |
| CDF (abandoned) | [run_production_cdf.py](run_production_cdf.py) | Legacy launcher from the abandoned CDF anomaly-detection track; kept for historical traceability only. |

## Validation and analysis

- 3W validators: [validate_hpo_3w_campaign.py](validate_hpo_3w_campaign.py), [validate_hpo_3w_results.py](validate_hpo_3w_results.py), [validate_3w_stage2_results.py](validate_3w_stage2_results.py), and [validate_fkmad_confirmatory_results.py](validate_fkmad_confirmatory_results.py).
- Forecasting aggregation and diagnostics: [aggregate_forecasting_results.py](aggregate_forecasting_results.py), [build_forecasting_mase_manifest.py](build_forecasting_mase_manifest.py), [validate_spe_berg_results.py](validate_spe_berg_results.py), [populate_spe_berg_tables.py](populate_spe_berg_tables.py), [forecasting_repair_map.py](forecasting_repair_map.py), and [forecasting_repair_multiwell.py](forecasting_repair_multiwell.py).
- Cross-task tooling: [run_statistical_tests.py](run_statistical_tests.py), [campaign_ctl.py](campaign_ctl.py), [run_m4_smoke.py](run_m4_smoke.py), and [rrv1/](rrv1/). Check [docs/CAMPAIGNS_AND_PROVENANCE.md](../docs/CAMPAIGNS_AND_PROVENANCE.md) before reusing older reports.

## Operations, HPC, and CI

| Paths | Role |
| --- | --- |
| `submit_*`, `slurm_*`, `hpc_job*.slurm` | Slurm submission wrappers and job scripts for Santos Dumont (e.g., [submit_hpo_3w_array.sh](submit_hpo_3w_array.sh), [submit_3w_stage2.sh](submit_3w_stage2.sh), [submit_forecasting_mase_reruns.sh](submit_forecasting_mase_reruns.sh)). |
| [lib/](lib/), [sweep_utils.py](sweep_utils.py), `hpo_3w_models.txt` | Shared admission, allocation, evidence, sweep, and model-list helpers. |
| `run_*_hpo_all.sh`, `run_all_production.sh`, `run_mlflow_tracked.sh` | Full multi-run orchestration scripts. |
| [docker_run.sh](docker_run.sh), [singularity_run.sh](singularity_run.sh), `verify_gpu.sh`, `deploy_*`, `push_to_registry.sh` | Container runtime, deployment, and registry publishing helpers. |
| [ci/](ci/) | Locked CPU installer, partition selector, execution guard, baseline comparator, ownership evaluator, Ruff-delta checker, and artifact shard verifiers. See [docs/CI.md](../docs/CI.md). |
| [archive/](archive/), `_apply_*`, `_run_*` | Earlier baseline runners and campaign-specific one-off scripts retained at stable paths. |
