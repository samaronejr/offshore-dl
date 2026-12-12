# Scripts

Run from the repository root. Start with `python scripts/<name>.py --help` for the public Python launchers below. Shell scripts can submit jobs, publish images or replace outputs: **inspect them before execution**, even when exploring an old campaign.

## By task

| Goal | Entry points | Scope |
| --- | --- | --- |
| 3W classification | [Raw windows](run_production_3w.py) · [feature variants](run_production_3w_features.py) · [stacking](ensemble_3w.py) | Distinguish 720-step Stage 1, follow-up features/windows and out-of-fold ensembles. |
| 3W specialist evaluation | [Fixed FK-MAD](run_fkmad_fixed_params_eval.py) · [TiRex extraction](extract_tirex_embeddings.py) · [folds](run_tirex_rf_folds.py) · [nested evaluation](run_tirex_rf_nested.py) | Seed confirmation and embedding classifiers have their own data contracts. |
| Forecasting | [Ganymede](run_production_ganymede.py) · [Volve](run_production_volve.py) · [SPE Berg](run_production_spe_berg.py) · [Inner Mongolia](run_production_inner_mongolia.py) | Check well mode, horizon and preprocessing. `run_ganymede_*` also covers ensemble, LightGBM and Chronos fine-tuning. |
| Zero-shot forecasting | [Raw-history evaluation](run_zero_shot_evaluation.py) · [physical rescoring](rescore_dl_physical.py) | Real model weights and pinned input identities are separate prerequisites. |
| Anomaly detection | [CDF](run_production_cdf.py) | Compare trained reconstruction and one-step forecast errors separately. |
| HPO | [Optuna](run_optuna_hpo.py) · [federated claims](run_federated_3w_claim_pipeline.py) · [forecasting batch workflow](forecasting_hpo_sd2_launch/README.md) | Resume only with matching campaign, grant, budget and storage identity. |

## Validation and analysis

- **3W:** [campaign](validate_hpo_3w_campaign.py), [HPO results](validate_hpo_3w_results.py), [Stage 2](validate_3w_stage2_results.py) and [FK-MAD confirmation](validate_fkmad_confirmatory_results.py) validate different cohorts. A summary is not a fresh experiment.
- **Forecasting:** [aggregate](aggregate_forecasting_results.py), [MASE manifest](build_forecasting_mase_manifest.py), [SPE Berg validation](validate_spe_berg_results.py) and [table production](populate_spe_berg_tables.py). [Profile map](forecasting_repair_map.py) and [multi-well diagnostics](forecasting_repair_multiwell.py) describe bounded diagnostic questions.
- **Across tasks:** [statistics](run_statistical_tests.py), [campaign control](campaign_ctl.py), [M4 smoke](run_m4_smoke.py) and [RRV1 tooling](rrv1/). Check [eligibility](../docs/CAMPAIGNS_AND_PROVENANCE.md) first.

## Operations and CI

| Paths | Role |
| --- | --- |
| `submit_*`, `slurm_*`, `hpc_job*.slurm` | Slurm submission wrappers and workers. See the [3W array](submit_hpo_3w_array.sh), [Stage 2 fixed CPU route](submit_3w_stage2.sh) and [MASE rerun planner](submit_forecasting_mase_reruns.sh). |
| [lib/](lib/), [sweep_utils.py](sweep_utils.py), `hpo_3w_models.txt` | Shared admission, allocation, evidence, sweep and model-list contracts. |
| `run_*_hpo_all.sh`, `run_all_production.sh`, `run_mlflow_tracked.sh` | Multi-run orchestration, not smoke checks. |
| [Docker](docker_run.sh), [Singularity](singularity_run.sh), `verify_gpu.sh`, `deploy_*`, `push_to_registry.sh` | Runtime, deployment and publishing tools. No deployment is needed for CPU verification. |
| [ci/](ci/) | Locked installation, partition selection, execution policy, baseline comparison, ownership reports, Ruff delta and artifact checks. See [CI](../docs/CI.md). |
| [archive/](archive/), `_apply_*`, `_run_*` | Earlier baselines and campaign-specific reruns. Keep historical paths stable; use the [project map](../docs/PROJECT_MAP.md) for new work. |
