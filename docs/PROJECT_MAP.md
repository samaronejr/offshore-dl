# Project map

Start from the question you want to answer. The same package serves all three tasks; a campaign’s data, split, grant and evaluation population determine which results can be compared.

| Question | First stop | Check before comparing |
| --- | --- | --- |
| Can the model recognize a 3W event? | [Standard production](../scripts/run_production_3w.py) · [feature variants](../scripts/run_production_3w_features.py) | Group by instance. Keep the 720-step reference separate from new features and window lengths. |
| How far ahead can we forecast a well? | [Ganymede](../scripts/run_production_ganymede.py) · [Volve](../scripts/run_production_volve.py) · [SPE Berg](../scripts/run_production_spe_berg.py) · [Inner Mongolia](../scripts/run_production_inner_mongolia.py) | Match horizon, wells, time split, target scale, preprocessing and masks. |
| Can a pretrained model use raw history? | [Zero-shot evaluation](../scripts/run_zero_shot_evaluation.py) · [physical rescoring](../scripts/rescore_dl_physical.py) | Verify model revision, available history, covariates and inverse transform. |
| Which compressor readings look unusual? | [CDF sweep](../scripts/run_production_cdf.py) | Separate reconstruction residuals from one-step forecast errors. |
| How were hyperparameters chosen? | [Optuna](../scripts/run_optuna_hpo.py) · [3W validation](../scripts/validate_hpo_3w_results.py) · [forecasting campaign](../scripts/forecasting_hpo_sd2_launch/README.md) | Count attempted, completed and accepted trials separately. Preserve train-pool isolation. |
| May I cite a result? | [Claim ledger](../reports/dissertation_claim_ledger_2026-05.md) · [validity guard](../reports/verified_theory_implementation_errors.md) | Match the original producing commit, dataset fingerprint and protocol. Check rerun status. |

## Follow an experiment through the code

1. Read [the configuration](../configs/README.md), then inspect `python -m offshore_dl --help` from the repository root.
2. Trace [dataset construction](../src/offshore_dl/data/datasets.py) and [split construction](../src/offshore_dl/evaluation/cv.py) before choosing a model.
3. Follow the [runner](../src/offshore_dl/training/experiment.py) or [specialist launcher](../scripts/README.md) into its evaluator. Registration alone does not guarantee generic runner support.
4. Interpret [results](../results/README.md) and [reports](../reports/README.md) using the [campaign boundaries](CAMPAIGNS_AND_PROVENANCE.md).

[Architecture](ARCHITECTURE.md) · [Environment and data](REPRODUCIBILITY.md) · [Checks](CI.md) · [Historical records](archive/README.md)
