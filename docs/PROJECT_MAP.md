# Project map

This package shares data, model, training, and evaluation code across tasks, while each campaign's dataset, split, grant, and evaluation population determines which outputs can be compared. The final dissertation ([samaronejr/msc-thesis](https://github.com/samaronejr/msc-thesis)) covers offline 3W fault classification and exploratory daily production forecasting on Ganymede and Volve. SPE Berg and Inner Mongolia code remains in the repository outside the final dissertation chapters, and CDF anomaly-detection experiments were abandoned.

| Task | Entry points | Comparison requirements |
| --- | --- | --- |
| 3W fault classification | [Standard 3W](../scripts/run_production_3w.py) · [Feature variants](../scripts/run_production_3w_features.py) | Group splits by file. Separate mixed vs. real-only subsets, window vs. file-level decisions, and 720-step Stage 1 vs. Stage 2 variants. |
| Production forecasting (dissertation) | [Ganymede](../scripts/run_production_ganymede.py) · [Volve](../scripts/run_production_volve.py) | Match horizon, well set, temporal split, target scale, output projection, preprocessing profile, and MASE aggregation. |
| Production forecasting (retained fields) | [SPE Berg](../scripts/run_production_spe_berg.py) · [Inner Mongolia](../scripts/run_production_inner_mongolia.py) | Retained outside the final dissertation chapters; follow the same scale, well-exclusion, and horizon rules. |
| Zero-shot forecasting | [Raw-history evaluation](../scripts/run_zero_shot_evaluation.py) · [Physical rescoring](../scripts/rescore_dl_physical.py) | Match pretrained model revision, context length (e.g., 90 vs. 512), covariates, and inverse transforms. |
| Hyperparameter search | [Optuna runner](../scripts/run_optuna_hpo.py) · [3W validator](../scripts/validate_hpo_3w_results.py) · [Forecasting launch tooling](../scripts/forecasting_hpo_sd2_launch/README.md) | Track attempted, completed, and accepted trials separately; fit transforms on the train pool only. |
| Result provenance | [Campaigns and provenance](CAMPAIGNS_AND_PROVENANCE.md) · [May 2026 claim ledger](../reports/dissertation_claim_ledger_2026-05.md) · [Theory repairs](../reports/verified_theory_implementation_errors.md) | Verify original producing commit, dataset fingerprint, protocol, and dissertation table mapping before citing. |
| CDF anomaly detection (abandoned) | [Legacy CDF sweep](../scripts/run_production_cdf.py) | Discontinued track excluded from the dissertation; kept strictly for historical reference. |

## Tracing an experiment through the codebase

1. Review [configs/README.md](../configs/README.md) and run `python -m offshore_dl --help` from the repository root.
2. Check dataset loading in [datasets.py](../src/offshore_dl/data/datasets.py) and splitting in [cv.py](../src/offshore_dl/evaluation/cv.py).
3. Follow either the generic [experiment runner](../src/offshore_dl/training/experiment.py) or the relevant specialist script in [scripts/README.md](../scripts/README.md) into its evaluator.
4. Interpret outputs under [results/README.md](../results/README.md) and [reports/README.md](../reports/README.md) alongside [CAMPAIGNS_AND_PROVENANCE.md](CAMPAIGNS_AND_PROVENANCE.md).

Related guides: [Architecture](ARCHITECTURE.md) · [Reproducibility](REPRODUCIBILITY.md) · [CI](CI.md) · [Historical archive](archive/README.md)
