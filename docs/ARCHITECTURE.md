# Architecture

The package separates **how to build an experiment** from **whether its output qualifies as evidence**. A successful training loop only answers the first question.

## From configuration to prediction

| Layer | Responsibility | Code |
| --- | --- | --- |
| Entry | Resolve explicit arguments and dataset/model registries. Specialist scripts also handle ensembles, tree estimators and pretrained adapters. | [Generic runner](../src/offshore_dl/run_experiment.py) · [scripts](../scripts/README.md) |
| Configuration | Merge base, dataset and model YAML in order. The library accepts an optional final override list. | [Loader](../src/offshore_dl/utils/config.py) · [config guide](../configs/README.md) |
| Data | Identify instances, wells, missing observations and window boundaries. Fit preprocessing on training partitions only. | [Datasets](../src/offshore_dl/data/datasets.py) · [forecast transforms](../src/offshore_dl/data/forecasting_transforms.py) |
| Evaluation | Keep correlated 3W windows together and protect temporal boundaries in forecasting and reconstruction. Use task-specific metrics. | [Splitters](../src/offshore_dl/evaluation/cv.py) · [metrics](../src/offshore_dl/evaluation/metrics.py) |
| Training | Orchestrate folds, optimization, stopping and final evaluation. Fixed settings and Optuna searches have different provenance. | [Experiment](../src/offshore_dl/training/experiment.py) · [training loop](../src/offshore_dl/training/trainer.py) |
| Publication | Serialize the result, identify the campaign, validate the cohort and retain the source identity. | [Serialization](../src/offshore_dl/utils/serialization.py) · [output paths](../src/offshore_dl/utils/results.py) · [campaign metadata](../src/offshore_dl/utils/campaign.py) |

## Two boundaries worth keeping

**Selection versus evaluation.** A validation score chooses a configuration. A held-out score evaluates that choice. Keep trial history, fold dispersion, training seeds and the held-out population visible rather than treating them as interchangeable repeats.

**Replay versus scientific validity.** A synthetic interruption test can demonstrate that a restored sampler continues correctly on the same runtime. It cannot establish historical byte agreement, dataset equivalence or model fidelity. See [CI](CI.md) for the independent checks.

When adding a family, identify its input shape, output units and evaluator first. Then update the relevant [package](../src/offshore_dl/README.md), [configuration](../configs/README.md) and [launcher](../scripts/README.md) together, with a small fixture for the intended route.
