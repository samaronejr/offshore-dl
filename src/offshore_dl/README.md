# `offshore_dl`

`python -m offshore_dl --help` enters [the experiment CLI](run_experiment.py) through [__main__.py](__main__.py). For a specific dataset, compare its registry entry with the dedicated [production script](../../scripts/README.md) before selecting an estimator.

| Package | Start here | Responsibility |
| --- | --- | --- |
| [data](data/) | [Datasets](data/datasets.py), [loaders](data/dataloaders.py), [forecasting transforms](data/forecasting_transforms.py) | Windowing, well identity, feature extraction, masks and train-only preprocessing. |
| [models](models/) | [Base model](models/base.py), [DeepONet](models/deeponet.py), [PatchTST](models/patchtst.py) | Trained networks, feature estimators and pretrained adapters. Tree and foundation-model routes may require specialist dispatch. |
| [training](training/) | [Experiment](training/experiment.py), [trainer](training/trainer.py), [HPO utilities](training/optuna_utils.py) | Folds, stopping, search, checkpoint state and final evaluation. |
| [evaluation](evaluation/) | [Cross-validation](evaluation/cv.py), [metrics](evaluation/metrics.py) | Group and time separation, task metrics and evaluation populations. |
| [campaigns](campaigns/) | Campaign-specific modules | Manifest identity, controlled execution and verification. |
| [analysis](analysis/) | [Forecasting audit](analysis/forecasting_audit.py), [academic metrics](analysis/readme_academic_metrics.py) | Cohort-specific comparisons and report preparation. |
| [utils](utils/) | [Configuration](utils/config.py), [reproducibility](utils/reproducibility.py), [serialization](utils/serialization.py) | Shared configuration, seeding and output contracts. |

Before adding a new route, identify the target scale and prediction shape, test its split and missingness behavior, and check how it writes [result metadata](../../results/README.md). Do not infer comparability from a common model name.
