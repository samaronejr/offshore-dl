# `offshore_dl`

Run `python -m offshore_dl --help` to reach the generic experiment CLI ([run_experiment.py](run_experiment.py) via [__main__.py](__main__.py)). Some model families (such as tree baselines, ensembles, and pretrained foundation-model evaluators) run through dedicated launchers listed in [scripts/README.md](../../scripts/README.md).

| Subpackage | Key modules | Responsibility |
| --- | --- | --- |
| [data](data/) | [datasets.py](data/datasets.py), [dataloaders.py](data/dataloaders.py), [forecasting_transforms.py](data/forecasting_transforms.py) | Windowing, well/file IDs, descriptor extraction, masks, and train-only preprocessing profiles (A0-A3). |
| [models](models/) | [base.py](models/base.py), [deeponet.py](models/deeponet.py), [fkmad.py](models/fkmad.py), [mambasl.py](models/mambasl.py), [patchtst.py](models/patchtst.py) | Trained neural networks, tree/feature wrappers, and zero-shot foundation-model adapters. |
| [training](training/) | [experiment.py](training/experiment.py), [trainer.py](training/trainer.py), [optuna_utils.py](training/optuna_utils.py) | Fold orchestration, early stopping, HPO search, checkpoint replay, and held-out evaluation. |
| [evaluation](evaluation/) | [cv.py](evaluation/cv.py), [metrics.py](evaluation/metrics.py) | File-grouped 3W splits, temporal forecasting splits, task metrics, and per-well MASE denominators. |
| [campaigns](campaigns/) | Campaign manifest and claim helpers | Manifest hashing, admission guards, and provenance verification. |
| [analysis](analysis/) | [forecasting_audit.py](analysis/forecasting_audit.py), [readme_academic_metrics.py](analysis/readme_academic_metrics.py) | Cohort comparisons and report generation. |
| [utils](utils/) | [config.py](utils/config.py), [reproducibility.py](utils/reproducibility.py), [serialization.py](utils/serialization.py) | Layered YAML loading, RNG seeding, and strict JSON/CSV output contracts. |

## Dissertation model-name mapping

In the final dissertation ([samaronejr/msc-thesis](https://github.com/samaronejr/msc-thesis), Appendix C, Table C.3):

- **MLP-D** and **CNN-D** refer to descriptor-route 3W classifiers built inside [deeponet.py](models/deeponet.py) with `trunk_clf=false` and `branch_type="mlp"` or `"conv1d"` (without the branch-trunk interaction used in forecasting).
- **FK-MAD** refers to the supervised 3W classification adaptation in [fkmad.py](models/fkmad.py), [fkmad_gating.py](models/fkmad_gating.py), and [fkmad_projection.py](models/fkmad_projection.py) (`window_size=14`, `n_vars=81`, `branch_mode="single"`).
- **Process feature bank** refers to the `physics` 3W feature variant (`configs/data/3w_physics.yaml`).

When adding a new model route, confirm its expected tensor shape, target units, split/missingness contract, and result writer in [results/README.md](../../results/README.md) alongside a synthetic test.
