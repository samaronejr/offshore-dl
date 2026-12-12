# Architecture

The codebase separates experiment execution from evidence validation so that every saved run carries enough metadata to verify its split, scale, and producing source revision.

## Pipeline layers

| Layer | Responsibility | Key files |
| --- | --- | --- |
| Entry | Parse CLI flags and dispatch to dataset/model registries. Specialist scripts handle ensembles, tree models, and pretrained adapters. | [run_experiment.py](../src/offshore_dl/run_experiment.py) · [scripts/README.md](../scripts/README.md) |
| Configuration | Merge `base.yaml`, a dataset YAML, and a model YAML in order, with optional dotlist overrides in Python. | [config.py](../src/offshore_dl/utils/config.py) · [configs/README.md](../configs/README.md) |
| Data | Track instance/well IDs, missing values, and window boundaries while fitting preprocessing strictly on training partitions. | [datasets.py](../src/offshore_dl/data/datasets.py) · [forecasting_transforms.py](../src/offshore_dl/data/forecasting_transforms.py) |
| Evaluation | Enforce grouped splits on 3W and temporal boundaries on forecasting (and legacy CDF), then compute task-specific metrics. | [cv.py](../src/offshore_dl/evaluation/cv.py) · [metrics.py](../src/offshore_dl/evaluation/metrics.py) |
| Training | Run CV folds, optimization, early stopping, HPO trials, and held-out evaluation with distinct metadata for fixed runs vs. searches. | [experiment.py](../src/offshore_dl/training/experiment.py) · [trainer.py](../src/offshore_dl/training/trainer.py) |
| Publication | Serialize JSON/CSV outputs strictly, bind campaign metadata, and record producer commit identities for downstream validators. | [serialization.py](../src/offshore_dl/utils/serialization.py) · [results.py](../src/offshore_dl/utils/results.py) · [campaign.py](../src/offshore_dl/utils/campaign.py) |

## Core design boundaries

### Selection vs. held-out evaluation
Validation scores select configurations during CV or HPO, whereas held-out scores evaluate the selected configuration on unseen instances or future windows. Keep trial histories, fold dispersion, multi-seed runs, and held-out scores reported separately so different sources of variance stay clear.

### Synthetic replay vs. scientific validity
Synthetic interruption tests verify that a restored sampler resumes deterministically on the current runtime. Historical byte reproduction, real dataset equivalence, and real foundation-model evaluation belong to separate verification gates documented in [docs/CI.md](CI.md).

When adding a model family, specify its expected input shape, target units, and evaluator first, then update [src/offshore_dl/README.md](../src/offshore_dl/README.md), [configs/README.md](../configs/README.md), and [scripts/README.md](../scripts/README.md) alongside a small synthetic test covering that route.
