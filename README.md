# offshore-dl

*Benchmarking Deep Learning & Time-Series Foundation Models for Offshore Production Monitoring — MSc Dissertation, UFRJ/COPPE PEE*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-245377)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-CE4529)](requirements/cpu.lock.txt)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-17685F)](LICENSE)
[![Three tasks](https://img.shields.io/badge/Tasks-3-245377)](#tasks-and-datasets)
[![Blocking CI](https://github.com/samaronejr/offshore-dl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/samaronejr/offshore-dl/actions/workflows/ci.yml)

How well can one model recognize a fault, forecast a well’s production or flag unusual compressor behavior? This repository compares trained networks, classical baselines and pretrained models on six datasets, with a separate evaluation protocol for each task. Start with the [frozen dissertation results](#what-the-dissertation-measured) or [inspect the code on CPU](#quickstart) without downloading weights.

```mermaid
flowchart LR
    D["6 benchmark datasets"] --> P["Preprocessing & split contracts"]
    P --> C["3W · fault classification"]
    P --> F["4 fields · production forecasting"]
    P --> A["CDF · anomaly detection"]
    C & F & A --> M["Model zoo<br/>14+ families · 7 paradigms"]
    M --> E["Evaluation, HPO<br/>& provenance reports"]
```

## Tasks and datasets

| Dataset · source | Task | Benchmark scale | Primary measure |
| --- | --- | --- | --- |
| **3W v2.0.0** · Petrobras | Fault classification | 10 classes, 27 sensors, 208,973 standard windows | Held-out macro-F1 |
| **Ganymede** · UK NSTA | Gas forecasting | 7 wells, 31,359 samples | MAE, RMSE, MASE |
| **Volve** · Equinor | Oil forecasting | 6 wells | MAE, RMSE, MASE |
| **SPE Berg** · SPE Data Repository | Gas forecasting | 53 wells | MAE, RMSE, MASE |
| **Inner Mongolia** · public field release | Gas forecasting | 30 reported wells; coverage varies by horizon | MAE, RMSE, MASE |
| **CDF** · Cognite Data Fusion | Anomaly detection | 1 compressor, 12 sensors, 4,367 hourly rows | Reconstruction or one-step forecast error |

Production forecasts use horizons of 7, 14, 30 and 90 steps. A per-well estimate and a pooled multi-well estimate answer different questions. See [dataset layout and coverage](data/README.md) for the inputs behind these figures.

## What the dissertation measured

> [!NOTE]
> **Historical results, May 2026.** The `dissertation-evidence-2026-05` freeze predates the July [theory and implementation repairs](reports/verified_theory_implementation_errors.md). `pre_fix` is audit history. Even a `post_fix` path does not establish that a result used the July repairs. No corrected benchmark ranking follows from a source change or a passing test.

| Comparison | Recorded result | How to read it |
| --- | --- | --- |
| 3W Stage 1 · 720 steps | Random Forest **0.968972**, DeepONet **0.962579** macro-F1 | Held-out scores after the historical 30-trial search, not fold means. |
| 3W Stage 2 · 360 steps | Random Forest **0.987797** macro-F1 | A different window length. Do not treat the difference as a gain over Stage 1. |
| Ganymede · multi-well | TiRex **0.3620** MAE; LSTM **0.0228** stored MASE | Four-horizon means. These metrics use different scales and can reverse the ordering. |
| CDF · reconstruction | LSTM **0.005878** mean error | Compare only with trained reconstruction models. |
| CDF · one-step forecast | Chronos-2 **0.243968** mean forecast error | Separate protocol; no combined CDF ranking. |

[Tables T1–T7](reports/dissertation_final_tables_2026-05.md) · [Claim ledger](reports/dissertation_claim_ledger_2026-05.md) · [Protocol and rerun requirements](docs/CAMPAIGNS_AND_PROVENANCE.md)

## Model zoo

| Paradigm | Families | Typical route |
| --- | --- | --- |
| Recurrent | LSTM | Classification, forecasting, reconstruction |
| Neural operator | DeepONet | Branch–trunk networks with task-specific heads |
| Transformer | PatchTST | Trained on the benchmark inputs |
| TCN / CNN–attention | TCN, ConvTimeNet, ConvTran, InceptionTime | Temporal forecasting or classification |
| State-space / FK-MAD | MambaSL, FK-MAD | 3W classification, separate GPU stack |
| Kernel / tree | Hydra–ROCKET, Random Forest, LightGBM | Feature-based classification or forecasting baselines |
| Zero-shot and pretrained | Chronos-2, TimesFM, TiRex; optional MOMENT and MANTIS adapters | Raw-history forecasting, one-step errors or classification representations |

Not every model supports every task. The [package guide](src/offshore_dl/README.md) distinguishes generic experiments from specialist launchers and optional adapters.

## Quickstart

From the repository root, use **CPython 3.11** for the locked CPU environment. Installation needs package access or a prepared cache; the checks below do not require datasets or model weights.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/ci/install_locked_cpu_environment.sh
make check-imports
python -m offshore_dl --help
```

Choose an entry point. These commands display options only; an experiment needs the corresponding [local data](data/README.md), explicit configuration and a fresh output directory.

```bash
python scripts/run_production_3w.py --help          # classification
python scripts/run_production_ganymede.py --help    # forecasting
python scripts/run_production_cdf.py --help         # anomaly detection
python scripts/run_optuna_hpo.py --help             # hyperparameter search
python scripts/validate_hpo_3w_results.py --help    # campaign validation
make test                                          # offline synthetic CPU tests
```

`make test` reports pytest failures as failures. See [CI](docs/CI.md) for inherited failures, resource exclusions and the difference between local checks and hosted acceptance.

<details>
<summary>Optional development extras, GPU, Docker and Singularity/Apptainer</summary>

Use separate environments for optional development dependencies and pinned experiments. Do not install these extras over the CPU lock.

```bash
python -m pip install -e '.[dev,fm]'       # optional foundation-model stack
python -m pip install -e '.[mamba]'        # compatible CUDA toolchain required
```

For a locked GPU build, use the repository’s training target instead:

```bash
docker build --target train -f docker/Dockerfile -t offshore-dl:train .
docker run --rm --gpus all offshore-dl:train python -m offshore_dl --help
apptainer build offshore-dl_train.sif docker-daemon://offshore-dl:train
scripts/singularity_run.sh python -m offshore_dl --help
```

See [reproducibility](docs/REPRODUCIBILITY.md) for lock identities, mounts, model access and Slurm prerequisites.

</details>

## Repository guide

```text
offshore-dl/
├── src/offshore_dl/   datasets, models, training and evaluation
├── configs/           experiment layers, ensembles and trust roots
├── scripts/           task launchers, validators, Slurm and CI
├── tests/             synthetic tests, partition manifests and baselines
├── requirements/      measured CPU and GPU dependency locks
├── docker/            container build and runtime definitions
├── data/              placement guide; local inputs stay out of Git
├── results/           historical outputs and tracked summaries
├── reports/           dissertation tables, claims and campaign evidence
└── docs/              methods, protocols and indexed historical records
```

[Project map](docs/PROJECT_MAP.md) · [Architecture](docs/ARCHITECTURE.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Campaigns and provenance](docs/CAMPAIGNS_AND_PROVENANCE.md) · [CI](docs/CI.md) · [All documentation](docs/README.md)

## Citation

```bibtex
@mastersthesis{limaSantosJunior2026offshore,
  author = {Samarone Lima Santos Júnior},
  title  = {Production Forecasting and Anomaly Detection on Offshore Platforms Using Deep Learning},
  school = {Universidade Federal do Rio de Janeiro, COPPE, Programa de Engenharia Elétrica},
  year   = {2026},
  url    = {https://github.com/samaronejr/offshore-dl}
}
```

**Author:** Samarone Lima Santos Júnior · UFRJ/COPPE PEE. When citing an experiment, include the producing revision, campaign and evaluation protocol.

Thanks to the dataset providers listed above and to LNCC for the Santos Dumont computing infrastructure. The code is licensed under [Apache-2.0](LICENSE). External datasets and model weights retain their own terms.
