# offshore-dl

Codebase and experimental provenance for the MSc dissertation *Analysis of Experimental Protocols for Time Series Using Machine Learning for Oil Well Monitoring* (*Análise de Protocolos Experimentais em Séries Temporais com o Uso de Aprendizado de Máquina no Monitoramento de Poços de Petróleo*), COPPE/UFRJ (PEE, November 2026).

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-245377)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-CE4529)](requirements/cpu.lock.txt)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-17685F)](LICENSE)
[![Blocking CI](https://github.com/samaronejr/offshore-dl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/samaronejr/offshore-dl/actions/workflows/ci.yml)

The dissertation manuscript, LaTeX sources, compiled PDF, and recalculation supplement live in [samaronejr/msc-thesis](https://github.com/samaronejr/msc-thesis). This repository holds the training, evaluation, HPO, validation, and CI infrastructure behind two oil-and-gas time-series benchmarks: **offline undesirable-event classification** on Petrobras 3W v2.0.0 and **exploratory daily production forecasting** on Ganymede (gas) and Volve (oil).

> [!IMPORTANT]
> **CDF experiments abandoned.** All unsupervised anomaly-detection experiments on the Cognite Data Fusion (CDF) compressor dataset were abandoned and excluded from the final dissertation. The legacy CDF launcher (`scripts/run_production_cdf.py`), configuration (`configs/data/cdf.yaml`), and earlier May 2026 outputs remain in the repository strictly for historical traceability.

```mermaid
flowchart LR
    D["Oil & gas time series"] --> P["Preprocessing & split contracts"]
    P --> C["3W v2.0.0 · event classification (dissertation)"]
    P --> F["Ganymede & Volve · production forecasting (dissertation)"]
    P -.-> X["SPE Berg & Inner Mongolia (retained code only)"]
    P -.-> A["CDF · anomaly detection (abandoned)"]
    C & F --> M["Models: RF, FK-MAD, MambaSL, ConvTimeNet, DeepONet, TCN, PatchTST, LSTM, Zero-Shot FMs"]
    M --> E["Protocol re-evaluation, HPO & provenance"]
```

## Datasets and tracks

| Dataset (source) | Task | Dissertation scale | Primary metric | Status |
| --- | --- | --- | --- | --- |
| **3W v2.0.0** (Petrobras) | 10-class offline event classification | 27 sensors; 167,286 train / 41,687 paired mixed test windows (18,583 real windows across 227 files, 26 well prefixes) | Macro-F1 (window & file level) | Active (dissertation) |
| **Ganymede** (UK NSTA) | Exploratory daily gas forecasting | 7 wells; ~86.3% zero targets | Physical MAE, RMSE, MASE | Active (dissertation) |
| **Volve** (Equinor) | Exploratory daily oil forecasting | 6 wells; 12,271 test pairs at 7-day horizon | Physical & log MAE, RMSE, MASE | Active (dissertation) |
| **SPE Berg** (SPE Data Repository) | Gas production forecasting | 53 wells | MAE, RMSE, MASE | Retained in code (outside final dissertation) |
| **Inner Mongolia** (public release) | Gas production forecasting | 30 reported wells | MAE, RMSE, MASE | Retained in code (outside final dissertation) |
| **CDF** (Cognite Data Fusion) | Unsupervised anomaly detection | 1 compressor, 12 sensors, 4,367 hourly rows | Reconstruction / 1-step forecast error | **Abandoned** |

Expected local file paths and dataset coverage notes are documented in [data/README.md](data/README.md).

## Key findings from the dissertation

The dissertation examines how empirical model rankings shift when fixed predictions are re-evaluated across six protocol dimensions: **sample composition**, **decision unit**, **class and well weighting**, **output rule**, **operating regime**, and **target scale**. Every dimension produced at least one ranking inversion in the evaluated campaigns (Chapter 5, Table 5.20 in [samaronejr/msc-thesis](https://github.com/samaronejr/msc-thesis)).

| Protocol dimension | Comparison | Condition A | Condition B |
| --- | --- | --- | --- |
| Sample composition | 3W paired test (41,687 windows), macro-F1 | Mixed test (real + simulated + drawn): **RF 0.9589** > FK-MAD 0.9529 > MambaSL 0.9405 > ConvTimeNet 0.9115 | Real subset (18,583 windows): **FK-MAD 0.7869** > RF 0.7790 > MambaSL 0.7303 > ConvTimeNet 0.6736 |
| Decision unit | 3W real records (227 files), RF vs. FK-MAD | Window macro-F1: **FK-MAD 0.7869** > RF 0.7790 | File-level decision (218/227 correct each): **RF 0.8028** > FK-MAD 0.7909 |
| Class weighting | 3W real mean accuracy, RF vs. FK-MAD | Equal weight per file: **RF 0.9578** > FK-MAD 0.9545 | Equal weight per class: **FK-MAD 0.7602** > RF 0.7497 |
| Output rule | Ganymede A0, 7-day MAE | Raw output: **LSTM 0.4254** < PatchTST 0.7146 | Non-negative projection: **PatchTST 0.3649** < LSTM 0.3833 |
| Operating regime | Ganymede A1, 30-day MAE | Zero origin, positive target: **PatchTST 2.1123** < Persistence 3.3775 | Positive origin & target: **Persistence 1.2801** < PatchTST 1.6592 |
| Target scale | Volve final campaign, 7-day MAE | Log scale: **DeepONet 2.8721** (lowest of 3 networks) | Physical scale: **DeepONet 8,433.92 Sm³/d** (highest, vs. TCN & PatchTST) |
| Well weighting | Volve 7-day MASE (90-step univariate) | Window-weighted: **Chronos-2 0.5051** < Persistence 0.5139 | Equal-well mean: **Persistence 0.7849** < Chronos-2 1.0092 |
| Per-well scaling | Volve 7-day (90-step univariate) | Physical MAE: **TimesFM 2.5 28.69** < Persistence 29.75 | Window-weighted MASE: **Persistence 0.5139** < TimesFM 2.5 0.5283 |

<p align="center">
  <img src="docs/assets/3w_mixed_vs_real_f1.svg" alt="3W macro-F1 drop from mixed test to real-only windows and RF vs FK-MAD ranking inversion" width="88%" />
</p>
<p align="center"><em>3W paired comparison: macro-F1 drops across all four models when moving from the mixed test set (41,687 windows) to real-only windows (18,583 windows), reversing the order between Random Forest and FK-MAD.</em></p>

<p align="center">
  <img src="docs/assets/ganymede_trajectory_a1.svg" alt="Annotated Ganymede gas production trajectory under preprocessing profile A1" width="88%" />
</p>
<p align="center"><em>Ganymede exploratory forecasting (profile A1): frequent shut-in/zero-production intervals explain why persistence outperforms local neural networks on global physical MAE while neural models improve transition intervals.</em></p>

Additional takeaways from the final manuscript:

- **3W rare-class concentration:** Classes 1, 2, 5, and 6—each represented by only 1 to 3 real files—account for **86% to 97%** of the macro-F1 drop between the mixed test and real-only windows. Paired grouped bootstrap 95% intervals for RF minus FK-MAD span both signs (`-0.0068` to `0.0225` on mixed windows), so the data support neither superiority nor equivalence.
- **Persistence baseline in forecasting:** Across the evaluated local networks, persistence achieved lower global physical MAE than all 16 multi-well screening configs on Ganymede and all 12 back-transformed screening configs plus the 3 final HPO networks on Volve. On Volve at 7 days (90-step univariate history), pretrained zero-shot models lowered physical MAE by **3.03% to 4.43%** (Chronos-2 `-4.43%`, TimesFM 2.5 `-3.57%`, TiRex `-3.03%`), though equal-well MASE did not preserve that margin.
- **Scope and historical reports:** Forecasting comparisons are exploratory because only 3W classification included an uncertainty analysis, and retrospective split/imputation records preclude claims of operational validity. To recalculate the published manuscript metrics directly from fixed outputs, use the computational verification package under `revisao_dissertacao/computacional` in [samaronejr/msc-thesis](https://github.com/samaronejr/msc-thesis). Earlier pre-revision May 2026 snapshots remain preserved under `reports/dissertation_*` (`dissertation-evidence-2026-05`) alongside the July 2026 source repairs in [verified_theory_implementation_errors.md](reports/verified_theory_implementation_errors.md); see [docs/CAMPAIGNS_AND_PROVENANCE.md](docs/CAMPAIGNS_AND_PROVENANCE.md) for the full provenance map and thesis-to-code naming table.

## Model zoo

| Family | Models in codebase | Dissertation role |
| --- | --- | --- |
| Tree & kernel baselines | Random Forest, LightGBM, Hydra-ROCKET | Primary tabular baseline on 3W Stage 1 & Stage 2 (RF); forecasting baselines |
| State-space / FK-MAD | FK-MAD, MambaSL | 3W classification on CUDA/Mamba GPU stack |
| Temporal CNN / attention | ConvTimeNet, ConvTran, InceptionTime, TCN | 3W classification (ConvTimeNet, ConvTran) and Volve/Ganymede forecasting (TCN) |
| Neural operator & descriptor nets | DeepONet (`deeponet.py`: branch-trunk forecasting; `MLP-D` / `CNN-D` descriptor classifiers when `trunk_clf=false`) | Forecasting operator and complementary 3W classification |
| Transformer & recurrent | PatchTST, LSTM | Ganymede/Volve forecasting and complementary 3W classification |
| Pretrained foundation models | Chronos-2, TimesFM 2.5, TiRex (plus optional MOMENT/MANTIS adapters) | Zero-shot forecasting on Ganymede and Volve (64 evaluations across context lengths, horizons, and covariates) |

[src/offshore_dl/README.md](src/offshore_dl/README.md) maps dissertation model terms (`MLP-D`, `CNN-D`, `FK-MAD`, `physics`) to their exact modules and launchers.

## Quickstart

Use **CPython 3.11** from the repository root to set up the locked CPU verification environment. Installing dependencies requires package access or a local wheel cache; the verification commands below run offline without datasets or model weights.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/ci/install_locked_cpu_environment.sh
make check-imports
python -m offshore_dl --help
```

Inspect active launchers before running any experiment. Training or evaluation requires placing the corresponding [local datasets](data/README.md), selecting explicit config layers, and writing to a fresh output directory.

```bash
python scripts/run_production_3w.py --help          # 3W fault classification
python scripts/run_production_ganymede.py --help    # Ganymede gas forecasting
python scripts/run_production_volve.py --help       # Volve oil forecasting
python scripts/run_optuna_hpo.py --help             # hyperparameter search
python scripts/validate_hpo_3w_results.py --help    # 3W campaign validation
make test                                           # offline synthetic CPU tests
```

Legacy scripts from the abandoned CDF track (`scripts/run_production_cdf.py`) and retained non-dissertation forecasting fields (`run_production_spe_berg.py`, `run_production_inner_mongolia.py`) remain in `scripts/` for traceability. See [docs/CI.md](docs/CI.md) for `make test` behavior, inherited baseline failures, and hosted CI gates.

<details>
<summary>Optional extras, GPU container, and Singularity/Apptainer</summary>

Keep optional development extras in a separate environment rather than installing them on top of the locked CPU stack:

```bash
python -m pip install -e '.[dev,fm]'       # optional foundation-model stack
python -m pip install -e '.[mamba]'        # requires a compatible CUDA toolchain
```

For the locked GPU training image:

```bash
docker build --target train -f docker/Dockerfile -t offshore-dl:train .
docker run --rm --gpus all offshore-dl:train python -m offshore_dl --help
apptainer build offshore-dl_train.sif docker-daemon://offshore-dl:train
scripts/singularity_run.sh python -m offshore_dl --help
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for lock hashes, bind mounts, model access, and Santos Dumont Slurm scripts.

</details>

## Repository layout

```text
offshore-dl/
├── src/offshore_dl/   core package: datasets, models, training, evaluation, analysis
├── configs/           YAML layers (base, data, models, ensembles, trust roots)
├── scripts/           task launchers, validators, Slurm wrappers, CI utilities
├── tests/             synthetic tests, CI partition manifests, failure baselines
├── requirements/      measured CPU and GPU dependency lockfiles
├── docker/            container definitions
├── data/              local data placement guide (datasets stay gitignored)
├── results/           historical outputs and tracked summary CSVs
├── reports/           earlier May 2026 tables, claim ledger, RRV1 & audit records
└── docs/              project guides and archived consolidation records
```

Documentation: [Project map](docs/PROJECT_MAP.md) · [Architecture](docs/ARCHITECTURE.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Campaigns and provenance](docs/CAMPAIGNS_AND_PROVENANCE.md) · [CI](docs/CI.md) · [Contributing](CONTRIBUTING.md) · [All docs](docs/README.md)

## Citation

GitHub also reads [CITATION.cff](CITATION.cff) directly for one-click BibTeX and APA citations.

```bibtex
@mastersthesis{lima2026protocolos,
  author  = {Samarone Fialho Lima},
  title   = {An{\'a}lise de Protocolos Experimentais em S{\'e}ries Temporais com o Uso de Aprendizado de M{\'a}quina no Monitoramento de Po{\c{c}}os de Petr{\'o}leo},
  school  = {Universidade Federal do Rio de Janeiro, COPPE, Programa de Engenharia El{\'e}trica},
  year    = {2026},
  month   = nov,
  note    = {English title: Analysis of Experimental Protocols for Time Series Using Machine Learning for Oil Well Monitoring},
  url     = {https://github.com/samaronejr/msc-thesis}
}
```

Author: **Samarone Fialho Lima** (Advisor: Prof. Natanael Nunes de Moura Junior, D.Sc. — PEE/COPPE/UFRJ). When citing specific experimental runs, include the producing commit, campaign ID, and evaluation protocol.

This research was supported by the Human Resources Program of the Brazilian National Agency of Petroleum, Natural Gas and Biofuels (PRH-ANP), managed by FAPESP (Grant 2025/18407-7), with computing resources provided by LNCC/MCTI on the Santos Dumont supercomputer (SDumont). Source code is licensed under [Apache-2.0](LICENSE); external datasets and pretrained weights remain under their respective licenses.
