# offshore-dl

For maintained classification and forecasting workflows, start with
[the project map](docs/PROJECT_MAP.md). The
[local consolidation record](docs/consolidation-record.md) distinguishes
integrated source, pending capabilities, historical evidence and verification.

**Benchmarking Deep Learning for Offshore Production Monitoring**

MSc dissertation — UFRJ/COPPE PEE  
*Production Forecasting and Anomaly Detection on Offshore Platforms Using Deep Learning*

---

## Overview

This repository contains the code and benchmark artifacts for an MSc dissertation on offshore production monitoring. It evaluates deep learning, neural operators, state-space models, tree ensembles, and zero-shot time-series foundation models across forecasting, classification, and anomaly-detection tasks.

The post-fix documentation separates **current validated results** from historical artifacts. Historical outputs remain under `results/pre_fix/`; new fixed-code runs use `results/post_fix/`, `results/hpo/`, or campaign-specific directories.

`reports/verified_theory_implementation_errors.md` is the controlling validity
note for the July 2026 implementation-theory repair pass. The source fixes are
documented and locally verified there, but no benchmark reruns were launched as
part of that pass. Result families marked `needs_rerun` remain historical
provenance until regenerated or recomputed under the corrected implementation.

**Source-only release status:** `release_status=source_only`;
`rerun_required=true`; `performance_status=unknown`;
`benchmark_rerun_performed=false`; `promotion_allowed=false`. The repaired
source range is
`c7f96d41f72bffd239963c9238e0d410fb5b58b4..55b2a37b43763f3d1248b6ea3ccd41297a661c03`
(23 commits). Affected historical claims cannot be promoted until regenerated
artifacts pass their repaired validators. No performance improvement is claimed.

| Paradigm | Model family | Training | Main tasks |
|----------|--------------|----------|------------|
| Recurrent | **LSTM** | From scratch | Forecasting · Anomaly detection · Classification |
| Neural operator | **DeepONet** | From scratch | Forecasting · Classification variants · Anomaly |
| Transformer | **PatchTST** | From scratch* | Forecasting · Anomaly detection · Classification |
| Temporal convolution | **TCN** | From scratch | Forecasting |
| Convolution/attention | **ConvTimeNet**, **ConvTran**, **InceptionTime** | From scratch | Classification |
| State-space | **MambaSL** | From scratch | Classification |
| Fourier-KAN/state-space | **FKMAD** | Supervised 3W adaptation | Classification |
| Kernel / tree | **HydraRocket**, **Random Forest** | sklearn-style | Classification |
| Zero-shot FM | **Chronos-2**, **TimesFM 2.5**, **TiRex** | Pretrained | Forecasting · Anomaly |
| Optional FM classifiers | **MOMENT**, **MANTIS**, **TiRex embeddings + RF** | Fine-tuned or frozen encoder | Classification |

<sub>*PatchTST uses the HuggingFace architecture but trains from scratch because available pretrained weights are incompatible with these dataset dimensions.</sub>

---

## Datasets

| Dataset | Source | Task | Scale |
|---------|--------|------|-------|
| **3W v2.0.0** | Petrobras | 10-class fault classification | 208,973 windows · 27 sensors · 1.8 GB |
| **Ganymede** | NSTA (UK Continental Shelf) | Gas production forecasting | 7 wells · 31,359 samples · 63 features |
| **CDF** | Cognite Data Fusion | Unsupervised anomaly detection | 1 compressor · 4,367 hourly rows · 12 sensors |
| **SPE Berg** | SPE Data Repository | Gas production forecasting | 53 wells · shale gas |
| **Volve** | Equinor (open release) | Oil production forecasting | 6 wells · oil field |
| **Inner Mongolia** | Public release | Gas production forecasting | 30 wells · gas |

---

## Results at a Glance

Metrics are task-specific: **macro-F1** is the primary 3W classification metric; **weighted-F1**, **AUC-PR**, and **EDR** add imbalance/domain diagnostics; forecasting metrics answer different questions by scale; and CDF reconstruction-error rows must not be pooled with foundation one-step forecast-error rows. Source-backed detailed tables are regenerated in `reports/readme_academic_metrics_20260615.md` by `python -m offshore_dl.analysis.readme_academic_metrics`.

The July 2026 repair pass affects interpretation, not stored generated
artifacts. Treat MambaSL 3W rows, compact 3W feature-matrix model rows,
generic zero-shot `run_experiment.py` forecasting/anomaly rows, MASE/naive
forecasting comparisons, and SupCon pre-training evidence according to
`reports/verified_theory_implementation_errors.md` before reusing them for new
corrected-implementation claims. Unaffected preserved artifacts remain usable
only within their documented protocol boundaries.

### 3W classification

#### Stage 1 historical HPO, standard 720-window leaderboard

Machine status: `C-3W-S1-001=pending_rerun`;
`C-3W-S1-002=pending_rerun`; `promotion_allowed=false`. The table below is a
historical record, not a current winner table: objective availability, HPO
completeness/state accounting, full-pool final fit, score AUC-PR, and explicit
missingness semantics changed after these artifacts were generated.

Held-out test size: 41,515 windows. Primary metric: **macro-F1**. This is the preserved apples-to-apples all-model Stage 1 table from the historical 30-trial HPO campaign documented in `results/README.md` and `reports/dissertation_final_tables_2026-05.md`. Its canonical historical summary path is `results/hpo/3w/3w-hpo-latest-20260510T180941Z/summary.json`; it is documented as HPC-backed and is not present in this local checkout, so expanded all-model weighted-F1/AUC-PR/CV columns are intentionally not backfilled from `results/pre_fix/` artifacts.

| Rank | Model | Macro-F1 | Accuracy | Trials | Best CV objective |
|---:|---|---:|---:|---:|---:|
| 1 | **Random Forest** | **0.968972** | **0.970228** | 30 | 0.966316 |
| 2 | DeepONet | 0.962579 | 0.968734 | 30 | 0.960540 |
| 3 | MambaSL | 0.962185 | 0.967313 | 30 | 0.958081 |
| 4 | LSTM | 0.960046 | 0.965314 | 30 | 0.953991 |
| 5 | FKMAD | 0.956388 | 0.964061 | 30 | 0.951980 |
| 6 | ConvTimeNet | 0.954953 | 0.959894 | 30 | 0.953499 |
| 7 | PatchTST | 0.953556 | 0.958738 | 30 | 0.957745 |

Historically, this artifact ranked Random Forest first and placed the listed
deep models below it. The source-only repair pass does not establish the current
Stage-1 winner; performance is unknown pending rerun.

#### FK-MAD A0 confirmatory validation, 5 training seeds

Machine status: `C-3W-FKMAD-A0-001=provenance_only`;
`C-3W-FKMAD-A0-002=pending_rerun`;
`C-3W-FKMAD-A0-003=pending_rerun`;
`C-3W-FKMAD-A0-004=pending_rerun`;
`C-3W-FKMAD-A0-005=pending_rerun`;
`C-3W-FKMAD-A0-006=invalid`; `promotion_allowed=false`. Campaign/seed/artifact
existence is retained, but the values below are historical because final-fit,
missingness, event-key EDR, score-only AUC-PR, fold coverage, and dispersion
semantics changed. The recorded `promote_candidate` decision is not active.

This FK-MAD-specific fixed-parameter confirmation is a follow-up to Stage 1, not a full all-model rerank. Held-out `±` values are standard deviations across seeds `41, 42, 73, 104, 137`; CV fold variability is reported separately. Sources: `results/hpo/3w/fkmad-a0-confirm-20260611T050343Z/seed_*/fkmad.json`, `reports/fkmad_improvement/fkmad_a0_confirmatory_multiseed.md`, and `reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.md`.

| Scope | Seeds | Train / test windows | Held-out macro-F1 | Held-out weighted-F1 | Held-out accuracy | Held-out AUC-PR | Held-out EDR | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| FK-MAD A0 fixed-parameter confirmation | 5 | 167,458 / 41,515 | 0.959583 ± 0.000890 | 0.965075 ± 0.001237 | 0.964899 ± 0.001237 | 0.954331 ± 0.003087 | 0.992593 ± 0.001691 | `promote_candidate` |

| CV metric | Mean of per-seed CV means | Mean fold std | Seed-to-seed std of CV means |
|---|---:|---:|---:|
| Macro-F1 | 0.952748 | 0.012235 | 0.002650 |
| Weighted-F1 | 0.966028 | 0.012142 | 0.001723 |
| Accuracy | 0.966060 | 0.012130 | 0.001727 |
| AUC-PR | 0.964086 | 0.012381 | 0.001735 |
| EDR | 0.994199 | 0.003335 | 0.001390 |

| Metric | Trusted pre-fix FK-MAD | Confirmatory mean | Delta mean | Interpretation |
|---|---:|---:|---:|---|
| Macro-F1 | 0.952282 | 0.959583 | +0.007301 | Promotion gate passed. |
| Accuracy | 0.963820 | 0.964899 | +0.001079 | Small positive lift. |
| AUC-PR | 0.964511 | 0.954331 | -0.010180 | Regression/tradeoff to disclose. |
| Normal↔Hydrate errors | 407 | 415.2 mean / 397 median | +8.2 mean / -10.0 median | Mixed confusion tradeoff. |

This historical evidence was classification-only and never supported
forecasting or protocol-change claims. It also cannot support a current FK-MAD
A0 promotion until a repaired five-seed rerun passes regenerated validators.

#### Stage 2 follow-up variants

Stage 2 explores feature and window-length variants. These runs answer different experimental questions and should **not** be merged into the Stage 1 apples-to-apples leaderboard. Expanded AUC-PR/CV columns should only be added after syncing the current Stage 2 source root; they are not backfilled from historical artifacts here.

| Variant | Macro-F1 | Accuracy | Interpretation |
|---|---:|---:|---|
| `window360_rf` | **0.987797** | **0.991537** | Best follow-up result; different window length, so report separately. |
| `window1440_rf` | 0.977011 | 0.989084 | Strong long-window RF variant; separate comparison. |
| `wavelet_rf` | 0.964309 | 0.966301 | Feature variant, below tuned Stage 1 RF. |
| `multiscale_rf` | 0.964184 | 0.966205 | Feature variant, below tuned Stage 1 RF. |
| `physics_rf` | 0.964070 | 0.966060 | Feature variant, below tuned Stage 1 RF. |
| `wavelet_deeponet` | 0.961252 | 0.967867 | Competitive DeepONet variant. |
| `convtran` | 0.955762 | 0.964398 | Completed baseline. |
| `multiscale_deeponet` | 0.954235 | 0.964880 | Completed variant. |
| `physics_deeponet` | 0.952286 | 0.961652 | Completed variant. |

Invalid/failed Stage 2 outputs are retained for audit only: `hydra_rocket` failed from impractical RAM allocation, and the raw deep variants (`convtimenet_raw`, `convtran_raw`, `fkmad_raw`, `mambasl_raw`) collapsed to macro-F1 0.027287 / accuracy 0.157991.

### Production forecasting

#### Ganymede multi-well example

Machine status: `C-FC-GAN-001=pending_rerun`;
`C-FC-GAN-002=pending_rerun`; `promotion_allowed=false`. Values below are
historical because full-pool final fit, missingness, MASE provenance, and
observed/productive-mask R2 semantics can change their interpretation.

Multi-well aggregate across horizons (`h7`, `h14`, `h30`, `h90`) from `results/post_fix/<model>/ganymede_h*_multi_well.json`. Values are on the denormalized target scale. Lower is better for MAE/RMSE/MASE; higher is better for R² diagnostics. The MASE column is the stored grouped MASE used in the existing Ganymede table.

| Model | MAE | RMSE | MASE | R² | R²_prod |
|---|---:|---:|---:|---:|---:|
| **TiRex** | **0.3620** | **1.2481** | 0.2072 | **0.3537** | -0.1499 |
| TimesFM | 0.3967 | 1.2640 | 0.2297 | 0.3356 | **-0.1293** |
| Chronos-2 | 0.5373 | 1.4426 | 0.3215 | 0.1094 | -0.3438 |
| LSTM | 0.5457 | 1.3519 | **0.0228** | 0.2453 | -0.6491 |
| TCN | 0.5680 | 1.3140 | 0.0234 | 0.2860 | -0.4109 |
| DeepONet | 0.6794 | 1.3748 | 0.0301 | 0.2219 | -0.4026 |
| PatchTST | 1.0774 | 2.1175 | 0.0474 | -0.8660 | -1.2016 |

The historical table ranked zero-shot foundation models first by absolute
MAE/RMSE and trained LSTM/TCN first by grouped MASE. The repaired protocol has
not been rerun, so no current Ganymede winner is asserted.

#### MASE denominator repair and A1 preprocessing ablation

Machine status: `historical`; `promotion_allowed=false`. This earlier ablation
predates the repaired full-pool fit, missingness, exact observed/productive-mask
R2, and complete forecasting claim contracts. Its percentages and “improves” or
“regresses” labels below are retained as historical observations, not current
performance claims; a repaired rerun is required.

The forecasting MASE repair reran LSTM `h7` multi-well slices for Ganymede and Volve under the conservative `A0_current_baseline` profile and the `A1_missing_robust` preprocessing profile. Repaired MASE uses a train-only grouped naive denominator and exports denominator metadata, so the scaled-error claim is auditable separately from the preprocessing comparison.

`A1_missing_robust` is **not** a global default replacement. It is a mixed ablation: useful in some dataset/track combinations, but not stable enough for an aggregate benchmark claim.

| Dataset | Track | A1 MAE delta | A1 MASE delta | A1 R² delta | Interpretation |
|---|---|---:|---:|---:|---|
| Ganymede | all-period | -10.2% | -16.6% | +0.023 | A1 improves this slice. |
| Ganymede | productive-filtered | +12.4% | +11.1% | -0.119 | A1 regresses; keep A0 for conservative reporting. |
| Volve | all-period | -41.5% | +18.6% | +0.290 | Mixed: absolute error improves, MASE worsens. |
| Volve | productive-filtered | -62.5% | -57.6% | +2.403 | A1 improves this slice. |

The historical decision used A0 as the conservative default and A1 only as an
ablation or track-specific candidate. Neither profile is promoted by this
source-only release; performance remains unknown pending rerun.

#### Full post-fix multi-dataset multi-well summary

Machine status: `C-FC-FULL-001=provenance_only`;
`C-FC-FULL-002=pending_rerun`; `C-FC-BORDA-001=pending_rerun`;
`C-FC-BORDA-002=pending_rerun`; `C-FC-BORDA-003=pending_rerun`;
`C-FC-SPARSE-001=pending_rerun`; `promotion_allowed=false`. Artifact and row
existence is retained, but performance, Borda, completeness, and sparse-well
interpretations await regenerated raw-target, exact-well, missingness,
final-fit, MASE-provenance, and R2 validation.

The post-fix forecasting campaign includes Ganymede, SPE Berg, Volve, and Inner Mongolia under `results/post_fix/`. The synced aggregate summary has 2,737 valid rows across seven models, four horizons (`h7`, `h14`, `h30`, `h90`), and both multi-well and per-well modes. The `±` values below are standard deviations across 16 multi-well dataset × horizon scenarios per model from `reports/forecasting_performance_audit/forecasting_result_rows_with_effective_mase.csv`; `effective MASE` uses the audited/recomputed MASE where available.

| Model | n scenarios | MAE mean ± std | RMSE mean ± std | effective MASE mean ± std | R² mean ± std | R²_prod mean ± std |
|---|---:|---:|---:|---:|---:|---:|
| TiRex | 16 | 1.810789 ± 1.488395 | 4.742325 ± 2.660642 | 1.284597 ± 1.184162 | 0.343106 ± 0.216935 | 0.217299 ± 0.323296 |
| Chronos-2 | 16 | 1.899681 ± 1.490139 | 4.937786 ± 2.724550 | 1.325730 ± 1.177525 | 0.248638 ± 0.316473 | 0.135368 ± 0.388180 |
| TimesFM | 16 | 2.235101 ± 1.746710 | 4.977464 ± 2.787217 | 1.620973 ± 1.491779 | 0.287371 ± 0.232285 | 0.171253 ± 0.306890 |
| PatchTST | 16 | 2.715644 ± 1.866426 | 5.436866 ± 2.720843 | 1.904169 ± 1.498649 | -0.097533 ± 0.616778 | -0.181178 ± 0.848714 |
| TCN | 16 | 2.939390 ± 2.071677 | 5.577293 ± 3.066169 | 2.157752 ± 1.895952 | 0.139315 ± 0.225160 | -0.035284 ± 0.321353 |
| LSTM | 16 | 3.172344 ± 2.406468 | 5.862071 ± 3.480429 | 2.203732 ± 1.774552 | 0.046455 ± 0.406702 | -0.177541 ± 0.512361 |
| DeepONet | 16 | 4.642046 ± 3.919484 | 7.024900 ± 4.986685 | 3.084302 ± 2.334333 | -0.447295 ± 1.371673 | -0.603709 ± 1.320392 |

All multi-well forecasting cells are complete:

| Dataset | Multi-well artifacts | Expected model × horizon artifacts |
|---|---:|---:|
| Ganymede | 28 | 28 |
| SPE Berg | 28 | 28 |
| Volve | 28 | 28 |
| Inner Mongolia | 28 | 28 |

Cross-dataset Borda diagnostics from `reports/forecasting_borda.json` are metric-specific; lower Borda score is better and should not be read as a raw error average.

| Metric | Best three models | Interpretation |
|---|---|---|
| MAE | TiRex 1.660 · Chronos-2 2.212 · TimesFM 3.230 | Absolute production-scale error ranking. |
| R²_prod | TiRex 2.588 · Chronos-2 3.077 · TimesFM 3.442 | Productive-period diagnostic ranking. |
| MASE | PatchTST 2.619 · LSTM 3.171 · TCN 3.427 | Scaled-error ranking under the existing Borda artifact. |

Audited/effective MASE scenario summary from `reports/forecasting_performance_audit/forecasting_mase_weighted_summary_effective.csv`:

| Model | Scenario count | effective MASE mean | effective MASE median | mean rank |
|---|---:|---:|---:|---:|
| TiRex | 32 | 2.877148 | 1.375581 | 1.1875 |
| Chronos-2 | 32 | 2.875073 | 1.394330 | 2.0312 |
| TimesFM | 32 | 3.920293 | 1.861655 | 3.1875 |
| LSTM | 32 | 5.644028 | 2.160373 | 4.7500 |
| PatchTST | 32 | 5.270728 | 2.082685 | 5.0938 |
| TCN | 32 | 5.747176 | 2.164346 | 5.2188 |
| DeepONet | 32 | 7.953992 | 3.837904 | 6.5312 |

Remaining missing expected rows are sparse h90 per-well exclusions, not active HPC failures: Inner Mongolia (`57-14X`, `57-15X`), SPE Berg (`well_11`, `well_2`), and Volve (`NO_15_9-F-5_AH`). Report these as data-coverage exclusions whenever using per-well h90 tables.

### CDF anomaly detection

Machine status: `C-CDF-001=preserved`; `C-CDF-002=pending_rerun`;
`C-CDF-003=preserved`. The trained reconstruction winner is historical pending
full-pool/CV regeneration. The semantic separation of reconstruction from
foundation forecast error remains unaffected. Foundation held-out
`forecast_error_*` evidence is preserved because it has no trainable final fit,
uses neither productive R2 nor CV-dispersion as the claim basis, and does not
depend on the governed 3W/four-forecasting-dataset missingness path.

Post-fix CDF rerun completed on HPC job `28934` with status `cdf_gate_passed` in `reports/cdf_post_fix_summary_2026-05.json`. The strict raw-row gap policy (`cv_gap=47`, `inner_gap=47`, `outer_gap=47`) is documented in `reports/dissertation_claim_ledger_2026-05.md`. Lower is better. Trained models report reconstruction `error_*`; foundation models report one-step `forecast_error_*`; compare rows only within each semantic group.

**Trained reconstruction models**

| Model | Train / test | error_mean | error_std | error_p50 | error_p95 | error_p99 | CV error_mean mean ± std |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lstm` | 3,409 / 864 | 0.005878 | 0.001993 | 0.005289 | 0.007909 | 0.015403 | 0.117188 ± 0.123675 |
| `patchtst` | 3,409 / 864 | 0.081621 | 0.041723 | 0.071603 | 0.150840 | 0.271780 | 0.279358 ± 0.124713 |
| `deeponet` | 3,409 / 864 | 0.230735 | 0.083707 | 0.223694 | 0.414683 | 0.425859 | 1.012869 ± 0.592645 |

**Foundation forecast models**

| Model | Train / test | forecast_error_mean | forecast_error_std | forecast_error_p50 | forecast_error_p95 | forecast_error_p99 | CV forecast_error_mean mean ± std |
|---|---:|---:|---:|---:|---:|---:|---:|
| `chronos` | 3,370 / 855 | 0.243968 | 0.111151 | 0.226866 | 0.457304 | 0.565650 | 0.755301 ± 0.424120 |
| `tirex` | 3,370 / 855 | 0.268548 | 0.125099 | 0.246441 | 0.501056 | 0.695557 | 0.890288 ± 0.511116 |
| `timesfm` | 3,370 / 855 | 0.295999 | 0.113961 | 0.283747 | 0.496752 | 0.589213 | 1.054075 ± 0.586277 |

Do not pool the trained and foundation CDF rows into one anomaly-detection ranking unless a later methodology decision establishes comparable reconstruction-vs-forecast error semantics.

---

## Project Structure

```text
offshore-dl/
├── src/offshore_dl/           # Main package
│   ├── models/                # Trained, sklearn-style, and FM wrapper models
│   ├── data/                  # Data loading and preprocessing
│   ├── training/              # Trainer, ExperimentRunner, Optuna HPO
│   ├── evaluation/            # Metrics, CV strategies, baselines
│   ├── analysis/              # LaTeX generation, statistical tests
│   └── utils/                 # Config, reproducibility, serialization
├── configs/                   # Hierarchical YAML configs
├── scripts/                   # Production, HPO, Slurm, and analysis scripts
├── docker/                    # CUDA container and docker-compose files
├── tests/                     # 673 collected pytest tests
├── results/                   # Generated result artifacts by validity epoch/campaign
├── reports/                   # LaTeX/PDF/statistical reports
├── dvc.yaml                   # DVC pipeline definition
└── pyproject.toml             # Package metadata and dependencies
```

Data are not committed. Provide datasets externally under `data/raw/` or run the preprocessing entry points before training.

---

## Quick Start

```bash
# Clone and install
git clone https://github.com/<user>/offshore-dl.git
cd offshore-dl
pip install -e ".[dev]"

# Run all tests
pytest tests/ -v

# Run a single experiment without MLflow
python -m offshore_dl.run_experiment --model lstm --dataset ganymede --max-epochs 5 --no-mlflow

# Production sweeps
python scripts/run_production_ganymede.py --device cuda
python scripts/run_production_3w_features.py --device cuda
python scripts/run_production_cdf.py --device cuda

# 3W HPO campaign summary/validation
python scripts/run_optuna_hpo.py --dataset 3w --models lstm patchtst --n-trials 30 --device cuda
python scripts/validate_hpo_3w_results.py --campaign-id <campaign-id> --write-summary

# Statistical tests
python scripts/run_statistical_tests.py
```

### Docker (GPU)

```bash
docker build -t offshore-dl:train -f docker/Dockerfile --target train .
scripts/docker_run.sh python scripts/run_production_ganymede.py --device cuda
```

### HPC (Singularity + Slurm)

```bash
sbatch scripts/hpc_job.slurm             # Ganymede sweep
sbatch scripts/hpc_job_3w.slurm          # 3W production training
sbatch scripts/slurm_hpo_3w_array.sh     # 3W HPO array campaign
```

HPC runs should write to explicit campaign directories and be validated before their values are promoted into reports or README tables.

---

## How It Works

### Architecture

Every trained model inherits from `BaseModel` and implements `training_step`, `predict`, and `configure_optimizers`. Zero-shot FMs return `loss = 0.0` from `training_step`. HydraRocket and Random Forest use sklearn-style dispatch paths and do not use the PyTorch training loop.

### Cross-Validation

| Dataset / sweep | Strategy | Rationale |
|-----------------|----------|-----------|
| Forecasting (`ganymede`, `spe_berg`, `volve`, `inner_mongolia`) | Grouped 80/20 temporal holdout + `GroupedExpandingWindowCV` | Preserve temporal order within wells. |
| 3W feature-based | Stratified-group holdout + `StratifiedGroupKFoldSKLearn` | Avoid leakage across event groups. |
| 3W raw windows | `TemporalSplitCV` | Legacy raw-window baseline path. |
| CDF | Temporal holdout + `SlidingWindowCV` with strict raw-row gap | Avoid adjacent-window leakage for the single-compressor series. |

3W windows use the folder-level class as the window label, including pre-fault
prefixes from the same folder; per-timestep transient label columns are not used
as window-level ground truth.

Normalization is fitted on the training partition only and then applied to validation/test partitions without refitting. README `±` values are table-specific: classification CV tables use fold standard deviation, FK-MAD held-out summaries use training-seed standard deviation, and forecasting summaries use dataset × horizon scenario standard deviation.

### Training Features

- **SupCon pre-training** is prototype-only; existing SupCon evidence is invalid
  until rerun with explicit representation extraction rather than classification
  logits.
- **Label smoothing / focal-loss variants** through model configs.
- **Optuna HPO** with resumable campaign directories and final evaluation gating.
- **MLflow** experiment tracking, plus JSON result outputs with fold-level detail.

### Configuration

Hierarchical YAML via OmegaConf: `base.yaml` ← `data/*.yaml` ← `models/*.yaml`. Configuration comes from that layered merge plus the explicit command-line flags each entry point defines (for example `--model`, `--dataset`, `--max-epochs`, `--device`); hyperparameters without a dedicated flag are changed by editing the YAML layers.

`load_merged_config()` in `src/offshore_dl/utils/config.py` accepts an optional `overrides=` dotlist that is applied last, but that parameter is part of the library API only — no entry point currently exposes a dotlist flag, so arbitrary `key=value` overrides cannot be passed on the command line at this revision.

### Reproducibility

`set_global_seed(42)` seeds Python `random`, NumPy, PyTorch CPU/CUDA, cuDNN, and CUBLAS workspace configuration. CUBLAS determinism depends on setting `CUBLAS_WORKSPACE_CONFIG` before CUDA initialization; use `set_global_seed(42, strict=True)` at process entry points to fail fast when that guarantee cannot be met. Results are stored as JSON with full fold-level detail via `utils/serialization.py`; README metric tables should be regenerated from source artifacts with `python -m offshore_dl.analysis.readme_academic_metrics` before hand-editing numeric claims.

---

## Adding a New Model

1. Create `src/offshore_dl/models/my_model.py` — inherit `BaseModel` or use sklearn-style handling for non-differentiable models.
2. Add `configs/models/my_model.yaml` with architecture parameters and an Optuna search-space block.
3. Register in `src/offshore_dl/models/__init__.py` and in the relevant experiment/production dispatch path.
4. Add tests and a dry-run/smoke path before launching production sweeps.

---

## Key Dependencies

| Package | Role |
|---------|------|
| PyTorch ≥ 2.3 | Core DL framework |
| LightGBM | Gradient boosted trees |
| OmegaConf | Hierarchical YAML config |
| MLflow ≥ 2.14 | Experiment tracking |
| Optuna ≥ 3.6 | Hyperparameter optimization |
| scikit-learn ≥ 1.4 | Metrics, preprocessing, RF |
| HuggingFace Transformers ≥ 4.40 | PatchTST architecture |

**Optional extras:**

| Package | Role | Extra |
|---------|------|-------|
| `timesfm` | TimesFM 2.5 zero-shot FM | `[fm]` |
| `chronos-forecasting` | Chronos-2 zero-shot FM | `[fm]` |
| `tirex-ts` | TiRex zero-shot FM | `[fm]` |
| `mamba-ssm` | MambaSL state-space model | `[mamba]` |
| `aeon` | InceptionTime, HydraRocket | `[aeon]` |
| `momentfm` | MOMENT LoRA fine-tuning | `[fm]` |
| `statsmodels` | Statistical comparison reports | `[stats]` |

- Install common development extras: `pip install -e ".[dev]"`
- Install foundation-model extras: `pip install -e ".[fm]"`
- Install optional model/report extras: `pip install -e ".[mamba,aeon,stats]"`
- Install all documented extras: `pip install -e ".[dev,fm,mamba,aeon,stats]"`

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
