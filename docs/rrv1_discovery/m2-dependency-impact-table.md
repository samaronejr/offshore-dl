# M2 / PR-B dependency impact table

_Rule-zero assessment for the rrv1 campaign environment measured at commit `c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86` on 2026-08-13 (`Python 3.11.14`)._

---

## 📋 Executive verdict

The environment is internally consistent enough to inspect—the measured snapshot resolves, imports, and was previously reported by M0 as having no broken requirements—but it is **not yet approved for claim-grade number generation**. Open-ended floors silently selected several scientifically material new version lines. An import check establishes symbol availability, not numerical equivalence.

The recommended policy is deliberately asymmetric:

1. **Down-pin Transformers to `4.57.3` before PatchTST claim runs.** Official source shows that the named PatchTST config defaults remain stable from `4.40.2` to `5.15.0`, but the v5 model changes its attention dispatch and weight-initialisation implementation.[^1][^2][^3][^4] PatchTST is a headline model, so this direct behavioural uncertainty is not worth accepting by default.
2. **Freeze the rest of the currently coherent numerical stack exactly, then run bridge canaries.** In particular, do not blindly force NumPy back to `1.26` or scikit-learn back to `1.4`: the resolved `aeon==1.5.0` metadata requires `numpy>=2.0` and `scikit-learn>=1.6`. Reverting only one package would create a different, incompatible stack rather than recover the unknown historical environment.
3. **Treat every comparison with May/June 2026 historical numbers as version-confounded.** All-rerun rrv1 comparisons can be internally valid under one exact environment; historical-vs-rrv1 deltas require paired bridge evidence and must not be attributed solely to the repaired protocol.

```mermaid
flowchart LR
    accTitle: Dependency Claim Gate
    accDescr: Claim-grade runs require an exact dependency decision followed by family-specific bridge canaries; historical comparisons remain explicitly version-confounded.

    floors[⚠️ Open-ended floors] --> freeze[📝 Measured freeze]
    freeze --> impact{🔍 Material drift?}
    impact -->|PatchTST direct change| down_pin[📌 Down-pin Transformers]
    impact -->|Coherent current stack| exact_pin[🔒 Pin exact versions]
    down_pin --> canary[🧪 Run bridge canaries]
    exact_pin --> canary
    canary -->|Pass| rrv1_claims[✅ rrv1 internal claims]
    canary -->|Fail or unknown| blocked[❌ Promotion blocked]

    classDef warning fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef process fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef success fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef danger fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d

    class floors,impact warning
    class freeze,down_pin,exact_pin,canary process
    class rrv1_claims success
    class blocked danger
```

## 🔍 Measured resolution evidence

The following is the relevant subset of the **actual** read-only command output from:

```bash
cd /home/samarone/Documents/final_msc_prh-rrv1-main
.venv/bin/pip freeze
```

It agrees with the measured snapshot in `requirements/cpu.lock.txt`. Package names retain `pip freeze` spelling so the evidence is directly comparable.

```text
aeon==1.5.0
causal_conv1d==1.6.2.post1
chronos-forecasting==2.3.1
lightgbm==4.7.0
mamba_ssm==2.3.1
mlflow==3.15.1
numpy==2.3.5
optuna==4.9.0
pandas==2.3.3
pytest==9.1.1
scikit-learn==1.8.0
scipy==1.17.1
statsmodels==0.14.6
timesfm==2.0.2
tirex-ts @ git+https://github.com/NX-AI/tirex@2226da4c9fa298ff34ad5af05369851674d622e5
torch==2.5.1+cu124
transformers==5.15.0
```

`pip list` independently reported the same installed versions, including `tirex-ts 1.4.2`. The interpreter is `Python 3.11.14`. This is required because `pyproject.toml:40` makes TimesFM conditional on `python_version < '3.12'`; TimesFM is therefore the reason the complete FM environment uses Python 3.11.

> 📌 **Historical-version limitation:** No pre-rrv1 `pip freeze` for the May/June 2026 benchmark environment was found in the repository. “Historical/expected era” below therefore means the declared floor/version line and project documentation, not a recovered exact historical lock. Floors must not be misrepresented as measured historical versions.

## 📊 Dependency impact table

Drift severity is relative to the declared/expected version line, not merely whether the current resolver considers the requirement satisfied. `major` includes a major-version transition or an unpinned VCS source; `minor` is same-major movement across materially newer minors; `none` is an intentionally bounded/current line.

| Package | Declared constraint (pyproject) | Resolved version now | Historical/expected era | Drift severity (none/minor/major) | Models & code paths gated | Tests that exercise it | Scientific risk if numbers are produced under this version | Recommended pin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `torch` | `>=2.3,<2.6` (`pyproject.toml:17`) | `2.5.1+cu124` | Deliberately bounded PyTorch 2.3–2.5 / CUDA 12.4 line | none | All neural and FM wrappers; representative imports: `models/base.py:21-25`, `training/experiment.py:25-29`, `models/fkmad.py:20-21` | `tests/test_reproducibility.py:14-22`; model files such as `tests/test_patchtst.py:3`, `tests/test_fkmad.py:6` | Low-to-moderate within rrv1 because the bound was intentional; kernel/backend differences can still perturb floating-point training and must be held exact | `torch==2.5.1+cu124` |
| `transformers` | `>=4.40` (`pyproject.toml:34`) | `5.15.0` | Transformers 4.x; exact historical patch unknown | major | PatchTST classification, forecasting, and anomaly paths (`models/patchtst.py:19-23,113-137`); also a runtime dependency of current Chronos and Mamba packages | `tests/test_patchtst.py:9-293`; import guarding in `tests/test_packaging_imports.py:44` | **High.** Imports and output-field names survive, but v5 changed PatchTST attention dispatch and initialisation code; from-scratch runs can move even at the same project seed | `transformers==4.57.3` after rebuilding a fresh lock and rerunning the baseline |
| `numpy` | `>=1.26` (`pyproject.toml:18`) | `2.3.5` | NumPy 1.26 line | major | Preprocessing, feature extraction, metrics, serialization, CV, all model wrappers; examples `utils/reproducibility.py:15,53-55`, `evaluation/metrics.py:22-23`, `training/experiment.py:25-27` | `tests/test_reproducibility.py:24`; `tests/test_metrics.py:8-10`; `tests/test_datasets.py:9-11` | **High and cross-cutting.** NEP 50 promotion, stricter `copy=False`, ABI changes, and build-scoped RNG guarantees can alter dtypes, failures, or floating-point inputs | `numpy==2.3.5` for the coherent rrv1 stack; compare to `1.26.4` only in an isolated bridge environment |
| `scikit-learn` | `>=1.4` (`pyproject.toml:21`) | `1.8.0` | scikit-learn 1.4 line | minor | Historical Stage-1 leader Random Forest (`run_experiment.py:91-93,208-209`), TiRex/MANTIS RF heads, classification metrics (`evaluation/metrics.py:24`), stratified-group CV (`evaluation/cv.py:379,719`) | `tests/test_random_forest.py:12,138-359`; `tests/test_cv.py:414`; sklearn oracle checks in `tests/test_auc_pr_contract.py:68-98` | **High for RF rankings.** Public RF defaults appear unchanged, and project seeds RF explicitly, but cross-version tree/tie/numeric equivalence is not guaranteed; a few predictions can move macro-F1 | `scikit-learn==1.8.0` for coherent `aeon==1.5.0`; require an isolated `1.4.2` bridge canary |
| `optuna` | `>=3.6` (`pyproject.toml:25`) | `4.9.0` | Optuna 3.6 line | major | All HPO studies and `best_params`; `training/optuna_utils.py:66-99,137-180`, objective/pruning modules | `tests/test_hpo_forecasting.py:10,157-233`; `tests/test_optuna_state_accounting.py:8,147-264`; `tests/test_optuna_rf_objective.py:10,187-409` | **High for selected hyperparameters, low for fixed-parameter reruns.** The project explicitly chooses seeded TPE and `MedianPruner`, reducing default-selection drift, but the optimisation trajectory remains version-bound | `optuna==4.9.0`; never resume or compare a study across Optuna versions |
| `mlflow` | `>=2.14` (`pyproject.toml:24`) | `3.15.1` | MLflow 2.14 line | major | Auxiliary tracking in `training/experiment.py:404-412,781-920,1529-1584`; RF tracking in `scripts/run_production_3w_features.py:681-759` | `tests/test_training.py:1617-1716`; config checks `tests/test_config.py:32-35` | **Low scientific risk.** The project uses basic run/metric/param logging rather than removed model/evaluation APIs; JSON artifacts, not MLflow, remain the metric authority. Tracking failure would damage provenance, not recompute predictions | `mlflow==3.15.1` |
| `lightgbm` | `>=4.5` (`pyproject.toml:22`) | `4.7.0` | LightGBM 4.5 line | minor | Ganymede supervised baseline (`scripts/run_ganymede_lightgbm.py:24-26,215-249,266-286`) | `tests/test_ganymede_mase_context.py:78-135`; `tests/test_forecasting_lightgbm_boundary_r14.py:18-189` | Moderate-to-high for LightGBM-only forecasts; tree implementation/default or dependency changes can alter fitted splits and horizon metrics | `lightgbm==4.7.0` |
| `scipy` | `>=1.12` (`pyproject.toml:29`) | `1.17.1` | SciPy 1.12 line | minor | 3W statistical feature extraction (`data/feature_extractor.py:15`) and inferential tests (`analysis/compare.py:345`; `scripts/run_statistical_tests.py:20`) | `tests/test_analysis.py:359-411`; feature/metric tests indirectly cover extracted values | Moderate: feature values can affect all 3W feature-based models; statistical routine changes can affect p-values without changing raw predictions | `scipy==1.17.1` |
| `pandas` | `>=2.2` (`pyproject.toml:19`) | `2.3.3` | pandas 2.2 line | minor | All dataset preprocessing/loading and missingness contracts; examples `data/datasets.py:20`, `data/missingness.py:11`, `data/forecasting_transforms.py:15` | `tests/test_datasets.py:9-11`; `tests/test_missingness.py:5-8`; `tests/test_transforms.py:5-7` | Moderate and cross-cutting: IO, dtype inference, indexing, and missing-value semantics can change model inputs even when model code is unchanged | `pandas==2.3.3` |
| `mamba-ssm` | `>=2.2` (`pyproject.toml:44`) | `2.3.1` | Mamba 2.2 line | minor | FKMAD imports `Mamba` (`models/fkmad.py:24-26`); MambaSL imports `selective_scan_fn` (`models/mambasl.py:28,221`) | `tests/test_fkmad.py:1-382`; `tests/test_mambasl.py:1-327` | **High for FKMAD/MambaSL.** CUDA kernels and selective-scan behaviour sit inside headline Stage-1 models; import success does not establish numerical or gradient parity | `mamba-ssm==2.3.1` |
| `causal-conv1d` | No pyproject declaration; Docker only `>=1.4.0` (`docker/Dockerfile:36-38`) | `1.6.2.post1` | Docker floor 1.4 line | minor | No direct project import; compiled transitive CUDA companion for Mamba-family execution | No direct package-specific test; indirectly exercised by `tests/test_fkmad.py` and `tests/test_mambasl.py` when the Mamba backend uses it | High when selected by Mamba kernels because compiled extension drift can change availability/performance/numerics; absence of a direct test increases uncertainty | `causal-conv1d==1.6.2.post1` |
| `aeon` | `>=0.11` (`pyproject.toml:47,53`) | `1.5.0` | aeon 0.11 pre-1.0 line | major | HydraROCKET dynamically imports `aeon.classification.convolution_based` and `MultiRocketHydraClassifier` (`models/hydra_rocket.py:87-103`) | `tests/test_hydra_rocket.py:94-250,280-314`; package declaration in `tests/test_packaging_imports.py:25-28` | **High for HydraROCKET.** Large API-era drift plus resolved metadata constraints (`numpy>=2`, `scikit-learn>=1.6`) couples this family to the new numerical stack | `aeon==1.5.0`; require a historical-profile bridge rather than an isolated downgrade |
| `chronos-forecasting` | `>=2.2.0` (`pyproject.toml:36`) | `2.3.1` | Chronos 2.2 line | minor | Chronos zero-shot forecasting/anomaly wrapper; lazy pipeline load at `models/chronos_wrapper.py:70-80` | `tests/test_zero_shot.py:20,31-142,657-674`; direct FM campaign contracts in `tests/test_forecasting_direct_fm_r21.py:231-314` | High for Chronos rows: wrapper/package/model-revision changes can alter forecasts without project training. Package pin alone is insufficient unless model revision/cache provenance is also fixed | `chronos-forecasting==2.3.1` |
| `timesfm` | `>=1.3.0; python_version < '3.12'` (`pyproject.toml:40`) | `2.0.2` | TimesFM 1.x package line; project wrapper names TimesFM 2.5 | major | TimesFM zero-shot forecasting/anomaly wrapper (`models/timesfm_wrapper.py:84-104,124-139`) | `tests/test_zero_shot.py:23-24,164,368-410`; marker test `tests/test_packaging_imports.py:32-36` | High for TimesFM rows: package major drift and remote checkpoint/API behaviour can change forecasts; Python 3.11 is part of the executable contract | `timesfm==2.0.2; python_version < '3.12'` |
| `tirex-ts` | Unpinned Git URL (`pyproject.toml:41`) | Distribution `1.4.2`, commit `2226da4c9fa298ff34ad5af05369851674d622e5` | Floating repository head | major | TiRex zero-shot wrapper (`models/tirex_wrapper.py:85-110`) and TiRex embeddings + RF (`models/tirex_classifier.py:64,247-326`) | `tests/test_zero_shot.py:25-27,425-472`; cache/producer contracts `tests/test_3w_prediction_producers.py:1064-1189` | **High and avoidable.** A floating Git dependency can change code without a version-spec change, invalidating environment hashes and forecast/classification comparability | `tirex-ts @ git+https://github.com/NX-AI/tirex@2226da4c9fa298ff34ad5af05369851674d622e5` |
| `statsmodels` | `>=0.14` (`pyproject.toml:50,60`) | `0.14.6` | statsmodels 0.14 line | none | Holm multiple-testing correction (`analysis/compare.py:479`; `scripts/run_statistical_tests.py:423`) | `tests/test_production.py:930`; statistical contracts in `tests/test_analysis.py:331-411` | Low for model predictions; moderate for inferential labels/p-values. It can change significance reporting but not trained forecasts/classifications | `statsmodels==0.14.6` |
| `pytest` | `>=8.0` (`pyproject.toml:58`) | `9.1.1` | pytest 8.x line | major | Test collection/execution and therefore the campaign evidence gate; no production model path | All `tests/test*.py`; representative framework use `tests/test_packaging_imports.py:11` | No direct numerical risk, but high assurance risk if collection, fixtures, skips, or plugin behaviour changes. A green baseline must be associated with the exact pytest/plugin set | `pytest==9.1.1` |

No test was started for this analysis. The “Tests that exercise it” column identifies existing test definitions only, as required by the no-contention constraint while the central baseline run is active.

## ⚠️ Highest-risk drift

### Transformers 5.15.0 and PatchTST

`PatchTSTForClassification` importing successfully proves only that the public symbol exists. The project creates PatchTST **from scratch** and uses it for classification, forecasting, and anomaly reconstruction (`src/offshore_dl/models/patchtst.py:112-167`), so initial weights, scaling, attention kernels, and output semantics all matter.

The official `PatchTSTConfig` sources for `4.40.2` and `5.15.0` retain the named defaults most relevant here: `scaling="std"`, `init_std=0.02`, `pooling_type="mean"`, `head_dropout=0.0`, `norm_type="batchnorm"`, and `use_cls_token=False`.[^1][^2] The project explicitly sets architecture sizes, `dropout`, `head_dropout`, targets, horizon, and loss, but leaves those other defaults implicit (`patchtst.py:113-129`). Therefore, there is **no evidence that these specific config defaults changed** across the major boundary.

The implementation did change. In `4.40.2`, PatchTST used a local eager-attention path and explicitly initialised `Linear`/`Conv1d` weights from `config.init_std`, zeroed biases, and initialised normalisation layers.[^3] In `5.15.0`, attention is dispatched through the Transformers attention registry and the class advertises Flash Attention, SDPA, and Flex Attention support; its `_init_weights` delegates generic module initialisation to the superclass and then handles PatchTST positional encoding separately.[^4] The output fields used by this repository—`prediction_logits` and `prediction_outputs`—remain present in the official v5 source, so interface compatibility does not imply numerical parity.

**Decision:** `PIN-DOWN-RECOMMENDED` to `transformers==4.57.3` before PatchTST claim runs. This is the newest documented 4.x line considered here, retains PatchTST's explicit family-specific linear initialisation,[^5] and satisfies the installed `chronos-forecasting==2.3.1` metadata requirement `transformers>=4.41,<6`. It is not claimed to reproduce the unknown historical version. The fresh lock must also resolve a compatible Hugging Face Hub stack, and a fixed-seed PatchTST bridge canary must compare initial parameter hashes, one-batch logits, and end metrics before promotion.

### NumPy 2.3.5 versus the 1.26 floor

NumPy 2.0 is a breaking line. Its official migration guide states that NEP 50 makes promotion dtype-based rather than value-based; mixed NumPy/Python scalar operations can retain lower precision, while some integer operations can overflow or error. It also changes `copy=False` to mean “never copy” and raise when a copy is required, changes the `__array__` protocol, and breaks the C ABI.[^6] Those mechanisms can affect preprocessing, feature extraction, metric reduction, compiled dependencies, and conversion boundaries even if no exception appears.

RNG risk needs precise wording. The project calls legacy `np.random.seed(seed)` at `utils/reproducibility.py:53-55`. NumPy documents a stricter version-to-version compatibility policy for legacy `RandomState`, while modern `Generator` stream compatibility is only guaranteed under strict same-build/environment/machine conditions; `default_rng` may change its default bit generator with warning.[^7] Thus, NumPy 2.x is not evidence of a blanket RNG-stream break, but neither is a seed alone proof of cross-build reproducibility. Dtype/control-flow changes can also change which random calls are made.

An isolated `numpy==1.26.4` down-pin is not a coherent recommendation because installed `aeon==1.5.0` requires `numpy>=2.0`. **Decision:** keep and pin `numpy==2.3.5` for one internally consistent rrv1 stack, then run an isolated bridge profile with NumPy `1.26.4` and a compatible historical aeon/sklearn set. Until preprocessing hashes and canary metrics are compared, NumPy-dependent families are `NEEDS-EMPIRICAL-CHECK`.

### scikit-learn 1.8.0 versus the 1.4 floor

The official `RandomForestClassifier` signatures in scikit-learn `1.4.2` and `1.8.0` expose the same relevant defaults: 100 estimators, Gini criterion, `max_features="sqrt"`, bootstrap enabled, and `random_state=None` by default.[^8][^9] No RandomForest-specific default change was identified in the 1.8 release notes.[^10] The project is better controlled than those defaults: production RF configurations explicitly set `random_state=42` (for example `scripts/run_production_3w_features.py:2297-2306`), and grouped CV also uses seed 42.

That reduces but does not erase the risk. The official RF documentation warns that features are randomly permuted at each split and tied impurity improvements can choose different splits; setting `random_state` makes fitting deterministic within the implementation, not demonstrably identical across versions.[^8][^9] Tree internals, dependency numerics, and tie boundaries can therefore move a small set of predictions and the headline macro-F1.

Installed `aeon==1.5.0` requires `scikit-learn>=1.6`, so a direct project-wide `1.4.2` pin would be inconsistent. **Decision:** retain exact `scikit-learn==1.8.0` for the rrv1 lock, but classify RF families as `NEEDS-EMPIRICAL-CHECK`. Settle the issue with the same 3W RF canary under coherent 1.4/NumPy-1.26 and 1.8/NumPy-2.3 profiles; compare prediction arrays, class probabilities, confusion matrices, and macro-F1 to six decimal places.

### Optuna 4.9.0 versus the 3.6 floor

Version drift in HPO can change suggested trials, pruning decisions, and therefore `best_params`, but the mechanism in this repository is more controlled than a default `create_study()`. `training/optuna_utils.py:85-99` explicitly selects `MedianPruner()` or `NopPruner()` and explicitly constructs `TPESampler(seed=42)`. Therefore, a generic change to Optuna's default sampler selection does **not** apply here.

The remaining uncertainty is real: `MedianPruner()` arguments are implicit; TPE and storage internals are versioned; and Optuna 4 removed deprecated APIs and substantially reworked/accelerated parts of TPE and study management.[^11][^12] The current docs still show `TPESampler` defaults such as 10 startup trials and 24 EI candidates, but same constructor parameters do not establish identical suggestion streams across a 3.6→4.9 transition.[^11]

**Decision:** pin `optuna==4.9.0` for every fresh rrv1 study and never resume one database across Optuna versions. This favours internal consistency for the full repaired rerun. Historical `best_params` remain provenance, not a controlled comparator. Before claiming HPO stability, replay a small fixed search under 3.6 and 4.9 and compare ordered suggestions, pruned trial IDs, objective values, and selected `best_params`.

### MLflow 3.15.1 versus the 2.14 floor

MLflow 3 has genuine breaking changes, including model-artifact storage, removed `run_uuid`, removed tags, and model/evaluation API changes.[^13] The project paths inspected here use `set_tracking_uri`, `set_experiment`, `start_run`, `log_param(s)`, `log_metric(s)`, `active_run`, and `end_run`; they do not use the removed model logging/evaluation surfaces. The authoritative scientific outputs are JSON result artifacts, not MLflow's model registry.

**Decision:** pin `mlflow==3.15.1` and classify this dependency as **lower scientific risk**. A tracking failure could damage provenance or operational observability, but there is no identified mechanism by which this version changes predictions or metrics computed before logging. The baseline's existing MLflow tests are the appropriate compatibility gate.

## 🔒 Recommended campaign constraint block

This block is ready to paste into a **candidate constraints file**. It is intentionally not a claim that this mixed recommendation has already been installed or tested: the active venv was not mutated. The lockfile task must create a fresh environment, resolve all transitives/hashes, and rerun the baseline after the current long run completes.

```text
# Python == 3.11.14 (TimesFM complete environment requires Python <3.12)

torch==2.5.1+cu124
transformers==4.57.3
numpy==2.3.5
scikit-learn==1.8.0
optuna==4.9.0
mlflow==3.15.1
lightgbm==4.7.0
scipy==1.17.1
pandas==2.3.3
mamba-ssm==2.3.1
causal-conv1d==1.6.2.post1
aeon==1.5.0
chronos-forecasting==2.3.1
timesfm==2.0.2; python_version < '3.12'
tirex-ts @ git+https://github.com/NX-AI/tirex@2226da4c9fa298ff34ad5af05369851674d622e5
statsmodels==0.14.6
pytest==9.1.1
```

One-line rationale per pin:

- `torch==2.5.1+cu124` — preserve the one intentionally bounded core dependency and measured CUDA 12.4 build
- `transformers==4.57.3` — remove the unreviewed v5 PatchTST initialisation change while satisfying Chronos's `>=4.41` requirement
- `numpy==2.3.5` — preserve the coherent aeon 1.5 stack; evaluate 1.26 only in a coordinated bridge profile
- `scikit-learn==1.8.0` — preserve aeon 1.5 compatibility; gate historical RF comparability empirically
- `optuna==4.9.0` — make every new rrv1 HPO trajectory version-explicit and forbid cross-version resume
- `mlflow==3.15.1` — freeze the measured, low-scientific-risk tracking client/server surface
- `lightgbm==4.7.0` — freeze the Ganymede tree baseline implementation
- `scipy==1.17.1` — freeze feature extraction and inferential statistics
- `pandas==2.3.3` — freeze IO, dtypes, indexing, and missingness behaviour across all datasets
- `mamba-ssm==2.3.1` — freeze the successfully imported CUDA selective-scan implementation
- `causal-conv1d==1.6.2.post1` — freeze the compiled Mamba companion rather than leaving the Docker floor open
- `aeon==1.5.0` — freeze HydraROCKET and document its enforced NumPy/sklearn compatibility floor
- `chronos-forecasting==2.3.1` — freeze the zero-shot Chronos wrapper API; model revision still needs separate provenance
- `timesfm==2.0.2` — freeze the zero-shot API and retain the Python `<3.12` environment marker
- exact TiRex commit — replace the floating Git head with the commit actually resolved by pip
- `statsmodels==0.14.6` — freeze multiple-testing correction used in reports
- `pytest==9.1.1` — bind baseline evidence to the exact test runner version

## 🚦 Model-family verdicts

These verdicts answer whether claim-grade numbers may be generated **under the current unmodified resolution now**, before a fresh lock and the listed bridge canaries exist.

| Model family | Verdict | Required gate |
| --- | --- | --- |
| PatchTST (classification, forecasting, anomaly) | `PIN-DOWN-RECOMMENDED` | Rebuild with `transformers==4.57.3`; compare parameter hashes, one-batch outputs, and fixed-seed task canaries before launch |
| Random Forest, TiRex+RF, MANTIS+RF | `NEEDS-EMPIRICAL-CHECK` | 3W paired sklearn 1.4/1.8 canary; compare exact predictions/probabilities and macro-F1 to six decimals |
| LSTM, DeepONet, TCN, ConvTimeNet, ConvTran, InceptionTime | `NEEDS-EMPIRICAL-CHECK` | Hash preprocessed arrays under the NumPy/pandas stack and run one fixed-seed canary per task family; no blanket down-pin recommended |
| FKMAD and MambaSL | `NEEDS-EMPIRICAL-CHECK` | Exact Mamba/causal-conv pins plus CUDA fixed-seed forward/gradient and 3W canaries; compare multi-seed dispersion |
| HydraROCKET | `NEEDS-EMPIRICAL-CHECK` | aeon 1.5 versus a coherent historical-era aeon profile on the same 3W split; include feature/probability hashes |
| LightGBM | `NEEDS-EMPIRICAL-CHECK` | Same Ganymede fold and parameters under the exact lock; compare prediction hashes and MAE/RMSE/MASE |
| Chronos, TimesFM, TiRex zero-shot | `NEEDS-EMPIRICAL-CHECK` | Pin package **and model-weight revision/cache digest**, then compare fixed-input forecasts against retained historical inputs |
| MLflow tracking (auxiliary, not a predictive family) | `SAFE` | Safe with respect to model numerics because only tracking APIs are used; logging/provenance tests must still pass |

**Overall go/no-go:** no predictive family is `SAFE` for claim promotion under the current drift-by-default resolution. This is not a recommendation to recreate an unknown old environment. It is a recommendation to freeze a deliberate rrv1 environment, make one targeted Transformers down-pin, and use bridge canaries to quantify the remaining cross-epoch confounding.

## 🧪 What cannot be determined without experiments

- Whether identical seeds produce identical PatchTST initial parameter tensors, logits, and trained metrics under Transformers `4.57.3` and `5.15.0`
- Whether Transformers attention dispatch selects eager, SDPA, Flash, or another backend for each rrv1 device/configuration, and whether forcing eager closes any observed delta
- Whether NumPy `1.26.4` versus `2.3.5` changes any processed-array dtype, missingness mask, feature value, split identity, serialized scalar, or downstream model metric
- Whether scikit-learn `1.4.2` versus `1.8.0` changes any RF bootstrap sample, tree structure, probability, prediction, confusion cell, or macro-F1 on the governed 3W canary
- Whether Optuna `3.6.x` versus `4.9.0` produces the same ordered suggestions, pruning points, completed-trial set, and `best_params` under the same search space and seed
- Whether `mamba-ssm==2.3.1` plus `causal-conv1d==1.6.2.post1` matches historical FKMAD/MambaSL forward, gradient, and multi-seed behaviour
- Whether Chronos, TimesFM, and TiRex remote model revisions/cached weights are byte-identical to those used historically; package versions alone cannot answer this
- The exact dependency versions used by the May/June 2026 campaigns, because no exact historical freeze was found in the inspected repository
- Whether the currently running full-suite baseline passes; this task deliberately did not start, duplicate, or inspect that run

## 📚 References

[^1]: Hugging Face. “PatchTST configuration, Transformers v4.40.2.” https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/patchtst/configuration_patchtst.py

[^2]: Hugging Face. “PatchTST configuration, Transformers v5.15.0.” https://github.com/huggingface/transformers/blob/v5.15.0/src/transformers/models/patchtst/configuration_patchtst.py

[^3]: Hugging Face. “PatchTST PyTorch implementation, Transformers v4.40.2.” https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/patchtst/modeling_patchtst.py

[^4]: Hugging Face. “PatchTST PyTorch implementation, Transformers v5.15.0.” https://github.com/huggingface/transformers/blob/v5.15.0/src/transformers/models/patchtst/modeling_patchtst.py

[^5]: Hugging Face. “PatchTST PyTorch implementation, Transformers v4.57.3.” https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/patchtst/modeling_patchtst.py

[^6]: NumPy Developers. “NumPy 2.0 migration guide.” https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html

[^7]: NumPy Developers. “Random sampling compatibility policy.” https://numpy.org/doc/2.0/reference/random/compatibility.html

[^8]: scikit-learn Developers. “RandomForestClassifier — scikit-learn 1.4.2.” https://scikit-learn.org/1.4/modules/generated/sklearn.ensemble.RandomForestClassifier.html

[^9]: scikit-learn Developers. “RandomForestClassifier — scikit-learn 1.8.0.” https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestClassifier.html

[^10]: scikit-learn Developers. “Version 1.8 release notes.” https://scikit-learn.org/stable/whats_new/v1.8.html

[^11]: Optuna Developers. “TPESampler API reference.” https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html

[^12]: Optuna Developers. “Optuna v4.0.0 release notes.” https://github.com/optuna/optuna/releases/tag/v4.0.0

[^13]: MLflow Project. “MLflow 3 Migration Guide.” https://mlflow.org/docs/latest/ml/mlflow-3/
