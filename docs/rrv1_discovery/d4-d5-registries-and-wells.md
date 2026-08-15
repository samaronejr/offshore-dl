# D-4 and D-5: Registries, Result Contracts, HPO, and Eligible Wells

This fragment compares plan facts F5, F8, and F9 with the merged source at campaign SHA `c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86`, then records the merged YAML well authorities required by D-5. The plan baselines are in `/home/samarone/Documents/final_msc_prh/.omo/plans/rrv1-post-pr8-rerun-validation-20260813.md:14`, `:17-18`, and assumptions A-5/A-6 at `:26-27`.

Fresh clean-worktree measurements used for the results-tree row were:

```text
git rev-parse HEAD
  c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86
git status --short
  <empty>
git ls-tree -d --name-only HEAD "results/"
  results/post_fix
  results/pre_fix
git ls-tree --name-only HEAD "results/README.md"
  results/README.md
git check-ignore -v results/hpo results/post_fix results/pre_fix
  <empty>
```

The repository documentation describes the intended broader results layout, including `hpo/`, but also warns that a fresh clone may omit large generated artifacts (`results/README.md:3`, `results/README.md:13-22`).

## 🔎 D-4 delta table

| Plan claim | Plan's stated value | Measured value at c006575a | MATCH / DELTA | Evidence (file:line) |
|---|---|---|---|---|
| F5 — `MODEL_REGISTRY` keys | Not enumerated in F5; F5 only summarizes active production surfaces. | Unconditional keys: `lstm`, `deeponet`, `deeponet_trunk_clf`, `tcn`, `inception_time`, `convtran`, `chronos`. Conditional keys, present only when their imports succeed: `patchtst`, `timesfm`, `tirex`, `fkmad`, `random_forest`, `mambasl`, `convtimenet`. This is the source-declared key universe; the runtime key set is dependency-sensitive. | **DELTA — plan omission** | `src/offshore_dl/run_experiment.py:58-93`; `src/offshore_dl/run_experiment.py:190-213` |
| F5 — `DATASET_REGISTRY` keys | Not enumerated in F5. | Exact keys: `3w`, `3w_multiscale`, `3w_features`, `3w_wavelet`, `ganymede`, `spe_berg`, `volve`, `inner_mongolia`, `cdf`. | **DELTA — plan omission** | `src/offshore_dl/run_experiment.py:226-294`; `src/offshore_dl/run_experiment.py:295-382` |
| F5 — standard forecasting production models | Trained `lstm, deeponet, patchtst, tcn` plus zero-shot `chronos, timesfm, tirex`. | Exact match in all four forecasting production launchers. The forecasting audit independently defines the same trained and FM sets. | **MATCH** | `scripts/run_production_ganymede.py:100-105`; `scripts/run_production_spe_berg.py:101-105`; `scripts/run_production_volve.py:102-106`; `scripts/run_production_inner_mongolia.py:101-105`; `src/offshore_dl/analysis/forecasting_audit.py:67-70` |
| F5 — standard forecasting `TREE_MODELS` | Literal `[]`; no tree model in the standard forecasting matrix. | Literal `TREE_MODELS: list[str] = []` in each of the four launchers. `ALL_MODELS` therefore contains only trained plus FM models. The complete consumption inventory is immediately below this table. | **MATCH** | `scripts/run_production_ganymede.py:102-105`; `scripts/run_production_spe_berg.py:102-105`; `scripts/run_production_volve.py:103-106`; `scripts/run_production_inner_mongolia.py:102-105` |
| F5 — CDF model families and metric semantics | Reconstruction: `lstm, deeponet, patchtst`; forecast-error: `chronos, timesfm, tirex`. | Exact model split. The FM path renames `error_*` to `forecast_error_*`, while the statistical surface keeps separate metric lists. | **MATCH** | `scripts/run_production_cdf.py:123-128`; `scripts/run_production_cdf.py:131-182`; `scripts/run_production_cdf.py:206-223`; `scripts/run_production_cdf.py:329-330`; `scripts/run_statistical_tests.py:61-66` |
| F5 — 3W feature-production model surface | `random_forest` plus variants; `fkmad`, `mambasl`, `convtimenet`, `convtran`, `inception_time`, `hydra_rocket`, DeepONet variants, and TiRex embeddings plus RF. | Selectable `ALL_MODELS` contains base `lstm`, `deeponet`, `patchtst`; feature/window variants `wavelet_rf`, `wavelet_deeponet`, `physics_rf`, `physics_deeponet`, `window360_rf`, `window1440_rf`; conditional compact models `fkmad`, `mambasl`, `convtimenet`, `convtran`; standalone `random_forest`, `hydra_rocket`; raw models `fkmad_raw`, `mambasl_raw`, `convtimenet_raw`, `convtran_raw`, `inception_time_raw`; and `multiscale_rf`, `multiscale_deeponet`. There is no compact `inception_time`; only `inception_time_raw`. TiRex embeddings+RF is a separate default-run path, but `tirex` is absent from `ALL_MODELS`, so an explicit `--models tirex` is rejected before that path. The plan also omitted compact `lstm` and `patchtst`. | **DELTA** | `scripts/run_production_3w_features.py:186-275`; `scripts/run_production_3w_features.py:277-327`; `scripts/run_production_3w_features.py:329-362`; `scripts/run_production_3w_features.py:975-998`; `scripts/run_production_3w_features.py:2215-2233`; `scripts/run_production_3w_features.py:2390-2407` |
| F8 — `resolve_results_dir()` priority | Explicit argument > `OFFSHORE_DL_RESULTS_DIR` > `results/post_fix`. | Writer resolution matches exactly. Reader resolution (`for_write=False`) adds a measured priority after explicit/env: use `results/post_fix` if it contains JSON; else `results/pre_fix` if it contains JSON; else flat `results`. | **DELTA — plan states only the write/default branch** | `src/offshore_dl/utils/results.py:17-46`; `src/offshore_dl/utils/results.py:49-54` |
| F8 — forecasting artifact name construction | `(dataset)_h(horizon)_(multi_well\|per_well)[_(well)].json`. | Constructed as `f"{dataset_name}_h{horizon}_{selection.filename_token}.json"`. The token is exactly `multi_well`, or `per_well_` plus the canonical URL-percent-encoded well identifier (`quote(..., safe='')`). The output path is `<output_root>/<model>/<filename>`. Thus the shape matches, but raw well text is not the exact contract when it contains reserved characters; e.g. `/` becomes `%2F`. | **DELTA — percent encoding omitted by plan** | `src/offshore_dl/data/forecasting_selection_identity.py:21-29`; `src/offshore_dl/data/forecasting_artifact_contract.py:141-166`; `src/offshore_dl/data/forecasting_launcher_selection.py:254-270`; `src/offshore_dl/run_experiment.py:600-615` |
| F8 — forecasting artifact name parsing | Same generic filename contract; construction and parsing code were not named. | The aggregator parses dataset, numeric horizon, mode, and optional well with `FILENAME_RE`, then loads the artifact through the governed consumer. Canonical decoding round-trips with `unquote` followed by `quote(..., safe='')`; non-canonical encodings fail. The forecasting audit owns an equivalent expected-grid filename parser. | **DELTA — parser/encoding constraints omitted by plan** | `scripts/aggregate_forecasting_results.py:107-120`; `scripts/aggregate_forecasting_results.py:124-139`; `src/offshore_dl/data/forecasting_selection_identity.py:93-100`; `src/offshore_dl/analysis/forecasting_audit.py:67-76` |
| F8 — local/merged `results/` state | Local `results/` contains only `README.md`; campaign trees are external/HPC-side. | Fresh `git ls-tree` at the campaign SHA and directory inspection show tracked `results/post_fix/`, `results/pre_fix/`, and `results/README.md`. `results/hpo/` is absent from this clean worktree and from the merged Git tree. Fresh `git check-ignore -v` reports no ignore rule for `results/hpo`, `results/post_fix`, or `results/pre_fix`; the repository ignore block has no blanket `results/` rule. The intended documentation nevertheless names `hpo/`. | **DELTA** | `results/README.md:3`; `results/README.md:13-22`; `results/README.md:27-32`; `.gitignore:36-49`; `scripts/run_optuna_hpo.py:195-196` |
| F9 — `run_optuna_hpo.py --dataset` choices | `{3w, ganymede, spe_berg, volve}`; no `inner_mongolia`. | Exact choices are `3w`, `ganymede`, `spe_berg`, `volve`; `inner_mongolia` is absent. | **MATCH** | `scripts/run_optuna_hpo.py:2497-2504` |
| F9 — campaign directory layout | `results/hpo/<dataset>/<campaign-id>/<model>.json`, `summary.json`, and `optuna/`. | Baseline campaign layout matches, but exact logic has additional forms: optional 3W `<preprocessing_profile>/`; optional forecasting `<preprocessing_profile>/<evaluation_track>/`; legacy no-campaign paths at `results/hpo/<dataset>/`; and forecasting result suffixes `<model>_<horizon>.json` for Ganymede/SPE Berg/Volve. Campaign storage ends in `optuna/`; campaign summary is `summary.json`, while no-campaign summary is `results/hpo/summary_<dataset>.json`. | **DELTA — plan layout is incomplete** | `scripts/run_optuna_hpo.py:195-196`; `src/offshore_dl/training/hpo_artifact_writer.py:63-89`; `scripts/run_optuna_hpo.py:290-344`; `scripts/run_optuna_hpo.py:2653-2674` |
| F9 — `--no-final-eval` | Documented smoke/preflight path. | Present in a mutually exclusive final-eval group; it sets `final_eval=False`, while final evaluation defaults to true. | **MATCH** | `scripts/run_optuna_hpo.py:2578-2591` |
| F9 — `--no-summary` | Present for array tasks. | Present and causes summary publication to be skipped after model processing. | **MATCH** | `scripts/run_optuna_hpo.py:2557-2561`; `scripts/run_optuna_hpo.py:3218-3225` |
| F9 — `--summary-only` | Present to merge campaign model outputs. | Present; merges existing outputs, refuses publication when any row is not `ok`, publishes `summary.json`, then exits. | **MATCH** | `scripts/run_optuna_hpo.py:2562-2566`; `scripts/run_optuna_hpo.py:2675-2700` |
| F9 — `--resume` | Present for interrupted campaigns. | Present; existing SQLite storage without `--resume` raises unless `--force` replaces it, while resume preserves and continues the study. | **MATCH** | `scripts/run_optuna_hpo.py:2573-2577`; `scripts/run_optuna_hpo.py:376-404` |
| F9 — exact `scripts/hpo_3w_models.txt` list | Expected seven-model set, stated elsewhere in plan order as `random_forest, deeponet, mambasl, lstm, fkmad, convtimenet, patchtst`. | Exact manifest order is `lstm`, `patchtst`, `deeponet`, `fkmad`, `mambasl`, `convtimenet`, `random_forest`. The seven-model set matches; the order does not. The loader preserves non-comment line order. | **DELTA — ordering** | `scripts/hpo_3w_models.txt:1-9`; `scripts/run_optuna_hpo.py:246-255`; `scripts/run_optuna_hpo.py:2595-2614` |

### TREE_MODELS consumption inventory

Each standard forecasting launcher repeats the same complete use chain: append `TREE_MODELS` into `ALL_MODELS`; classify each plan entry with membership; store `is_tree` on multi-well and per-well specs; label/count tree runs in dry-run output; recover `is_tree` during execution; and route the tree branch to a fail-fast `NotImplementedError`. Because the literal list is empty, none of those branches is reachable from the standard model matrix.

| Launcher | Literal value and every consumption site | Evidence (file:line) |
|---|---|---|
| Ganymede | Literal/`ALL_MODELS`; membership; both run-spec writes; dry-run tag; trained/tree counts; execution read; execution branch. | `scripts/run_production_ganymede.py:104-105`; `scripts/run_production_ganymede.py:510`; `scripts/run_production_ganymede.py:520`; `scripts/run_production_ganymede.py:532`; `scripts/run_production_ganymede.py:547`; `scripts/run_production_ganymede.py:556-558`; `scripts/run_production_ganymede.py:725`; `scripts/run_production_ganymede.py:878-880` |
| SPE Berg | Literal/`ALL_MODELS`; membership; both run-spec writes; dry-run tag; trained/tree counts; execution read; execution branch. | `scripts/run_production_spe_berg.py:104-105`; `scripts/run_production_spe_berg.py:513`; `scripts/run_production_spe_berg.py:523`; `scripts/run_production_spe_berg.py:535`; `scripts/run_production_spe_berg.py:550`; `scripts/run_production_spe_berg.py:559-561`; `scripts/run_production_spe_berg.py:729`; `scripts/run_production_spe_berg.py:883` |
| Volve | Literal/`ALL_MODELS`; membership; both run-spec writes; dry-run tag; trained/tree counts; execution read; execution branch. | `scripts/run_production_volve.py:105-106`; `scripts/run_production_volve.py:510`; `scripts/run_production_volve.py:521`; `scripts/run_production_volve.py:534`; `scripts/run_production_volve.py:549`; `scripts/run_production_volve.py:558-560`; `scripts/run_production_volve.py:716`; `scripts/run_production_volve.py:870` |
| Inner Mongolia | Literal/`ALL_MODELS`; membership; both run-spec writes; dry-run tag; trained/tree counts; execution read; execution branch. | `scripts/run_production_inner_mongolia.py:104-105`; `scripts/run_production_inner_mongolia.py:515`; `scripts/run_production_inner_mongolia.py:525`; `scripts/run_production_inner_mongolia.py:537`; `scripts/run_production_inner_mongolia.py:552`; `scripts/run_production_inner_mongolia.py:561-563`; `scripts/run_production_inner_mongolia.py:731`; `scripts/run_production_inner_mongolia.py:885` |

The separate 3W feature launcher uses a different, non-empty `TREE_MODELS = ["random_forest"]` and dispatches it through `_run_rf_model`; that value is not the standard forecasting `TREE_MODELS` claim (`scripts/run_production_3w_features.py:334-362`, `scripts/run_production_3w_features.py:1120-1133`).

## 🛢️ D-5 authoritative eligible wells

The authoritative key is `data.preprocessing_contract.well_policy.eligible_wells`. The parser requires that key, rejects unknown or excluded selections, and requires multi-well `selected_wells` to exactly equal `eligible_wells` in order (`src/offshore_dl/data/forecasting_well_policy.py:161-210`, `src/offshore_dl/data/forecasting_well_policy.py:231-254`). Runtime selection reads `policy.eligible_wells` directly for multi-well and validates a requested per-well identifier against it (`src/offshore_dl/data/forecasting_well_selection.py:46-83`). All four merged dataset configs declare an explicit set; no data-file-derived fallback is used.

| Dataset | Exact eligible well identifiers | Count | Config key + evidence (file:line) |
|---|---|---:|---|
| Ganymede | `49/22-Z01Z`, `49/22-Z02Z`, `49/22-Z04`, `49/22-Z05Z`, `49/22-Z06`, `49/22-Z07`, `49/22-Z08` | 7 | `data.preprocessing_contract.well_policy.eligible_wells` — `configs/data/ganymede.yaml:144-154` |
| SPE Berg | `well_1`, `well_2`, `well_3`, `well_4`, `well_5`, `well_6`, `well_7`, `well_8`, `well_9`, `well_10`, `well_11`, `well_12`, `well_13`, `well_14`, `well_15`, `well_16`, `well_17`, `well_18`, `well_19`, `well_20`, `well_21`, `well_22`, `well_23`, `well_24`, `well_25`, `well_26`, `well_27`, `well_28`, `well_29`, `well_30`, `well_31`, `well_32`, `well_33`, `well_34`, `well_35`, `well_36`, `well_37`, `well_38`, `well_39`, `well_40`, `well_41`, `well_42`, `well_43`, `well_44`, `well_45`, `well_46`, `well_47`, `well_48`, `well_49`, `well_50`, `well_51`, `well_52`, `well_53` | 53 | `data.preprocessing_contract.well_policy.eligible_wells` — `configs/data/spe_berg.yaml:124-182` |
| Volve | `NO_15_9-F-1_C`, `NO_15_9-F-5_AH`, `NO_15_9-F-11_H`, `NO_15_9-F-12_H`, `NO_15_9-F-14_H`, `NO_15_9-F-15_D` | 6 | `data.preprocessing_contract.well_policy.eligible_wells` — `configs/data/volve.yaml:122-133` |
| Inner Mongolia | `54-16X`, `54-21X`, `54-22X`, `55-15`, `55-16X`, `55-21`, `55-22`, `56-21`, `56-23`, `57-14X`, `57-15X`, `57-21X`, `57-22X`, `57-23X`, `58-18X`, `58-24X`, `58-25`, `59-18X`, `59-19X`, `59-20`, `59-24X`, `59-31X`, `59-32X`, `60-28X`, `60-29X`, `60-30X`, `60-31`, `60-32`, `60-34H` | 29 | `data.preprocessing_contract.well_policy.eligible_wells` — `configs/data/inner_mongolia.yaml:113-147` |

### Verbatim YAML authority blocks

Ganymede (`configs/data/ganymede.yaml:144-163`):

```yaml
    well_policy:
      allowed_modes: ["multi_well", "per_well"]
      mode: "multi_well"
      eligible_wells:
        - "49/22-Z01Z"
        - "49/22-Z02Z"
        - "49/22-Z04"
        - "49/22-Z05Z"
        - "49/22-Z06"
        - "49/22-Z07"
        - "49/22-Z08"
      selected_wells:
        - "49/22-Z01Z"
        - "49/22-Z02Z"
        - "49/22-Z04"
        - "49/22-Z05Z"
        - "49/22-Z06"
        - "49/22-Z07"
        - "49/22-Z08"
      excluded_wells: []
```

SPE Berg (`configs/data/spe_berg.yaml:124-182`):

```yaml
    well_policy:
      allowed_modes: ["multi_well", "per_well"]
      mode: "multi_well"
      eligible_wells: &spe_berg_wells
        - "well_1"
        - "well_2"
        - "well_3"
        - "well_4"
        - "well_5"
        - "well_6"
        - "well_7"
        - "well_8"
        - "well_9"
        - "well_10"
        - "well_11"
        - "well_12"
        - "well_13"
        - "well_14"
        - "well_15"
        - "well_16"
        - "well_17"
        - "well_18"
        - "well_19"
        - "well_20"
        - "well_21"
        - "well_22"
        - "well_23"
        - "well_24"
        - "well_25"
        - "well_26"
        - "well_27"
        - "well_28"
        - "well_29"
        - "well_30"
        - "well_31"
        - "well_32"
        - "well_33"
        - "well_34"
        - "well_35"
        - "well_36"
        - "well_37"
        - "well_38"
        - "well_39"
        - "well_40"
        - "well_41"
        - "well_42"
        - "well_43"
        - "well_44"
        - "well_45"
        - "well_46"
        - "well_47"
        - "well_48"
        - "well_49"
        - "well_50"
        - "well_51"
        - "well_52"
        - "well_53"
      selected_wells: *spe_berg_wells
      excluded_wells: []
```

Volve (`configs/data/volve.yaml:122-133`):

```yaml
    well_policy:
      allowed_modes: ["multi_well", "per_well"]
      mode: "multi_well"
      eligible_wells: &volve_wells
        - "NO_15_9-F-1_C"
        - "NO_15_9-F-5_AH"
        - "NO_15_9-F-11_H"
        - "NO_15_9-F-12_H"
        - "NO_15_9-F-14_H"
        - "NO_15_9-F-15_D"
      selected_wells: *volve_wells
      excluded_wells: ["NO_15_9-F-4_AH"]
```

Inner Mongolia (`configs/data/inner_mongolia.yaml:113-147`):

```yaml
    well_policy:
      allowed_modes: ["multi_well", "per_well"]
      mode: "multi_well"
      eligible_wells: &inner_mongolia_wells
        - "54-16X"
        - "54-21X"
        - "54-22X"
        - "55-15"
        - "55-16X"
        - "55-21"
        - "55-22"
        - "56-21"
        - "56-23"
        - "57-14X"
        - "57-15X"
        - "57-21X"
        - "57-22X"
        - "57-23X"
        - "58-18X"
        - "58-24X"
        - "58-25"
        - "59-18X"
        - "59-19X"
        - "59-20"
        - "59-24X"
        - "59-31X"
        - "59-32X"
        - "60-28X"
        - "60-29X"
        - "60-30X"
        - "60-31"
        - "60-32"
        - "60-34H"
      selected_wells: *inner_mongolia_wells
      excluded_wells: ["56-14X"]
```

### Historical sparse-h90 identifier cross-check

These checks establish only whether the historical hypothesis identifiers occur in the authoritative eligible set. They do not establish horizon feasibility. In every case, the identifiers are eligible and are not listed in `excluded_wells`; any h90 exclusion must therefore be re-derived from coverage/window feasibility rather than hard-coded as dataset-level ineligibility.

| Dataset | Historical hypothesis identifiers | Cross-check | Evidence (file:line) |
|---|---|---|---|
| Inner Mongolia | `57-14X`, `57-15X` | **MATCH — both identifiers are present in `eligible_wells`; neither is the configured exclusion (`56-14X`).** | `configs/data/inner_mongolia.yaml:116-127`; `configs/data/inner_mongolia.yaml:146-147` |
| SPE Berg | `well_11`, `well_2` | **MATCH — both identifiers are present in `eligible_wells`; `excluded_wells` is empty.** | `configs/data/spe_berg.yaml:127-139`; `configs/data/spe_berg.yaml:181-182` |
| Volve | `NO_15_9-F-5_AH` | **MATCH — the identifier is present in `eligible_wells`; the configured exclusion is `NO_15_9-F-4_AH`.** | `configs/data/volve.yaml:125-133` |

## ❓ Open questions / could not determine

1. The exact runtime `MODEL_REGISTRY` key set cannot be fixed from source alone because seven additions are guarded by optional-import success. The unconditional and conditional source-declared keys are fully enumerated above (`src/offshore_dl/run_experiment.py:65-93`, `src/offshore_dl/run_experiment.py:190-213`).
2. A prior notepad says this clean worktree contained `results/hpo/`, `results/post_fix/`, and `results/pre_fix/` as untracked/ignored trees (`/home/samarone/Documents/final_msc_prh/.omo/notepads/rrv1-post-pr8-rerun-validation-20260813/learnings.md:13`). Fresh measurement now finds only tracked `post_fix/`, tracked `pre_fix/`, and `README.md`; `hpo/` is absent and none of the three paths matches an ignore rule. The time and cause of that checkout-state drift were not determined because they are outside D-4/D-5 and do not change the merged source contracts (`results/README.md:3`, `results/README.md:13-22`).
