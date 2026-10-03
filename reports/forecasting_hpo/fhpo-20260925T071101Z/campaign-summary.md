# Combined closure summary: tuned deep learning + zero-shot foundation models

- written_utc: 2026-10-03T09:38:50.676Z
- hpo_campaign: `fhpo-20260925T071101Z` (source pin `3b6854032bfba763a2de7f69b56f93313ab6961f`)
- zero_shot_campaign: `fzs-20260924T043001Z` (evaluator pin `9d4084a5a651251de2a927da8e07b9af61d9b5bc`)
- classification: **CLOSED** (scoped), stop_reason: `null`
- HPO cells: 8 declared, 3 accepted with artifact, 1 observed expected refusal, 4 declared excluded as infeasible
- zero-shot evaluations: 64; persistence anchors: 8 (deduplicated by dataset, horizon and test-window identity)

`CLOSED` here means **scoped** closure: every unit of in-scope work is accounted for. It does not mean all eight cells produced artifacts, and nothing in this bundle claims that every declared cell was accepted.

## What to read, and how to check it

| file | what it holds |
| --- | --- |
| `matrix.csv` | every published result row: 3 tuned DL, 64 zero-shot, 8 persistence anchors, with explicit `result_kind`, `score_scale_primary`, context, inputs, horizon, `n_test`, artifact sha256 and source pin |
| `cell-outcomes.csv` | all 8 HPO cell outcomes, the generator's own outcome section verbatim plus scope-provenance columns |
| `classification.json` | the generator's scoped classification, unchanged, plus additive `hpo_result_entries`, `zero_shot_entries`, `persistence_anchors` and `merge` blocks |
| `generated/campaign-summary.md` | the generator's own mechanical summary, unmodified |
| `generated/matrix.csv` | the generator's NATIVE HPO matrix, unmodified. Its `test_*` columns are **native log units** and its `elapsed_hours` column is allocation **walltime**, not GPU-hours |
| `generated/classification-base.json` | pre-merge snapshot of the classification, so the additive merge is diffable |
| `merge-qa/merge-qa-report.json` | machine-checkable verification of every count, identity, metric, hash and budget figure in this bundle |
| `MANIFEST.sha256` | written last, over every other file in the bundle |

```sh
cd <bundle> && sha256sum -c MANIFEST.sha256        # seal
cd <bundle> && python3 merge-qa/merge_qa.py --bundle . --out /tmp/forecasting-merge-qa.json   # re-run without changing the seal
```

## Primary comparison: Volve, horizon 7, physical Sm3/day

Identical evaluation windows for every row: 1753 forecast origins, test-sample identity `281fe0131b981fc0`, 12271 forecast points, MASE denominator `grouped_train` with naive MAE 137.760282 Sm3/day in every row. Foundation models are shown at their pre-registered primary setting: 90-day context, univariate target history.

| kind | model | context | inputs | MAE | RMSE | MASE | R2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zero-shot FM | chronos2 | 90 | univariate | 28.431898 | 79.088163 | 0.505068 | 0.878997 |
| baseline | persistence_naive_1 | 1 | last_observed_value | 29.751369 | 82.876469 | 0.513906 | 0.867127 |
| zero-shot FM | tirex | 90 | univariate | 28.849877 | 78.415813 | 0.517852 | 0.881045 |
| zero-shot FM | timesfm25 | 90 | univariate | 28.688836 | 77.660370 | 0.528284 | 0.883326 |
| tuned DL (HPO) | tcn | 90 | multivariate_features | 193.201409 | 256.957835 | 2.264673 | -0.277316 |
| tuned DL (HPO) | patchtst | 90 | multivariate_features | 242.645957 | 383.295566 | 3.342955 | -1.842119 |
| tuned DL (HPO) | deeponet | 90 | multivariate_features | 8433.916783 | 85740.067086 | 51.393029 | -142212.993536 |

Read this table carefully. Of the three primary foundation models, 1 improves on the persistence anchor (chronos2 0.505068 against 0.513906) and 2 do not (tirex 0.517852, timesfm25 0.528284). There is no blanket foundation-model win at the primary setting, and no blanket foundation-model-versus-deep-learning reversal: the ordering depends on the model, the context length and the metric scale.

All three tuned deep-learning models score worse than persistence on physical MASE. Within them, physical MASE ranks tcn, patchtst, deeponet, while log MASE ranks deeponet, tcn, patchtst. The two scales rank the same three models differently, which is why both tables are published.

## Secondary comparison: the same windows in native log units

The tuning objective was log-space MAE, so this is the scale the deep-learning search actually optimized. It is secondary for reporting because the pinned Volve parquets store oil volume as `log(raw + 1e-8)`, which puts shutdown days at -18.42: a model predicting a small positive rate on a zero-production day is off by about 17 log units at that point, while persistence repeats -18.42 exactly. This transform amplifies errors near zero; this analysis does not quantify how much of the aggregate log-scale gap comes from shutdown days.

| kind | model | context | inputs | MAE (log) | RMSE (log) | MASE (log) | R2 (log) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zero-shot FM | chronos2 | 90 | univariate | 3.178402 | 7.845259 | 5.167365 | 0.206762 |
| baseline | persistence_naive_1 | 1 | last_observed_value | 1.129878 | 4.951319 | 1.430607 | 0.684041 |
| zero-shot FM | tirex | 90 | univariate | 2.043348 | 6.280905 | 3.637503 | 0.491567 |
| zero-shot FM | timesfm25 | 90 | univariate | 2.381228 | 6.806212 | 4.718972 | 0.402964 |
| tuned DL (HPO) | tcn | 90 | multivariate_features | 4.117660 | 6.694162 | 6.471838 | 0.422461 |
| tuned DL (HPO) | patchtst | 90 | multivariate_features | 4.661600 | 6.433319 | 7.019900 | 0.466592 |
| tuned DL (HPO) | deeponet | 90 | multivariate_features | 2.872111 | 5.066027 | 4.374957 | 0.669231 |

Log-space naive MAE denominator: 0.814013 in every row. Row order is held at the physical-MASE order of the table above, not re-sorted by log MASE, so the two tables can be read side by side.

## What the comparison does and does not control for

The windows, origins, target column and MASE denominators are identical across every row, verified bit-for-bit. Almost nothing else is.

- **Information set.** The tuned deep-learning models receive the dataset's multivariate feature tensor under preprocessing profile `A1_missing_robust`. The primary foundation-model configuration receives univariate target history only. The Chronos-2 past-covariate variant, reported as supplementary, is the closest multivariate foundation-model comparison; no future covariates are used anywhere, because supplying them would leak.
- **Pretraining.** Chronos-2, TimesFM 2.5 and TiRex arrive pretrained on large external corpora and were not trained or fine-tuned here. The deep-learning models were trained from scratch on this dataset only.
- **Tuning budget.** The deep-learning models received 15 attempted Optuna trials each over a 3-fold inner CV at 50 epochs. The foundation models received zero tuning: one forward pass per window at a fixed 0.5 quantile.
- **Compute.** This campaign cost 724.743333 allocated GPU-hours across all four declared Volve cells, which is the three tuned cells plus the deterministic refusal cell's 0.001389 hours. The entire 64-cell zero-shot matrix cost 2.526667 GPU-hours.

Any claim that one family is better than the other has to carry these differences with it. This bundle reports observed scores on identical windows and nothing beyond them: no significance test, no confidence interval, no uncertainty quantification and no convergence claim is made or implied.

## Tuned deep-learning models: selected settings and tuning dispersion

`best_value` and the cross-validation aggregates are in **native log units**, the tuning objective's scale. The dispersion is a fold-score population standard deviation (ddof 0) over 3 folds. It is not a standard error and not a confidence interval.

| model | best trial | best value (log CV MAE) | CV MAE mean +/- std (log) | CV MASE mean +/- std (log) | CV R2 mean (log) | attempted | complete | pruned | failed | distinct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deeponet | 14 | 3.278063 | 3.278063 +/- 0.563421 | 4.200688 +/- 0.562164 | 0.435697 | 15 | 10 | 3 | 2 | 15 |
| tcn | 4 | 3.762191 | 3.762191 +/- 1.151602 | 4.847609 +/- 0.977651 | 0.384766 | 15 | 8 | 6 | 1 | 15 |
| patchtst | 8 | 4.205585 | 4.205585 +/- 0.620033 | 6.123877 +/- 0.706722 | 0.352192 | 15 | 9 | 5 | 1 | 15 |

Selected hyperparameters, copied from each canonical artifact's `hpo.best_params`:

- **deeponet** (`results/cell-01/final/deeponet_h7.json`, sha256 `d9067dc880b20a8d`, search space sha256 `52aed5595908eaa6`): `{"batch_size": 16, "dropout": 0.2985473995164678, "lr": 0.004849198485370003, "rank": 64, "scheduler": "cosine"}`
- **tcn** (`results/cell-02/final/tcn_h7.json`, sha256 `248bbe60d3f47f25`, search space sha256 `5fd954c64e202797`): `{"dropout": 0.248390241543412, "kernel_size": 5, "lr": 0.006690284401705902, "n_channels": 64, "n_layers": 7}`
- **patchtst** (`results/cell-03/final/patchtst_h7.json`, sha256 `be43e93912005341`, search space sha256 `9a8d4e451023409b`): `{"d_model": 128, "dropout": 0.2401341720022211, "lr": 0.0002986216150395664, "n_heads": 16, "n_layers": 4}`

These parameters are evidence, not a promotion: `promotion_allowed` is false in `campaign.json` and nothing was written back into the project's model configs.

## Supplementary: all 64 zero-shot evaluations

Three models times two datasets times four horizons times two context lengths gives 48 univariate cells, plus 16 Chronos-2 past-covariate cells. Volve is reported in physical Sm3/day with log units secondary; Ganymede is physical MMSCF/day only, because the Ganymede target is stored physical. Every row's `persist_MASE` column is the deduplicated anchor for that dataset and horizon.

| model | dataset | h | ctx | inputs | n_test | MAE | RMSE | MASE | R2 | persist MASE | MASE (log) | artifact sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chronos2 | ganymede | 7 | 90 | past_covariates | 9739 | 0.292854 | 1.114001 | 0.329309 | 0.492025 | 0.308252 | n/a | `48248f1838c58c9a` |
| chronos2 | ganymede | 7 | 90 | univariate | 9739 | 0.289118 | 1.106754 | 0.322713 | 0.498612 | 0.308252 | n/a | `fc3fffc92a2b1cb9` |
| timesfm25 | ganymede | 7 | 90 | univariate | 9739 | 0.276980 | 1.042602 | 0.310396 | 0.555053 | 0.308252 | n/a | `ed4d096f69ae06c9` |
| tirex | ganymede | 7 | 90 | univariate | 9739 | 0.272599 | 1.074021 | 0.300809 | 0.527832 | 0.308252 | n/a | `2a9d30db6705fb02` |
| chronos2 | ganymede | 7 | 512 | past_covariates | 9739 | 0.275601 | 1.074023 | 0.307408 | 0.527831 | 0.308252 | n/a | `971f0906000150d7` |
| chronos2 | ganymede | 7 | 512 | univariate | 9739 | 0.276078 | 1.074302 | 0.308722 | 0.527585 | 0.308252 | n/a | `9451fa6f45ed6370` |
| timesfm25 | ganymede | 7 | 512 | univariate | 9739 | 0.276127 | 1.040235 | 0.304657 | 0.557071 | 0.308252 | n/a | `b70fb0e3590a96d1` |
| tirex | ganymede | 7 | 512 | univariate | 9739 | 0.271675 | 1.076913 | 0.300416 | 0.525286 | 0.308252 | n/a | `3b702dcd3760548e` |
| chronos2 | ganymede | 14 | 90 | past_covariates | 9732 | 0.356875 | 1.256909 | 0.395866 | 0.352177 | 0.394971 | n/a | `3d7cedc9e7a4a629` |
| chronos2 | ganymede | 14 | 90 | univariate | 9732 | 0.355171 | 1.255136 | 0.391339 | 0.354003 | 0.394971 | n/a | `71dea1745dc7e84b` |
| timesfm25 | ganymede | 14 | 90 | univariate | 9732 | 0.341980 | 1.182379 | 0.380953 | 0.426727 | 0.394971 | n/a | `79259c4bccd14606` |
| tirex | ganymede | 14 | 90 | univariate | 9732 | 0.342738 | 1.223225 | 0.373944 | 0.386434 | 0.394971 | n/a | `431100d4028d15d5` |
| chronos2 | ganymede | 14 | 512 | past_covariates | 9732 | 0.343450 | 1.211556 | 0.380212 | 0.398084 | 0.394971 | n/a | `2c0a38a9073212aa` |
| chronos2 | ganymede | 14 | 512 | univariate | 9732 | 0.345683 | 1.213008 | 0.381525 | 0.396641 | 0.394971 | n/a | `3cde3f902a3b04bd` |
| timesfm25 | ganymede | 14 | 512 | univariate | 9732 | 0.342971 | 1.177190 | 0.380168 | 0.431747 | 0.394971 | n/a | `76b4e2c77875eea5` |
| tirex | ganymede | 14 | 512 | univariate | 9732 | 0.346874 | 1.230557 | 0.382404 | 0.379057 | 0.394971 | n/a | `ecf5ed96164f5b35` |
| chronos2 | ganymede | 30 | 90 | past_covariates | 9706 | 0.410857 | 1.375946 | 0.445849 | 0.221184 | 0.477988 | n/a | `cb3776625344c51a` |
| chronos2 | ganymede | 30 | 90 | univariate | 9706 | 0.413517 | 1.379875 | 0.445235 | 0.216729 | 0.477988 | n/a | `7b9139615932eeaf` |
| timesfm25 | ganymede | 30 | 90 | univariate | 9706 | 0.400715 | 1.302680 | 0.438695 | 0.301916 | 0.477988 | n/a | `4e64cec52cb94cc6` |
| tirex | ganymede | 30 | 90 | univariate | 9706 | 0.397413 | 1.318466 | 0.432141 | 0.284894 | 0.477988 | n/a | `3fad148b17ea0374` |
| chronos2 | ganymede | 30 | 512 | past_covariates | 9706 | 0.404024 | 1.326213 | 0.441917 | 0.276466 | 0.477988 | n/a | `bf8c534e4ed6a2c9` |
| chronos2 | ganymede | 30 | 512 | univariate | 9706 | 0.409804 | 1.332609 | 0.444445 | 0.269471 | 0.477988 | n/a | `fd44784b59d2a389` |
| timesfm25 | ganymede | 30 | 512 | univariate | 9706 | 0.400629 | 1.292484 | 0.442429 | 0.312801 | 0.477988 | n/a | `1ec7b8616c9d2e7b` |
| tirex | ganymede | 30 | 512 | univariate | 9706 | 0.416709 | 1.363403 | 0.456778 | 0.235319 | 0.477988 | n/a | `d3d8805c8ed66370` |
| chronos2 | ganymede | 90 | 90 | past_covariates | 9622 | 0.446918 | 1.439174 | 0.489477 | 0.142445 | 0.549447 | n/a | `40fa30b6084067c7` |
| chronos2 | ganymede | 90 | 90 | univariate | 9622 | 0.450574 | 1.448279 | 0.494236 | 0.131560 | 0.549447 | n/a | `772c8a9bd0b3f654` |
| timesfm25 | ganymede | 90 | 90 | univariate | 9622 | 0.447968 | 1.390802 | 0.502673 | 0.199122 | 0.549447 | n/a | `7d23f7c2af4f316e` |
| tirex | ganymede | 90 | 90 | univariate | 9622 | 0.435132 | 1.376501 | 0.474173 | 0.215508 | 0.549447 | n/a | `94c20f525fc6df46` |
| chronos2 | ganymede | 90 | 512 | past_covariates | 9622 | 0.442252 | 1.380239 | 0.485453 | 0.211242 | 0.549447 | n/a | `1492adc4e1d11a56` |
| chronos2 | ganymede | 90 | 512 | univariate | 9622 | 0.446747 | 1.373543 | 0.490021 | 0.218876 | 0.549447 | n/a | `f14d46b859d25e4a` |
| timesfm25 | ganymede | 90 | 512 | univariate | 9622 | 0.444016 | 1.372713 | 0.489587 | 0.219819 | 0.549447 | n/a | `08d2a9d751a4c04e` |
| tirex | ganymede | 90 | 512 | univariate | 9622 | 0.466912 | 1.451972 | 0.515851 | 0.127125 | 0.549447 | n/a | `6b874b3220bce5b0` |
| chronos2 | volve | 7 | 90 | past_covariates | 1753 | 28.966328 | 80.080615 | 0.524413 | 0.875941 | 0.513906 | 3.691606 | `72a1089d4cfba058` |
| chronos2 | volve | 7 | 90 | univariate | 1753 | 28.431898 | 79.088163 | 0.505068 | 0.878997 | 0.513906 | 5.167365 | `08b89e300f6dee43` |
| timesfm25 | volve | 7 | 90 | univariate | 1753 | 28.688836 | 77.660370 | 0.528284 | 0.883326 | 0.513906 | 4.718972 | `fbffee5bcccc87ea` |
| tirex | volve | 7 | 90 | univariate | 1753 | 28.849877 | 78.415813 | 0.517852 | 0.881045 | 0.513906 | 3.637503 | `8e87fed8310371c8` |
| chronos2 | volve | 7 | 512 | past_covariates | 1753 | 27.683001 | 73.529243 | 0.491617 | 0.895409 | 0.513906 | 3.233761 | `80003e7bef58695a` |
| chronos2 | volve | 7 | 512 | univariate | 1753 | 26.762385 | 70.655636 | 0.478879 | 0.903424 | 0.513906 | 4.485695 | `5acec91215091cad` |
| timesfm25 | volve | 7 | 512 | univariate | 1753 | 26.901396 | 73.086582 | 0.464350 | 0.896664 | 0.513906 | 3.215317 | `0f127dc9f5a21628` |
| tirex | volve | 7 | 512 | univariate | 1753 | 27.024573 | 76.316482 | 0.470448 | 0.887329 | 0.513906 | 4.899016 | `6e16149eda2ac601` |
| chronos2 | volve | 14 | 90 | past_covariates | 1746 | 39.001221 | 91.471102 | 0.764997 | 0.839183 | 0.807536 | 4.752655 | `4b4846eb9ab77490` |
| chronos2 | volve | 14 | 90 | univariate | 1746 | 37.992342 | 90.421216 | 0.720740 | 0.842853 | 0.807536 | 5.263367 | `12dc0aa7fb97ebc6` |
| timesfm25 | volve | 14 | 90 | univariate | 1746 | 40.393249 | 91.388099 | 0.807077 | 0.839474 | 0.807536 | 4.885180 | `1414e3888a192d41` |
| tirex | volve | 14 | 90 | univariate | 1746 | 40.292579 | 91.034524 | 0.788016 | 0.840714 | 0.807536 | 4.624397 | `ce483fa90c97beaa` |
| chronos2 | volve | 14 | 512 | past_covariates | 1746 | 35.532203 | 82.619848 | 0.686596 | 0.868800 | 0.807536 | 3.887912 | `0be2d142fa71c510` |
| chronos2 | volve | 14 | 512 | univariate | 1746 | 35.109382 | 80.255958 | 0.688955 | 0.876200 | 0.807536 | 4.677055 | `a6b039afb049efe6` |
| timesfm25 | volve | 14 | 512 | univariate | 1746 | 35.600539 | 82.626601 | 0.653673 | 0.868779 | 0.807536 | 4.349128 | `8df3ae64769b2b41` |
| tirex | volve | 14 | 512 | univariate | 1746 | 35.835801 | 84.895782 | 0.677515 | 0.861472 | 0.807536 | 4.914102 | `5f8692176dfec6af` |
| chronos2 | volve | 30 | 90 | past_covariates | 1728 | 55.470980 | 119.692069 | 1.010458 | 0.728750 | 1.166075 | 5.796709 | `211171825312141c` |
| chronos2 | volve | 30 | 90 | univariate | 1728 | 55.297810 | 122.214333 | 0.965922 | 0.717198 | 1.166075 | 5.951397 | `5d6b4ad433d4a189` |
| timesfm25 | volve | 30 | 90 | univariate | 1728 | 56.430129 | 118.989944 | 1.072096 | 0.731923 | 1.166075 | 5.743312 | `3391bcb879b0b4de` |
| tirex | volve | 30 | 90 | univariate | 1728 | 56.904707 | 118.469346 | 1.060526 | 0.734264 | 1.166075 | 5.618950 | `591aed9bda9673f1` |
| chronos2 | volve | 30 | 512 | past_covariates | 1728 | 49.396216 | 107.347718 | 0.921493 | 0.781815 | 1.166075 | 5.516728 | `0c95f76a8d4b85a2` |
| chronos2 | volve | 30 | 512 | univariate | 1728 | 49.717878 | 106.008729 | 0.948779 | 0.787224 | 1.166075 | 5.752123 | `0b77a1bea91f8b1c` |
| timesfm25 | volve | 30 | 512 | univariate | 1728 | 51.001440 | 110.452031 | 0.907243 | 0.769014 | 1.166075 | 5.426079 | `4ff93c1faf660baf` |
| tirex | volve | 30 | 512 | univariate | 1728 | 50.713792 | 109.716774 | 0.937280 | 0.772079 | 1.166075 | 5.677556 | `e0dae4e08a01a1ac` |
| chronos2 | volve | 90 | 90 | past_covariates | 1659 | 93.318546 | 171.435601 | 1.397000 | 0.485373 | 1.520585 | 3.461279 | `84a07fc8e48e9a49` |
| chronos2 | volve | 90 | 90 | univariate | 1659 | 90.705311 | 172.440692 | 1.405623 | 0.479321 | 1.520585 | 3.696132 | `9a32f765044246b6` |
| timesfm25 | volve | 90 | 90 | univariate | 1659 | 89.290781 | 161.662608 | 1.389039 | 0.542375 | 1.520585 | 3.365010 | `33fb87f4b29b6418` |
| tirex | volve | 90 | 90 | univariate | 1659 | 90.663167 | 163.784282 | 1.423411 | 0.530285 | 1.520585 | 3.441863 | `1f18df408164d68f` |
| chronos2 | volve | 90 | 512 | past_covariates | 1659 | 78.576041 | 153.211853 | 1.232845 | 0.588969 | 1.520585 | 3.271511 | `1503a5a857638cb4` |
| chronos2 | volve | 90 | 512 | univariate | 1659 | 80.249959 | 151.185617 | 1.227293 | 0.599769 | 1.520585 | 3.312099 | `bb240c5bfa9f0c8f` |
| timesfm25 | volve | 90 | 512 | univariate | 1659 | 86.615559 | 158.367598 | 1.229882 | 0.560840 | 1.520585 | 3.255377 | `377731d372650ddb` |
| tirex | volve | 90 | 512 | univariate | 1659 | 88.568599 | 163.927255 | 1.301326 | 0.529464 | 1.520585 | 3.345107 | `79f032c5b5223e85` |

### Persistence anchors

| dataset | horizon | n_test | identity | MASE (physical) | MASE (log) | shared by |
| --- | --- | --- | --- | --- | --- | --- |
| ganymede | h7 | 9739 | `348cd4b4ce12d27d` | 0.308252 | n/a | 8 cells |
| ganymede | h14 | 9732 | `ead27e0df33ab2db` | 0.394971 | n/a | 8 cells |
| ganymede | h30 | 9706 | `bc115e251734cf43` | 0.477988 | n/a | 8 cells |
| ganymede | h90 | 9622 | `7a24ee7df67730c9` | 0.549447 | n/a | 8 cells |
| volve | h7 | 1753 | `281fe0131b981fc0` | 0.513906 | 1.430607 | 8 cells |
| volve | h14 | 1746 | `c0a9c7ddf9aa0ece` | 0.807536 | 2.658152 | 8 cells |
| volve | h30 | 1728 | `3ff8e289c80afad6` | 1.166075 | 5.241971 | 8 cells |
| volve | h90 | 1659 | `c305d0ddc4b95b7e` | 1.520585 | 4.349962 | 8 cells |

### Context-length sensitivity, Volve h7

The pre-registered primary context is 90 days, matching the deep-learning `input_window`. A 512-day causal-history variant was run as a sensitivity check. All four 512-day Volve h7 variants improve on the persistence anchor, spanning physical MASE 0.464350 to 0.491617, whereas at 90 days only Chronos-2 univariate does. The 512-day result is a sensitivity finding and is **not** the pre-registered primary comparison; it is never substituted for the 90-day row above.

| context | model | inputs | MASE (physical) | beats persistence (0.513906) |
| --- | --- | --- | --- | --- |
| 90 | chronos2 | past_covariates | 0.524413 | no |
| 90 | chronos2 | univariate | 0.505068 | yes |
| 90 | timesfm25 | univariate | 0.528284 | no |
| 90 | tirex | univariate | 0.517852 | no |
| 512 | chronos2 | past_covariates | 0.491617 | yes |
| 512 | chronos2 | univariate | 0.478879 | yes |
| 512 | timesfm25 | univariate | 0.464350 | yes |
| 512 | tirex | univariate | 0.470448 | yes |

### Chronos-2 past-covariate variant

16 of the 64 cells feed Chronos-2 past-only covariates alongside the target history. The covariate sets differ by dataset: 11 Volve columns (`ON_STREAM_HRS`, `AVG_DOWNHOLE_PRESSURE`, `AVG_DOWNHOLE_TEMPERATURE`, `AVG_DP_TUBING`, `AVG_ANNULUS_PRESS`, `AVG_CHOKE_SIZE_P`, `AVG_WHP_P`, `AVG_WHT_P`, `DP_CHOKE_SIZE`, `BORE_GAS_VOL`, `BORE_WAT_VOL`) and 7 Ganymede columns (`BHP_BARG`, `BHT_DEGC`, `CHOKE`, `HRS_ON`, `WHP_BARG`, `WHT_DEGC`, `GAS_INJ_SM3`), each taken as stored and never including a value at or after the forecast origin. TimesFM's XReg path needs future covariate values, which would leak, and TiRex has no covariate mode, so neither has a covariate variant. At the primary Volve h7 90-day setting the covariate variant scores physical MASE 0.524413, worse than its univariate sibling 0.505068 and worse than the anchor 0.513906.

## HPO cell outcomes: all eight declared cells

Full machine-readable detail is in **[`cell-outcomes.csv`](cell-outcomes.csv)**, and the generator's own unmodified outcome section is the second half of **[`generated/matrix.csv`](generated/matrix.csv)**.

| index | cell_id | model | dataset | status | terminal | declared scope | scope consistent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 00 | `fhpo-v1/A1_missing_robust/S4/lstm` | lstm | volve | expected_refusal | true | expected_refusal | consistent |
| 01 | `fhpo-v1/A1_missing_robust/S4/deeponet` | deeponet | volve | accepted_with_artifact | true | none | n/a |
| 02 | `fhpo-v1/A1_missing_robust/S4/tcn` | tcn | volve | accepted_with_artifact | true | none | n/a |
| 03 | `fhpo-v1/A1_missing_robust/S4/patchtst` | patchtst | volve | accepted_with_artifact | true | none | n/a |
| 04 | `fhpo-v1/A1_missing_robust/S1/lstm` | lstm | ganymede | excluded_infeasible | true | excluded_infeasible | consistent |
| 05 | `fhpo-v1/A1_missing_robust/S1/deeponet` | deeponet | ganymede | excluded_infeasible | true | excluded_infeasible | consistent |
| 06 | `fhpo-v1/A1_missing_robust/S1/tcn` | tcn | ganymede | excluded_infeasible | true | excluded_infeasible | consistent |
| 07 | `fhpo-v1/A1_missing_robust/S1/patchtst` | patchtst | ganymede | excluded_infeasible | true | excluded_infeasible | consistent |

The Volve LSTM cell is an **observed refusal**, not a silent omission: its receipt carries `disposition=chunk_exhausted` with `plan_reason=NO_TRIAL_FITS`, which is what the declared expected refusal predicted. The four Ganymede cells were **declared excluded** before submission as structurally infeasible at this allocation (defect D8: no intra-trial checkpointing, right-censored per-trial lower bounds of roughly 68,600 to 70,000 seconds against about 70,980 seconds of usable chunk time, and a dedicated finalize needing more than the chunk provides). Neither is counted as a failure and neither is dropped.

## How this campaign actually ran

### Trial budget: 15 attempted, not 30

The owner reduced the per-model trial target from 30 to 15 attempted trials on 2026-09-25 under a time constraint. Folds (3), epochs (50) and the search spaces were unchanged. This matters for comparability: the fsd2 screening reference lineage was produced at a 30-trial budget, so the tuning effort behind these three models is half that reference's, and any side-by-side reading of the two must carry that caveat.

`attempted` means `n_trials_total`, which counts all five Optuna states. The realised breakdown is:

| model | attempted | complete | pruned | failed | distinct parameter sets |
| --- | --- | --- | --- | --- | --- |
| deeponet | 15 | 10 | 3 | 2 | 15 |
| tcn | 15 | 8 | 6 | 1 | 15 |
| patchtst | 15 | 9 | 5 | 1 | 15 |

Pruning is legitimate TPE practice and was active in the reference artifacts too; it is disclosed rather than removed. Fifteen attempted is **not** fifteen complete, and this bundle never reports it as such.

### Defect D-SAMPLER-RESEED and the discarded campaign

An earlier campaign, `fhpo-20260917T201045Z`, was halted and discarded on 2026-09-25. Every resumed single-trial chunk rebuilt `TPESampler(seed=42)` in a fresh process, so the startup draws were identical and each chunk re-ran trial 0. All of that campaign's trials per model collapse onto one parameter set and one objective value. Its artifacts are retained as **defect evidence only**. No number in this bundle's matrix, summary or classification comes from it.

The restart fixed the sampler with a per-trial seed of 42 plus the trial index and a `constant_liar` constraint so concurrent in-flight trials do not duplicate each other's draws, then started fresh studies (`campaign.json batch.fresh_studies = true`). A separate qualification job confirmed the fix before science resumed: distinct parameters at seeds 42 and 43, distinct GPU UUIDs, and a clean study-database integrity check.

### Runtime failures and the worker exit hang

Two distinct runtime problems are visible in the trial accounting.

Four of twenty trials in the first waves exceeded the roughly 19.2-hour training budget and were recorded as failed attempts rather than silently dropped: DeepONet trials 3 and 4 at batch size 16, TCN trial 7, and PatchTST trial 3 at a learning rate of 1.2e-5.

Defect D-WORKER-EXIT-HANG, observed 2026-09-26: after a trial completed, the worker process could not exit because a thread stayed in uninterruptible sleep inside the NVIDIA `uvm_global_gpu_release` path. The `srun` steps lingered, the coordinator waited until its training deadline and ended without writing a receipt or running its post-pass. Trials already marked COMPLETE are durable and survived in the study database, which is why the resumed chunks could continue. The hang fix was left uncommitted: deploying it mid-campaign would also have needed a re-stage path for the launcher binaries.

### Walltime: the 30-hour amendment and the 24-hour association cap

Per-job walltime was raised from 20 to 30 hours on 2026-09-28 (amendments `0001-bin` and `0002-walltime`) after the owner question about batch-16 DeepONet trials timed out and the default was applied. Those 30-hour jobs never started: the `hubdigital_coppe` association caps a single job at `MaxWall=1-00:00:00` on `lncc-h100_shared`, so they pended with `AssocMaxWallDurationPerJobLimit`. The correction on 2026-09-29 taught the planner to cap by the actual Slurm limit and lowered the effective walltime to 24 hours (amendments `0003-bin` and `0004-walltime`). Effective walltime for the three science cells was therefore 24 hours; the refusal cell stayed at 20 so its refusal remained deterministic.

## Budget accounting

The unit is allocated GPU-hours: `ElapsedRaw` times allocated `gres/gpu` on leaf task rows, array parent and step rows excluded, the same protocol for every campaign. This distinction is load-bearing here, because this campaign ran two-GPU batch allocations: the four declared cells consumed 405.791111 hours of allocation **walltime** but 724.743333 allocated **GPU-hours**. The generator's native `generated/matrix.csv` reports the walltime figure in its `elapsed_hours` column; `matrix.csv` reports both, separately labelled.

| component | GPU-seconds | GPU-hours |
| --- | --- | --- |
| this campaign `fhpo-20260925T071101Z` | 2609076 | 724.743333 |
| prior HPO campaigns + qualification | 2327527 | 646.535278 |
| **HPO lineage total** | **4936603** | **1371.278611** |
| zero-shot campaign `fzs-20260924T043001Z` | 9096 | 2.526667 |
| **combined total** | **4945699** | **1373.805278** |

Against the declared gate of 170 GPU-hours the combined spend is over by 1203.805278 GPU-hours. The owner authorized exceeding the gate on 2026-09-16 and `campaign.json budget.halt_on_exceed` is false, so the gate reports and does not halt. The overrun is reported here because that is the condition of the override, not because it was inside budget.

The components are this campaign, the prior HPO lineage (which already contains the three prior campaigns, the cancelled chunk-07 work and the qualification job), and the zero-shot campaign. No earlier cumulative subtotal is re-added as a component. The fsd2 screening lineage (27.934 GPU-hours) is a separate reference lineage at a different pin and is deliberately **not** summed into any total above.

### Two figures carry weaker provenance, stated rather than hidden

**Cancelled chunk-07 work: 38929 GPU-seconds (10.813611 GPU-hours).** jobs 646256_1 / 646654_2 / 646821_3 of fhpo-20260917T201045Z s1-chunk-07, elapsed 18824 / 11712 / 8393 s. Raw sacct capture, start and end timestamps and AllocTRES are ABSENT. Terminal state and elapsed seconds survive in the ulw-execute ledger (prior-accounting/ledger-cancellation-snapshot.json) and the three retained sbatch intents (prior-accounting/intents/) prove a one-GPU request each. Retained EXACTLY, never estimated, never omitted.

**Qualification job: 3824 GPU-seconds.** job 647230 elapsed 1912 s on 2 GPUs = 3824 GPU-s, from a retained ledger capture; the cited evidence_source 'qualification-ledger-capture.json' is a LOGICAL LABEL with no file of that name on disk, so prior-accounting/qualification-ledger-snapshot.json carries the surviving entries. Pending-cancelled job 647226 consumed zero GPU time.

Individual per-cell GPU costs are **not** known for the zero-shot cells. All 64 ran inside one shared matrix job plus a probe and two smokes, so the 9096 GPU-seconds is job-scoped. Dividing it across cells, or attributing the whole job to each cell, would both be fabrications; the per-cell column is left empty with that note attached.

## Data, preprocessing and the log-storage finding

Both campaigns use preprocessing profile `A1_missing_robust` on the `all_period` evaluation track, with a grouped temporal holdout (test ratio 0.2) and a causal-horizon gap. Volve is scenario S4 (multi-well), Ganymede S1.

The pinned Volve parquets store `BORE_OIL_VOL` as `log(raw + 1e-8)`, not as a physical rate. Zero-production days are stored as -18.42. This was verified against the six pinned well files and it contradicts the configuration's `legacy_in_place_log.columns = []` declaration, so the declaration is wrong and the data is what it is. Three consequences follow, and all three are handled explicitly:

- The deep-learning HPO objective and its reported `test_metrics` are in stored log units. That is why the physical table above comes from a rescore and not from the raw artifact.
- Foundation models are fed physical history, recovered as `max(exp(v) - 1e-8, 0)`; the inverse transform was checked against the original workbook with a maximum error of 0.0026 Sm3/day.
- Under profile `A1_missing_robust` the target channel inside the feature tensor is clipped and robust-scaled while the targets stay raw. Any model fed the transformed feature tensor as its target history would forecast in the wrong units. The rebuilt adapters take raw target history instead, and a scale regression test fails on the old path.

The physical rescore is **holdout only**. The cross-validation aggregates in `matrix.csv` and in the artifacts remain in native log units and are labelled `cv_scale = log`. Holdout and cross-validation figures are never mixed, and physical and log figures are never mixed.

### The DeepONet physical outlier

DeepONet's physical MAE is 8433.916783 Sm3/day against an RMSE of 85740.067086 and an R2 of -142212.993536. Its largest physical prediction is 1,819,473.5003 Sm3/day while the largest test target is 1,162.06994 Sm3/day.

That number is not a bug in the rescore and not an outlier filter that was forgotten. It is the exact exponentiation of the model's own saved log prediction 14.41406: `exp(14.41406) - 1e-8` = 1,819,473.5003. The model was selected on log-space error, whose penalty differs from physical-space error, and exponentiation turns that into an enormous physical rate. No cap, no clipping, no winsorization and no retuning were introduced; the rescore converts predictions, targets and the MASE denominator with one transform and recomputes the metrics. Reporting the raw consequence is the point.

## Scientific limitations

- **Single seed.** Seed 42, one run per cell. No seed-variance estimate exists, so none of the differences above can be attributed to anything beyond the observed run.
- **Overlapping windows.** The forecast origins overlap, so the per-point errors are not independent. Every interval or test that assumes independence is inapplicable, which is one reason none is reported.
- **No uncertainty or significance claims.** No p-values, no confidence intervals, no significance tests, no power analysis. The cross-validation dispersion is a fold-score population standard deviation over three folds and nothing more.
- **No convergence claim.** `--no-convergence-stop` was mandatory for this campaign, so the search was not allowed to declare convergence, and 15 attempted trials would not support such a claim regardless.
- **Scope.** Volve horizon 7 only for the tuned models, profile `A1_missing_robust`, track `all_period`. The four Ganymede HPO cells are infeasible at this allocation and were never run. No per-well scenario, no other horizon and no other dataset is covered by the tuned results.
- **Comparability.** 15 attempted trials against the fsd2 reference's 30; different pins between the HPO campaign, the zero-shot evaluator and the rescore tooling. The comparison rests on identical window identities, fingerprints and MASE denominators, each verified equal, not on identical code.
- **No citations.** This is a bundle-internal report. It cites artifacts in this bundle by relative path and sha256, and no external literature.

## Superseded and omitted

- **Superseded: the `results/pre_fix` foundation-model numbers.** They were produced by older model versions (Chronos v1 `t5-tiny` loaded through the v1 pipeline, TimesFM 1.0 behind a 2.5 docstring) with wrong target-channel and scale wiring. Not a single score in this bundle comes from them.
- **Superseded: campaign `fhpo-20260917T201045Z` science.** Defect evidence only, per D-SAMPLER-RESEED above.
- **Omitted by design: the container image.** The pinned SIF is content-addressed and 5.6 GB, so its bytes are not copied. Its sha256 and OCI digest are recorded in `campaign.json` and in the collection report.
- **Omitted by design: unreferenced heartbeat database generations.** 4,316 snapshot files not referenced by any receipt or generations index were not fetched. Every receipt-referenced or index-referenced generation database (24 unique paths; all of them) was fetched and hash-verified.
- **Absent on the remote, recorded as such:** a handful of study-database backups that were never written, listed in `closure-collection/collection-accounting-report.json` under `referenced_but_absent_on_remote`.

## Provenance index

| evidence | path |
| --- | --- |
| full campaign mirror (fhpo-20260925T071101Z) | `./` (campaign.json, manifest.json, receipts/, results/, optuna/, submissions/, amendments/, bin/, data/, checkout/, source/) |
| physical and log rescores of the three accepted artifacts | `physical-rescores/` |
| zero-shot bundle, 64 JSON + 64 NPZ + its own manifest | `zero-shot/` |
| corrected collection and accounting report, raw captures, canonical mapping, oracle verdicts | `closure-collection/` |
| parent accounting and prose audit, normalized accounting, closure test record | `parent-audit/` |
| prior-campaign raw sacct captures, c3 one-GPU sbatch intents, ledger cancellation and qualification snapshots | `prior-accounting/` |
| the three independent per-model final archives, each with its own ACCEPT and manifest | `final-archives/` |
| generator-native classification snapshot, HPO matrix and mechanical summary | `generated/` |
| machine-checkable merge QA harness and report | `merge-qa/` |

Every metric published above is formatted at 6 decimal places and traced to one of these hashed artifacts. `merge-qa/merge-qa-report.json` re-derives each one from the artifact and compares it to the published string.
