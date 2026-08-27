# Forecasting Repair Audit Specification (Phase 1 pre-registration)

Plan: `forecasting-preprocessing-audit`, todo 5.
Machine copy: `reports/forecasting_repair/forecasting_audit_spec.json` (schema `forecasting_repair_audit_spec`, version 1).
Schema guard: `tests/test_forecasting_repair_inventory.py`.

This document is written **before any diagnostic number exists**. Everything below
is pre-registered: the scenario key, every diagnostic column, every label rule with
its numeric thresholds, the effective-MASE definition, the selection rule, the HOLD
conditions, the cross-venue rule, and the evidence buckets. Downstream tools load
these values from the JSON copy rather than hard-coding them a second time, so the
spec is load-bearing and not decoration.

No performance number is computed or quoted here. Nothing historical is promoted or
re-ranked. The historical A0 versus A1 ablation decision is not a current finding.

**Amendment policy.** Changing any threshold, rule, gate, or bucket after diagnostic
values exist is a dated spec amendment. It goes in the JSON `amendments` array with an
explicit rationale, and the pre-amendment result gets reported alongside the amended
one. Quietly retuning a threshold once the numbers are visible is prohibited.

## Profile map

| Token | Profile |
| --- | --- |
| F0 | `A0_current_baseline` (control) |
| F1 | `A1_missing_robust` |
| F2 | `A2_per_well_robust` |
| F3 | `A3_log_target` |

## 1. Scenario identity key

The diagnostic table is keyed on:

```
dataset x horizon x mode x well_or_group x model x fold_or_test
```

`well_or_group` is the empty string for a multi-well row and the literal well id for a
per-well row. CLI well ids use the slash form from `configs/data/ganymede.yaml:147-154`;
artifact and token forms use underscores.

Selection uses the reduced key `(dataset, horizon, mode, well)`.

**Binding atomic-scenario rule.** S3 (`ganymede`, `per_well`, `49/22-Z01Z`, h7) is an
atomic representative-well scenario. It's never collapsed over the complete configured
Ganymede well population, and the absence of the other six Ganymede wells is not a HOLD
condition. The collapse-over-the-complete-population rule, where a missing well forces
HOLD, applies only to the Phase-10 claim-grade matrix.

| id | dataset | mode | well | horizon |
| --- | --- | --- | --- | --- |
| S1 | ganymede | multi_well | - | 7 |
| S2 | ganymede | multi_well | - | 30 |
| S3 | ganymede | per_well | `49/22-Z01Z` | 7 |
| S4 | volve | multi_well | - | 7 |
| S5 | volve | multi_well | - | 30 |

## 2. Phase-2 diagnostic table columns

**Identity block.** `dataset`, `horizon`, `mode`, `well_or_group`, `model`,
`fold_or_split`, `row_type`, `evaluation_track`, `preprocessing_profile`,
`source_commit`, `split_fingerprint`, `selection_fingerprint`, `data_fingerprint`,
`evidence_path`, `evidence_bucket`.

**Data block.** `n_train`, `n_test`, `n_cv_folds`, `has_test_predictions`,
`has_test_targets`, `input_window`, `gap`, `cv_gap_policy`, `mase_seasonal_period`,
`train_target_median_abs`, `train_target_p90_abs`, `train_target_iqr`,
`test_target_median_abs`, `test_target_p90_abs`, `test_target_iqr`,
`shutdown_point_count`, `productive_point_count`, `shutdown_fraction`,
`missing_indicator_prevalence`, `absent_indicator_prevalence`, `base_channel_count`,
`channels_at_prevalence_ge_50pct`.

**Metrics block.** `status`, `mae`, `rmse`, `r2`, `r2_prod`, `mase`, `mase_valid`,
`mase_warning`, `mase_denominator_source`, `mase_naive_mae`, `mase_scale_n`,
`raw_train_naive_mae`, `recomputed_mase`, `effective_mase`, `effective_mase_source`,
`effective_mase_provenance`, `persistence_naive_mae`, `persistence_naive_rmse`,
`persistence_naive_mase`, `seasonal_naive_mae`, `seasonal_naive_mase`,
`mae_shutdown_points`, `mae_productive_points`, `top_decile_abs_error_share`,
`recompute_error`, `labels`, `not_assessable_reasons`.

Two policies govern the label column. A scenario may carry several labels at once; they
aren't mutually exclusive. And when the evidence needed to evaluate a label is missing,
the row records `NOT_ASSESSABLE` with the reason. Missing evidence never silently becomes
label-absence.

## 3. The eleven labels and their thresholds

### NONFINITE_PREDICTION
True when any value in `test_predictions` is non-finite, or the row carries a metric
reason of `nonfinite_selected_prediction`. Threshold: at least 1 non-finite value.
`NOT_ASSESSABLE` when `has_test_predictions` is false.

### MASE_DENOMINATOR_INSTABILITY
True when `mase_valid != true`, or `mase_denominator_source` isn't in
{`grouped_train`, `train_flat`}, or `mase_warning` is non-empty, or
`raw_train_naive_mae <= 1e-4` (`tiny_denominator_max = 0.0001`), or
`mase_scale_n <= max(30, 10 * mase_seasonal_period)`.
`NOT_ASSESSABLE` when the row records no MASE fields at all.

### MODEL_FAILURE
True when `status != "ok"`, or when `effective_mase >= 2.0` **and** a valid `r2`
satisfies `r2 <= -1.0`. `NOT_ASSESSABLE` when both `effective_mase` and `status` are
absent.

### HORIZON_DATA_INSUFFICIENT
True when `n_train < 10 * horizon` or `n_test < 2 * horizon`. `NOT_ASSESSABLE` when
either count is absent.

### SPARSE_WELL
Per-well rows only. True when `n_train < max(128, 5 * horizon)` or
`n_test < max(32, 2 * horizon)`. `NOT_ASSESSABLE` when either count is absent on a
per-well row.

### SHUTDOWN_REGIME_FAILURE
True when there are at least 20 shutdown points **and** at least 20 productive points
**and** the shutdown fraction is at least 0.10 **and**
`MAE_shutdown / max(MAE_productive, 1e-12) >= 2.0`. `NOT_ASSESSABLE` without pointwise
arrays or the production-state mask.

### TARGET_SCALE_SHIFT
True when the train-versus-test median of `|y|` differs by more than 25%
(`median_relative_shift_max = 0.25`), or the P90 of `|y|` differs by more than 25%
(`p90_relative_shift_max = 0.25`), or the train/test naive-MAE ratio falls outside
`[0.8, 1.25]`. `NOT_ASSESSABLE` when the train or test raw-target arrays are missing.

### MISSINGNESS_HEAVY
True when overall input missing-or-absent indicator prevalence is at least 0.30, or at
least 20% of base channels sit at prevalence 0.50 or higher. Legacy rows without
indicator evidence are explicitly `NOT_ASSESSABLE`. This label is never inferred from MAE.

### MULTIWELL_HETEROGENEITY
Multi-well rows only. True when at least 3 matched per-well rows exist **and** the
per-well P90/P10 ratio of effective MASE is at least 4.0 **and** the multi-well effective
MASE is at least `1.25 x median(per-well effective MASE)`. Quantiles use the linear
method. `NOT_ASSESSABLE` with fewer than 3 matched per-well rows.

### TARGET_RANGE_DOMINATION
True when `P90(|y|) / max(median(|y| over y > 0), 1e-12) >= 10` **and** the top-decile
`|y|` points carry at least 50% of the total absolute error. `NOT_ASSESSABLE` without
pointwise arrays.

### BASELINE_BEATS_MODEL
True when model test MAE is greater than or equal to the persistence-naive test MAE
computed in Phase 2. Reported separately from the MASE-based view, never merged into it.
`NOT_ASSESSABLE` when either MAE is unavailable.

## 4. Auxiliary numeric verdicts

The plan forbids human judgement here, so these are pre-registered numerically too.

**MULTIWELL_GLOBAL_SCALE_MISMATCH.** True when, across wells selected in `multi_well`
mode and evaluated on training rows only,
`max_w(median|y_w|) / max(min_w(median|y_w|), 1e-12) >= 10` or
`max_w(IQR_w) / max(min_w(IQR_w), 1e-12) >= 10`.

**MULTIWELL_IDENTITY_UNREPRESENTED.** Decided by a tensor-level positive control: build
two samples from different wells with identical feature windows. If the input tensors
come out identical, the input carries no well identity and the verdict is true. Inferring
this from config or metadata alone isn't permitted.

**LightGBM interpretation.** A run is "good" when effective MASE is below 1.0 and
`r2_prod` is above 0; it's "poor" when effective MASE is at least 1.0 or `r2_prod` is at
most 0. The three verdicts follow from the (LightGBM, neural) good/poor pair:

- LightGBM good, neural poor: predictive signal exists, and neural representation or
  optimization dominates.
- Both poor: target definition, regimes, scale shift, or data quality dominates.
- Per-well good and multi-well poor: multi-well identity and scaling heterogeneity
  dominates. This one requires the per-well LightGBM run to be good and the multi-well
  run to be poor on the same horizon.

LightGBM evidence is diagnostic. It's never a winner.

## 5. Effective MASE and its provenance rule

Effective MASE is the value used for every audit and selection comparison: the stored
artifact MASE when its denominator provenance is train-only and contract-conforming,
otherwise a recomputed value carrying its own provenance label.

Every row must record `effective_mase_provenance` as one of `stored_grouped_train`,
`stored_train_flat`, `recomputed_flattened_legacy`, or `unavailable`. When provenance
can't be determined, the row records `unavailable`. Falling back to the stored MASE
without provenance is prohibited.

Only `stored_grouped_train` and `stored_train_flat` are selection-grade.
`recomputed_flattened_legacy` is not, and here's why:
`src/offshore_dl/analysis/forecasting_audit.py:306-325` (`_collect_targets`) ravels all
horizon values before differencing, while the live metric contract at
`src/offshore_dl/evaluation/metrics.py:1108-1132` uses only the first horizon value after
temporal sort. For any horizon above 1 those two disagree, so the historical
`raw_train_recomputed` value can't drive a selection.

Seasonal period comes from `configs/data/*.yaml` (`mase_seasonal_period: 1`). The CV gap
policy is `causal_horizon`.

## 6. Phase-7 selection rule

Baseline profile F0; candidates F1, F2, F3. Models `lstm` and `patchtst` are evaluated
independently and never pooled. Seed 42 throughout.

**Row eligibility.** `status == "ok"`; finite MAE, RMSE and effective MASE; MASE
denominator source in {`grouped_train`, `train_flat`}; `mase_valid == true`;
`mase_uses_y_train == true`; finite stored predictions; valid profile metadata; no
duplicate artifact.

**Improvement statistic.** For candidate `k`, model `m`, over scenario keys `s`:

```
G_q[k,m] = 1 - Q_q({E[k,m,s]}) / Q_q({E[0,m,s]})
```

where `E` is effective MASE and `Q_q` is the NumPy **linear** quantile.

**Gates.**

| Gate | Threshold |
| --- | --- |
| Median improvement | `G_0.50 >= 0.10` (`median_mase_improvement_min = 0.10`) |
| P90 improvement | `G_0.90 >= 0.10` (`p90_mase_improvement_min = 0.10`) |
| Dataset MAE regression | `R[k,d,m] = median_s_in_d(MAE[k,m,s]) / median_s_in_d(MAE[0,m,s]) - 1 <= 0.05` for every dataset and both models |
| Quantile method | `linear` |
| Finite epsilon | `1e-12` |

**Drift gate.** Exact equality between each candidate row and its F0 partner on
`dataset`, `horizon`, `mode`, selected wells, `selection_fingerprint`,
`data_fingerprint`, `preprocessing_fingerprint`, the full `split_contract`,
`split_fingerprint`, `test_indices`, raw `test_targets`, and `source_commit`. Runtime
profile metadata is expected to differ and is excluded from the comparison.

**Leakage gate.** Every candidate artifact must record
`transform_fit_scope == "train_only"`, and its recorded fit indices must be a subset of
the training indices.

**Candidate ranking.** `score[k] = min over m of {G_0.50[k,m], G_0.90[k,m]}`, greatest
score ranks first. No profile is selected unless every gate above also passes. Ties
within `1e-12` break by lower pooled median effective MASE, then by the fixed order F1,
F2, F3.

**KEEP_F0.** When no candidate qualifies but evidence is complete and every integrity
gate passes, the outcome is KEEP_F0. That outcome is evidence-complete and not blocked,
and `A0_current_baseline` remains in force.

**Prohibited inputs.** Mean MASE alone, Borda rankings, the legacy flattened recompute,
productive-filtered evidence overriding an all-period regression, and raw-scale metrics
averaged across datasets.

**Status mapping.** `PROMOTE` maps to `FORECASTING_PROFILE_SELECTED`; `HOLD` to
`FORECASTING_PROFILE_HOLD`; the cross-venue case to
`FORECASTING_PROFILE_HOLD_CROSS_VENUE_DISAGREEMENT`; `KEEP_F0` to
`FORECASTING_PROFILE_HOLD` with `hold_reason: no_candidate_met_criteria_baseline_retained`.

**Two modes, never conflated.** Final mode emits `decision`. When the SD root is absent,
empty, or holds zero validated receipts, `decision` must be HOLD with
`cross_venue_confirmation_unavailable`, and PROMOTE isn't a permitted output. Preliminary
mode (`--no-sd`) emits no `decision` and no final status at all: just `mode`,
`preliminary: true`, the local gate table, and one `preliminary_candidate` from
{F1, F2, F3, F0, none}.

**Statistical power.** Single seed (42). Five scenarios per model. The NumPy linear P90
over five values is `0.4*x[3] + 0.6*x[4]`, so it's dominated by the largest observation.
No replicate estimates training stochasticity. Any dataset contributing fewer than three
scenarios carries a mandatory small-sample caveat, and Volve contributes 2 of 5, so its
P90 isn't meaningful and must be flagged.

## 7. HOLD conditions

| Id | Condition | Outcome |
| --- | --- | --- |
| `cross_venue_confirmation_unavailable` | Final mode ran with no SD root, an empty root, or zero validated SD receipts | `FORECASTING_PROFILE_HOLD` |
| `cross_venue_disagreement` | The cross-venue rule fired | `FORECASTING_PROFILE_HOLD_CROSS_VENUE_DISAGREEMENT` |
| `f0_quantile_denominator_degenerate` | The F0 quantile denominator is `<= 1e-12` | `FORECASTING_PROFILE_HOLD` |
| `split_drift_present` | Any drift-gate field differs from the F0 partner | `FORECASTING_PROFILE_HOLD` |
| `leakage_gate_failed` | `transform_fit_scope != train_only`, or fit indices aren't a subset of training indices | `FORECASTING_PROFILE_HOLD` |
| `evidence_incomplete` | A required screening cell is missing, failed, or fails eligibility | `FORECASTING_PROFILE_HOLD` |
| `no_candidate_met_criteria_baseline_retained` | Evidence complete, gates pass, no candidate clears the thresholds | `FORECASTING_PROFILE_HOLD` (KEEP_F0 semantics; evidence-complete, not blocked) |
| `claim_grade_population_incomplete` | Phase-10 matrix only: a per-well row is missing from the complete well population | `FORECASTING_PROFILE_HOLD` |

The last one never applies to the five screening scenarios.

## 8. Cross-venue disagreement rule

Four Santos Dumont pairs: {S1, S5} x {`lstm`, `patchtst`}. For each pair compute
`d_local` and `d_sd`, the candidate minus F0 effective MASE within each venue.

Declare `HOLD_CROSS_VENUE_DISAGREEMENT` when at least **2 of the 4** pairs have opposite
signs with an absolute difference above **5%** of the F0 value, or when the pooled median
improvement sign flips between venues.

Cross-venue confirmation is required before any final selection. When the preliminary
candidate is F0 or `none`, the confirmation would be a degenerate {A0, A0} comparison and
must never be submitted.

## 9. Evidence buckets and the no-pooling rule

| Bucket | Contents and standing |
| --- | --- |
| `historical` | Archived post-fix and pre-fix artifacts. Provenance only, never claim-grade, never re-ranked or promoted by this plan. |
| `diagnostic` | Scenario tables, multi-well representation audit, preprocessing map, LightGBM information-sufficiency run. Explains failure. Never a performance claim, never a winner. |
| `screening` | The 40 local non-claim cells plus the 8 cross-venue confirmation cells, stamped `screening_only=true`, `claim_grade=false`, `promotion_allowed=false`. Supports a preprocessing-profile decision only. |
| `claim_grade` | Reserved and empty. No claim-grade rerun is launched by this plan. |

**No pooling.** Trained-model, foundation-model, LightGBM-diagnostic and screening rows
are never combined into one table or one statistic. Raw-scale metrics are never averaged
across datasets. Every reported number carries its bucket label.

**Comparability.** A MASE-only recompute stays recompute-comparable with its source rows.
Any change of split, target, mode, horizon, or filtering is protocol-changing, and
protocol-changing rows must not be pooled with the rows they supersede. Source:
`reports/forecasting_performance_audit/forecasting_comparability_ledger.md`.

## 10. Standing prohibitions

- No performance number is computed or quoted in this specification.
- No historical result is promoted or re-ranked.
- The historical A0/A1 ablation decision is not a current finding. It's non-promotable
  prior evidence scoped to LSTM, h7, multi-well, Ganymede and Volve only.
- No current forecasting winner is named from historical results.
- No diagnostic or screening number is presented as claim-grade.
