# Verified Theory Implementation Errors Validity Report

Status: final source-controlled validity report for known
implementation-theory mismatches repaired by
`.omo/plans/fix-verified-theory-implementation-errors.md`.

This report does not rewrite historical evidence, does not promote corrected
metrics, and does not claim any production/HPC rerun. Todos 2-16 repaired source
semantics and local tests for future runs. Generated benchmark artifacts remain
unchanged and need rerun or recomputation before they can support claims about
the corrected implementation semantics.

## Scope Boundary

- Preserved historical/generated results remain provenance records of the code
  and configuration that produced them.
- Preserved historical/generated results are not automatically valid evidence
  for future corrected semantics.
- No generated `results/`, `data/`, `logs/`, `mlruns`, `.omx`, `.omc`, or
  `results/README.md` content is changed by this report.
- Rows below use `needs_rerun` conservatively whenever the existing artifact can
  be affected by the verified implementation error.
- Todo 17 local verification checks source compilation, targeted regression
  tests, CLI help surfaces, and a baseline-vs-post generated-artifact diff. It
  does not launch HPO, HPC, production sweeps, or data/result regeneration.

## Completed Source Fixes

| Todo | Source repair | Result interpretation effect |
| --- | --- | --- |
| 2 | MambaSL applies the time-step projection bias exactly once in the `tv_dt=True` selective-scan path. | Existing MambaSL 3W rows remain historical until rerun. |
| 3 | Short compact feature matrices bypass descriptor-axis instance normalization, while long raw windows keep instance normalization; FK-MAD gated bypass is clamped. | Existing compact 3W feature-matrix rows remain historical until rerun. |
| 4 | Generic zero-shot forecasting through `ExperimentRunner` is evaluated on raw scale; generic zero-shot anomaly now fails closed. | Existing generic FM runner artifacts remain historical until rerun or replaced by a supported raw-scale sweep. |
| 5 | Forecasting MASE period is routed explicitly from dataset config with non-seasonal default `1`. | Existing MASE tables are metric-sensitive and need recomputation or rerun. |
| 6 | Seasonal naive baseline uses each validation sample's own context and target-channel history. | Existing naive-baseline comparisons need recomputation or rerun. |
| 7 | Integration coverage ties zero-shot raw-scale forecasting to configured MASE period. | Future zero-shot forecasting runs have a local regression guard. |
| 8 | Shutdown-target normalization policy is documented in metadata/warnings and MASE fallback non-NaN behavior is explicit. | Existing forecasting rows are unaffected unless they depend on newly reported shutdown metadata. |
| 9 | Standalone TiRex/MANTIS EDR semantics use event-instance EDR where instance IDs exist, otherwise report class coverage as `class_detection_rate`. | Standalone zero-shot classification rows using prior `edr` naming need interpretation review. |
| 10 | SupCon pretraining refuses classifier logits and requires an explicit representation extractor. | Existing SupCon evidence is invalid until rerun. |
| 11 | FK-MAD, InceptionTime, SupCon, and 3W label-policy docs/comments now match implementation semantics. | Claim text is corrected; generated metrics are unchanged. |
| 12 | Unimplemented warmup configuration claims were removed instead of implying active warmup. | Config/prose claim fix; generated metrics are unchanged. |
| 13 | Trainer preserves explicit zero overrides for `max_epochs`, `patience`, and `gradient_clip_val`. | Future controlled tests respect explicit-zero settings; existing ordinary training rows are not reinterpreted unless they used those overrides. |
| 14 | Wavelet features require PyWavelets and record backend policy instead of falling back silently. | Existing wavelet-feature artifacts remain historical unless their backend provenance is established. |
| 15 | Preprocessing avoids anti-causal leading backfill, and balanced sampling is seedable. | Future preprocessing/sampling is deterministic and causal; existing generated rows remain historical if they used the repaired paths. |
| 16 | Statistical tests pair by fold identity and keep reported Friedman model order aligned to matrix order. | Existing statistical-test reports using old pairing/order semantics need regeneration before corrected statistical claims. |

## Affected Families

| Family | Affected surface | Validity marker | Conservative interpretation |
| --- | --- | --- | --- |
| MambaSL 3W | MambaSL raw-window and feature-path 3W classification where time-step spacing or feature input semantics affect model behavior. | `needs_rerun` | Keep historical MambaSL 3W numbers as generated evidence only. Do not use them as corrected architecture comparisons until the 3W rows are rerun under the repaired MambaSL time-step implementation. |
| feature-matrix normalization models | Models that consume compact 3W feature matrices, including FK-MAD, DeepONet classification, ConvTimeNet, and MambaSL feature-path variants. | `needs_rerun` | Treat existing feature-matrix results as historical outputs under prior normalization behavior. Future claims about feature-matrix normalization models require fresh validation under corrected short-matrix handling. |
| generic FM `run_experiment.py` | Generic foundation-model execution through `run_experiment.py`, especially zero-shot forecasting scale handling and unsupported generic zero-shot anomaly routing. | `needs_rerun` | Preserve existing FM outputs as historical zero-shot artifacts. Do not claim corrected raw-scale zero-shot forecasting semantics, or generic anomaly support, until the runner path is rerun or replaced by a supported raw-scale sweep. |
| MASE/naive forecasting comparisons | Forecasting metrics and baseline comparisons whose MASE denominator, seasonal period, or naive forecast construction can change the reported scaled-error ranking. | `needs_rerun` | Existing MASE and naive-baseline comparison tables are audit/provenance records. Future corrected forecasting comparisons must use the explicit MASE period and repaired context-aware naive baseline before promotion. |
| SupCon classification evidence | Any SupCon pre-training evidence produced before explicit representation extraction is enforced. | `invalid_until_rerun` | Existing SupCon claims must not be used as success evidence; rerun only after the pretrainer consumes model representations rather than classification logits. |
| standalone EDR/class coverage | TiRex/MANTIS standalone classification outputs that used `edr` for per-class coverage without event-instance IDs. | `needs_review` | Keep those rows as historical outputs. Corrected reports should use event-instance `edr` only when IDs exist, otherwise `class_detection_rate`. |
| statistical-test reports | Wilcoxon/Friedman outputs generated before fold-identity pairing and order alignment. | `needs_regeneration` | Preserve as historical analysis output. Regenerate statistical reports before making corrected paired-test or model-order claims. |

## Claim Guidance

For dissertation, paper, or README-facing claims, use language that separates
historical generation from corrected semantics:

- Acceptable: "The preserved historical artifact reported MambaSL 3W accuracy
  under the pre-repair implementation; this family is marked `needs_rerun` for
  corrected semantics."
- Acceptable: "Feature-matrix normalization model evidence is preserved for
  provenance, but corrected feature-matrix handling requires rerun validation."
- Acceptable: "Generic FM `run_experiment.py` zero-shot forecasting artifacts
  require repaired raw-scale evaluation before future corrected claims."
- Acceptable: "MASE and naive forecasting comparisons are metric-sensitive and
  remain `needs_rerun` until explicit period routing and context-aware naive
  baselines are verified."
- Not acceptable: "Historical generated rows already prove the corrected
  implementation semantics."

## Rerun Matrix

| Marker | Required before corrected claim |
| --- | --- |
| `MambaSL 3W needs_rerun` | Repair MambaSL time-step behavior, rerun targeted 3W classification validation, and cite the new artifact path. |
| `feature-matrix needs_rerun` | Repair short feature-matrix normalization handling, rerun affected feature-path model validations, and keep raw-window comparisons separate. |
| `zero-shot FM needs_rerun` | Verify `run_experiment.py` evaluates zero-shot forecasting on raw scale and fails closed for unsupported generic anomaly evaluation. |
| `MASE needs_rerun` | Route MASE period explicitly, repair naive forecasting comparison construction, and regenerate or recompute affected forecasting tables under documented semantics. |
| `SupCon invalid_until_rerun` | Repair SupCon representation extraction and rerun before making any SupCon-success claim. |
| `standalone EDR needs_review` | Review affected standalone TiRex/MANTIS outputs; regenerate reports with `edr` or `class_detection_rate` according to available event-instance IDs. |
| `statistical tests needs_regeneration` | Regenerate analysis outputs from the corrected fold-identity pairing and Friedman ordering code before citing corrected statistical-test results. |

## Unaffected By This Report

This report is a validity marker only. It does not change train/test splits,
model weights, stored predictions, generated CSV/JSON outputs, or historical
run provenance. It also does not decide final model rankings. Corrected rankings
must come from the later repair and verification tasks in the plan.

The following families are unaffected by this report unless they overlap one of
the affected surfaces above:

- CDF trained reconstruction versus foundation forecast-error separation and the
  CDF strict raw-row gap policy.
- Stage 1/Stage 2 3W separation as a reporting boundary.
- FK-MAD A0 five-seed classification-only scope statements, except for any
  compact feature-matrix normalization rerun need identified above.
- Historical manifests, checksum manifests, and post-fix sync summaries as
  provenance records.
- Data-coverage caveats such as sparse h90 per-well exclusions.

## Todo 17 Verification Contract

Todo 17 is satisfied only when the local evidence directory contains:

- `task-17-manual-qa.md`: affected/unaffected result matrix, rerun needs, and
  UltraQA checks.
- `task-17-final-green.txt`: compileall, targeted tests, CLI help capture, and
  generated-artifact baseline diff transcript.
- `task-17-run-experiment-help.txt` and `task-17-run-optuna-help.txt`: CLI help
  artifacts proving no rerun was launched.
- `task-17-generated-post.txt`: post-task generated-artifact status, expected to
  match the empty Todo 1 baseline.
