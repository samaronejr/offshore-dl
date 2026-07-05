# Verified Theory Implementation Errors Validity Report

Status: source-controlled validity report for known implementation-theory mismatches.

This report does not rewrite historical evidence and does not promote corrected
metrics. It marks result families whose previous semantics are not sufficient for
future claims until the implementation repairs in
`.omo/plans/fix-verified-theory-implementation-errors.md` are completed and the
affected experiments are rerun or recomputed under the corrected path.

## Scope Boundary

- Preserved historical/generated results remain provenance records of the code
  and configuration that produced them.
- Preserved historical/generated results are not automatically valid evidence
  for future corrected semantics.
- No generated `results/`, `data/`, `logs/`, `mlruns`, `.omx`, `.omc`, or
  `results/README.md` content is changed by this report.
- Rows below use `needs_rerun` conservatively whenever the existing artifact can
  be affected by the verified implementation error.

## Affected Families

| Family | Affected surface | Validity marker | Conservative interpretation |
| --- | --- | --- | --- |
| MambaSL 3W | MambaSL raw-window and feature-path 3W classification where time-step spacing or feature input semantics affect model behavior. | `needs_rerun` | Keep historical MambaSL 3W numbers as generated evidence only. Do not use them as corrected architecture comparisons until the MambaSL time-step implementation is repaired and the 3W rows are rerun. |
| feature-matrix normalization models | Models that consume compact 3W feature matrices, including FK-MAD, DeepONet classification, ConvTimeNet, and MambaSL feature-path variants. | `needs_rerun` | Treat existing feature-matrix results as historical outputs under prior normalization behavior. Future claims about feature-matrix normalization models require corrected short-matrix handling and fresh validation. |
| generic FM `run_experiment.py` | Generic foundation-model execution through `run_experiment.py`, especially zero-shot forecasting scale handling and unsupported generic zero-shot anomaly routing. | `needs_rerun` | Preserve existing FM outputs as historical zero-shot artifacts. Do not claim corrected raw-scale zero-shot forecasting semantics, or generic anomaly support, until the runner path is repaired and verified. |
| MASE/naive forecasting comparisons | Forecasting metrics and baseline comparisons whose MASE denominator, seasonal period, or naive forecast construction can change the reported scaled-error ranking. | `needs_rerun` | Existing MASE and naive-baseline comparison tables are audit/provenance records. Future corrected forecasting comparisons must route the explicit MASE period and use the repaired context-aware naive baseline before promotion. |
| SupCon classification evidence | Any SupCon pre-training evidence produced before explicit representation extraction is enforced. | `invalid_until_rerun` | Existing SupCon claims must not be used as success evidence; rerun only after the pretrainer consumes model representations rather than classification logits. |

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

## Unaffected By This Report

This report is a validity marker only. It does not change train/test splits,
model weights, stored predictions, generated CSV/JSON outputs, or historical
run provenance. It also does not decide final model rankings. Corrected rankings
must come from the later repair and verification tasks in the plan.
