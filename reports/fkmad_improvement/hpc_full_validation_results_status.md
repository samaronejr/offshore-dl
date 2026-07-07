# FK-MAD improvement HPC full-validation results status

- Campaign: `fkmad-improvement-20260608T145000Z`
- Baseline full-validation job `31554`: `COMPLETED 0:0`, elapsed `1-02:31:04`
- Robust full-validation job `31555`: `COMPLETED 0:0`, elapsed `1-23:38:21`
- Validator status: `passed_locally_against_synced_hpc_jsons`

## Metrics

| Run | Test macro-F1 | Accuracy | AUC-PR | CV macro-F1 mean ± std | N test | Normal↔Hydrate errors |
|---|---:|---:|---:|---:|---:|---:|
| Trusted pre-fix FK-MAD | 0.952282 | 0.963820 | 0.964511 | 0.934196 ± 0.021145 | None | 407 |
| HPC full FK-MAD A0 | 0.959236 | 0.964013 | 0.948811 | 0.951673 ± 0.013385 | 41515 | 410 |
| HPC full FK-MAD robust_clip_scale | 0.875739 | 0.917379 | 0.920995 | 0.867287 ± 0.072237 | 41515 | 396 |

## Comparison vs trusted pre-fix FK-MAD baseline

- A0 full-validation Δ macro-F1: `+0.006953`
- A0 full-validation Δ accuracy: `+0.000193`
- A0 full-validation Δ Normal↔Hydrate errors: `+3`
- Robust full-validation Δ macro-F1: `-0.076543`
- Robust full-validation Δ accuracy: `-0.046441`
- Robust full-validation Δ Normal↔Hydrate errors: `-11`

## Interpretation guard

- The A0 HPO full-validation run is validator-acceptable and improves test macro-F1 modestly over the trusted local historical FK-MAD baseline.
- `robust_clip_scale` underperformed the trusted baseline and should not be promoted as an improvement.
- These are 3W FK-MAD classification results only; no forecasting or protocol-change claim is implied.
