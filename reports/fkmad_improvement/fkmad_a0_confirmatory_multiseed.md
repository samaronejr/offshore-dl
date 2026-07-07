# FK-MAD A0 confirmatory multi-seed evidence

- Campaign: `fkmad-a0-confirm-20260611T050343Z`
- Source result: `results/hpo/3w/fkmad-improvement-20260608T145000Z/fkmad.json`
- Source SHA256: `252144e123413a6f3dbd94b0bb237dd9ddbb93e0ed583ab894c6330a315062a3`
- Decision: `promote_candidate`
- Gate reason: `multi_seed_gate_passed`

## Baseline and source candidate

| Artifact | Test macro-F1 | Accuracy | AUC-PR | N test |
|---|---:|---:|---:|---:|
| Trusted pre-fix FK-MAD | 0.952282 | 0.963820 | 0.964511 | 41515 |
| Source A0 HPO | 0.959236 | 0.964013 | 0.948811 | 41515 |

## Multi-seed aggregate

| Metric | Mean | Std | Min | Median | Max | Count |
|---|---:|---:|---:|---:|---:|---:|
| f1_macro | 0.959583 | 0.000890 | 0.958609 | 0.959776 | 0.960535 | 5 |
| accuracy | 0.964899 | 0.001237 | 0.964133 | 0.964374 | 0.967096 | 5 |
| auc_pr | 0.954331 | 0.003087 | 0.951919 | 0.953057 | 0.959656 | 5 |

## Per-seed results

| Seed | Status | Test macro-F1 | Accuracy | AUC-PR | CV macro-F1 mean ± std | Normal↔Hydrate errors |
|---:|---|---:|---:|---:|---:|---:|
| 41 | `ok` | 0.959776 | 0.964133 | 0.952814 | 0.953600 ± 0.013334 | 429 |
| 42 | `ok` | 0.958703 | 0.964543 | 0.959656 | 0.952093 ± 0.013417 | 397 |
| 73 | `ok` | 0.960535 | 0.967096 | 0.951919 | 0.956503 ± 0.009683 | 397 |
| 104 | `ok` | 0.958609 | 0.964350 | 0.953057 | 0.952354 ± 0.012256 | 397 |
| 137 | `ok` | 0.960294 | 0.964374 | 0.954208 | 0.949188 ± 0.012487 | 456 |

## Interpretation guard

- This report is scoped to 3W FK-MAD classification only.
- It does not support forecasting or protocol-change claims.
- README/dissertation headline claims remain blocked unless the decision is `promote_candidate` and the evidence is reviewed.
