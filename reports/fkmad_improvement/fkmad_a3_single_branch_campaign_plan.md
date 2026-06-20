# FK-MAD A3 single-branch baseline campaign ledger

This comparator-only ledger starts A3 from the validated single-branch path after A2 dual-branch smoke rejection. A3 remains 3W FK-MAD classification-only, with `branch_mode=single` and without `a2_dual_branch_raw_plus_preprocessed`. It does not update README/dissertation claims and does not support forecasting, anomaly, or protocol-change claims.

## A3 Campaign IDs

| Stage | Campaign ID | Gate |
|---|---|---|
| Smoke | `fkmad-a3-single-branch-smoke-20260620` | Infrastructure/disaster gate before full HPO |
| Full HPO | `fkmad-a3-single-branch-full-20260620` | Only after smoke qualifies |
| Confirmation | `fkmad-a3-single-branch-confirm-20260620` | Only after full HPO qualifies |

## Explicit Comparator Metrics

| Comparator | Decision | Held-out Macro-F1 | Held-out Weighted-F1 | Held-out Accuracy | Held-out AUC-PR | CV Macro-F1 mean/std | Normal-Hydrate diagnostics |
|---|---|---:|---:|---:|---:|---|---:|
| A0 confirmatory | `promote_candidate` | 0.959583464056618 | n/a | 0.964899433939540 | 0.954330771030573 | n/a | mean 415.2 |
| A1 smoke | `reject_after_smoke` | 0.957994623083556 | 0.963820865643006 | 0.963675779838613 | 0.952469177624895 | 0.946577007167777 +/- 0.012539666259454 | bidirectional 400 |
| A2 smoke | `reject_after_smoke` | 0.739542160435615 | 0.813070725396102 | 0.824087679152114 | 0.752851754357606 | 0.722462654159344 +/- 0.017290194551700 | bidirectional 396 |

## Promotion Comparator

- Macro-F1 promotion floor: `0.961364081316809`
- AUC-PR floor: `0.954330771030573`
- Normal-Hydrate comparator mean: `415.2`

## Source Paths

| Evidence | Path |
|---|---|
| A0 confirmatory status | `reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json` |
| A1 smoke status | `reports/fkmad_improvement/fkmad_a1_norm_gate_metadata_repair_smoke_status.json` |
| A2 final status | `reports/fkmad_improvement/fkmad_a2_dual_branch_smoke_final_status.json` |
| A2 smoke result | `results/hpo/3w/fkmad-a2-dual-branch-smoke-strict-20260620T160127Z/a2_dual_branch_raw_plus_preprocessed/fkmad.json` |
| A2 strict summary | `results/hpo/3w/fkmad-a2-dual-branch-smoke-strict-20260620T160127Z/a2_dual_branch_raw_plus_preprocessed/summary.json` |
| Work plan | `.omo/plans/fkmad-a3-single-branch-error-slice-campaign-20260620.md` |

## Claim Boundary

A2 is not promotable and full A2 HPO was not submitted. This A3 ledger is comparator-only and 3W classification-only. It does not update README/dissertation claims and does not support forecasting, anomaly, or protocol-change claims. A3 smoke evidence, by itself, is not promotion evidence; promotion requires the later full-HPO and five-seed confirmation gates.
