# FK-MAD A0 confirmatory final status

- Campaign: `fkmad-a0-confirm-20260611T050343Z`
- Slurm job: `31692` / `all_tasks_COMPLETED_0:0`
- Validator decision: `promote_candidate` (`multi_seed_gate_passed`)

## Aggregate metrics

| Metric | Trusted pre-fix | Confirmatory mean | Confirmatory median | Delta mean |
|---|---:|---:|---:|---:|
| Macro-F1 | 0.952282 | 0.959583 | 0.959776 | 0.007301 |
| Accuracy | 0.963820 | 0.964899 | 0.964374 | 0.001079 |
| AUC-PR | 0.964511 | 0.954331 | 0.953057 | -0.010180 |

## Normal↔Hydrate errors

- Per seed: `{'41': 429, '42': 397, '73': 397, '104': 397, '137': 456}`
- Mean: `415.2` vs trusted pre-fix `407` (delta `+8.2`).
- Median: `397.0` vs trusted pre-fix `407` (delta `-10.0`).

## Interpretation guard

- This supports only the 3W FK-MAD classification A0 fixed-parameter confirmation.
- It does not support forecasting or protocol-change claims.
- Macro-F1 promotion gate passed; AUC-PR and Normal↔Hydrate tradeoffs should be disclosed with any write-up.
