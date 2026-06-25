# A0 vs A1 forecasting preprocessing decision (forecast_mase_repair_smoke_20260610T144402Z)

Scope: LSTM, horizon 7, multi-well, Ganymede + Volve, all-period and productive-filtered tracks.

## Decision

Do **not** promote `A1_missing_robust` as the global default preprocessing profile. Treat it as a mixed, dataset/track-specific variant.

Rationale: A1 improves some target metrics, but it also regresses others, including Ganymede productive-filtered MAE/MASE/R²/R²_prod and Volve all-period MASE. The MASE denominator repair itself is valid and should be kept independently from the A1 performance interpretation.

## Metric comparison

Lower is better for MAE/MASE; higher is better for R²/R²_prod. `delta = A1 - A0`.

| Dataset | Track | MAE Δ | MASE Δ | R² Δ | R²_prod Δ | A1 wins/losses |
|---|---|---|---|---|---|---|
| ganymede | all_period | -0.0509235 (A1_win) | -0.0625434 (A1_win) | 0.0233275 (A1_win) | 0.00878391 (A1_win) | 4/0 |
| ganymede | productive_filtered | 0.1495 (A1_loss) | 0.0813897 (A1_loss) | -0.11944 (A1_loss) | -0.0927494 (A1_loss) | 0/4 |
| volve | all_period | -1.94832 (A1_win) | 0.446732 (A1_loss) | 0.289754 (A1_win) | 0.289754 (A1_win) | 3/1 |
| volve | productive_filtered | -2.90421 (A1_win) | -1.52854 (A1_win) | 2.4034 (A1_win) | 2.4034 (A1_win) | 4/0 |

## Recommended use

- Keep A0 as the conservative/default profile for aggregate benchmark claims.
- Use A1 only as an ablation or track-specific candidate, not as a universal improvement claim.
- Report MASE from the repaired denominator path with `mase_uses_y_train=True` and denominator metadata included.

CSV companion: `reports/forecast_mase_repair_smoke_20260610T144402Z/a0_vs_a1_comparison.csv`
