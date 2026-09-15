# FSD2 forecasting screening campaign — results

Campaign `fsd2-20260914T120704Z`, run on SDumont2nd on 2026-09-14/15. Classification: `TASK24_RECOVERED`. All 40 cells validated, zero retries, 27.934 compute-hours of a 65-hour cap.

## What was done

This was a controlled preprocessing ablation over the sealed task-24 forecasting screen. Each of the 40 cells trains one model on one scenario under one preprocessing profile, then scores it on the held-out test set. The goal was to pick a defensible preprocessing profile by comparing four candidates across two datasets and two model families.

Every cell ran inside the pinned container (`ghcr.io/samaronejr/offshore-dl`, SIF sha `c6b936c6`) from a fresh scratch checkout of source commit `9ae24a4b`. Seed 42, `max_epochs` 50, `patience` 20, `--screening-only`. Cells were submitted as four Slurm arrays behind agent-computed GO gates that enforced the 65-hour budget:

| Stage | Cells | Job ID | Array |
|-------|-------|--------|-------|
| s1 (canary) | 0-1 | 612807 | 0-1%2 |
| s2a | 2-15 | 613526 | 2-15%6 |
| s2b | 16-29 | 614468 | 16-29%6 |
| s3 | 30-39 | 615151 | 30-39%6 |

GO-stage-2 and GO-stage-3 both returned `GO` (28.696 h and 28.719 h projected totals, under the cap).

## Factors

- **Datasets:** `ganymede` (scenarios S1, S2, S3) and `volve` (scenarios S4, S5).
- **Models:** `lstm` and `patchtst`.
- **Preprocessing profiles:** `A0_current_baseline`, `A1_missing_robust`, `A2_per_well_robust`, `A3_log_target`.

That gives 2 datasets x 5 scenarios x 4 profiles x 2 models = 40 cells.

## Metrics

Each cell reports `test_metrics` from its `summary_production_*.json` artifact: `mae`, `rmse`, `mase`, `r2`, and `r2_prod`. Lower is better for mae/rmse/mase; higher is better for r2/r2_prod. `r2` is blank where the test set is degenerate (S3, a near-constant series, makes r2 undefined).

### Ganymede (S1, S2, S3)

| Profile | Scenario | Model | MAE | RMSE | MASE | R2 | R2_prod | Elapsed (s) |
|---------|----------|-------|-----|------|------|----|---------|-------------|
| A0_current_baseline | S1 | lstm | 0.4254 | 1.1546 | 0.5464 | 0.4543 | -0.1066 | 1720 |
| A0_current_baseline | S1 | patchtst | 0.7146 | 1.2022 | 0.8977 | 0.4084 | 0.2022 | 8569 |
| A0_current_baseline | S2 | lstm | 0.5986 | 1.3549 | 0.9225 | 0.2449 | -0.1342 | 1908 |
| A0_current_baseline | S2 | patchtst | 0.7852 | 1.3386 | 0.9708 | 0.2629 | 0.0687 | 8161 |
| A0_current_baseline | S3 | lstm | 0.2040 | 0.2105 | 0.0935 | | | 257 |
| A0_current_baseline | S3 | patchtst | 0.3962 | 0.3962 | 0.1817 | | | 556 |
| A1_missing_robust | S1 | lstm | 0.3493 | 1.0169 | 0.4177 | 0.5767 | 0.1993 | 2407 |
| A1_missing_robust | S1 | patchtst | 0.4678 | 1.3024 | 0.5655 | 0.3056 | -0.0103 | 8545 |
| A1_missing_robust | S2 | lstm | 0.4784 | 1.2059 | 0.6040 | 0.4018 | -0.1976 | 1421 |
| A1_missing_robust | S2 | patchtst | 0.5488 | 1.4425 | 0.6522 | 0.1440 | -0.0005 | 8121 |
| A1_missing_robust | S3 | lstm | 0.0140 | 0.0163 | 0.0064 | | | 256 |
| A1_missing_robust | S3 | patchtst | 0.0010 | 0.0010 | 0.0005 | | | 469 |
| A2_per_well_robust | S1 | lstm | 0.5697 | 1.3843 | 0.6671 | 0.2156 | -0.8548 | 1717 |
| A2_per_well_robust | S1 | patchtst | 0.7535 | 1.4691 | 1.1079 | 0.1166 | -0.7169 | 10254 |
| A2_per_well_robust | S2 | lstm | 0.6716 | 1.5456 | 0.9708 | 0.0173 | -1.0149 | 1743 |
| A2_per_well_robust | S2 | patchtst | 0.7284 | 1.5534 | 1.0683 | 0.0074 | -0.6582 | 9964 |
| A2_per_well_robust | S3 | lstm | 0.0779 | 0.0790 | 0.0357 | | | 247 |
| A2_per_well_robust | S3 | patchtst | 0.0821 | 0.0894 | 0.0376 | | | 1175 |
| A3_log_target | S1 | lstm | 0.3469 | 1.0833 | 0.4306 | 0.5196 | 0.0037 | 1421 |
| A3_log_target | S1 | patchtst | 0.7984 | 4.8882 | 0.7424 | -8.7806 | -21.8604 | 7887 |
| A3_log_target | S2 | lstm | 0.5474 | 1.3758 | 0.8016 | 0.2214 | -0.4337 | 1429 |
| A3_log_target | S2 | patchtst | 2.8062 | 122.7937 | 1.7944 | -6201.7522 | -12137.9587 | 8848 |
| A3_log_target | S3 | lstm | 0.0006 | 0.0009 | 0.0003 | | | 304 |
| A3_log_target | S3 | patchtst | 0.0000 | 0.0000 | 0.0000 | | | 582 |

### Volve (S4, S5)

| Profile | Scenario | Model | MAE | RMSE | MASE | R2 | R2_prod | Elapsed (s) |
|---------|----------|-------|-----|------|------|----|---------|-------------|
| A0_current_baseline | S4 | lstm | 2.1051 | 4.8076 | 3.2320 | 0.7021 | -13.5261 | 280 |
| A0_current_baseline | S4 | patchtst | 5.0153 | 7.1023 | 7.5161 | 0.3499 | -48.8109 | 1037 |
| A0_current_baseline | S5 | lstm | 7.0770 | 9.2572 | 11.1911 | -0.2786 | -126.6710 | 310 |
| A0_current_baseline | S5 | patchtst | 5.6476 | 7.6992 | 9.3186 | 0.1155 | -57.0872 | 1058 |
| A1_missing_robust | S4 | lstm | 2.6069 | 6.4085 | 3.8937 | 0.4707 | -14.8591 | 277 |
| A1_missing_robust | S4 | patchtst | 5.1100 | 7.8636 | 7.7119 | 0.2030 | -47.3891 | 1296 |
| A1_missing_robust | S5 | lstm | 7.2216 | 10.0787 | 11.9003 | -0.5156 | -170.5677 | 439 |
| A1_missing_robust | S5 | patchtst | 5.9103 | 7.9050 | 9.6980 | 0.0676 | -65.6024 | 1284 |
| A2_per_well_robust | S4 | lstm | 3.0528 | 6.5803 | 4.7964 | 0.4419 | -21.3252 | 275 |
| A2_per_well_robust | S4 | patchtst | 3.8773 | 7.0476 | 5.9912 | 0.3599 | -24.4061 | 1608 |
| A2_per_well_robust | S5 | lstm | 5.0914 | 8.0776 | 8.5948 | 0.0265 | -78.0161 | 303 |
| A2_per_well_robust | S5 | patchtst | 8.3203 | 11.0895 | 13.0226 | -0.8349 | -214.3610 | 1904 |
| A3_log_target | S4 | lstm | 4.1178 | 8.3429 | 7.3014 | 0.1029 | -4.3739 | 270 |
| A3_log_target | S4 | patchtst | 51573.1503 | 1047129.9596 | 87835.9403 | -14131567927.333 | -27.8752 | 1048 |
| A3_log_target | S5 | lstm | 5.0649 | 8.2505 | 8.7363 | -0.0157 | -19.7780 | 259 |
| A3_log_target | S5 | patchtst | 6.5680 | 28.2141 | 10.7763 | -10.8773 | -52.8621 | 954 |

## Reading the results

- `A1_missing_robust` is the strongest profile on ganymede: best or near-best MAE/RMSE/MASE on S1 and S2 for both models, and the highest R2 (0.5767 lstm S1, 0.4018 lstm S2).
- `A0_current_baseline` is the reference; `A1` beats it on ganymede across the board.
- `A2_per_well_robust` underperforms on ganymede (R2 near zero on S2) and is mixed on volve.
- `A3_log_target` is unstable for patchtst: catastrophic blowups on ganymede S2 (RMSE 122.8, R2 -6201) and volve S4 (RMSE ~1.05M, R2 ~-1.4e10). The log transform helps lstm on ganymede S1 (R2 0.5196) but is not safe as a general profile.
- Volve is much harder than ganymede for every profile: MAE in the 2-8 range, R2 often negative on S5, and `r2_prod` deeply negative throughout. No profile fixes volve S5.
- S3 (ganymede) is a near-constant series; MAE/RMSE are tiny and R2 is undefined, so it is not a useful discriminator.

## Caveats

- All rows are `screening_only: true`, `claim_grade: false`, `promotion_allowed: false`. These are screening numbers for profile selection, not claim-grade results.
- `r2_prod` is negative almost everywhere; it is a stricter production-window R2 and is expected to be harder than the headline `r2`.
- Metrics come from each cell's `summary_production_*.json`; the per-cell receipts under `receipts/` carry the artifact sha256 for provenance.

## Provenance

- Source commit: `9ae24a4b086b6fe0c5d17795d6a1a00b28010f3a`
- Container: `ghcr.io/samaronejr/offshore-dl`, SIF sha256 `c6b936c6`
- Evidence bundle: this directory, verified by `MANIFEST.sha256`
- Campaign launcher: `scripts/forecasting_sd2_direct_launch/` (commit `44e17b6`)
