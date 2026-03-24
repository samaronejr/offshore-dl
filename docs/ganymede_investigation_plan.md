# Ganymede Forecasting — Investigation & Next Steps Plan

**Date:** 2026-03-24
**Status:** Investigation complete. Decision needed before re-running.

---

## Root Cause Analysis

### What Happened
The audit fix C2 (commit `d0195f6`) corrected target column alignment in `GanymedeDataset`:
- **Old code**: Computed target column index from **original** parquet column order (`ALLOC_GAS_VOL_SM3` at index 0), then used it to index into **sorted** columns — accidentally reading `ALLOC_GAS_VOL_MMSCF` (sorted index 0).
- **New code**: Computes target index **after** sorting — correctly reads `ALLOC_GAS_VOL_SM3` (sorted index 6).

### The Data Issue
| Column | Unit | Preprocessing | Range (processed) | Variance |
|--------|------|--------------|-------------------|----------|
| `ALLOC_GAS_VOL_SM3` | ln(1 + cubic meters) | **log1p** transformed | 5–15 | std ≈ 2 |
| `ALLOC_GAS_VOL_MMSCF` | Million std cubic ft | **Not** transformed | 0–128 | std ≈ 13 |

Both measure the same physical quantity (daily gas production) in different units:
- Raw: `SM3 = MMSCF × 28,316.85` (exact unit conversion)
- After preprocessing: `processed_SM3 = ln(1 + raw_SM3)` — compressed to range ~5–15

The `ganymede.yaml` config specifies `log_transform_columns: ["ALLOC_GAS_VOL_SM3"]` and `target_column: "ALLOC_GAS_VOL_SM3"`. This means the target is on a **log scale** — very compressed dynamic range where small prediction errors in log-space translate to large relative errors.

### Impact on Results
| Model | Old R²p (wrong col: MMSCF) | New R²p (correct col: log SM3) |
|-------|---------------------------|-------------------------------|
| TimesFM | 0.826 | 0.061 |
| TiRex | 0.822 | 0.068 |
| Chronos | 0.734 | 0.060 |
| PatchTST | 0.590 | −0.609 |
| LSTM | −0.032 | −0.303 |
| DeepONet | −5.565 | −0.162 |

All R²p collapsed because the log-transformed target has very low variance — even small absolute errors yield negative R².

---

## Options

### Option A: Switch target to MMSCF (Recommended)
**Change** `target_column` in `ganymede.yaml` from `ALLOC_GAS_VOL_SM3` to `ALLOC_GAS_VOL_MMSCF`.

**Pros:**
- Raw production volume — directly interpretable (million cubic feet per day)
- Sufficient variance for meaningful R² discrimination between models
- Standard in production forecasting literature (volumes, not log-volumes)
- The old results (before C2 fix) were accidentally using this column and were reasonable

**Cons:**
- Need to re-run all Ganymede experiments
- Highly right-skewed distribution (may benefit from normalization)

### Option B: Keep SM3 but remove log transform
**Remove** `ALLOC_GAS_VOL_SM3` from `log_transform_columns` in config.

**Pros:**
- Keeps the configured target column
- SM3 has physical meaning (cubic meters)

**Cons:**
- Raw SM3 range [0, 3.6M] — very large scale, needs careful normalization
- MMSCF is more standard in industry reporting

### Option C: Keep log-SM3, adjust evaluation
**Keep** current setup but evaluate in original scale (exp transform predictions before R²).

**Pros:**
- No re-running needed
- Log-scale errors are percentage-like (useful for production planning)

**Cons:**
- R² on log-scale is misleading (variance is too low)
- Need custom metric implementation
- Back-transformed R² may differ from literature conventions

### Option D: Forecast MMSCF, add EMA features for MMSCF
**Switch to MMSCF** and ensure EMA lag features are computed from MMSCF (not from log-SM3).

**Pros:**
- Clean feature engineering: input features and target on same scale
- Most scientifically rigorous

**Cons:**
- Need to check if EMA features in the dataset are SM3-based or MMSCF-based

---

## Recommended Plan

### Phase 1: Data Fix (30 min)
1. Change `target_column` to `ALLOC_GAS_VOL_MMSCF` in `ganymede.yaml`
2. Verify EMA features exist for MMSCF (they do: `ALLOC_GAS_VOL_MMSCF_ema_7/14/30/90`)
3. Re-run Ganymede preprocessing (or confirm MMSCF doesn't need it)
4. Quick local sanity check: load dataset, verify target range/variance

### Phase 2: Re-run on HPC (6–8 hrs)
Submit `slurm_ganymede.sh` — all 6 models × 4 horizons × multi-well + per-well

### Phase 3: Update Paper (1 hr)
- New Ganymede table with MMSCF results
- Update figure with R²p curves
- Note in Methods: "Gas production volume in MMSCF (million standard cubic feet)"
- Explain in Discussion: why MMSCF over SM3

### Phase 4: Statistical Tests (5 min)
Re-run Friedman/Nemenyi with new Ganymede fold-level results

---

## Key Research Insights

From the literature search:

1. **Non-stationarity is the main DL challenge for production forecasting** — <cite>GAS-Norm (CIKM 2024)</cite> shows DNNs fail in non-stationary settings. Gas production has well-level decline curves and shutdown periods that create distributional shift.

2. **Target normalization matters** — z-score normalization excluding shutdowns (which we already do) is the right approach for MMSCF. The existing `target_mean`/`target_std` mechanism in `experiment.py` handles this.

3. **Multi-well heterogeneity** — the 7 Ganymede wells have very different production profiles (Z01Z: 2185 productive days, Z08: 844). Per-well evaluation is essential alongside multi-well.

4. **Feature engineering** — EMA lag features (7/14/30/90 day) capture trend information. The existing preprocessing already provides these for MMSCF.

5. **Bi-LSTM + attention and Informer architectures** perform well on gas production — our LSTM already uses this pattern. The issue was the target column, not the architecture.

---

## Timeline
- Phase 1: Immediate (before next HPC submission)
- Phase 2: Submit alongside HPO jobs if nodes available
- Phase 3: After Phase 2 results land
- Phase 4: With Phase 3
