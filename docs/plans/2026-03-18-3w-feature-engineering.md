# 3W Classification: Feature Engineering Approach

**Date**: 2026-03-18
**Goal**: Achieve ≥80% accuracy on 3W event classification
**Key insight**: Published 3W literature achieves 87-95% F1 using statistical feature extraction + classical ML, not raw-window deep learning.

---

## 1. Why Raw Windows Don't Work

Our current approach feeds 720-timestep × 27-sensor windows directly to neural networks. This fails because:

1. **Dimensionality**: 720×27 = 19,440 input features per sample — far too many for 208k samples
2. **Near-constant channels**: 18 of 27 sensors are all-NaN ESTADO columns padded with zeros
3. **Scale variance**: Pressure sensors range 0-1.5e7 Pa; temperature sensors range 0-200°C
4. **Temporal redundancy**: 720 timesteps at 1Hz contains massive redundancy — the event signature is in statistical patterns (trends, variance changes), not individual readings

## 2. What the Published Literature Does

### Fernandes Junior et al. (2024) — LOF, F1=95.1%
- Used 3W Dataset 2.0.0 (same as ours)
- Extracted **6 statistical features per sensor**: median, mean, std, variance, max, min
- Used `tsfresh` with MinimalFCParameters
- LOF classifier with sliding window approach
- Average F1 score: **0.9511** across 9 anomaly types

### Fernandes Junior et al. (2023) — LOF, F1=87.0%
- Same 3W dataset, used `tsfresh` with minimal features
- 6 features × N sensors = compact feature vector per window
- LOF achieved 87% F1 on real instances with feature extraction
- Feature extraction improved results vs raw data

### Vargas et al. (2019) — Original 3W benchmark
- Isolation Forest and OCSVM baselines
- Used basic statistical summaries per sensor channel
- Established the feature extraction baseline approach

## 3. Implementation Plan

### Phase A: Feature Extractor (Est. 1-2 hours)

Create `offshore_dl/data/feature_extractor.py`:

```python
def extract_window_features(window: np.ndarray) -> np.ndarray:
    """Extract statistical features from a (720, n_vars) window.
    
    Per-sensor features (6 × n_vars):
      - mean, std, min, max, median, skewness
    
    Per-sensor temporal features (4 × n_vars):
      - linear_trend_slope, mean_abs_change, 
        count_above_mean, longest_strike_above_mean
    
    Cross-sensor features (3):
      - correlation matrix eigenvalues (top 3)
    
    Returns: 1D feature vector (~270 features for 27 sensors)
    """
```

Key features per sensor (matching published 3W work):
| Feature | Purpose |
|---------|---------|
| mean | Central tendency |
| std | Variability (key for anomaly) |
| min/max | Range (detects extreme events) |
| median | Robust central tendency |
| skewness | Distribution asymmetry |
| slope | Linear trend (detects drifts) |
| mean_abs_change | Temporal variability |
| count_above_mean | Shape of distribution |
| longest_strike_above_mean | Sustained deviations |
| number_peaks | Event pattern detection |

### Phase B: Feature-Based Dataset (Est. 1 hour)

Create `ThreeWFeatureDataset` that:
1. Loads 3W windows exactly as current `ThreeWDataset`
2. Applies `extract_window_features()` to each window
3. Returns `(feature_vector, label, metadata)` — feature_vector is ~270D, not 19,440D
4. Caches extracted features for speed

### Phase C: Classifier Models (Est. 1 hour)

Add lightweight classifiers that work on feature vectors:

1. **XGBoost** (top priority — best on tabular data):
   - `XGBClassifier(n_estimators=500, max_depth=8, learning_rate=0.05)`
   - With class weights via `scale_pos_weight` or `sample_weight`

2. **Random Forest** (baseline):
   - `RandomForestClassifier(n_estimators=500, class_weight='balanced')`

3. **LSTM on features** (hybrid):
   - Same LSTM architecture but input is 1×270 instead of 720×27
   - Much faster training, better convergence

4. **MLP** (neural baseline):
   - Simple feedforward: 270 → 512 → 256 → 10
   - With BatchNorm + dropout

### Phase D: Run & Evaluate (Est. 1-2 hours)

1. Extract features for all 208k windows (parallelizable)
2. Train XGBoost + RF + MLP with class weights
3. Compare against raw-window LSTM (15.2% baseline)
4. Regenerate comparison reports

### Phase E: Optional — Hybrid Deep Learning (if needed)

If XGBoost doesn't hit 80%, try:
- **1D-CNN on raw windows**: Conv1d with global pooling (lightweight, preserves temporal patterns)
- **tsfresh comprehensive features**: ~800 features per sensor with built-in selection

## 4. Expected Results

| Method | Expected Accuracy | Rationale |
|--------|------------------|-----------|
| XGBoost + statistical features | **80-90%** | Published LOF gets 87-95% F1 with same features |
| Random Forest + features | **75-85%** | Standard baseline for tabular |
| MLP + features | **70-80%** | Neural net on compact features |
| Current LSTM + raw windows | 15.2% | Baseline (too many dimensions) |

## 5. References

1. Fernandes Junior et al. (2024). "Detection of unexpected events in oil wells" — LOF F1=95.1% on 3W 2.0
2. Fernandes Junior et al. (2023). "Anomaly detection in oil-producing wells" — LOF F1=87.0% with tsfresh features
3. Vargas et al. (2019). "A realistic and public dataset with rare undesirable real events in oil wells"
4. Christ et al. (2018). "tsfresh — Time Series Feature Extraction on basis of Scalable Hypothesis Tests"
