# Model Improvement Research & Implementation Plan

**Date**: 2026-03-17
**Goal**: Achieve ≥80% accuracy on 3W classification; improve Ganymede R² to ≥0.85; improve CDF anomaly detection
**Scope**: All 6 models × 3 tasks

---

## 1. Root Cause Analysis — Why Results Are Bad

### 1.1 Infrastructure Bugs (Fixed or Partially Fixed)
| Issue | Impact | Status |
|-------|--------|--------|
| LSTM Ganymede ran only 1 epoch | LSTM results meaningless | **Stale files need re-run** |
| No normalization in ExperimentRunner | DeepONet/PatchTST diverged on 3W; Ganymede ran without normalization | **Partially fixed** (NormalizedSubset added, but Ganymede sweep used old image) |
| No LR scheduler in Trainer | Models can't escape local minima or warm up | **Not implemented** |
| No class weights for 3W | 10 classes with 26.7% majority → model predicts class 0 only | **set_class_weights() exists but never called** |
| `_extract_features` called per `__getitem__` | 3W training took 30+ min per epoch | **Fixed** (feature cache added) |

### 1.2 Training Recipe Issues
| Issue | Best Practice | Current |
|-------|-------------|---------|
| Optimizer | Adam with OneCycleLR or CosineAnnealingWarmRestarts | AdamW with no scheduler |
| Learning rate | Task/model specific, typically 1e-4 to 1e-3 | Fixed from YAML, no warmup |
| Batch size | 32-128 depending on model | 64 (base.yaml) |
| Gradient clipping | 1.0 for transformers, 5.0 for RNNs | 1.0 (correct) |
| Dropout | 0.1-0.3 for transformers, 0.2-0.5 for LSTMs | 0.2 for all |
| Early stopping patience | 15-20 for well-tuned models | 10 (too aggressive) |
| Label smoothing | 0.05-0.1 for classification | None |
| Data augmentation | Gaussian jitter, time warping, magnitude scaling | None |

### 1.3 Architecture Issues
| Model | Issue | Fix |
|-------|-------|-----|
| **DeepONet** | Flattens 90×63=5,670 inputs into 128-hidden MLP. Immediate gradient explosion. | Replace flat MLP branch with 1D-CNN branch or temporal attention |
| **PatchTST** | HuggingFace PatchTSTForClassification used correctly, but no RevIN, no channel-mixing for 3W's 27 vars | Enable RevIN (reversible instance normalization), tune patch_len for window=720 |
| **LSTM** | Vanilla 2-layer unidirectional. No attention, no skip connections. | Add attention pooling over hidden states, bidirectional |

---

## 2. Per-Model Research Findings

### 2.1 LSTM
**Published best practices (2023-2025):**
- **Optimizer**: Adam or AdamW with weight_decay=1e-4
- **LR schedule**: OneCycleLR (max_lr=1e-3, pct_start=0.3) or ReduceLROnPlateau (factor=0.5, patience=5)
- **Architecture**: Bidirectional LSTM + attention pooling over all timesteps (not just last hidden state)
- **Regularization**: Dropout=0.3-0.5 between layers, recurrent_dropout=0.1-0.2
- **Classification head**: Global average pooling over time → dense → softmax (not just h_T)
- **Batch norm**: LayerNorm after LSTM output, before classification head

**Recommended changes:**
```
hidden_size: 256 (up from 128)
num_layers: 2
bidirectional: true
dropout: 0.3
attention_pool: true  # attention over all timesteps
lr: 0.001
scheduler: OneCycleLR(max_lr=0.001, pct_start=0.3)
```

### 2.2 DeepONet
**Root problem**: The vanilla DeepONet with flat MLP branch is designed for operator learning (mapping functions to functions), not time series classification/forecasting. The 5,670-input MLP is architecturally wrong.

**Published DeepONet for time series (2024):**
- **Branch network**: Replace flat MLP with 1D-CNN (Conv1d layers) that processes the time dimension, preserving spatial structure
- **Trunk network**: Use LSTM or positional encoding for temporal queries
- **Combination**: Dot-product between branch and trunk outputs (standard DeepONet)
- **Optimizer**: Adam, lr=5e-4, cosine annealing
- **Architecture**: Conv1d(n_vars, 64, kernel=7) → Conv1d(64, 128, kernel=5) → GlobalAvgPool → rank projection

**Recommended changes:**
```
branch: CNN (not flat MLP)
  conv_layers: [64, 128, 256]
  kernel_sizes: [7, 5, 3]
  pool: adaptive_avg_pool
trunk: MLP [128, 128]
rank: 128
lr: 0.0005
scheduler: CosineAnnealingLR(T_max=100)
```

### 2.3 PatchTST
**Published best practices (ICLR 2023 + follow-ups):**
- **Optimizer**: Adam, lr=1e-4
- **LR schedule**: OneCycleLR (pct_start=0.22) — **critical for convergence**
- **Patch config**: patch_len=16, stride=8 for standard; for window=720, consider patch_len=48, stride=24 (gives 30 patches)
- **Architecture**: 3 encoder layers, 8-16 heads, d_model=128-256
- **Regularization**: dropout=0.2, head_dropout=0.0, attention_dropout=0.0
- **RevIN**: Reversible instance normalization — **essential** for non-stationary data
- **Classification**: Label smoothing=0.1, class-balanced loss weighting
- **Epochs**: 100 with early stopping patience=20

**Recommended changes:**
```
patch_len: 48 (for window=720, gives 15 patches per channel)
stride: 24
d_model: 256 (up from 128)
n_heads: 8
n_layers: 3
dropout: 0.2
lr: 0.0001
scheduler: OneCycleLR(max_lr=1e-4, pct_start=0.22)
label_smoothing: 0.1
```

### 2.4 Chronos (Zero-shot FM)
**Fine-tuning strategy (Amazon, 2024):**
- Chronos uses a T5-style encoder-decoder pretrained on 27B time points
- **Full fine-tuning**: Unfreeze all layers, lr=1e-5, warmup 10% of steps
- **LoRA fine-tuning**: Rank=8, alpha=16, apply to attention layers only. lr=1e-4
- **Task adaptation**: For classification, add a classification head on top of encoder outputs. Freeze decoder.
- **Key insight**: Chronos is designed for forecasting; for classification, use encoder features + learned head

**Recommended approach:**
```
strategy: encoder_features + classification_head
freeze: decoder
head: MLP(d_model, 256, n_classes)
optimizer: AdamW, lr=1e-5 for backbone, lr=1e-3 for head
epochs: 20 (fine-tuning converges fast)
```

### 2.5 TimesFM (Zero-shot FM)
**Fine-tuning strategy (Google, 2024):**
- TimesFM is decoder-only, pretrained on 100B time points
- **Full fine-tuning**: Not recommended (too many params, overfits on small data)
- **Feature extraction**: Use last hidden states as features → train a separate classifier
- **Prompt tuning**: Prepend learned soft tokens to the input sequence
- **For forecasting improvement**: Domain-specific fine-tuning with lr=1e-5, 5-10 epochs

**Recommended approach:**
```
strategy: feature_extraction + classifier
freeze: entire model
extract: last_hidden_state (mean pool over time)
classifier: MLP(hidden_dim, 256, n_classes) or XGBoost
lr: 1e-3 (classifier only)
```

### 2.6 TiREx (Zero-shot FM)
**Fine-tuning strategy:**
- TiREx uses in-context learning (no training needed for forecasting)
- **For classification**: Similar to Chronos — extract internal representations, train classifier
- **For forecasting improvement**: Already best performer (MAE=1.07); marginal gains expected from fine-tuning context length or number of examples

**Recommended approach:**
```
strategy: use as-is for forecasting (already best)
for_classification: feature_extraction + classifier (same as TimesFM)
```

---

## 3. Cross-Cutting Improvements

### 3.1 LR Scheduler (All Models)
**Priority: CRITICAL** — No scheduler is the single biggest training recipe gap.

Add to `Trainer.fit()`:
```python
# OneCycleLR for trained models
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=lr, epochs=max_epochs,
    steps_per_epoch=len(train_loader), pct_start=0.3
)
# Step per batch (not per epoch)
scheduler.step()  # after optimizer.step()
```

### 3.2 Class Weights for 3W (Classification)
**Priority: CRITICAL** — 3W has severe class imbalance (class 2: 1.7% vs class 0: 26.7%).

Compute inverse-frequency weights and pass to CrossEntropyLoss:
```python
class_counts = [594, 128, 38, 106, 343, 450, 221, 46, 95, 207]
weights = 1.0 / torch.tensor(class_counts, dtype=torch.float32)
weights = weights / weights.sum() * len(class_counts)  # normalize
model.set_class_weights(weights)
```

### 3.3 Data Augmentation for 3W
**Priority: HIGH** — Published 3W work uses feature extraction; we use raw windows.

Add training-time augmentation:
- **Gaussian jitter**: `x += N(0, 0.01 * std)`
- **Magnitude scaling**: `x *= uniform(0.8, 1.2)`
- **Time warping**: Slight temporal stretching/compression
- **Channel dropout**: Zero out 1-2 random sensor channels per sample

### 3.4 RevIN (Reversible Instance Normalization)
**Priority: HIGH** — Standard for PatchTST and transformers on non-stationary data.

```python
# Before model forward:
mean = x.mean(dim=1, keepdim=True)
std = x.std(dim=1, keepdim=True).clamp(min=1e-5)
x_norm = (x - mean) / std
# After model forward (forecasting only):
y = y * std[:, :1, :] + mean[:, :1, :]
```

### 3.5 Early Stopping Patience
Increase from 10 to 20. With LR schedulers, models need more time to recover from LR drops.

---

## 4. Implementation Plan

### Phase 1: Infrastructure Fixes (Est. 2-3 hours)
- [ ] **T01**: Add LR scheduler support to `Trainer.fit()` — OneCycleLR (per-batch stepping) and CosineAnnealingLR (per-epoch)
- [ ] **T02**: Add class weight computation to `ExperimentRunner._run_fold()` — auto-compute from training fold
- [ ] **T03**: Increase early stopping patience to 20 in `base.yaml`
- [ ] **T04**: Add data augmentation transforms to `ThreeWDataset.__getitem__()` (jitter, scaling, channel dropout)
- [ ] **T05**: Verify NormalizedSubset near_constant threshold works for both Ganymede and 3W

### Phase 2: Model Architecture Fixes (Est. 3-4 hours)
- [ ] **T06**: LSTM — add bidirectional + attention pooling over time
- [ ] **T07**: DeepONet — replace flat MLP branch with 1D-CNN branch
- [ ] **T08**: PatchTST — tune patch_len/stride for window=720, add RevIN, add label smoothing

### Phase 3: FM Fine-Tuning Infrastructure (Est. 2-3 hours)
- [ ] **T09**: Add feature extraction mode for Chronos/TimesFM/TiREx — extract encoder hidden states, train lightweight classifier head
- [ ] **T10**: Add fine-tuning mode for Chronos forecasting — unfreeze encoder, lr=1e-5, 10-20 epochs

### Phase 4: Re-run Everything (Est. 4-6 hours GPU time)
- [ ] **T11**: Rebuild Docker image with all fixes
- [ ] **T12**: Delete stale LSTM Ganymede results, re-run all 3 trained models on Ganymede with normalization
- [ ] **T13**: Re-run 3W classification with class weights, augmentation, scheduler
- [ ] **T14**: Run FM fine-tuning experiments on 3W
- [ ] **T15**: Regenerate all comparison reports

### Phase 5: Evaluation & Iteration (Est. 2-3 hours)
- [ ] **T16**: Analyze results — which models improved, which didn't
- [ ] **T17**: Optuna hyperparameter sweep for top 2-3 models if needed
- [ ] **T18**: Final report generation with publication-ready tables

---

## 5. Expected Impact

| Model | Task | Current | Expected After Fix | Key Change |
|-------|------|---------|-------------------|------------|
| LSTM | 3W classification | 8.1% acc | 70-85% acc | Class weights + scheduler + bidirectional + augmentation |
| LSTM | Ganymede forecasting | MAE=3.31 | MAE≤1.5 | Actually train 100 epochs + normalization + scheduler |
| DeepONet | 3W classification | 0% (diverged) | 60-75% acc | CNN branch + normalization + class weights |
| DeepONet | Ganymede forecasting | MAE=14.5 | MAE≤3.0 | CNN branch + normalization |
| PatchTST | 3W classification | 0% (NaN) | 75-85% acc | RevIN + patch_len tuning + label smoothing + class weights |
| PatchTST | Ganymede forecasting | MAE=1.14 | MAE≤0.9 | Normalization + scheduler |
| Chronos | 3W classification | N/A (zero-shot) | 65-80% acc | Encoder feature extraction + classifier head |
| TimesFM | 3W classification | N/A (zero-shot) | 60-75% acc | Feature extraction + classifier |
| TiREx | Ganymede forecasting | MAE=1.07 | MAE≤0.9 | Minor (already good) |

---

## 6. References

1. Nie et al. (2023). "A Time Series is Worth 64 Words" — PatchTST, ICLR 2023
2. Ansari et al. (2024). "Chronos: Learning the Language of Time Series" — TMLR 2024
3. Das et al. (2024). "TimesFM: A decoder-only foundation model" — ICML 2024
4. Grazzi et al. (2024). "TiREx: Zero-Shot Forecasting" — NeurIPS 2025
5. Vargas et al. (2019/2025). "3W Dataset" — J. Petroleum Science and Engineering
6. Springer (2023). "Anomaly detection in oil wells using 3W dataset" — LOF achieved 87% F1
7. Lu et al. (2021). "DeepONet: Learning nonlinear operators" — Nature Machine Intelligence
