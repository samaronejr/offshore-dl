---
estimated_steps: 6
estimated_files: 4
---

# T01: BaseModel ABC and DummyModel

**Slice:** S03 — Training Engine & Experiment Tracking
**Milestone:** M001

## Description

Define the model contract that all 6 architectures must follow, and implement a minimal DummyModel that proves the interface works for all 3 task types (classification, forecasting, anomaly). This establishes the stable surface downstream model slices code against.

## Steps

1. Create `src/offshore_dl/models/base.py` with `BaseModel(nn.Module, ABC)`. Abstract methods: `forward(x) → tensor`, `training_step(batch) → loss_tensor`, `validation_step(batch) → dict(loss, predictions, targets)`, `configure_optimizers(cfg) → optimizer`, `predict(batch) → predictions_tensor`. Concrete property: `task` (set in __init__). Concrete method: `get_loss_fn()` dispatching by task type.
2. Implement loss dispatch: `"classification"` → `CrossEntropyLoss(weight=class_weights)`, `"forecasting"` → `MSELoss()`, `"anomaly"` → `MSELoss()` (reconstruction error). Class weights optionally passed in config.
3. Create `src/offshore_dl/models/dummy.py` with `DummyModel(BaseModel)`. Architecture: `nn.Linear(n_vars, output_dim)` with global average pooling over the time dimension. For classification: output_dim = n_classes, softmax prediction. For forecasting: output_dim = horizon. For anomaly: output_dim = n_vars * window_size, reshape to reconstruction.
4. Implement `model_summary(model) → dict` utility returning `param_count`, `trainable_params`, `model_size_mb`.
5. Write initial tests in `tests/test_training.py`: DummyModel forward pass for each task type, loss computation, predict method, model_summary output.
6. Update `src/offshore_dl/models/__init__.py` with exports.

## Must-Haves

- [ ] `BaseModel` defines abstract interface with forward, training_step, validation_step, configure_optimizers, predict
- [ ] `DummyModel` produces valid loss for classification (CrossEntropy), forecasting (MSE), anomaly (MSE)
- [ ] `model_summary()` returns param_count and model_size_mb
- [ ] `pytest tests/test_training.py -k "dummy" -v` passes

## Verification

- `pytest tests/test_training.py -k "dummy" -v --tb=short` — all DummyModel tests pass
- DummyModel.training_step() returns scalar loss tensor
- DummyModel.predict() returns tensor of correct shape

## Inputs

- `src/offshore_dl/data/base.py` — BaseDataset return format: `(Tensor, target, metadata)`
- D#1: 10 classes for 3W classification
- D#2: CDF anomaly via reconstruction error
- D#12: Normalization deferred to training time

## Expected Output

- `src/offshore_dl/models/base.py` — BaseModel ABC
- `src/offshore_dl/models/dummy.py` — DummyModel for testing
- `tests/test_training.py` — initial training tests
