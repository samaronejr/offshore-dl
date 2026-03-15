---
estimated_steps: 5
estimated_files: 3
---

# T01: LSTMModel implementation for all 3 tasks

**Slice:** S04 — LSTM Baseline (End-to-End Proof)
**Milestone:** M001

## Description

Implement the LSTM model as the first real BaseModel subclass. Multi-layer LSTM encoder shared across all 3 tasks, with task-specific output heads: classification logits (3W), forecast values (Ganymede), reconstruction (CDF anomaly).

## Steps

1. Read `src/offshore_dl/models/base.py` and `dummy.py` to follow the established interface pattern
2. Implement `LSTMModel(BaseModel)` in `src/offshore_dl/models/lstm.py`:
   - Constructor takes `task, n_vars, hidden_size, num_layers, dropout, bidirectional, n_classes, horizon, window_size, lr, weight_decay`
   - LSTM encoder: `nn.LSTM(n_vars, hidden_size, num_layers, batch_first=True, dropout=dropout, bidirectional=bidirectional)`
   - Classification head: use final hidden state → `nn.Linear(hidden_dim, n_classes)` → logits
   - Forecasting head: use final hidden state → `nn.Linear(hidden_dim, horizon)`
   - Anomaly head: use full sequence output → `nn.Linear(hidden_dim, n_vars)` → `(B, window, n_vars)` reconstruction
   - `hidden_dim = hidden_size * (2 if bidirectional else 1)`
3. Implement `configure_optimizers(cfg)` → AdamW with lr and weight_decay from config
4. Export from `__init__.py`
5. Write tests in `tests/test_lstm.py`: forward shape, training_step returns scalar loss, validation_step returns dict, predict returns correct shape — for all 3 tasks

## Must-Haves

- [ ] LSTMModel inherits BaseModel and implements forward + configure_optimizers
- [ ] Classification forward: `(B, 720, 27)` → `(B, 10)` logits
- [ ] Forecasting forward: `(B, 90, 63)` → `(B, 30)` values
- [ ] Anomaly forward: `(B, 48, 11)` → `(B, 48, 11)` reconstruction
- [ ] training_step returns scalar loss for all 3 tasks
- [ ] predict returns correct shapes for all 3 tasks
- [ ] Tests pass for all 3 task variants

## Verification

- `pytest tests/test_lstm.py -v` — all tests pass
- `pytest tests/ -v` — full suite green

## Inputs

- `src/offshore_dl/models/base.py` — BaseModel ABC interface
- `src/offshore_dl/models/dummy.py` — Reference implementation pattern
- `configs/models/lstm.yaml` — Architecture defaults

## Expected Output

- `src/offshore_dl/models/lstm.py` — Complete LSTMModel implementation
- `src/offshore_dl/models/__init__.py` — Updated exports
- `tests/test_lstm.py` — LSTM-specific test suite
