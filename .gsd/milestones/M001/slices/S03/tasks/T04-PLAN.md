---
estimated_steps: 5
estimated_files: 6
---

# T04: Model configs, exports, and integration smoke test

**Slice:** S03 — Training Engine & Experiment Tracking
**Milestone:** M001

## Description

Create model config templates for downstream slices, finalize exports, and run a full integration smoke test proving DummyModel goes through the complete ExperimentRunner → Trainer → MLflow → Optuna pipeline.

## Steps

1. Create `configs/models/lstm.yaml` with model architecture params (hidden_size, num_layers, dropout) and Optuna search space (suggest ranges for each).
2. Create `configs/models/deeponet.yaml` with architecture params (branch/trunk networks, activation, rank) and search space.
3. Create `configs/models/patchtst.yaml` with architecture params (patch_len, d_model, n_heads, n_layers) and search space.
4. Update `src/offshore_dl/models/__init__.py` and `src/offshore_dl/training/__init__.py` with clean exports. Verify `from offshore_dl.models import BaseModel, DummyModel` and `from offshore_dl.training import Trainer, ExperimentRunner` work.
5. Run full test suite `pytest tests/ -v --tb=short` to confirm all existing + new tests pass. If any failures, fix them.

## Must-Haves

- [ ] Model config YAMLs exist for LSTM, DeepONet, PatchTST with valid architecture params and Optuna search spaces
- [ ] All package imports work: `from offshore_dl.models import BaseModel, DummyModel`; `from offshore_dl.training import Trainer, ExperimentRunner`
- [ ] `pytest tests/ -v` — full suite passes

## Verification

- `pytest tests/ -v --tb=short` — all tests pass
- `python -c "from offshore_dl.models import BaseModel, DummyModel; from offshore_dl.training import Trainer, ExperimentRunner; print('OK')"` outputs OK

## Inputs

- T01, T02, T03 outputs
- `configs/base.yaml` — existing config pattern

## Expected Output

- `configs/models/lstm.yaml` — LSTM model config template
- `configs/models/deeponet.yaml` — DeepONet model config template
- `configs/models/patchtst.yaml` — PatchTST model config template
- Updated `__init__.py` exports
