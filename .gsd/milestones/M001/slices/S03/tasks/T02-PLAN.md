---
estimated_steps: 7
estimated_files: 3
---

# T02: Trainer with train loop, validation, and checkpointing

**Slice:** S03 — Training Engine & Experiment Tracking
**Milestone:** M001

## Description

Core training engine: epoch-based train/val loop with gradient clipping, early stopping, checkpoint save/load, and computational cost tracking. Every model runs through this.

## Steps

1. Create `src/offshore_dl/training/trainer.py` with `Trainer` class. Constructor takes `cfg` (OmegaConf), optional `device` override.
2. Implement `Trainer.fit(model, train_loader, val_loader, max_epochs, ...)`: inner loop iterates epochs → batches, calls `model.training_step(batch)`, backward, optimizer.step(). Gradient clipping via `torch.nn.utils.clip_grad_norm_` using `cfg.training.gradient_clip_val`.
3. Implement validation: after each epoch, iterate val_loader calling `model.validation_step(batch)`, aggregate predictions and targets, compute metrics via `MetricRegistry.compute()`.
4. Implement early stopping: monitor `val_loss`, stop if no improvement for `patience` epochs (from `cfg.training.early_stopping_patience`). Return best epoch index.
5. Implement checkpoint save/load: `save_checkpoint(model, optimizer, epoch, path)` and `load_checkpoint(model, optimizer, path)`. Save includes model state_dict, optimizer state_dict, epoch, best_val_loss.
6. Implement `CostTracker`: context manager measuring `wall_time_seconds`, `gpu_memory_peak_mb` (via `torch.cuda.max_memory_allocated` if available), `param_count` (from model). Returns dict of costs.
7. Add Trainer tests to `tests/test_training.py`: train DummyModel for a few epochs on synthetic data, verify loss decreases or stays reasonable, checkpoint saves and reloads, early stopping triggers correctly, CostTracker returns valid values.

## Must-Haves

- [ ] `Trainer.fit()` runs a complete train/val loop with gradient clipping
- [ ] Early stopping halts training when val_loss plateaus
- [ ] Checkpoint save/load round-trips correctly (model produces same output after reload)
- [ ] `CostTracker` returns wall_time_seconds and param_count
- [ ] `pytest tests/test_training.py -k "trainer" -v` passes

## Verification

- `pytest tests/test_training.py -k "trainer" -v --tb=short` — all trainer tests pass
- Checkpoint file exists after training
- Reloaded model produces identical output to pre-save model

## Inputs

- `src/offshore_dl/models/base.py` — BaseModel with training_step, validation_step from T01
- `src/offshore_dl/evaluation/metrics.py` — MetricRegistry.compute() from S02
- `configs/base.yaml` — training config section

## Expected Output

- `src/offshore_dl/training/trainer.py` — Trainer, CostTracker
- `tests/test_training.py` — trainer tests added
