---
estimated_steps: 5
estimated_files: 3
---

# T01: DeepONetModel implementation for all 3 tasks

**Slice:** S05 — Time-Dependent DeepONet
**Milestone:** M001

## Description

Implement the Time-Dependent DeepONet as a BaseModel subclass. DeepONet decomposes operator learning into a branch network (encodes the input function — sensor history) and a trunk network (encodes the query/output locations). The output is a bilinear combination (inner product) of branch and trunk embeddings.

Adaptation for our 3 tasks:
- **Forecasting**: Branch encodes the input window. Trunk encodes horizon query positions (t=1..H). Output is forecast values at each query position.
- **Anomaly**: Branch encodes the input window. Trunk encodes (timestep, variable) reconstruction query positions. Output is reconstructed sensor values.
- **Classification**: Branch encodes the input window. A classification head replaces the trunk — the branch embedding is projected to class logits directly (DeepONet structure applied as a feature extractor).

## Steps

1. Read `base.py` and `lstm.py` for interface pattern
2. Implement branch network: MLP that takes flattened input `(batch, window*n_vars)` → `(batch, rank)` embedding
3. Implement trunk network: MLP that takes query positions → `(n_queries, rank)` embedding. For forecasting: `n_queries=horizon`, positions are normalized timestep values. For anomaly: `n_queries=window*n_vars`, positions are (t, v) coordinates.
4. Implement output combination: `output = branch_emb @ trunk_emb.T` giving `(batch, n_queries)` values. For classification: replace trunk with linear head `(rank → n_classes)`.
5. Write tests for all 3 tasks covering forward shape, training_step, predict

## Must-Haves

- [ ] DeepONetModel inherits BaseModel, implements forward + configure_optimizers
- [ ] Classification: `(B, 720, 27)` → `(B, 10)` logits
- [ ] Forecasting: `(B, 90, 63)` → `(B, 30)` predictions
- [ ] Anomaly: `(B, 48, 11)` → `(B, 48, 11)` reconstruction
- [ ] Branch and trunk are configurable MLPs (hidden sizes, dropout, activation)
- [ ] Loss decreases over a few training steps (convergence sanity check)

## Verification

- `pytest tests/test_deeponet.py -v` — all tests pass
- `pytest tests/ -v` — full suite green

## Inputs

- `src/offshore_dl/models/base.py` — BaseModel ABC
- `src/offshore_dl/models/lstm.py` — Reference for the 3-task pattern
- `configs/models/deeponet.yaml` — Architecture config

## Expected Output

- `src/offshore_dl/models/deeponet.py` — Complete DeepONetModel
- `tests/test_deeponet.py` — Unit tests for all 3 tasks
