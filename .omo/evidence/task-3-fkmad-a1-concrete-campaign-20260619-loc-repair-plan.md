# Todo 3 FK-MAD LOC repair plan

## Scope
- Edit `src/offshore_dl/models/fkmad.py`.
- Add one cohesive module under `src/offshore_dl/models/` if needed.
- Do not touch Todo 2 analysis/confirmatory files or unrelated dirty worktree changes.

## Behavior lock
Baseline test command completed before edits: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -p no:cacheprovider tests/test_fkmad.py -q`.
Baseline pure LOC was recorded in `task-3-fkmad-a1-concrete-campaign-20260619-loc-repair-loc-before.txt`; `fkmad.py` is 266 pure LOC and must be brought under 250.

## Split responsibility
Extract the FK-MAD input-normalization mode mechanics into `src/offshore_dl/models/fkmad_input_norm.py`:
- Owns `InputNormMode`, allowed mode constants, the gated logit initializer, gate parameter registration, and tensor normalization/blending.
- `fkmad.py` continues to own model architecture, task validation, hyperparameters, Mamba blocks, pooling, and classifier head.

## Why behavior is preserved
- Default `input_norm_mode="instance"` remains unchanged.
- `off` returns the original input tensor unchanged.
- `gated` still registers one scalar parameter initialized to `torch.tensor(2.944439)` and computes `alpha * instance_normalize(x) + (1 - alpha) * x` with `alpha = sigmoid(logit)`.
- Existing tests already lock default/instance parity, off mode, gated alpha range/blend, output shapes, and invalid mode; the same tests will be rerun after the split.

## Slop categories addressed
- Oversized module: split one cohesive responsibility out of `fkmad.py`.
- Needless abstraction risk: keep only functions with multiple lines of moved behavior and direct model call sites; no generic utils/helpers/common module.
- Behavior coverage: rely on existing `tests/test_fkmad.py` baseline and post-edit rerun; add tests only if behavior/imports require it.

## Plan refinement after dry LOC check
A normalization-only extraction left `fkmad.py` at 260 pure LOC, still above the hard 250 ceiling. To keep a single cohesive new module instead of adding a second helper file, rename the extracted responsibility to FK-MAD gating mechanics in `src/offshore_dl/models/fkmad_gating.py`:
- input normalization mode constants/gate registration/blending;
- `GatedSharpeningTemperature`, the architecture's other gating operation.

`fkmad.py` will import and re-export `GatedSharpeningTemperature` so the existing public import path used by tests remains stable.
