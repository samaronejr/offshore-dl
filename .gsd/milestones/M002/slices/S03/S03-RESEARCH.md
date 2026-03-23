# S03: Full-Scale Production Runs — Research

**Date:** 2026-03-16
**Slice:** M002/S03
**Status:** Ready for planning

## Summary

S03 closes R003 (multi-horizon) and R005 (per-well vs multi-well) by running LSTM, DeepONet, PatchTST, Chronos, TimesFM, and TiRex through the full production parameter space: 4 horizons (7d/14d/30d/90d), both Ganymede modes (per\_well, multi\_well), and full-epoch 3W training with the complete dataset. All the underlying infrastructure is proven — ExperimentRunner, GanymedeDataset, ThreeWDataset, docker\_run.sh, GPU passthrough. This slice is almost entirely wiring, but two critical gaps require code changes before any production run can proceed.

**Gap 1 — run\_experiment.py missing --horizon and --mode flags.** The CLI has no way to parameterise horizon or Ganymede mode at invocation time. The DATASET\_REGISTRY for "ganymede" always creates a `multi_well` dataset at `default_horizon=30`. Multi-horizon and per-well sweeps cannot be driven from the CLI without these additions.

**Gap 2 — folds\_clf\_02.csv is incompatible with the 3W v2.0.0 parquet dataset.** The folds file references instance IDs like `WELL-00012_20170320143144.csv` (old timestamp format), but the v2.0.0 parquet directory has completely different instance names — confirmed 0/150 overlap. `StratifiedGroupKFoldCV.get_splits()` will produce empty splits → experiment crashes with no folds. D#3 must be superseded; the 3W production run will use `TemporalSplitCV` on the full dataset instead.

**Gap 3 — StratifiedGroupKFoldCV performance.** Even if folds matched, the current implementation calls `dataset[idx]` for every sample to read the `instance_id` from metadata. With ~200k windows, this iterates the entire dataset loading parquet data for each window. A fast path exists: `ThreeWDataset._windows[idx]["instance_id"]` holds the same value without tensor construction. This should be patched regardless.

## Recommendation

Build S03 in three tasks:

**T01 — CLI/CV fixes (prerequisite for everything else).** Extend `run_experiment.py` with `--horizon` and `--mode` flags; update output naming to `ganymede_h{horizon}_{mode}.json`; patch `StratifiedGroupKFoldCV.get_splits()` to fast-path via `dataset._windows`; add a new decision (D#41) superseding D#3 for the folds mismatch.

**T02 — Production run scripts.** Write `scripts/run_production_ganymede.py` (all 6 models × 4 horizons × 2 modes) and `scripts/run_production_3w.py` (LSTM/DeepONet/PatchTST with `TemporalSplitCV` on the full dataset, full epochs). These scripts are Docker-invokable via `docker_run.sh`.

**T03 — DVC wiring + tests.** Add DVC stages for multi-horizon and per-well runs; add tests confirming multi-horizon output naming and per-well dataset variability; ensure 224+ existing tests still pass.

## Implementation Landscape

### Key Files

- `src/offshore_dl/run_experiment.py` — needs `--horizon`, `--mode` flags; output path must encode `h{horizon}_{mode}`; DATASET\_REGISTRY's ganymede entry needs to pass `horizon` and `mode` kwargs through to `GanymedeDataset`
- `src/offshore_dl/evaluation/cv.py` — `StratifiedGroupKFoldCV.get_splits()` lines 97–105: replace `_, _, meta = self.dataset[idx]` with `meta = {"instance_id": self.dataset._windows[idx].get("instance_id", "")}` if `hasattr(dataset, "_windows")`
- `src/offshore_dl/data/datasets.py` — `GanymedeDataset.__init__` already accepts `mode` and `horizon` kwargs (lines 432–437); `ThreeWDataset` already stores `instance_id` in `_windows`; no changes needed to dataset classes
- `scripts/run_production_ganymede.py` — NEW: iterates all 6 models × [7,14,30,90] horizons × [multi\_well, per\_well] modes; saves to `results/{model}/ganymede_h{horizon}_{mode}.json`
- `scripts/run_production_3w.py` — NEW: runs LSTM/DeepONet/PatchTST with full dataset (no `max_instances_per_class`), `TemporalSplitCV(train_ratio=0.7)`, `--max-epochs 100`
- `scripts/docker_run.sh` — no changes; already passes `--gpus all` and volume mounts
- `dvc.yaml` — add `train_ganymede_multihorizon` and `train_3w_full` stages
- `tests/test_production.py` — NEW: verify multi-horizon output naming, per-well n\_vars variability, TemporalSplitCV on full 3W dataset

### Build Order

1. **T01 first** — CLI and CV fixes unlock everything; no production scripts can run without them
2. **T02 second** — production scripts depend on the fixed CLI; write them after T01 tests pass
3. **T03 last** — DVC wiring and tests written alongside T02; can be done concurrently

### Verification Approach

After T01:
```bash
# Smoke test: horizon flag works
docker_run.sh python -m offshore_dl.run_experiment --model lstm --dataset ganymede \
  --horizon 7 --mode multi_well --max-epochs 2 --device cuda
# Verify output naming
ls results/lstm/ganymede_h7_multi_well.json

# Smoke test: 3W full dataset with TemporalSplitCV (small epoch count)
docker_run.sh python -m offshore_dl.run_experiment --model lstm --dataset 3w \
  --max-epochs 2 --device cuda
```

After T02:
```bash
# Production ganymede sweep (all models × all horizons × both modes)
docker_run.sh python scripts/run_production_ganymede.py

# Verify all horizon files exist for at least one model
ls results/lstm/ganymede_h*.json   # expect 8 files (4 horizons × 2 modes)

# Full 3W production run
docker_run.sh python scripts/run_production_3w.py
python3 -c "import json; r=json.load(open('results/lstm/3w.json')); print('n_folds:', r['n_folds'])"
# should show n_folds > 1 (TemporalSplitCV) and aggregate metrics better than CPU baseline
```

After T03:
```bash
pytest tests/ -v    # should be ≥ 224 passed
dvc status          # new stages should exist
```

## Constraints

- **folds\_clf\_02.csv is v1.x format** — the 150 instance IDs do not match any of the 1568 v2.0.0 parquet filenames (confirmed 0% overlap). `StratifiedGroupKFoldCV` cannot be used for the 3W full-scale run without regenerating the folds file against v2.0.0 data. Using `TemporalSplitCV` is the correct production fallback.
- **per\_well n\_vars differs per well** — `GanymedeDataset(mode='per_well', well_name='49/22-Z01Z')` has `n_vars=48` while most other wells have `n_vars=63` (different sensor availability). The model kwargs in DATASET\_REGISTRY must use `ds[0][0].shape[-1]` (already done for multi\_well) and this pattern must be preserved for per\_well.
- **FM models (Chronos, TimesFM, TiRex) are zero-shot** — they don't train; for multi-horizon sweeps, a new model instance must be created for each horizon since `horizon` is a constructor argument. The per-well per-horizon combinatorial blowup (7 wells × 4 horizons × 3 FMs = 84 runs) should be batched efficiently.
- **3W full dataset is ~200k windows** — TemporalSplitCV produces 1 fold; training on 70% of 200k windows per epoch will be substantially slower than CPU baseline (3 instances). Budget for longer runs; `--batch-size 128` and `num_workers=4` from base.yaml are appropriate.
- **data/ is read-only in Docker** — `docker_run.sh` mounts `data/` as `:ro`. Any preprocessing (e.g., `preprocess_3w`) must either have already run or be excluded from the production run scripts.

## Common Pitfalls

- **StratifiedGroupKFoldCV returns empty splits** — If called with a dataset where no instance\_ids match folds\_clf\_02.csv, all `sample_folds` stay `-1`, all splits are empty, and `ExperimentRunner.run()` returns `fold_results=[]` with an empty aggregate. Always add a `len(splits) == 0` guard in `ExperimentRunner.run()` and log a warning before erroring.
- **Output path collision** — The existing `results/lstm/ganymede.json` is from S02's 30d multi\_well run. The production run at horizon=30 multi\_well should either overwrite this (updating it with full-epoch results) or save to `ganymede_h30_multi_well.json` and keep backward compatibility. Keep the production name consistent: `ganymede_h30_multi_well.json` is new and `ganymede.json` is the legacy file; S05's compare.py update will switch to the new naming.
- **GanymedeDataset mode kwarg not in DATASET\_REGISTRY** — `DATASET_REGISTRY["ganymede"]` currently passes no `mode` or `horizon` to `GanymedeDataset`. When the new `--mode` and `--horizon` CLI flags are added, `build_experiment()` must extract them from `dataset_kwargs` and forward them correctly. The `cv_factory` lambda may also need updating since per\_well creates 7 independent small datasets (not one big dataset for ExpandingWindowCV).
- **Per-well CV strategy** — `ExpandingWindowCV(n_splits=3)` on a single well's ~7600 samples works; the 3 folds have reasonable sizes. Don't use `StratifiedGroupKFoldCV` for per-well runs — it's instance-based and doesn't make sense for a single-well dataset.
- **ThreeWDataset 3W preprocessing required** — `processed/3w/` does not exist (only `raw/3w/` has parquet). `ThreeWDataset._build_index()` falls back to raw dir automatically (line 87–89 of datasets.py), so preprocessing is not strictly required. But the fallback reads raw parquets which already have the correct format — this is fine.

## Open Risks

- **Full 3W training time** — Loading all 200k windows into memory (cache\_in\_memory=True from 3w.yaml) requires ~5 GB RAM; confirmed feasible on the RTX 3090 host. But one epoch over 200k samples with batch\_size=128 is ~1560 batches. With LSTM on GPU, expect ~30–60s per epoch × 100 epochs = 50–100 minutes per model. PatchTST and DeepONet will be similar or faster. Budget 3–4 hours for the full 3W production run across all 3 trained models.
- **Ganymede per-well combinatorial run time** — 7 wells × 4 horizons × 3 trained models = 84 separate ExperimentRunner invocations. Each per-well run is small (~7600 samples), so each fold is fast. But 84 runs × overhead adds up. Batch the per-well loop efficiently in the production script.
- **compare.py doesn't know about multi-horizon files** — `compare.py` loads `results/{model}/ganymede.json` (singular). The production run adds `ganymede_h7_multi_well.json` etc. These won't appear in comparison tables until S05 updates compare.py. That's by design — S05 is the publication output slice.

## Decisions to Record

- **D#41 (new)** — Supersede D#3: 3W full production run uses `TemporalSplitCV` (train\_ratio=0.7) on full v2.0.0 dataset. folds\_clf\_02.csv is v1.x format — 0% instance ID overlap with v2.0.0 parquets. `StratifiedGroupKFoldCV` produces empty splits on this data and cannot be used without regenerating folds from scratch. `TemporalSplitCV` on full 208k windows still yields more training data than the CPU baseline's 3 max\_instances, giving more representative results.

## Files Created/Modified Summary

| File | Action | What changes |
|------|--------|-------------|
| `src/offshore_dl/run_experiment.py` | MODIFY | Add `--horizon`, `--mode` flags; update output naming; update DATASET\_REGISTRY to pass kwargs; update `build_experiment()` signature |
| `src/offshore_dl/evaluation/cv.py` | MODIFY | `StratifiedGroupKFoldCV.get_splits()` fast-path via `_windows`; add empty-splits guard |
| `src/offshore_dl/training/experiment.py` | MODIFY | Add `len(splits) == 0` guard with clear error message |
| `scripts/run_production_ganymede.py` | NEW | Multi-horizon × multi-mode sweep for all 6 models |
| `scripts/run_production_3w.py` | NEW | Full 3W run for LSTM/DeepONet/PatchTST, TemporalSplitCV, full dataset |
| `dvc.yaml` | MODIFY | Add `train_ganymede_multihorizon` and `train_3w_full` stages |
| `tests/test_production.py` | NEW | Multi-horizon naming, per-well n\_vars, TemporalSplitCV on full 3W |
| `.gsd/DECISIONS.md` | MODIFY | Append D#41 (supersedes D#3) |

## Forward Intelligence (for planner)

- `GanymedeDataset` constructor signature: `(config, base_config="configs/base.yaml", mode="multi_well", well_name=None, horizon=None, input_window=None)` — both `mode` and `horizon` are already supported kwargs; just need CLI-to-registry wiring.
- `DATASET_REGISTRY["ganymede"]["cv_factory"]` uses `ExpandingWindowCV(n_splits=3)` — this is correct for multi\_well; keep for per\_well too (3 folds on ~7600 samples still reasonable).
- The multi-horizon result naming scheme `ganymede_h{horizon}_{mode}.json` is a new convention. `ganymede.json` (legacy, horizon=30, multi\_well) should remain in place for backward compat with current compare.py.
- `results/{model}/ganymede.json` should be OVERWRITTEN by the horizon=30 multi\_well production run once full-epoch results supersede the S02 quick-run results. This is intentional.
- 3W production run: `ThreeWDataset("configs/data/3w.yaml")` with no `max_instances_per_class` loads all 1568 instances → estimated 200k windows. `cache_in_memory=True` is the default — initial load into RAM takes ~10s, then training is fast.
- `ExperimentRunner` already handles empty `fold_results` in `_aggregate_folds` — it returns NaN aggregates rather than crashing. But the JSON output will be useless. Better to add a pre-check in `run()`.
