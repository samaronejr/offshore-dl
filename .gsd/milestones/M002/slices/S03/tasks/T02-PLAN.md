---
estimated_steps: 5
estimated_files: 2
---

# T02: Write production sweep scripts for Ganymede and 3W

**Slice:** S03 — Full-Scale Production Runs
**Milestone:** M002

## Description

Write the two orchestration scripts that drive all production runs. `run_production_ganymede.py` sweeps all 6 models × 4 horizons × 2 modes on Ganymede. `run_production_3w.py` trains LSTM/DeepONet/PatchTST on the full 3W dataset with TemporalSplitCV. Both scripts are Docker-invokable via `docker_run.sh` and accept `--device` and `--max-epochs` overrides for local smoke testing.

## Steps

1. **Write `scripts/run_production_ganymede.py`:**
   - Accept CLI args: `--device` (default "cuda"), `--max-epochs` (default None = use config), `--models` (default all 6), `--dry-run` (print plan without executing)
   - Define the sweep: `HORIZONS = [7, 14, 30, 90]`, `MODES = ["multi_well", "per_well"]`, `TRAINED_MODELS = ["lstm", "deeponet", "patchtst"]`, `FM_MODELS = ["chronos", "timesfm", "tirex"]`
   - For **trained models** in multi_well mode: use `run_and_save(model_name, "ganymede", max_epochs=max_epochs, device=device, dataset_kwargs={"horizon": h, "mode": "multi_well"})` from `offshore_dl.run_experiment`
   - For **trained models** in per_well mode: iterate over all 7 wells from `configs/data/ganymede.yaml`, calling `run_and_save()` with `dataset_kwargs={"horizon": h, "mode": "per_well", "well_name": well}` for each. Output: `results/{model}/ganymede_h{h}_per_well_{safe_well_name}.json` — note the well name must be sanitized (replace `/` with `_`)
   - For **FM models** (zero-shot): these don't use `run_and_save()` — they need direct instantiation like the existing `run_chronos_baseline.py` pattern. For each FM × horizon × mode:
     - Create the `GanymedeDataset` with the right mode/horizon/well_name
     - Instantiate the FM wrapper with `horizon=h` and correct `n_vars`
     - Run zero-shot evaluation using CV splits (ExpandingWindowCV for multi_well)
     - Save results to `results/{model}/ganymede_h{h}_{mode}.json`
   - After the h=30 multi_well run for each model, also copy/overwrite `results/{model}/ganymede.json` (legacy path) with the same result for backward compat with current `compare.py`
   - Track and log per-run status (ok/error), elapsed time, and key metrics
   - Save `results/{model}/summary_production_ganymede.json` with all run statuses

2. **Write `scripts/run_production_3w.py`:**
   - Accept CLI args: `--device` (default "cuda"), `--max-epochs` (default 100), `--batch-size` (default 128)
   - Run LSTM, DeepONet, PatchTST on full 3W (no `max_instances_per_class`)
   - Use `TemporalSplitCV(train_ratio=0.7)` — NOT StratifiedGroupKFoldCV (D#41: folds_clf_02.csv incompatible with v2.0.0)
   - For each model: use `run_and_save(model_name, "3w", max_epochs=max_epochs, batch_size=batch_size, device=device)` — but the DATASET_REGISTRY's cv_factory for 3w uses StratifiedGroupKFoldCV by default. **Override this**: either (a) pass `dataset_kwargs` that trigger a different cv path, or (b) call `build_experiment()` and replace the cv_strategy before running, or (c) directly construct the ExperimentRunner with TemporalSplitCV like the baseline scripts do.
   - **Recommended approach (c):** Follow the pattern from `run_lstm_baseline.py` — directly create `ThreeWDataset("configs/data/3w.yaml")` (no max_instances), `TemporalSplitCV(train_ratio=0.7)`, load model config via `load_merged_config`, and construct `ExperimentRunner` directly. This avoids modifying DATASET_REGISTRY defaults.
   - Each model's result overwrites `results/{model}/3w.json` — this is intentional (production supersedes baseline)
   - Track and log per-model status, elapsed time, metrics
   - Save `results/summary_production_3w.json` with all run statuses

3. **Handle per-well per-horizon FM combinatorial runs efficiently:**
   - For per_well mode with FMs: 7 wells × 4 horizons × 3 FMs = 84 runs
   - Each run is small (~7600 samples per well), but overhead adds up
   - Batch by model: create FM once per horizon, run all wells, then move to next horizon
   - Key detail: `horizon` is a constructor arg for FM wrappers (D#37), so a new model instance is needed per horizon

4. **Ensure per-well n_vars is handled correctly:**
   - `GanymedeDataset(mode="per_well", well_name="49/22-Z01Z")` has `n_vars=48` while most wells have `n_vars=63`
   - Model kwargs must use `ds[0][0].shape[-1]` or `ds.n_vars` per dataset instantiation
   - This is already handled by the `model_kwargs` lambda in DATASET_REGISTRY for multi_well; for per_well direct construction, read `ds.n_vars` after dataset creation

5. **Add `sys.path` insert for script invocability:**
   - Follow existing baseline scripts: `sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))`
   - This allows both `python scripts/run_production_ganymede.py` and `docker_run.sh python scripts/run_production_ganymede.py`

## Must-Haves

- [ ] `run_production_ganymede.py` iterates all 6 models × 4 horizons × 2 modes (including per-well with 7 wells)
- [ ] `run_production_3w.py` trains 3 models on full 3W with TemporalSplitCV, not StratifiedGroupKFoldCV
- [ ] Both scripts accept `--device` and `--max-epochs` overrides
- [ ] Per-well n_vars is read from the actual dataset, not hardcoded
- [ ] Legacy `ganymede.json` is overwritten with h30 multi_well results
- [ ] Both scripts are executable with `python scripts/run_production_*.py --max-epochs 1 --device cpu`

## Verification

- `python scripts/run_production_ganymede.py --max-epochs 1 --device cpu --models lstm 2>&1 | tail -20` — completes at least one horizon/mode combination
- `ls results/lstm/ganymede_h7_multi_well.json results/lstm/ganymede_h14_multi_well.json` — files exist after a sweep
- `python scripts/run_production_3w.py --max-epochs 1 --device cpu 2>&1 | tail -10` — starts training LSTM on full 3W

## Inputs

- `src/offshore_dl/run_experiment.py` — T01 output: `run_and_save()` with horizon/mode-aware output naming; `build_experiment()` forwards dataset_kwargs
- `scripts/run_lstm_baseline.py` — pattern reference: direct ExperimentRunner construction with custom CV, OmegaConf config, model_kwargs
- `scripts/run_chronos_baseline.py` — pattern reference: zero-shot FM evaluation with direct model instantiation, manual CV splits, `_zero_shot_evaluate()`
- `configs/data/ganymede.yaml` — well list (7 wells), horizon list [7,14,30,90], mode list [per_well, multi_well]
- `configs/data/3w.yaml` — sensor columns (27), n_classes=10, window_size=720

## Observability Impact

- **New signals:** `results/{model}/summary_production_ganymede.json` — per-run status (ok/error/skipped), elapsed time, and aggregate metrics for all Ganymede sweep runs. `results/summary_production_3w.json` — same for 3W training.
- **Inspection:** `ls results/*/ganymede_h*.json` shows which horizon/mode runs completed; `cat results/*/summary_production_ganymede.json | python -m json.tool` for structured sweep status; `--dry-run` flag prints full 192-run plan without executing.
- **Failure state:** Scripts log tracebacks per-run but continue to the next run. Partial results are saved even when later runs fail. Summary JSON includes error messages for failed runs.
- **Future agent inspection:** Run `python scripts/run_production_ganymede.py --dry-run` to see the sweep plan. Check `results/{model}/summary_production_ganymede.json` for batch status. Look for `"status": "error"` entries in summary files to find failed runs.

## Expected Output

- `scripts/run_production_ganymede.py` — new: orchestrates 6 models × 4 horizons × 2 modes on Ganymede
- `scripts/run_production_3w.py` — new: trains 3 models on full 3W with TemporalSplitCV
