"""Production sweep: 7 models × 4 horizons × 2 modes on Inner Mongolia.

Orchestrates all production runs for the Inner Mongolia Shanxi Formation gas
production forecasting benchmark. Trained models (LSTM, DeepONet, PatchTST,
TCN) use ``run_and_save()``; zero-shot FMs (Chronos, TimesFM, TiRex) use
direct instantiation with manual CV evaluation.

Usage::

    # Full production sweep (GPU)
    python scripts/run_production_inner_mongolia.py

    # Smoke test (CPU, 1 epoch, single model)
    python scripts/run_production_inner_mongolia.py --max-epochs 1 --device cpu --models lstm

    # Dry run — print plan without executing
    python scripts/run_production_inner_mongolia.py --dry-run

    # Docker invocation
    docker_run.sh python scripts/run_production_inner_mongolia.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path

# Allow invocation from project root or via docker_run.sh
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for sweep_utils

import numpy as np
import torch

from offshore_dl.data.datasets import InnerMongoliaDataset
from offshore_dl.evaluation.aggregation import (
    direct_metric_summary,
    format_direct_metrics,
)
from offshore_dl.evaluation.scalar_metric import parse_metric_json_object
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.campaign import (
    attach_campaign_metadata,
    build_campaign_metadata,
    campaign_output_root,
    track_filter_shutdowns,
    validate_zero_shot_preprocessing_metadata,
)
from offshore_dl.utils.results import resolve_results_dir
from sweep_utils import (
    FM_WRAPPER_MAP,
    safe_well as _safe_well,
    sample_groups as _sample_groups,
    make_holdout as _make_holdout,
    make_inner_cv as _make_inner_cv,
    split_metadata as _split_metadata,
    aggregate as _aggregate,
    zero_shot_evaluate as _zero_shot_evaluate,
    _unwrap_eval_result,
    load_fm_class as _load_fm_class,
    parse_horizons as _parse_horizons,
    parse_modes as _parse_modes,
    parse_wells as _parse_wells,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════
# Sweep dimensions
# ═══════════════════════════════════════════════════════════════════

HORIZONS = [7, 14, 30, 90]
MODES = ["multi_well", "per_well"]
TRAINED_MODELS = ["lstm", "deeponet", "patchtst", "tcn"]
FM_MODELS = ["chronos", "timesfm", "tirex"]
TREE_MODELS: list[str] = []
ALL_MODELS = TRAINED_MODELS + FM_MODELS + TREE_MODELS

# Inner Mongolia: 29 wells (Shanxi Formation, 56-14X excluded — <180 production days)
WELLS = [
    "54-16X",
    "54-21X",
    "54-22X",
    "55-15",
    "55-16X",
    "55-21",
    "55-22",
    "56-21",
    "56-23",
    "57-14X",
    "57-15X",
    "57-21X",
    "57-22X",
    "57-23X",
    "58-18X",
    "58-24X",
    "58-25",
    "59-18X",
    "59-19X",
    "59-20",
    "59-24X",
    "59-31X",
    "59-32X",
    "60-28X",
    "60-29X",
    "60-30X",
    "60-31",
    "60-32",
    "60-34H",
]

RESULTS_DIR = resolve_results_dir(for_write=True)
CAMPAIGN_METADATA = build_campaign_metadata()


from offshore_dl.utils.serialization import make_serializable as _make_serializable


# ═══════════════════════════════════════════════════════════════════
# Trained-model sweep (uses run_and_save)
# ═══════════════════════════════════════════════════════════════════


def _run_trained_model(
    model_name: str,
    horizon: int,
    mode: str,
    well: str | None,
    max_epochs: int | None,
    device: str,
    use_mlflow: bool = True,
) -> dict:
    """Run a trained model with nested CV: temporal holdout + inner CV.

    Protocol:
      1. Temporal holdout: last 20% of samples → test set
      2. Inner 3-fold ExpandingWindowCV within the 80% training pool
      3. Retrain on full training pool
      4. Evaluate on held-out test set
    """
    # Lazy import — pulls in transformers/torch heavy dependencies only when
    # a trained model is actually requested (not needed for tree/FM paths).
    from offshore_dl.run_experiment import build_experiment  # noqa: F811

    ds_kwargs: dict = {
        "horizon": horizon,
        "mode": mode,
        "filter_shutdowns": track_filter_shutdowns(
            CAMPAIGN_METADATA.get("evaluation_track")
        ),
    }
    if well:
        ds_kwargs["well_name"] = well

    runner, cfg = build_experiment(
        model_name=model_name,
        dataset_name="inner_mongolia",
        max_epochs=max_epochs,
        device=device,
        dataset_kwargs=ds_kwargs,
        preprocessing_profile=CAMPAIGN_METADATA.get("preprocessing_profile") or None,
    )

    # Temporal holdout: last 20% as test
    n = len(runner.dataset)
    holdout = _make_holdout(runner.dataset)
    train_pool, test_indices = holdout.split(n)

    results = runner.run_nested(
        train_pool=train_pool,
        test_indices=test_indices,
        use_mlflow=use_mlflow,
    )
    results["split_metadata"] = _split_metadata(
        runner.dataset,
        n_train=len(train_pool),
        n_test=len(test_indices),
        n_cv_folds=results.get("n_cv_folds", 0),
    )

    # Save results
    if well:
        safe_name = _safe_well(well)
        out_path = (
            RESULTS_DIR
            / model_name
            / f"inner_mongolia_h{horizon}_{mode}_{safe_name}.json"
        )
    else:
        out_path = RESULTS_DIR / model_name / f"inner_mongolia_h{horizon}_{mode}.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    attach_campaign_metadata(
        results,
        CAMPAIGN_METADATA,
        output_path=out_path,
        model_shape_metadata=runner._model_shape_metadata(),
    )
    out_path.write_text(
        json.dumps(_make_serializable(results), indent=2, allow_nan=False)
    )
    logger.info("  Saved %s", out_path)

    # Print summary
    tm = parse_metric_json_object(json.dumps(results.get("test_metrics", {})))
    metric_str = format_direct_metrics(
        tm, ("mae", "rmse", "mase", "r2", "r2_prod"), precision=4
    )
    print(
        f"\n  {model_name.upper()} on INNER_MONGOLIA h{horizon} {mode}"
        f"{(' ' + well) if well else ''}"
    )
    print(f"  TEST: {metric_str}")
    print(f"  Results saved: {out_path}\n")

    return results


# ═══════════════════════════════════════════════════════════════════
# FM zero-shot sweep (direct instantiation)
# ═══════════════════════════════════════════════════════════════════


def _run_fm_multi_well(
    model_name: str,
    horizon: int,
    max_samples: int | None = None,
) -> dict:
    """Run zero-shot FM on Inner Mongolia multi_well with temporal holdout.

    FMs don't train, so the protocol is simpler:
      1. Temporal holdout: last 20% → test set
      2. Evaluate FM on test set only
      3. Also run inner CV on train pool for variance estimates

    target_channel must be passed because daily_gas_volume_1e4m3
    does NOT sort to index 0 in the common columns.
    """
    set_global_seed(42)
    dataset = InnerMongoliaDataset(
        "configs/data/inner_mongolia.yaml",
        horizon=horizon,
        mode="multi_well",
        filter_shutdowns=track_filter_shutdowns(
                            CAMPAIGN_METADATA.get("evaluation_track")
                        ),
    )
    n_vars = dataset.n_vars

    fm_class = _load_fm_class(model_name)
    # Pass target_channel so FM predicts the correct channel
    model = fm_class(
        task="forecasting",
        n_vars=n_vars,
        horizon=horizon,
        window_size=90,
        target_channel=dataset._target_col_idx,
    )

    # Temporal holdout: last 20%
    n = len(dataset)
    holdout = _make_holdout(dataset)
    train_pool, test_indices = holdout.split(n)

    # ── Evaluate on held-out test set (primary metric) ──
    test_result = _zero_shot_evaluate(
        model, dataset, test_indices, max_samples=max_samples, train_idx=train_pool
    )

    # ── Inner CV on train pool (for variance estimates) ──
    cv = _make_inner_cv(dataset, train_pool)
    inner_splits = cv.get_splits(len(train_pool))
    cv_fold_results = []
    for fold_idx, (local_train, local_val) in enumerate(inner_splits):
        global_val = train_pool[local_val]
        logger.info(
            "  ── %s h%d multi_well inner fold %d/%d",
            model_name,
            horizon,
            fold_idx + 1,
            len(inner_splits),
        )
        fold_result = _zero_shot_evaluate(
            model,
            dataset,
            global_val,
            max_samples=max_samples,
            train_idx=train_pool[local_train],
        )
        cv_fold_results.append(_unwrap_eval_result(fold_result, fold_idx))

    cv_agg = _aggregate(cv_fold_results)

    result = {
        "test_metrics": test_result["metrics"],
        "test_indices": test_result["sample_indices"],
        "test_predictions": test_result["predictions"],
        "test_targets": test_result["targets"],
        "cv_aggregate": cv_agg,
        "cv_fold_results": cv_fold_results,
        "n_train": len(train_pool),
        "n_test": len(test_indices),
        "n_cv_folds": len(inner_splits),
        "split_metadata": _split_metadata(
            dataset,
            n_train=len(train_pool),
            n_test=len(test_indices),
            n_cv_folds=len(inner_splits),
        ),
    }

    # Save
    out_path = RESULTS_DIR / model_name / f"inner_mongolia_h{horizon}_multi_well.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    attach_campaign_metadata(result, CAMPAIGN_METADATA, output_path=out_path)
    out_path.write_text(
        json.dumps(_make_serializable(result), indent=2, allow_nan=False)
    )
    logger.info("  Saved %s", out_path)

    return result


def _run_fm_per_well(
    model_name: str,
    horizon: int,
    max_samples: int | None = None,
) -> list[dict]:
    """Run zero-shot FM on each Inner Mongolia well for one horizon.

    Batches by model: creates FM once per well (n_vars can vary), iterates wells.

    target_channel must be passed — daily_gas_volume_1e4m3 is not at index 0.
    """
    fm_class = _load_fm_class(model_name)
    per_well_results = []

    for well in WELLS:
        set_global_seed(42)
        safe = _safe_well(well)
        dataset = InnerMongoliaDataset(
            "configs/data/inner_mongolia.yaml",
            horizon=horizon,
            mode="per_well",
            well_name=well,
            filter_shutdowns=track_filter_shutdowns(
                            CAMPAIGN_METADATA.get("evaluation_track")
                        ),
        )

        if len(dataset) == 0:
            logger.warning(
                "  ── %s h%d per_well %s: empty dataset, skipping",
                model_name,
                horizon,
                well,
            )
            per_well_results.append(
                {
                    "well": well,
                    "status": "skipped",
                    "reason": "empty dataset",
                }
            )
            continue

        n_vars = dataset.n_vars  # varies per well
        # Pass target_channel so FM predicts the correct channel
        model = fm_class(
            task="forecasting",
            n_vars=n_vars,
            horizon=horizon,
            window_size=90,
            target_channel=dataset._target_col_idx,
        )

        # Temporal holdout: last 20%
        n = len(dataset)
        holdout = _make_holdout(dataset)
        train_pool, test_idx = holdout.split(n)

        # Evaluate on held-out test
        test_result = _zero_shot_evaluate(
            model, dataset, test_idx, max_samples=max_samples, train_idx=train_pool
        )

        # Inner CV for variance
        cv = _make_inner_cv(dataset, train_pool)
        inner_splits = cv.get_splits(len(train_pool))
        cv_fold_results = []
        for fold_idx, (local_train, local_val) in enumerate(inner_splits):
            global_val = train_pool[local_val]
            logger.info(
                "  ── %s h%d per_well %s inner fold %d/%d",
                model_name,
                horizon,
                well,
                fold_idx + 1,
                len(inner_splits),
            )
            fold_result = _zero_shot_evaluate(
                model,
                dataset,
                global_val,
                max_samples=max_samples,
                train_idx=train_pool[local_train],
            )
            cv_fold_results.append(_unwrap_eval_result(fold_result, fold_idx))

        cv_agg = _aggregate(cv_fold_results)
        result = {
            "test_metrics": test_result["metrics"],
            "test_indices": test_result["sample_indices"],
            "test_predictions": test_result["predictions"],
            "test_targets": test_result["targets"],
            "cv_aggregate": cv_agg,
            "cv_fold_results": cv_fold_results,
            "n_train": len(train_pool),
            "n_test": len(test_idx),
            "n_cv_folds": len(inner_splits),
            "split_metadata": _split_metadata(
                dataset,
                n_train=len(train_pool),
                n_test=len(test_idx),
                n_cv_folds=len(inner_splits),
            ),
            "well": well,
        }

        out_path = (
            RESULTS_DIR / model_name / f"inner_mongolia_h{horizon}_per_well_{safe}.json"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(_make_serializable(result), indent=2, allow_nan=False)
        )
        logger.info("  Saved %s", out_path)

        per_well_results.append(
            {
                "well": well,
                "status": "ok",
                "test_metrics": test_result["metrics"],
                "cv_aggregate": cv_agg,
            }
        )

    return per_well_results


# ═══════════════════════════════════════════════════════════════════
# Main orchestrator
# ═══════════════════════════════════════════════════════════════════


def _build_plan(
    models: list[str],
    multi_well_only: bool = False,
    horizons: list[int] | None = None,
    modes: list[str] | None = None,
    wells: list[str] | None = None,
) -> list[dict]:
    """Build the ordered list of runs for the sweep.

    Filters:
      - ``horizons`` — subset of HORIZONS (defaults to all).
      - ``modes`` — subset of MODES (defaults to all).
      - ``wells`` — subset of WELLS applied to per_well mode only.
      - ``multi_well_only`` — legacy flag; equivalent to ``modes=["multi_well"]``.
    """
    h_list = list(horizons) if horizons else list(HORIZONS)
    m_list = list(modes) if modes else list(MODES)
    if multi_well_only:
        m_list = [m for m in m_list if m == "multi_well"]
    w_list = list(wells) if wells else list(WELLS)

    plan: list[dict] = []
    for model in models:
        is_fm = model in FM_MODELS
        is_tree = model in TREE_MODELS
        for horizon in h_list:
            if "multi_well" in m_list:
                plan.append(
                    {
                        "model": model,
                        "horizon": horizon,
                        "mode": "multi_well",
                        "well": None,
                        "is_fm": is_fm,
                        "is_tree": is_tree,
                    }
                )
            if "per_well" in m_list:
                for well in w_list:
                    plan.append(
                        {
                            "model": model,
                            "horizon": horizon,
                            "mode": "per_well",
                            "well": well,
                            "is_fm": is_fm,
                            "is_tree": is_tree,
                        }
                    )
    return plan


def _print_plan(plan: list[dict]) -> None:
    """Print sweep plan without executing."""
    print(f"\n{'═' * 70}")
    print(f"  INNER MONGOLIA PRODUCTION SWEEP PLAN — {len(plan)} runs")
    print(f"{'═' * 70}")
    for i, run in enumerate(plan, 1):
        well_str = f" well={run['well']}" if run["well"] else ""
        if run["is_fm"]:
            tag = " [zero-shot]"
        elif run.get("is_tree"):
            tag = " [tree]"
        else:
            tag = " [trained]"
        print(
            f"  {i:4d}. {run['model']:10s} h={run['horizon']:2d} {run['mode']:12s}{well_str}{tag}"
        )
    print(f"{'═' * 70}")
    print(f"  Total runs: {len(plan)}")
    n_trained = sum(1 for r in plan if not r["is_fm"] and not r.get("is_tree"))
    n_fm = sum(1 for r in plan if r["is_fm"])
    n_tree = sum(1 for r in plan if r.get("is_tree"))
    print(f"  Trained: {n_trained}, Zero-shot FM: {n_fm}, Tree: {n_tree}")
    print(f"{'═' * 70}\n")


def main() -> None:
    global RESULTS_DIR, CAMPAIGN_METADATA
    set_global_seed(42)

    parser = argparse.ArgumentParser(
        description="Production sweep: Inner Mongolia Shanxi Formation gas forecasting",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--device", type=str, default="cuda", help="Compute device")
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Override max training epochs (None = use config)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=ALL_MODELS,
        choices=ALL_MODELS,
        help="Models to run",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print plan without executing"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap val samples per FM fold (for smoke tests)",
    )
    parser.add_argument(
        "--no-mlflow", action="store_true", help="Disable MLflow tracking"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip runs whose result JSON already exists",
    )
    parser.add_argument(
        "--results-dir",
        default=str(RESULTS_DIR),
        help="Output root for repaired result JSONs (default: results/post_fix)",
    )
    parser.add_argument(
        "--multi-well-only",
        action="store_true",
        help="Run only multi_well mode, skip per_well",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=None,
        help=f"Subset of horizons to run; default = all {HORIZONS}",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        choices=MODES,
        help=f"Subset of modes to run; default = all {MODES}",
    )
    parser.add_argument(
        "--wells",
        nargs="+",
        default=None,
        help=(
            "Subset of wells for per_well mode. Either explicit IDs "
            "(e.g. 54-16X 55-15) or a Python-style slice START:END "
            "into the dataset WELLS list (e.g. 0:10)."
        ),
    )

    parser.add_argument(
        "--campaign-id",
        default=None,
        help="Optional campaign id; enables nested campaign output paths",
    )
    parser.add_argument(
        "--preprocessing-profile",
        default=None,
        help="Optional forecasting preprocessing profile",
    )
    parser.add_argument(
        "--evaluation-track",
        default=None,
        choices=["all_period", "productive_filtered"],
        help="Campaign evaluation track",
    )

    args = parser.parse_args()
    base_results_dir = resolve_results_dir(args.results_dir, for_write=True)
    CAMPAIGN_METADATA = build_campaign_metadata(
        campaign_id=args.campaign_id,
        preprocessing_profile=args.preprocessing_profile,
        evaluation_track=args.evaluation_track,
    )
    RESULTS_DIR = campaign_output_root(base_results_dir, CAMPAIGN_METADATA)

    horizons_filt = _parse_horizons(args.horizons, HORIZONS)
    modes_filt = _parse_modes(args.modes, MODES)
    wells_filt = _parse_wells(args.wells, WELLS)

    plan = _build_plan(
        args.models,
        multi_well_only=args.multi_well_only,
        horizons=horizons_filt,
        modes=modes_filt,
        wells=wells_filt,
    )

    # Sweep plan summary — helps SLURM array tasks confirm their slice.
    modes_expanded = list(modes_filt)
    if args.multi_well_only:
        modes_expanded = [m for m in modes_expanded if m == "multi_well"]
    n_expected = (
        len(args.models)
        * len(horizons_filt)
        * (
            (1 if "multi_well" in modes_expanded else 0)
            + (len(wells_filt) if "per_well" in modes_expanded else 0)
        )
    )
    print(
        f"[sweep plan] models={args.models} horizons={horizons_filt} "
        f"modes={modes_expanded} wells={len(wells_filt)} "
        f"→ expected_runs={n_expected} actual_plan={len(plan)}"
    )

    for run_spec in plan:
        if run_spec["is_fm"]:
            validate_zero_shot_preprocessing_metadata(
                CAMPAIGN_METADATA, model_name=run_spec["model"]
            )

    if args.dry_run:
        _print_plan(plan)
        return

    logger.info("═" * 70)
    logger.info("INNER MONGOLIA PRODUCTION SWEEP — %d runs", len(plan))
    logger.info(
        "  device=%s  max_epochs=%s  models=%s  horizons=%s  modes=%s  wells=%d",
        args.device,
        args.max_epochs,
        args.models,
        horizons_filt,
        modes_expanded,
        len(wells_filt),
    )
    logger.info("═" * 70)

    sweep_start = time.time()
    all_status: dict[str, list[dict]] = {}  # model → list of run statuses

    # Group plan by model for efficient FM batching
    current_model = None
    for run_spec in plan:
        model = run_spec["model"]
        horizon = run_spec["horizon"]
        mode = run_spec["mode"]
        well = run_spec["well"]
        is_fm = run_spec["is_fm"]
        is_tree = run_spec.get("is_tree", False)

        if model not in all_status:
            all_status[model] = []

        run_label = f"{model} h{horizon} {mode}"
        if well:
            run_label += f" {well}"

        logger.info("─" * 60)
        logger.info("RUN: %s", run_label)
        logger.info("─" * 60)

        # Compute expected output path for skip check
        if well:
            _skip_safe = _safe_well(well)
            out_path = (
                RESULTS_DIR
                / model
                / f"inner_mongolia_h{horizon}_per_well_{_skip_safe}.json"
            )
        elif mode == "multi_well" and is_fm:
            # FM multi_well uses a different naming convention (no mode prefix)
            out_path = (
                RESULTS_DIR / model / f"inner_mongolia_h{horizon}_multi_well.json"
            )
        else:
            out_path = RESULTS_DIR / model / f"inner_mongolia_h{horizon}_{mode}.json"

        if args.skip_existing and out_path.exists():
            logger.info("  SKIP (exists): %s", out_path)
            all_status[model].append(
                {"run": run_label, "status": "skipped", "reason": "exists"}
            )
            continue

        start = time.time()
        try:
            if is_fm:
                if mode == "multi_well":
                    result = _run_fm_multi_well(
                        model, horizon, max_samples=args.max_samples
                    )
                else:
                    # per_well individual run
                    set_global_seed(42)
                    safe = _safe_well(well)
                    dataset = InnerMongoliaDataset(
                        "configs/data/inner_mongolia.yaml",
                        horizon=horizon,
                        mode="per_well",
                        well_name=well,
                        filter_shutdowns=track_filter_shutdowns(
                            CAMPAIGN_METADATA.get("evaluation_track")
                        ),
                    )
                    if len(dataset) == 0:
                        elapsed = time.time() - start
                        all_status[model].append(
                            {
                                "run": run_label,
                                "status": "skipped",
                                "reason": "empty dataset",
                                "elapsed": round(elapsed, 1),
                            }
                        )
                        logger.warning("  Skipped: empty dataset")
                        continue

                    n_vars = dataset.n_vars
                    fm_class = _load_fm_class(model)
                    # Pass target_channel so FM predicts the correct channel
                    fm_model = fm_class(
                        task="forecasting",
                        n_vars=n_vars,
                        horizon=horizon,
                        window_size=90,
                        target_channel=dataset._target_col_idx,
                    )

                    # Temporal holdout
                    n_ds = len(dataset)
                    holdout = _make_holdout(dataset)
                    pw_train_pool, pw_test_idx = holdout.split(n_ds)

                    # Evaluate on held-out test
                    test_result = _zero_shot_evaluate(
                        fm_model,
                        dataset,
                        pw_test_idx,
                        max_samples=args.max_samples,
                        train_idx=pw_train_pool,
                    )

                    # Inner CV for variance
                    cv = _make_inner_cv(dataset, pw_train_pool)
                    inner_splits = cv.get_splits(len(pw_train_pool))
                    fold_results = []
                    for fold_idx, (local_train, local_val) in enumerate(inner_splits):
                        global_val = pw_train_pool[local_val]
                        fold_result = _zero_shot_evaluate(
                            fm_model,
                            dataset,
                            global_val,
                            max_samples=args.max_samples,
                            train_idx=pw_train_pool[local_train],
                        )
                        fold_results.append(_unwrap_eval_result(fold_result, fold_idx))

                    cv_agg = _aggregate(fold_results)
                    result = {
                        "test_metrics": test_result["metrics"],
                        "test_indices": test_result["sample_indices"],
                        "test_predictions": test_result["predictions"],
                        "test_targets": test_result["targets"],
                        "cv_aggregate": cv_agg,
                        "cv_fold_results": fold_results,
                        "n_train": len(pw_train_pool),
                        "n_test": len(pw_test_idx),
                        "n_cv_folds": len(inner_splits),
                        "split_metadata": _split_metadata(
                            dataset,
                            n_train=len(pw_train_pool),
                            n_test=len(pw_test_idx),
                            n_cv_folds=len(inner_splits),
                        ),
                        "well": well,
                    }

                    out_path = (
                        RESULTS_DIR
                        / model
                        / f"inner_mongolia_h{horizon}_per_well_{safe}.json"
                    )
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    attach_campaign_metadata(
                        result, CAMPAIGN_METADATA, output_path=out_path
                    )
                    out_path.write_text(
                        json.dumps(
                            _make_serializable(result), indent=2, allow_nan=False
                        )
                    )
                    logger.info("  Saved %s", out_path)
            elif is_tree:
                # Tree model — sklearn-style fit/predict path
                raise NotImplementedError(f"No tree-model runner for {model}")
            else:
                # Trained model — uses nested CV
                result = _run_trained_model(
                    model,
                    horizon,
                    mode,
                    well,
                    args.max_epochs,
                    args.device,
                    use_mlflow=not args.no_mlflow,
                )

            tm = parse_metric_json_object(json.dumps(result.get("test_metrics", {})))
            elapsed = time.time() - start
            metric_names = ("mae", "rmse", "mase", "r2", "r2_prod")
            metric_str = format_direct_metrics(tm, metric_names, precision=4)
            metric_summary = direct_metric_summary(tm, metric_names)
            all_status[model].append(
                {
                    "run": run_label,
                    "status": "ok",
                    "elapsed": round(elapsed, 1),
                    "test_metrics": metric_summary,
                }
            )
            logger.info("✓ %s: %s (%.1fs)", run_label, metric_str, elapsed)

        except ImportError as e:
            # FM model dependency not available (e.g. TimesFM needs Python <3.12, TiRex not installed)
            # Write a graceful unavailability stub so downstream code can filter rather than crash.
            elapsed = time.time() - start
            stub = {
                "test_metrics": {},
                "cv_aggregate": {},
                "cv_fold_results": [],
                "status": "unavailable",
                "reason": str(e),
                "n_train": 0,
                "n_test": 0,
                "n_cv_folds": 0,
            }
            if is_fm:
                try:
                    stub_path = out_path
                    stub_path.parent.mkdir(parents=True, exist_ok=True)
                    attach_campaign_metadata(stub, CAMPAIGN_METADATA, output_path=stub_path)
                    stub_path.write_text(json.dumps(stub, indent=2, allow_nan=False))
                    logger.warning(
                        "  UNAVAILABLE %s → stub written: %s", run_label, stub_path
                    )
                except Exception:
                    pass
            all_status[model].append(
                {
                    "run": run_label,
                    "status": "unavailable",
                    "elapsed": round(elapsed, 1),
                    "error": str(e),
                }
            )
            logger.error("✗ %s unavailable: %s (%.1fs)", run_label, e, elapsed)

        except Exception as e:
            elapsed = time.time() - start
            all_status[model].append(
                {
                    "run": run_label,
                    "status": "error",
                    "elapsed": round(elapsed, 1),
                    "error": str(e),
                }
            )
            logger.error("✗ %s failed: %s (%.1fs)", run_label, e, elapsed)
            traceback.print_exc()

    # ── Per-model summary files ──────────────────────────────────
    for model, statuses in all_status.items():
        summary_path = RESULTS_DIR / model / "summary_production_inner_mongolia.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(_make_serializable(statuses), indent=2, allow_nan=False)
        )
        logger.info("Summary saved: %s", summary_path)

    # ── Final report ─────────────────────────────────────────────
    total_elapsed = time.time() - sweep_start
    n_ok = sum(1 for sts in all_status.values() for s in sts if s["status"] == "ok")
    n_err = sum(1 for sts in all_status.values() for s in sts if s["status"] == "error")
    n_skip = sum(
        1 for sts in all_status.values() for s in sts if s["status"] == "skipped"
    )

    print(f"\n{'═' * 70}")
    print(f"  INNER MONGOLIA PRODUCTION SWEEP COMPLETE")
    print(f"{'═' * 70}")
    print(f"  Total time: {total_elapsed:.0f}s ({total_elapsed / 60:.1f} min)")
    print(f"  OK: {n_ok}  Errors: {n_err}  Skipped: {n_skip}")
    for model, statuses in all_status.items():
        ok = sum(1 for s in statuses if s["status"] == "ok")
        err = sum(1 for s in statuses if s["status"] == "error")
        skip = sum(1 for s in statuses if s["status"] == "skipped")
        print(f"    {model:12s} — ok={ok}, err={err}, skip={skip}")
    print(f"{'═' * 70}\n")


if __name__ == "__main__":
    main()
