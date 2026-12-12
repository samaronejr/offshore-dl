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
from collections.abc import Sequence
from pathlib import Path

# Allow invocation from project root or via docker_run.sh
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for sweep_utils

import sweep_utils as _sweep_utils

from offshore_dl.data.datasets import InnerMongoliaDataset
from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_consumer import (
    direct_evaluation_claim as _direct_evaluation_claim,
)
from offshore_dl.data.forecasting_launcher_selection import (
    ForecastingLauncherNamespace,
    ForecastingRunSpec,
    flatten_forecasting_well_occurrences,
    resolve_forecasting_launcher_modes,
    resolve_forecasting_launcher_wells,
    validate_existing_forecasting_artifact,
    validate_forecasting_plan_output_paths,
)
from offshore_dl.data.forecasting_well_selection import (
    ExperimentDatasetOptions,
    RequestedWells,
    build_forecasting_artifact_contract,
    resolve_forecasting_well_selection,
)
from offshore_dl.evaluation.aggregation import (
    direct_metric_summary,
    format_direct_metrics,
)
from offshore_dl.evaluation.scalar_metric import parse_metric_json_object
from offshore_dl.training.experiment import NestedRunResult
from offshore_dl.utils.atomic_output import atomic_write_text
from offshore_dl.utils.campaign import (
    CampaignMetadata,
    attach_campaign_metadata,
    build_campaign_metadata,
    campaign_output_root,
    screening_result_metadata,
    track_filter_shutdowns,
    validate_zero_shot_preprocessing_metadata,
)
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.results import resolve_results_dir
from offshore_dl.utils.serialization import (
    make_serializable as _make_serializable,
)
from offshore_dl.utils.serialization import (
    make_serializable_mapping as _make_serializable_mapping,
)

_make_holdout = _sweep_utils.make_holdout
_make_inner_cv = _sweep_utils.make_inner_cv
_split_metadata = _sweep_utils.split_metadata
_aggregate = _sweep_utils.aggregate
_zero_shot_evaluate = _sweep_utils.zero_shot_evaluate
_unwrap_eval_result = _sweep_utils._unwrap_eval_result
_load_fm_class = _sweep_utils.load_fm_class
_parse_horizons = _sweep_utils.parse_horizons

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
DATASET_CONFIG = load_merged_config(
    "configs/base.yaml", "configs/data/inner_mongolia.yaml"
)
WELLS = list(
    resolve_forecasting_well_selection(
        DATASET_CONFIG, "multi_well", None
    ).selected_wells
)

RESULTS_DIR = resolve_results_dir(for_write=True)
CAMPAIGN_METADATA: CampaignMetadata = build_campaign_metadata()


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
) -> NestedRunResult:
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

    ds_kwargs: ExperimentDatasetOptions = {
        "horizon": horizon,
        "mode": mode,
        "filter_shutdowns": track_filter_shutdowns(
            str(CAMPAIGN_METADATA.get("evaluation_track") or "")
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
        preprocessing_profile=str(CAMPAIGN_METADATA.get("preprocessing_profile") or "") or None,
    )

    # Temporal holdout: last 20% as test
    n = len(runner.dataset)
    holdout = _make_holdout(runner.dataset)
    train_pool, test_indices = holdout.split(n)
    if not isinstance(runner.dataset, InnerMongoliaDataset):
        raise TypeError("forecasting runner did not retain an InnerMongoliaDataset")
    dataset = runner.dataset
    artifact = build_forecasting_artifact_contract(dataset.selection, horizon)
    out_path = RESULTS_DIR / model_name / artifact.filename
    selection_metadata = artifact.validate(
        dataset.get_metadata(), artifact.metadata(dataset.get_metadata()), out_path
    )

    results = runner.run_nested(
        train_pool=train_pool,
        test_indices=test_indices,
        use_mlflow=use_mlflow,
    )
    results["status"] = "ok"
    results["split_metadata"] = _split_metadata(
        runner.dataset,
        n_train=len(train_pool),
        n_test=len(test_indices),
        n_cv_folds=results.get("n_cv_folds", 0),
    )

    serialized_results = _make_serializable_mapping(results)
    _ = attach_campaign_metadata(
        serialized_results,
        CAMPAIGN_METADATA,
        output_path=out_path,
        selection_metadata=selection_metadata,
        model_shape_metadata=results["model_shape_metadata"],
    )
    complete_results = artifact.complete_result_payload(
        serialized_results, dataset.get_metadata(), out_path
    )
    document = json.dumps(
        _make_serializable(complete_results), indent=2, allow_nan=False
    )
    atomic_write_text(out_path, document)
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


run_trained_model = _run_trained_model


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
            str(CAMPAIGN_METADATA.get("evaluation_track") or "")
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

    result: dict[str, object] = {
        **_direct_evaluation_claim(max_samples),
        "test_metrics": test_result["metrics"],
        "test_indices": test_result["sample_indices"],
        "test_predictions": test_result["predictions"],
        "test_targets": test_result["targets"],
        "cv_aggregate": cv_agg,
        "cv_fold_results": cv_fold_results,
        "n_train": len(train_pool),
        "n_test": len(test_result["sample_indices"]),
        "n_cv_folds": len(inner_splits),
        "split_metadata": _split_metadata(
            dataset,
            n_train=len(train_pool),
            n_test=len(test_result["sample_indices"]),
            n_cv_folds=len(inner_splits),
        ),
    }

    artifact = build_forecasting_artifact_contract(dataset.selection, horizon)
    out_path = RESULTS_DIR / model_name / artifact.filename
    selection_metadata = artifact.validate(
        dataset.get_metadata(), artifact.metadata(dataset.get_metadata()), out_path
    )
    serialized_result = _make_serializable_mapping(result)
    _ = attach_campaign_metadata(
        serialized_result,
        CAMPAIGN_METADATA,
        output_path=out_path,
        selection_metadata=selection_metadata,
    )
    complete_result = artifact.complete_result_payload(
        serialized_result, dataset.get_metadata(), out_path
    )
    document = json.dumps(
        _make_serializable(complete_result), indent=2, allow_nan=False
    )
    atomic_write_text(out_path, document)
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
        dataset = InnerMongoliaDataset(
            "configs/data/inner_mongolia.yaml",
            horizon=horizon,
            mode="per_well",
            well_name=well,
            filter_shutdowns=track_filter_shutdowns(
                str(CAMPAIGN_METADATA.get("evaluation_track") or "")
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
        result: dict[str, object] = {
            **_direct_evaluation_claim(max_samples),
            "test_metrics": test_result["metrics"],
            "test_indices": test_result["sample_indices"],
            "test_predictions": test_result["predictions"],
            "test_targets": test_result["targets"],
            "cv_aggregate": cv_agg,
            "cv_fold_results": cv_fold_results,
            "n_train": len(train_pool),
            "n_test": len(test_result["sample_indices"]),
            "n_cv_folds": len(inner_splits),
            "split_metadata": _split_metadata(
                dataset,
                n_train=len(train_pool),
                n_test=len(test_result["sample_indices"]),
                n_cv_folds=len(inner_splits),
            ),
            "well": well,
        }

        artifact = build_forecasting_artifact_contract(dataset.selection, horizon)
        out_path = RESULTS_DIR / model_name / artifact.filename
        selection_metadata = artifact.validate(
            dataset.get_metadata(), artifact.metadata(dataset.get_metadata()), out_path
        )
        serialized_result = _make_serializable_mapping(result)
        _ = attach_campaign_metadata(
            serialized_result,
            CAMPAIGN_METADATA,
            output_path=out_path,
            selection_metadata=selection_metadata,
        )
        complete_result = artifact.complete_result_payload(
            serialized_result, dataset.get_metadata(), out_path
        )
        document = json.dumps(
            _make_serializable(complete_result), indent=2, allow_nan=False
        )
        atomic_write_text(out_path, document)
        logger.info("  Saved %s", out_path)

        per_well_results.append(
            {
                "well": well,
                **_direct_evaluation_claim(max_samples),
                "test_metrics": test_result["metrics"],
                "cv_aggregate": cv_agg,
            }
        )

    return per_well_results


# ═══════════════════════════════════════════════════════════════════
# Main orchestrator
# ═══════════════════════════════════════════════════════════════════


def build_plan(
    models: list[str],
    horizons: list[int] | None = None,
    modes: Sequence[str] | None = None,
    wells: RequestedWells = None,
) -> list[ForecastingRunSpec]:
    """Build the ordered list of runs for the sweep.

    Filters:
      - ``horizons`` — subset of HORIZONS (defaults to all).
      - ``modes`` — subset of MODES (defaults to all).
      - ``wells`` — subset of WELLS applied to per_well mode only.
    """
    h_list = list(horizons) if horizons else list(HORIZONS)
    m_list = list(
        resolve_forecasting_launcher_modes(
            DATASET_CONFIG,
            None if modes is None else (modes,),
            MODES,
        )
    )
    w_list = list(resolve_forecasting_launcher_wells(DATASET_CONFIG, wells, m_list))

    plan: list[ForecastingRunSpec] = []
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


def _print_plan(plan: list[ForecastingRunSpec]) -> None:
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
        "--horizons",
        nargs="+",
        type=int,
        default=None,
        help=f"Subset of horizons to run; default = all {HORIZONS}",
    )
    parser.add_argument(
        "--modes",
        action="append",
        nargs="+",
        default=None,
        choices=MODES,
        help=f"Subset of modes to run; default = all {MODES}",
    )
    parser.add_argument(
        "--wells",
        action="append",
        nargs="*",
        default=None,
        help=(
            "Exact well ID for per_well mode (e.g. 54-16X); one well per invocation; "
            "unknown or malformed IDs fail closed."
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
        "--screening-only",
        action="store_true",
        help="Stamp artifacts as non-claim screening evidence",
    )
    parser.add_argument(
        "--evaluation-track",
        default=None,
        choices=["all_period", "productive_filtered"],
        help="Campaign evaluation track",
    )

    args = parser.parse_args(
        namespace=ForecastingLauncherNamespace(ALL_MODELS, str(RESULTS_DIR))
    )
    horizons_filt = _parse_horizons(args.horizons, HORIZONS)
    modes_filt = list(
        resolve_forecasting_launcher_modes(DATASET_CONFIG, args.modes, MODES)
    )
    requested_wells = flatten_forecasting_well_occurrences(args.wells)
    plan = build_plan(
        args.models,
        horizons=horizons_filt,
        modes=modes_filt,
        wells=requested_wells,
    )
    validate_forecasting_plan_output_paths(DATASET_CONFIG, plan)
    wells_filt = list(
        resolve_forecasting_launcher_wells(DATASET_CONFIG, requested_wells, modes_filt)
    )

    base_results_dir = resolve_results_dir(args.results_dir, for_write=True)
    CAMPAIGN_METADATA = {
        **build_campaign_metadata(
            campaign_id=args.campaign_id,
            preprocessing_profile=args.preprocessing_profile,
            evaluation_track=args.evaluation_track,
        ),
        **screening_result_metadata(args.screening_only),
    }
    RESULTS_DIR = campaign_output_root(base_results_dir, CAMPAIGN_METADATA)

    # Sweep plan summary — helps SLURM array tasks confirm their slice.
    modes_expanded = list(modes_filt)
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
    all_status: dict[str, list[dict[str, object]]] = {}

    # Group plan by model for efficient FM batching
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

        selection = resolve_forecasting_well_selection(DATASET_CONFIG, mode, well)
        artifact = build_forecasting_artifact_contract(selection, horizon)
        out_path = RESULTS_DIR / model / artifact.filename

        if args.skip_existing and out_path.exists():
            _ = validate_existing_forecasting_artifact(
                out_path,
                artifact,
                lambda: (
                    InnerMongoliaDataset(
                        "configs/data/inner_mongolia.yaml",
                        horizon=horizon,
                        mode=mode,
                        well_name=well,
                        filter_shutdowns=track_filter_shutdowns(
                            str(CAMPAIGN_METADATA.get("evaluation_track") or "")
                        ),
                    ).split_identity
                ),
            )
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
                    dataset = InnerMongoliaDataset(
                        "configs/data/inner_mongolia.yaml",
                        horizon=horizon,
                        mode="per_well",
                        well_name=well,
                        filter_shutdowns=track_filter_shutdowns(
                            str(CAMPAIGN_METADATA.get("evaluation_track") or "")
                        ),
                    )
                    selection_metadata = artifact.validate(
                        dataset.get_metadata(),
                        artifact.metadata(dataset.get_metadata()),
                        out_path,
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
                    result: dict[str, object] = {
                        **_direct_evaluation_claim(args.max_samples),
                        "test_metrics": test_result["metrics"],
                        "test_indices": test_result["sample_indices"],
                        "test_predictions": test_result["predictions"],
                        "test_targets": test_result["targets"],
                        "cv_aggregate": cv_agg,
                        "cv_fold_results": fold_results,
                        "n_train": len(pw_train_pool),
                        "n_test": len(test_result["sample_indices"]),
                        "n_cv_folds": len(inner_splits),
                        "split_metadata": _split_metadata(
                            dataset,
                            n_train=len(pw_train_pool),
                            n_test=len(test_result["sample_indices"]),
                            n_cv_folds=len(inner_splits),
                        ),
                        "well": well,
                    }

                    serialized_result = _make_serializable_mapping(result)
                    _ = attach_campaign_metadata(
                        serialized_result,
                        CAMPAIGN_METADATA,
                        output_path=out_path,
                        selection_metadata=selection_metadata,
                    )
                    complete_result = artifact.complete_result_payload(
                        serialized_result, dataset.get_metadata(), out_path
                    )
                    document = json.dumps(
                        _make_serializable(complete_result),
                        indent=2,
                        allow_nan=False,
                    )
                    atomic_write_text(out_path, document)
                    logger.info("  Saved %s", out_path)
            elif is_tree:
                # Tree model — sklearn-style fit/predict path
                raise NotImplementedError(f"No tree-model runner for {model}")
            else:
                # Trained model — uses nested CV
                result = dict(
                    _run_trained_model(
                        model,
                        horizon,
                        mode,
                        well,
                        args.max_epochs,
                        args.device,
                        use_mlflow=not args.no_mlflow,
                    )
                )

            tm = parse_metric_json_object(json.dumps(result.get("test_metrics", {})))
            elapsed = time.time() - start
            metric_names = ("mae", "rmse", "mase", "r2", "r2_prod")
            metric_str = format_direct_metrics(tm, metric_names, precision=4)
            metric_summary = direct_metric_summary(tm, metric_names)
            result_status = result.get("status")
            if result_status not in ("ok", "diagnostic"):
                raise FeatureSchemaContractError(
                    "invalid_result_status",
                    run_label,
                    f"expected ok or diagnostic, got {result_status!r}",
                )
            all_status[model].append(
                {
                    "run": run_label,
                    "status": result_status,
                    "elapsed": round(elapsed, 1),
                    "test_metrics": metric_summary,
                    **screening_result_metadata(args.screening_only),
                    "claim_grade": (
                        False
                        if args.screening_only
                        else result.get("claim_grade", result_status == "ok")
                    ),
                    "nonclaim_reason": (
                        "screening_only"
                        if args.screening_only
                        else result.get("nonclaim_reason")
                    ),
                }
            )
            logger.info("✓ %s: %s (%.1fs)", run_label, metric_str, elapsed)

        except ImportError as e:
            # FM model dependency not available (e.g. TimesFM needs Python <3.12, TiRex not installed)
            # Write a graceful unavailability stub so downstream code can filter rather than crash.
            elapsed = time.time() - start
            stub: dict[str, object] = {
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
                stub_path = out_path
                stub_dataset = InnerMongoliaDataset(
                    "configs/data/inner_mongolia.yaml",
                    horizon=horizon,
                    mode=mode,
                    well_name=well,
                    filter_shutdowns=track_filter_shutdowns(
                        str(CAMPAIGN_METADATA.get("evaluation_track") or "")
                    ),
                )
                serialized_stub = _make_serializable_mapping(stub)
                _ = attach_campaign_metadata(
                    serialized_stub,
                    CAMPAIGN_METADATA,
                    output_path=stub_path,
                    selection_metadata=artifact.metadata(),
                )
                complete_stub = artifact.complete_result_payload(
                    serialized_stub, stub_dataset.get_metadata(), stub_path
                )
                document = json.dumps(complete_stub, indent=2, allow_nan=False)
                atomic_write_text(stub_path, document)
                logger.warning(
                    "  UNAVAILABLE %s → stub written: %s", run_label, stub_path
                )
            all_status[model].append(
                {
                    "run": run_label,
                    "status": "unavailable",
                    "elapsed": round(elapsed, 1),
                    "error": str(e),
                }
            )
            logger.error("✗ %s unavailable: %s (%.1fs)", run_label, e, elapsed)

        except FeatureSchemaContractError:
            raise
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
        atomic_write_text(
            summary_path,
            json.dumps(_make_serializable(statuses), indent=2, allow_nan=False),
        )
        logger.info("Summary saved: %s", summary_path)

    # ── Final report ─────────────────────────────────────────────
    total_elapsed = time.time() - sweep_start
    n_ok = sum(1 for sts in all_status.values() for s in sts if s["status"] == "ok")
    n_err = sum(1 for sts in all_status.values() for s in sts if s["status"] == "error")
    n_skip = sum(
        1 for sts in all_status.values() for s in sts if s["status"] == "skipped"
    )
    n_diagnostic = sum(
        1 for sts in all_status.values() for s in sts if s["status"] == "diagnostic"
    )

    print(f"\n{'═' * 70}")
    print("  INNER MONGOLIA PRODUCTION SWEEP COMPLETE")
    print(f"{'═' * 70}")
    print(f"  Total time: {total_elapsed:.0f}s ({total_elapsed / 60:.1f} min)")
    print(
        f"  OK: {n_ok}  Diagnostic: {n_diagnostic}  ",
        f"Errors: {n_err}  Skipped: {n_skip}",
        sep="",
    )
    for model, statuses in all_status.items():
        ok = sum(1 for s in statuses if s["status"] == "ok")
        err = sum(1 for s in statuses if s["status"] == "error")
        skip = sum(1 for s in statuses if s["status"] == "skipped")
        diagnostic = sum(1 for s in statuses if s["status"] == "diagnostic")
        print(
            f"    {model:12s} — ok={ok}, diagnostic={diagnostic}, ",
            f"err={err}, skip={skip}",
            sep="",
        )
    print(f"{'═' * 70}\n")


if __name__ == "__main__":
    main()
