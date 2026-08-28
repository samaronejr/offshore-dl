"""Standalone LightGBM baseline for Ganymede forecasting.

Loads preprocessed per-well parquet files, adds enhanced autoregressive /
seasonal features, reproduces the benchmark's grouped temporal holdout + inner
GroupedExpandingWindowCV protocol, and writes benchmark-compatible JSON files.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.analysis.forecasting_repair_lightgbm import (
    DEFAULT_PARAMS,
    LightgbmResult,
    SampleMeta,
    SupervisedData,
    _aggregate,
    _build_supervised_data,
    _evaluate_split,
    _predict_multioutput,
    load_selected_well_frames,
)
from offshore_dl.analysis.forecasting_repair_lightgbm_payload import (
    HorizonRunOutcome,
    HorizonRunSpec,
    build_lightgbm_payload,
)
from offshore_dl.data.forecasting_well_selection import (
    build_forecasting_dataset_split_identity,
    resolve_forecasting_well_selection,
)
from offshore_dl.data.ganymede_lightgbm_artifact import (
    LightgbmArtifactPublication,
    ScalarFoldResult,
    complete_and_persist_lightgbm_result,
)
from offshore_dl.evaluation.aggregation import format_metric, read_direct_metric
from offshore_dl.evaluation.cv import (
    GroupedExpandingWindowCV,
    GroupedTemporalHoldoutSplitter,
    resolve_cv_gap,
)
from offshore_dl.evaluation.scalar_metric import parse_metric_json_object
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.results import resolve_results_dir

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Re-exported for tests that monkeypatch the LightGBM boundary on this module,
# and for tests/test_fold_aggregation.py which imports _aggregate from here.
__all__ = ("SampleMeta", "SupervisedData", "_aggregate")
RESULTS_DIR = resolve_results_dir(for_write=True) / "lightgbm"


def run_horizon(
    cfg_path: str,
    horizon: int,
    max_samples: int | None,
    output_dir: Path,
    *,
    mode: str = "multi_well",
    wells: tuple[str, ...] | None = None,
) -> LightgbmResult:
    cfg = load_merged_config("configs/base.yaml", cfg_path)
    mase_seasonal_period = int(cfg.data.forecasting.get("mase_seasonal_period", 1))
    input_window = int(cfg.data.forecasting.input_window)
    dataset_gap = int(cfg.data.forecasting.get("gap", 0))
    processed_dir = Path(cfg.data.paths.processed)
    selection = resolve_forecasting_well_selection(cfg, mode, wells)
    wells = load_selected_well_frames(processed_dir, selection)
    split_identity = build_forecasting_dataset_split_identity(
        cfg,
        processed_dir,
        selection,
        input_window=input_window,
        horizon=horizon,
        gap=dataset_gap,
        filter_shutdowns=False,
    )
    dataset = _build_supervised_data(
        wells,
        target_col=cfg.data.target_column,
        input_window=input_window,
        horizon=horizon,
        gap=dataset_gap,
        max_samples=max_samples,
    )

    if len(dataset.X) < 2:
        raise ValueError("Not enough samples to run LightGBM baseline")

    cv_gap = resolve_cv_gap(
        cfg.data.get("cv_gap_policy", "causal_horizon"),
        task="forecasting",
        input_window=input_window,
        horizon=int(horizon),
        dataset_gap=dataset_gap,
        explicit_gap=cfg.data.get("cv_gap", None),
    )
    holdout = GroupedTemporalHoldoutSplitter(test_ratio=0.2, groups=dataset.groups, gap=cv_gap)
    train_pool, test_idx = holdout.split(len(dataset.X))

    cv = GroupedExpandingWindowCV(
        groups=dataset.groups[train_pool], n_splits=3, min_train_ratio=0.5, gap=cv_gap
    )
    inner_splits = cv.get_splits(len(train_pool))

    cv_fold_results: list[ScalarFoldResult] = []
    for fold_idx, (local_train, local_val) in enumerate(inner_splits):
        global_train = train_pool[local_train]
        global_val = train_pool[local_val]
        metrics, _ = _evaluate_split(
            dataset,
            global_train,
            global_val,
            DEFAULT_PARAMS,
            mase_seasonal_period,
        )
        cv_fold_results.append(
            {
                "fold_idx": fold_idx,
                "metrics": metrics,
                "n_train": len(global_train),
                "n_val": len(global_val),
            }
        )

    test_metrics, models = _evaluate_split(
        dataset,
        train_pool,
        test_idx,
        DEFAULT_PARAMS,
        mase_seasonal_period,
    )
    test_predictions = _predict_multioutput(models, dataset.X[test_idx])
    test_metric_payload = parse_metric_json_object(json.dumps(test_metrics))

    result = build_lightgbm_payload(
        HorizonRunSpec(
            selection=selection,
            split_identity=split_identity,
            horizon=horizon,
            input_window=input_window,
            gap=dataset_gap,
            mase_seasonal_period=mase_seasonal_period,
            max_samples=max_samples,
        ),
        HorizonRunOutcome(
            dataset=dataset,
            train_pool=train_pool,
            test_idx=test_idx,
            test_predictions=test_predictions,
            test_metric_payload=test_metric_payload,
            cv_fold_results=cv_fold_results,
            n_cv_folds=len(inner_splits),
            models=models,
        ),
    )

    complete_result, out_path = complete_and_persist_lightgbm_result(
        result,
        LightgbmArtifactPublication(
            selection=selection,
            split_identity=split_identity,
            horizon=horizon,
            sample_well_names=tuple(item["well_name"] for item in dataset.sample_meta),
            output_dir=output_dir,
        ),
    )
    logger.info("Saved %s", out_path)
    logger.info(
        "h=%d test metrics: mae=%s rmse=%s r2=%s",
        horizon,
        format_metric(read_direct_metric(test_metric_payload, "mae"), precision=4),
        format_metric(read_direct_metric(test_metric_payload, "rmse"), precision=4),
        format_metric(read_direct_metric(test_metric_payload, "r2"), precision=4),
    )
    return complete_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[7, 14, 30, 90],
        help="Forecast horizons to evaluate.",
    )
    parser.add_argument(
        "--mode",
        choices=("multi_well", "per_well"),
        default="multi_well",
        help="Well-selection mode for the diagnostic.",
    )
    parser.add_argument(
        "--wells",
        nargs="+",
        default=None,
        help="Exactly one configured well identifier; valid only in per-well mode.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on total supervised samples for smoke tests.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Accepted for compatibility; LightGBM runs on CPU in this script.",
    )
    parser.add_argument(
        "--config",
        default="configs/data/ganymede.yaml",
        help="Dataset config path.",
    )
    parser.add_argument(
        "--results-dir",
        default=str(RESULTS_DIR),
        help="Output root for repaired LightGBM artifacts.",
    )
    args = parser.parse_args()
    if args.mode == "multi_well" and args.wells is not None:
        parser.error("--wells is valid only with --mode per_well")
    return args


def main() -> None:
    args = parse_args()
    set_global_seed(42)
    output_dir = resolve_results_dir(args.results_dir, for_write=True)
    logger.info("Running Ganymede LightGBM baseline on device=%s", args.device)
    for horizon in args.horizons:
        run_horizon(
            cfg_path=args.config,
            horizon=horizon,
            max_samples=args.max_samples,
            output_dir=output_dir,
            mode=args.mode,
            wells=tuple(args.wells) if args.wells is not None else None,
        )


if __name__ == "__main__":
    main()
