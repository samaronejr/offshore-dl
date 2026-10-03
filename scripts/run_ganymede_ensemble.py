"""Ensemble stacking for Ganymede gas production forecasting.

Combines zero-shot foundation models with trained forecasters using a
linear regression stacker trained on inner-CV out-of-fold predictions and
evaluated on the same grouped temporal holdout used by the base runs.

Method (Modi & Pan 2025-inspired):
1. Collect per-sample validation/test predictions from each base model.
2. Build stacked features from base-model forecasts.
3. Fit a linear regression meta-learner on validation-fold predictions.
4. Evaluate the stacker on the held-out test set.

Notes
-----
- Existing result JSONs in this repo currently contain aggregate metrics only.
  When sample-level predictions are missing, this script can regenerate
  zero-shot FM predictions directly.
- Trained-model regeneration requires re-running training because checkpoints
  are not stored in the repository results. By default those models are
  skipped unless ``--retrain-trained-models`` is passed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import torch
from sklearn.linear_model import LinearRegression

# Allow invocation from project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from offshore_dl.data.datasets import GanymedeDataset
from offshore_dl.data.forecasting_artifact_consumer import (
    load_forecasting_artifact_for_consumer,
)
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ExperimentDatasetOptions,
    ForecastingSplitIdentity,
    build_forecasting_artifact_contract,
    require_current_forecasting_split_identity,
    resolve_forecasting_well_selection,
)
from offshore_dl.evaluation.aggregation import format_metric, read_direct_metric
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    parse_metric_json_object,
)
from offshore_dl.models.zero_shot_forecasting import raw_target_history
from offshore_dl.run_experiment import build_experiment
from offshore_dl.utils.atomic_output import atomic_write_text
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.serialization import (
    SerializableInput,
)
from offshore_dl.utils.serialization import (
    make_serializable as _make_serializable,
)
from scripts.sweep_utils import (
    collect_mase_context as _collect_mase_context,
)
from scripts.sweep_utils import (
    extract_metadata_arrays as _extract_metadata_arrays,
)
from scripts.sweep_utils import (
    load_fm_class as _load_fm_class,
)
from scripts.sweep_utils import (
    make_holdout as _make_holdout,
)
from scripts.sweep_utils import (
    make_inner_cv as _make_inner_cv,
)
from scripts.sweep_utils import (
    resolve_dataset_mase_seasonal_period as _resolve_dataset_mase_seasonal_period,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "ensemble_stack"
HORIZONS = [7, 14, 30, 90]
FM_MODELS = ["timesfm", "tirex", "chronos"]
TRAINED_MODELS = ["lstm", "deeponet", "patchtst"]
DEFAULT_MODELS = FM_MODELS + TRAINED_MODELS


class EnsembleArguments(argparse.Namespace):
    horizons: list[int] = HORIZONS
    models: list[str] = DEFAULT_MODELS
    batch_size: int = 32
    device: str = "cpu"
    max_epochs: int | None = None
    retrain_trained_models: bool = False


def load_result_artifact(path: Path) -> JsonObject | None:
    if not path.exists():
        return None
    cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
    value, _identity = load_forecasting_artifact_for_consumer(cfg, path)
    return value if value["status"] == "ok" else None


def _stack_fold_payloads(
    cv_fold_results: list[dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    blocks = []
    for fold in cv_fold_results:
        if not {"sample_indices", "predictions", "targets"}.issubset(fold):
            return None
        blocks.append(
            (
                np.asarray(fold["sample_indices"], dtype=np.int64),
                np.asarray(fold["predictions"], dtype=np.float32),
                np.asarray(fold["targets"], dtype=np.float32),
            )
        )

    if not blocks:
        return None

    indices = np.asarray(np.concatenate([b[0] for b in blocks]), dtype=np.int64)
    predictions = np.asarray(
        np.concatenate([b[1] for b in blocks], axis=0), dtype=np.float32
    )
    targets = np.asarray(
        np.concatenate([b[2] for b in blocks], axis=0), dtype=np.float32
    )
    if np.unique(indices).size != indices.size:
        raise ValueError("Duplicate train sample indices in stored predictions")
    order = np.argsort(indices)
    return indices[order], predictions[order], targets[order]


def _bundle_from_result(model_name: str, result: dict) -> dict | None:
    train_payload = _stack_fold_payloads(result.get("cv_fold_results", []))
    if train_payload is None:
        return None
    if not {"test_indices", "test_predictions", "test_targets"}.issubset(result):
        return None

    train_indices, train_predictions, train_targets = train_payload
    return {
        "model": model_name,
        "source": "stored_result",
        "train_indices": train_indices,
        "train_predictions": train_predictions,
        "train_targets": train_targets,
        "test_indices": np.asarray(result["test_indices"], dtype=np.int64),
        "test_predictions": np.asarray(result["test_predictions"], dtype=np.float32),
        "test_targets": np.asarray(result["test_targets"], dtype=np.float32),
    }


def _predict_fm_indices(
    model,
    dataset: GanymedeDataset,
    indices: np.ndarray,
    batch_size: int,
    train_idx: np.ndarray | None,
) -> dict[str, SerializableInput]:
    all_preds = []
    all_targets = []
    metadata_rows = []
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        batch_x = torch.stack([
            torch.from_numpy(raw_target_history(dataset, int(i))) for i in batch_idx
        ])
        batch_y = torch.stack([dataset[int(i)][1] for i in batch_idx])
        batch_metadata = [dataset[int(i)][2] for i in batch_idx]
        batch = (batch_x, batch_y, batch_metadata)
        preds = model.predict(batch)
        all_preds.append(preds.detach().cpu())
        all_targets.append(batch_y.cpu())
        metadata_rows.extend(batch_metadata)

    predictions = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    groups, order = _extract_metadata_arrays(metadata_rows)
    y_train, y_train_groups, y_train_order = _collect_mase_context(dataset, train_idx)
    mase_seasonal_period = _resolve_dataset_mase_seasonal_period(dataset)
    return {
        "sample_indices": np.asarray(indices, dtype=np.int64),
        "predictions": predictions,
        "targets": targets,
        "metrics": MetricRegistry.compute(
            "forecasting",
            predictions,
            targets,
            seasonal_period=mase_seasonal_period,
            y_train=y_train,
            groups=groups,
            y_train_groups=y_train_groups,
            order=order,
            y_train_order=y_train_order,
        ),
        "mase_seasonal_period": mase_seasonal_period,
    }


def _regenerate_fm_bundle(
    model_name: str,
    horizon: int,
    batch_size: int,
) -> dict[str, SerializableInput]:
    set_global_seed(42)
    dataset = GanymedeDataset(
        "configs/data/ganymede.yaml",
        horizon=horizon,
        mode="multi_well",
        filter_shutdowns=False,
    )
    fm_class = _load_fm_class(model_name)
    model = fm_class(
        task="forecasting",
        n_vars=dataset.n_vars,
        horizon=horizon,
        window_size=dataset.input_window,
        target_channel=dataset._target_col_idx,
    )

    holdout = _make_holdout(dataset)
    train_pool, test_indices = holdout.split(len(dataset))

    inner_cv = _make_inner_cv(dataset, train_pool)
    inner_splits = inner_cv.get_splits(len(train_pool))
    fold_payloads = []
    for local_train, local_val in inner_splits:
        global_val = train_pool[local_val]
        fold_payloads.append(
            _predict_fm_indices(
                model,
                dataset,
                global_val,
                batch_size,
                train_pool[local_train],
            )
        )

    train_indices, train_predictions, train_targets = _stack_fold_payloads(
        fold_payloads
    )
    test_payload = _predict_fm_indices(
        model, dataset, test_indices, batch_size, train_pool
    )
    return {
        "model": model_name,
        "source": "regenerated_fm",
        "train_indices": train_indices,
        "train_predictions": train_predictions,
        "train_targets": train_targets,
        "test_indices": test_payload["sample_indices"],
        "test_predictions": test_payload["predictions"],
        "test_targets": test_payload["targets"],
    }


def _regenerate_trained_bundle(
    model_name: str,
    horizon: int,
    device: str,
    max_epochs: int | None,
) -> dict:
    ds_kwargs: ExperimentDatasetOptions = {
        "horizon": horizon,
        "mode": "multi_well",
        "filter_shutdowns": False,
    }
    runner, _ = build_experiment(
        model_name=model_name,
        dataset_name="ganymede",
        max_epochs=max_epochs,
        device=device,
        dataset_kwargs=ds_kwargs,
    )
    holdout = _make_holdout(runner.dataset)
    train_pool, test_indices = holdout.split(len(runner.dataset))
    result = runner.run_nested(
        train_pool=train_pool, test_indices=test_indices, use_mlflow=False
    )
    bundle = _bundle_from_result(model_name, _make_serializable(result))
    if bundle is None:
        raise RuntimeError(
            f"{model_name}: trained regeneration did not produce sample-level predictions"
        )
    bundle["source"] = "retrained_nested"
    return bundle


def _resolve_model_bundle(
    model_name: str,
    horizon: int,
    batch_size: int,
    device: str,
    max_epochs: int | None,
    retrain_trained_models: bool,
    current_split_identity: ForecastingSplitIdentity,
) -> tuple[dict | None, str | None]:
    cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
    selection = resolve_forecasting_well_selection(cfg, "multi_well", None)
    artifact = build_forecasting_artifact_contract(selection, horizon)
    result_path = RESULTS_DIR / model_name / artifact.filename
    result = load_result_artifact(result_path)
    if result is not None:
        _ = artifact.validate_existing(result, result_path)
        require_current_forecasting_split_identity(
            result,
            current_split_identity,
            f"ganymede.ensemble.{model_name}.stored_result",
        )
        bundle = _bundle_from_result(model_name, result)
        if bundle is not None:
            return bundle, None

    if model_name in FM_MODELS:
        try:
            return _regenerate_fm_bundle(model_name, horizon, batch_size), None
        except Exception as exc:
            return None, f"FM regeneration failed: {exc}"

    if retrain_trained_models:
        logger.warning(
            "%s h%d: no stored sample-level predictions/checkpoints; re-running deterministic nested training",
            model_name,
            horizon,
        )
        try:
            return _regenerate_trained_bundle(
                model_name, horizon, device, max_epochs
            ), None
        except Exception as exc:
            return None, f"trained regeneration failed: {exc}"

    return (
        None,
        "missing sample-level predictions and no checkpoint-free inference path",
    )


def _align_indices(
    bundles: Sequence[Mapping[str, np.ndarray]], split: str
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    index_key = f"{split}_indices"
    pred_key = f"{split}_predictions"
    target_key = f"{split}_targets"

    if not bundles:
        raise ValueError(f"Missing {split} prediction bundles")
    common = np.asarray(bundles[0][index_key], dtype=np.int64)
    if common.ndim != 1 or common.size == 0 or np.unique(common).size != common.size:
        raise ValueError(f"Invalid {split} sample identity population")

    aligned_predictions: list[np.ndarray] = []
    reference_targets: np.ndarray | None = None
    for bundle in bundles:
        indices = np.asarray(bundle[index_key], dtype=np.int64)
        if indices.ndim != 1 or np.unique(indices).size != indices.size:
            raise ValueError(f"Invalid {split} sample identity population")
        if not np.array_equal(common, indices):
            raise ValueError(f"Mismatched {split} sample identity population/order")
        preds = np.asarray(bundle[pred_key], dtype=np.float32)
        targets = np.asarray(bundle[target_key], dtype=np.float32)
        if preds.shape[0] != common.size or targets.shape[0] != common.size:
            raise ValueError(f"Mismatched {split} prediction row count")
        aligned_predictions.append(preds)
        if reference_targets is None:
            reference_targets = targets
        elif not np.allclose(reference_targets, targets, atol=1e-5, rtol=1e-5):
            raise ValueError(f"Target mismatch while aligning {split} predictions")

    if reference_targets is None:
        raise ValueError(f"Missing {split} targets")
    return common, aligned_predictions, reference_targets


def _mase_context_for_indices(
    horizon: int,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    GanymedeDataset | None,
]:
    try:
        dataset = GanymedeDataset(
            "configs/data/ganymede.yaml",
            horizon=horizon,
            mode="multi_well",
            filter_shutdowns=False,
        )
    except (FileNotFoundError, OSError):
        return None, None, None, None, None, None

    metadata_rows = [dataset[int(index)][2] for index in test_indices]
    groups, order = _extract_metadata_arrays(metadata_rows)
    y_train, y_train_groups, y_train_order = _collect_mase_context(
        dataset, train_indices
    )
    return y_train, groups, y_train_groups, order, y_train_order, dataset


def _summarize_weights(
    model_names: list[str], coef: np.ndarray, horizon: int
) -> dict[str, dict[str, float]]:
    if coef.ndim == 1:
        coef = coef[None, :]
    summary = {}
    for i, model_name in enumerate(model_names):
        block = coef[:, i * horizon : (i + 1) * horizon]
        summary[model_name] = {
            "mean_abs_weight": float(np.mean(np.abs(block))),
            "mean_signed_weight": float(np.mean(block)),
            "max_abs_weight": float(np.max(np.abs(block))),
        }
    return summary


def run_horizon(
    horizon: int,
    models: list[str],
    batch_size: int,
    device: str,
    max_epochs: int | None,
    retrain_trained_models: bool,
) -> dict[str, ContractValue]:
    included = []
    alignment_bundles: list[Mapping[str, np.ndarray]] = []
    included_count = 0
    skipped = []
    current_dataset = GanymedeDataset(
        "configs/data/ganymede.yaml",
        horizon=horizon,
        mode="multi_well",
        filter_shutdowns=False,
    )

    for model_name in models:
        logger.info("Resolving %s h%d predictions", model_name, horizon)
        bundle, reason = _resolve_model_bundle(
            model_name=model_name,
            horizon=horizon,
            batch_size=batch_size,
            device=device,
            max_epochs=max_epochs,
            retrain_trained_models=retrain_trained_models,
            current_split_identity=current_dataset.split_identity,
        )
        if bundle is None:
            skipped.append({"model": model_name, "reason": reason})
            logger.warning("Skipping %s h%d: %s", model_name, horizon, reason)
            continue
        included.append(bundle)
        alignment_bundles.append(cast(Mapping[str, np.ndarray], bundle))
        included_count += 1

    if included_count < 2:
        raise RuntimeError(f"Need at least 2 models for stacking; got {included_count}")

    train_indices, train_pred_blocks, y_train = _align_indices(
        alignment_bundles, "train"
    )
    test_indices, test_pred_blocks, y_test = _align_indices(
        alignment_bundles, "test"
    )
    x_train = np.concatenate(train_pred_blocks, axis=1)
    x_test = np.concatenate(test_pred_blocks, axis=1)

    stacker = LinearRegression()
    stacker.fit(x_train, y_train)
    y_pred = stacker.predict(x_test)
    cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
    mase_seasonal_period = int(cfg.data.forecasting.get("mase_seasonal_period", 1))
    y_train_context, groups, y_train_groups, order, y_train_order, dataset = (
        _mase_context_for_indices(
            horizon,
            train_indices,
            test_indices,
        )
    )
    if dataset is None:
        raise RuntimeError(
            "Ganymede selection metadata is required for result identity"
        )
    test_metrics = MetricRegistry.compute(
        "forecasting",
        y_pred,
        y_test,
        seasonal_period=mase_seasonal_period,
        y_train=y_train_context,
        groups=groups,
        y_train_groups=y_train_groups,
        order=order,
        y_train_order=y_train_order,
    )

    model_names = [bundle["model"] for bundle in included]
    result: dict[str, SerializableInput] = {
        "status": "ok",
        "ensemble_type": "linear_regression_stacking",
        "dataset": "ganymede",
        "horizon": horizon,
        "n_train": int(len(train_indices)),
        "n_test": int(len(test_indices)),
        "result_evidence": {"kind": "ensemble_stack", "model_count": len(included)},
        **dataset.selection.metadata(),
        **dataset.split_identity.metadata(),
        "models_used": model_names,
        "model_sources": {bundle["model"]: bundle["source"] for bundle in included},
        "skipped_models": skipped,
        "stack_train_samples": int(len(train_indices)),
        "stack_test_samples": int(len(test_indices)),
        "test_indices": test_indices,
        "test_predictions": y_pred,
        "test_targets": y_test,
        "test_metrics": test_metrics,
        "mase_seasonal_period": mase_seasonal_period,
        "stacker": {
            "intercept": stacker.intercept_,
            "coef": stacker.coef_,
            "per_model_weight_summary": _summarize_weights(
                model_names, stacker.coef_, horizon
            ),
        },
    }

    artifact = build_forecasting_artifact_contract(dataset.selection, horizon)
    out_path = OUTPUT_DIR / artifact.filename
    complete_result = artifact.complete_result_payload(
        result, dataset.get_metadata(), out_path
    )
    document = json.dumps(complete_result, indent=2, allow_nan=False)
    atomic_write_text(out_path, document)
    logger.info("Saved ensemble result to %s", out_path)
    metric_payload = parse_metric_json_object(json.dumps(test_metrics))
    logger.info(
        "h%d ensemble: r2_prod=%s mae=%s rmse=%s",
        horizon,
        format_metric(read_direct_metric(metric_payload, "r2_prod"), precision=4),
        format_metric(read_direct_metric(metric_payload, "mae"), precision=4),
        format_metric(read_direct_metric(metric_payload, "rmse"), precision=4),
    )
    return complete_result


def parse_args() -> EnsembleArguments:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument(
        "--retrain-trained-models",
        action="store_true",
        help="Regenerate trained-model predictions by re-running nested training when sample-level predictions are unavailable.",
    )
    args = EnsembleArguments()
    _ = parser.parse_args(namespace=args)
    return args


def main() -> None:
    args = parse_args()
    for horizon in args.horizons:
        _ = run_horizon(
            horizon=horizon,
            models=args.models,
            batch_size=args.batch_size,
            device=args.device,
            max_epochs=args.max_epochs,
            retrain_trained_models=args.retrain_trained_models,
        )


if __name__ == "__main__":
    main()
