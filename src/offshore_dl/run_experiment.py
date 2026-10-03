"""CLI entrypoint for running experiments.

Usage::

    python -m offshore_dl.run_experiment --model lstm --dataset 3w
    python -m offshore_dl.run_experiment --model lstm --dataset ganymede --max-epochs 5
    python -m offshore_dl.run_experiment --model lstm --dataset cdf --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import cast

import numpy as np
from omegaconf import DictConfig, OmegaConf

from offshore_dl.utils.atomic_output import atomic_write_text
from offshore_dl.utils.serialization import (
    make_serializable as _make_serializable,
    serialize_feature_predictions,
)
from offshore_dl.data.datasets import (
    CDFDataset,
    GanymedeDataset,
    InnerMongoliaDataset,
    ThreeWFeatureDataset,
    SPEBergDataset,
    ThreeWMultiScaleDataset,
    ThreeWDataset,
    ThreeWWaveletDataset,
    VolveDataset,
)
from offshore_dl.data.forecasting_launcher_selection import (
    FORECASTING_CONFIG_PATHS,
    prepare_forecasting_result_artifact,
    require_forecasting_metadata_dataset,
    resolve_experiment_dataset_occurrences,
    resolve_forecasting_cli_mode,
)
from offshore_dl.data.forecasting_well_selection import (
    ExperimentCliNamespace,
    ExperimentDatasetOptions,
    apply_forecasting_dataset_options,
    resolve_forecasting_well_selection,
)
from offshore_dl.data.feature_schema import FeatureSchema
from offshore_dl.evaluation.cv import (
    GroupedExpandingWindowCV,
    SlidingWindowCV,
    StratifiedGroupKFoldSKLearn,
    resolve_cv_gap,
)
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.models.chronos_wrapper import ChronosWrapper
from offshore_dl.models.convtran import ConvTranModel
from offshore_dl.models.deeponet import DeepONetModel
from offshore_dl.models.inception_time import InceptionTimeModel
from offshore_dl.models.lstm import LSTMModel
from offshore_dl.models.tcn import TCNModel

try:
    from offshore_dl.models.patchtst import PatchTSTModel
except (ImportError, ModuleNotFoundError, RuntimeError):
    PatchTSTModel = None

try:
    from offshore_dl.models.timesfm_wrapper import TimesFMWrapper
except ImportError:
    TimesFMWrapper = None
try:
    from offshore_dl.models.tirex_wrapper import TiRexWrapper
except ImportError:
    TiRexWrapper = None
try:
    from offshore_dl.models.fkmad import FKMADModel
except (ImportError, ModuleNotFoundError, RuntimeError):
    FKMADModel = None
try:
    from offshore_dl.models.mambasl import MambaSLModel
except (ImportError, ModuleNotFoundError, RuntimeError):
    MambaSLModel = None
try:
    from offshore_dl.models.convtimenet import ConvTimeNetModel
except (ImportError, ModuleNotFoundError, RuntimeError):
    ConvTimeNetModel = None
try:
    from sklearn.ensemble import RandomForestClassifier as RandomForestModel
except ImportError:
    RandomForestModel = None
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.forecasting_execution import (
    run_governed_forecasting,
    summarize_experiment_result,
)
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.campaign import (
    CampaignMetadata,
    attach_campaign_metadata,
    build_campaign_metadata,
    campaign_enabled,
    campaign_output_root,
    screening_result_metadata,
    track_filter_shutdowns,
)
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.results import resolve_results_dir


def _cfg_get(node, key: str, default=None):
    """Return ``node.key`` for OmegaConf/dict-like configs without requiring it."""
    if node is None:
        return default
    if hasattr(node, key):
        return getattr(node, key)
    if isinstance(node, dict):
        return node.get(key, default)
    return default


def _cv_setting(data_cfg, legacy_cv_cfg, top_level_key: str, legacy_key: str, default=None):
    """Read new top-level CV fields while preserving older nested test shape."""
    value = _cfg_get(data_cfg, top_level_key)
    if value is not None:
        return value
    return _cfg_get(legacy_cv_cfg, legacy_key, default)


def _forecast_cv_gap(cfg, ds) -> int:
    """Resolve forecasting CV embargo gap from explicit policy config.

    Preferred config shape is ``data.cv_gap_policy`` / ``data.cv_gap``.
    The older nested ``data.cv.gap_policy`` / ``data.cv.gap`` shape is accepted
    for compatibility with tests and external overrides.
    """
    data_cfg = _cfg_get(cfg, "data")
    legacy_cv_cfg = _cfg_get(data_cfg, "cv")
    explicit_gap = _cv_setting(data_cfg, legacy_cv_cfg, "cv_gap", "gap")
    policy = _cv_setting(
        data_cfg, legacy_cv_cfg, "cv_gap_policy", "gap_policy", "causal_horizon"
    )
    if explicit_gap is not None and explicit_gap != "auto":
        return resolve_cv_gap(policy, task="forecasting", explicit_gap=explicit_gap)

    horizon = int(getattr(ds, "horizon", _cfg_get(data_cfg, "horizon", 0)))
    input_window = int(
        getattr(ds, "input_window", getattr(ds, "window_size", ds[0][0].shape[0]))
    )
    dataset_gap = int(
        getattr(ds, "gap", _cfg_get(_cfg_get(data_cfg, "forecasting"), "gap", 0))
    )
    return resolve_cv_gap(
        policy,
        task="forecasting",
        input_window=input_window,
        horizon=horizon,
        dataset_gap=dataset_gap,
        explicit_gap=explicit_gap,
    )


def _cdf_cv_gap(cfg) -> int:
    """Resolve CDF/anomaly CV embargo gap from explicit policy config."""
    data_cfg = _cfg_get(cfg, "data")
    legacy_cv_cfg = _cfg_get(data_cfg, "cv")
    explicit_gap = _cv_setting(data_cfg, legacy_cv_cfg, "cv_gap", "gap")
    policy = _cv_setting(
        data_cfg, legacy_cv_cfg, "cv_gap_policy", "gap_policy", "strict_raw_row"
    )
    if explicit_gap is not None and explicit_gap != "auto":
        return resolve_cv_gap(policy, task="anomaly", explicit_gap=explicit_gap)

    window_size = int(_cfg_get(_cfg_get(data_cfg, "preprocessing"), "window_size", 1))
    return resolve_cv_gap(
        policy,
        task="anomaly",
        window_size=window_size,
        explicit_gap=explicit_gap,
    )

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════

MODEL_REGISTRY: dict[str, type] = {
    "lstm": LSTMModel,
    "deeponet": DeepONetModel,
    "deeponet_trunk_clf": DeepONetModel,
    "tcn": TCNModel,
    "inception_time": InceptionTimeModel,
    "convtran": ConvTranModel,
    "chronos": ChronosWrapper,
}

if PatchTSTModel is not None:
    MODEL_REGISTRY["patchtst"] = PatchTSTModel
if TimesFMWrapper is not None:
    MODEL_REGISTRY["timesfm"] = TimesFMWrapper
if TiRexWrapper is not None:
    MODEL_REGISTRY["tirex"] = TiRexWrapper
if FKMADModel is not None:
    MODEL_REGISTRY["fkmad"] = FKMADModel
if RandomForestModel is not None:
    MODEL_REGISTRY["random_forest"] = RandomForestModel
if MambaSLModel is not None:
    MODEL_REGISTRY["mambasl"] = MambaSLModel
if ConvTimeNetModel is not None:
    MODEL_REGISTRY["convtimenet"] = ConvTimeNetModel


def _model_input_width(dataset: object) -> int:
    schema = getattr(dataset, "feature_schema", None)
    if isinstance(schema, FeatureSchema):
        return schema.model_input_width
    n_vars = getattr(dataset, "n_vars", None)
    if n_vars is not None:
        return int(n_vars)
    raise TypeError("dataset must expose feature_schema or n_vars")


DATASET_REGISTRY: dict[str, dict] = {
    "3w": {
        "class": ThreeWDataset,
        "config": "configs/data/3w.yaml",
        "task": "classification",
        "cv_factory": lambda cfg, ds: StratifiedGroupKFoldSKLearn(
            n_folds=5,
            labels=np.array([w["class_id"] for w in ds._windows]),
            groups=np.array([w["instance_id"] for w in ds._windows]),
            seed=42,
        ),
        "model_kwargs": lambda ds, cfg: {
            "task": "classification",
            "n_vars": ds.n_vars,
            "n_classes": cfg.data.n_classes,
            "window_size": cfg.data.preprocessing.window_size,
        },
    },
    "3w_multiscale": {
        "class": ThreeWMultiScaleDataset,
        "config": "configs/data/3w_multiscale.yaml",
        "task": "classification",
        "cv_factory": lambda cfg, ds: StratifiedGroupKFoldSKLearn(
            n_folds=5,
            labels=np.array([w["class_id"] for w in ds._inner._windows]),
            groups=np.array([w["instance_id"] for w in ds._inner._windows]),
            seed=42,
        ),
        "model_kwargs": lambda ds, cfg: {
            "task": "classification",
            "n_vars": ds.n_vars,
            "n_classes": cfg.data.n_classes,
            "window_size": ds.window_size,
        },
    },
    "3w_features": {
        "class": ThreeWFeatureDataset,
        "config": "configs/data/3w.yaml",
        "task": "classification",
        "cv_factory": lambda cfg, ds: StratifiedGroupKFoldSKLearn(
            n_folds=5,
            labels=np.array([w["class_id"] for w in ds._inner._windows]),
            groups=np.array([w["instance_id"] for w in ds._inner._windows]),
            seed=42,
        ),
        "model_kwargs": lambda ds, cfg: {
            "task": "classification",
            "n_vars": ds.n_vars,
            "n_classes": cfg.data.n_classes,
            "window_size": ds.window_size,
        },
    },
    "3w_wavelet": {
        "class": ThreeWWaveletDataset,
        "config": "configs/data/3w_wavelet.yaml",
        "task": "classification",
        "cv_factory": lambda cfg, ds: StratifiedGroupKFoldSKLearn(
            n_folds=5,
            labels=np.array([w["class_id"] for w in ds._inner._windows]),
            groups=np.array([w["instance_id"] for w in ds._inner._windows]),
            seed=42,
        ),
        "model_kwargs": lambda ds, cfg: {
            "task": "classification",
            "n_vars": ds.n_vars,
            "n_classes": cfg.data.n_classes,
            "window_size": ds.window_size,
        },
    },
    "ganymede": {
        "class": GanymedeDataset,
        "config": FORECASTING_CONFIG_PATHS["ganymede"],
        "task": "forecasting",
        "cv_factory": lambda cfg, ds: GroupedExpandingWindowCV(
            groups=np.array([well_idx for well_idx, _ in ds._samples], dtype=np.int32),
            n_splits=3,
            min_train_ratio=0.5,
            gap=_forecast_cv_gap(cfg, ds),
        ),
        "model_kwargs": lambda ds, cfg: {
            "task": "forecasting",
            "n_vars": _model_input_width(ds),
            "horizon": ds.horizon,
            "window_size": ds[0][0].shape[0],  # actual input window length
            "target_channel": ds._target_col_idx,
        },
    },
    "spe_berg": {
        "class": SPEBergDataset,
        "config": FORECASTING_CONFIG_PATHS["spe_berg"],
        "task": "forecasting",
        "cv_factory": lambda cfg, ds: GroupedExpandingWindowCV(
            groups=np.array([well_idx for well_idx, _ in ds._samples], dtype=np.int32),
            n_splits=3,
            min_train_ratio=0.5,
            gap=_forecast_cv_gap(cfg, ds),
        ),
        "model_kwargs": lambda ds, cfg: {
            "task": "forecasting",
            "n_vars": _model_input_width(ds),
            "horizon": ds.horizon,
            "window_size": ds[0][0].shape[0],
            "target_channel": ds._target_col_idx,
        },
    },
    "volve": {
        "class": VolveDataset,
        "config": FORECASTING_CONFIG_PATHS["volve"],
        "task": "forecasting",
        "cv_factory": lambda cfg, ds: GroupedExpandingWindowCV(
            groups=np.array([well_idx for well_idx, _ in ds._samples], dtype=np.int32),
            n_splits=3,
            min_train_ratio=0.5,
            gap=_forecast_cv_gap(cfg, ds),
        ),
        "model_kwargs": lambda ds, cfg: {
            "task": "forecasting",
            "n_vars": _model_input_width(ds),
            "horizon": ds.horizon,
            "window_size": ds[0][0].shape[0],
            "target_channel": ds._target_col_idx,
        },
    },
    "inner_mongolia": {
        "class": InnerMongoliaDataset,
        "config": FORECASTING_CONFIG_PATHS["inner_mongolia"],
        "task": "forecasting",
        "cv_factory": lambda cfg, ds: GroupedExpandingWindowCV(
            groups=np.array([well_idx for well_idx, _ in ds._samples], dtype=np.int32),
            n_splits=3,
            min_train_ratio=0.5,
            gap=_forecast_cv_gap(cfg, ds),
        ),
        "model_kwargs": lambda ds, cfg: {
            "task": "forecasting",
            "n_vars": _model_input_width(ds),
            "horizon": ds.horizon,
            "window_size": ds[0][0].shape[0],
            "target_channel": ds._target_col_idx,
        },
    },
    "cdf": {
        "class": CDFDataset,
        "config": "configs/data/cdf.yaml",
        "task": "anomaly",
        "cv_factory": lambda cfg, ds: SlidingWindowCV(
            n_splits=3,
            train_ratio=cfg.data.preprocessing.train_ratio,
            gap=_cdf_cv_gap(cfg),
        ),
        "model_kwargs": lambda ds, cfg: {
            "task": "anomaly",
            "n_vars": ds.n_vars,
            "window_size": cfg.data.preprocessing.window_size,
        },
    },
}


def _sanitize_patchtst_short_window(model_kwargs: dict) -> dict:
    """Clamp generic PatchTST kwargs that are invalid only for short windows.

    Direct ``PatchTSTModel`` construction remains fail-fast; this helper is
    applied only by ``build_experiment()`` after dataset/config kwargs are
    merged so short-window datasets do not inherit unsafe default patch config.
    Returns explicit runtime adjustment metadata when it mutates kwargs.
    """
    adjustments: dict[str, dict[str, int]] = {}
    window_size = model_kwargs.get("window_size")
    patch_len = model_kwargs.get("patch_len")
    stride = model_kwargs.get("stride")

    if window_size is None or patch_len is None:
        return adjustments

    if patch_len > window_size and window_size > 0:
        original = patch_len
        patch_len = max(1, window_size)
        model_kwargs["patch_len"] = patch_len
        adjustments["patch_len"] = {"from": int(original), "to": int(patch_len)}

    if stride is not None and stride > patch_len and patch_len > 0:
        original = stride
        model_kwargs["stride"] = patch_len
        adjustments["stride"] = {"from": int(original), "to": int(patch_len)}

    if adjustments:
        logger.warning(
            "Adjusted PatchTST short-window kwargs: %s",
            adjustments,
        )

    return adjustments


def task_scoped_preprocessing_profiles(
    task: str,
    preprocessing_profile: str | None,
) -> tuple[str | None, str | None]:
    """Route the shared CLI preprocessing flag to exactly one task family.

    The public ``--preprocessing-profile`` flag is intentionally shared for
    backward compatibility, but the underlying ExperimentRunner knobs are
    task-scoped.  This helper prevents classification profiles from being
    interpreted as forecasting profiles, or vice versa.
    """
    if task == "forecasting":
        return preprocessing_profile, None
    if task == "classification":
        return None, preprocessing_profile
    return None, None


def build_experiment(
    model_name: str,
    dataset_name: str,
    max_epochs: int | None = None,
    batch_size: int | None = None,
    device: str = "cpu",
    dataset_kwargs: ExperimentDatasetOptions | None = None,
    preprocessing_profile: str | None = None,
) -> tuple[ExperimentRunner, DictConfig]:
    """Build an ExperimentRunner from model and dataset names.

    Args:
        model_name: Key in MODEL_REGISTRY.
        dataset_name: Key in DATASET_REGISTRY.
        max_epochs: Override max epochs.
        batch_size: Override batch size.
        device: Device string.

    Returns:
        Tuple of (ExperimentRunner, merged_config).
    """
    if model_name not in MODEL_REGISTRY:
        msg = f"Unknown model: {model_name!r}. Available: {list(MODEL_REGISTRY.keys())}"
        raise ValueError(msg)
    if dataset_name not in DATASET_REGISTRY:
        msg = f"Unknown dataset: {dataset_name!r}. Available: {list(DATASET_REGISTRY.keys())}"
        raise ValueError(msg)

    ds_entry = DATASET_REGISTRY[dataset_name]
    model_class = MODEL_REGISTRY[model_name]

    # Load and merge configs
    model_config_path = f"configs/models/{model_name}.yaml"
    cfg = load_merged_config("configs/base.yaml", ds_entry["config"], model_config_path)

    # Apply overrides
    if max_epochs is not None:
        cfg.training.max_epochs = max_epochs
    if batch_size is not None:
        cfg.training.batch_size = batch_size
    cfg.device = device

    # Set seed
    set_global_seed(cfg.seed)

    # Instantiate dataset
    ds_class = ds_entry["class"]
    extra_ds_kwargs: ExperimentDatasetOptions = dataset_kwargs or {}
    if dataset_name in {"ganymede", "spe_berg", "volve", "inner_mongolia"}:
        _ = apply_forecasting_dataset_options(cfg, extra_ds_kwargs)
    dataset = ds_class(ds_entry["config"], **extra_ds_kwargs)

    # Create CV strategy (some strategies need the dataset, e.g. StratifiedGroupKFoldSKLearn)
    cv_strategy = ds_entry["cv_factory"](cfg, dataset)

    # Get model kwargs
    model_kwargs = ds_entry["model_kwargs"](dataset, cfg)

    # Add architecture params from model config
    if hasattr(cfg, "model") and hasattr(cfg.model, "architecture"):
        arch = OmegaConf.to_container(cfg.model.architecture, resolve=True)
        if isinstance(arch, dict):
            model_kwargs.update(arch)
        else:
            flat_model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
            for reserved_key in (
                "architecture",
                "training",
                "optuna_search_space",
                "name",
            ):
                flat_model_cfg.pop(reserved_key, None)
            model_kwargs.update(flat_model_cfg)

    for key in ("loss_type", "focal_gamma", "label_smoothing"):
        if hasattr(cfg, "model") and hasattr(cfg.model, key):
            model_kwargs[key] = getattr(cfg.model, key)

    # Add training params
    if hasattr(cfg, "model") and hasattr(cfg.model, "training"):
        if hasattr(cfg.model.training, "lr"):
            model_kwargs["lr"] = cfg.model.training.lr
        if hasattr(cfg.model.training, "weight_decay"):
            model_kwargs["weight_decay"] = cfg.model.training.weight_decay

    runtime_adjustments: JsonObject = {}
    if model_name == "patchtst":
        patchtst_adjustments = _sanitize_patchtst_short_window(model_kwargs)
        if patchtst_adjustments:
            runtime_adjustments["patchtst_short_window"] = patchtst_adjustments

    forecasting_profile, classification_profile = task_scoped_preprocessing_profiles(
        cfg.data.task,
        preprocessing_profile,
    )

    runner = ExperimentRunner(
        model_class=model_class,
        dataset=dataset,
        cv_strategy=cv_strategy,
        cfg=cfg,
        model_kwargs=model_kwargs,
        runtime_adjustments=runtime_adjustments,
        forecasting_preprocessing_profile=forecasting_profile,
        classification_preprocessing_profile=classification_profile,
    )

    return runner, cfg


def run_and_save(
    model_name: str,
    dataset_name: str,
    max_epochs: int | None = None,
    batch_size: int | None = None,
    device: str = "cpu",
    use_mlflow: bool = True,
    output_dir: str | Path | None = None,
    dataset_kwargs: ExperimentDatasetOptions | None = None,
    campaign_metadata: CampaignMetadata | None = None,
    preprocessing_profile: str | None = None,
    screening_only: bool = False,
) -> dict:
    """Run an experiment and save results to JSON.

    Args:
        model_name: Model name.
        dataset_name: Dataset name.
        max_epochs: Epoch limit.
        batch_size: Batch size override.
        device: Compute device.
        use_mlflow: Enable MLflow logging.
        output_dir: Base output directory.

    Returns:
        Results dict.
    """
    effective_campaign_metadata = {
        **dict(campaign_metadata or {}),
        **screening_result_metadata(screening_only),
    }
    runner, cfg = build_experiment(
        model_name=model_name,
        dataset_name=dataset_name,
        max_epochs=max_epochs,
        batch_size=batch_size,
        device=device,
        dataset_kwargs=dataset_kwargs,
        preprocessing_profile=preprocessing_profile,
    )

    logger.info(
        "Running %s on %s (max_epochs=%s, device=%s)",
        model_name,
        dataset_name,
        max_epochs if max_epochs is not None else "configured",
        device,
    )

    output_root = resolve_results_dir(output_dir, for_write=True)
    output_root = campaign_output_root(output_root, effective_campaign_metadata)
    out_path = output_root / model_name / f"{dataset_name}.json"
    forecasting_artifact = None
    forecasting_dataset = None
    forecasting_metadata = None

    if dataset_name in {"ganymede", "spe_berg", "volve", "inner_mongolia"}:
        forecasting_kwargs: ExperimentDatasetOptions = dataset_kwargs or {}
        forecasting_dataset = require_forecasting_metadata_dataset(runner)
        selection = resolve_forecasting_well_selection(
            cfg,
            forecasting_kwargs.get("mode", "multi_well"),
            forecasting_kwargs.get("well_name"),
        )
        forecasting_artifact, out_path = prepare_forecasting_result_artifact(
            selection,
            forecasting_kwargs.get("horizon", forecasting_dataset.horizon),
            output_root,
            model_name,
            forecasting_dataset.get_metadata(),
            effective_campaign_metadata,
        )
        forecasting_metadata = forecasting_artifact.metadata(
            forecasting_dataset.get_metadata()
        )

    raw_results: object
    if forecasting_artifact is not None:
        raw_results = cast(
            object, run_governed_forecasting(runner, use_mlflow=use_mlflow)
        )
    else:
        raw_results = cast(object, runner.run(use_mlflow=use_mlflow))

    results = _make_serializable(raw_results)
    if not isinstance(results, dict):
        raise TypeError("experiment result must be a mapping")
    feature_schema = getattr(runner, "feature_schema", None)
    if isinstance(feature_schema, FeatureSchema) and "test_predictions" in results:
        results["feature_predictions"] = _make_serializable(
            serialize_feature_predictions(
                feature_schema,
                results["test_predictions"],
            )
        )

    forecasting_model_shape = None
    if forecasting_artifact is not None:
        forecasting_model_shape = results["model_shape_metadata"]
        if not isinstance(forecasting_model_shape, dict):
            raise TypeError("forecasting result model_shape_metadata must be a mapping")

    # Make results JSON-serializable
    results = attach_campaign_metadata(
        results,
        effective_campaign_metadata,
        output_path=out_path,
        selection_metadata=(
            forecasting_metadata if forecasting_artifact is not None else None
        ),
        model_shape_metadata=(
            forecasting_model_shape
            if forecasting_artifact is not None
            else (
                runner._model_shape_metadata()
                if campaign_enabled(effective_campaign_metadata)
                else None
            )
        ),
    )
    if forecasting_artifact is not None and forecasting_dataset is not None:
        complete_results = forecasting_artifact.complete_result_payload(
            results,
            forecasting_dataset.get_metadata(),
            out_path,
        )
    else:
        complete_results = results
    serializable = _make_serializable(complete_results)
    document = json.dumps(serializable, indent=2, allow_nan=False)
    atomic_write_text(out_path, document)
    logger.info("Results saved to %s", out_path)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"  {model_name.upper()} on {dataset_name.upper()}")
    print(f"{'=' * 60}")
    fold_count, metric_lines, has_cost, cost_lines = summarize_experiment_result(
        results
    )
    print(f"  Folds: {fold_count}")
    print("  Aggregate metrics:")
    for line in metric_lines:
        print(line)
    if has_cost:
        print("  Cost:")
        for line in cost_lines:
            print(line)
    print(f"  Results saved: {out_path}")
    print(f"{'=' * 60}\n")

    return results


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run offshore DL experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model name",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        type=str,
        required=True,
        choices=list(DATASET_REGISTRY.keys()),
        help="Dataset name",
    )
    parser.add_argument(
        "--max-epochs", type=int, default=None, help="Max training epochs"
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device")
    parser.add_argument(
        "--no-mlflow", action="store_true", help="Disable MLflow logging"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(resolve_results_dir(for_write=True)),
        help="Output directory for repaired result JSONs",
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Max instances per class (3W only)",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Forecast horizon in days (forecasting datasets)",
    )
    parser.add_argument(
        "--mode",
        action="append",
        type=str,
        default=None,
        choices=["multi_well", "per_well"],
        help="Forecasting well mode",
    )
    _ = parser.add_argument(
        "--well", action="append", nargs="?", const="", default=None,
        help="Exact well ID supplied once; required by per_well and forbidden by multi_well",
    )
    parser.add_argument(
        "--campaign-id",
        default=None,
        help="Optional campaign id; enables nested campaign output paths",
    )
    parser.add_argument(
        "--preprocessing-profile",
        default=None,
        help=(
            "Optional split-fitted preprocessing profile. Scope is task-specific: "
            "forecasting profiles apply only to forecasting datasets; "
            "classification profiles apply only to classification datasets."
        ),
    )
    parser.add_argument(
        "--screening-only",
        action="store_true",
        help="Stamp this forecasting artifact as non-claim screening evidence",
    )
    parser.add_argument(
        "--evaluation-track",
        default=None,
        choices=["all_period", "productive_filtered"],
        help="Campaign evaluation track",
    )

    args = parser.parse_args(
        namespace=ExperimentCliNamespace(str(resolve_results_dir(for_write=True)))
    )

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
    )

    # Build dataset kwargs from CLI
    dataset_name = resolve_experiment_dataset_occurrences(args.dataset)
    ds_kwargs: ExperimentDatasetOptions = {}
    if args.max_instances and dataset_name == "3w":
        ds_kwargs["max_instances_per_class"] = args.max_instances
    if dataset_name in {"ganymede", "spe_berg", "volve", "inner_mongolia"}:
        if args.horizon is not None:
            ds_kwargs["horizon"] = args.horizon
        selection_cfg = load_merged_config(
            "configs/base.yaml",
            FORECASTING_CONFIG_PATHS[dataset_name],
        )
        mode = resolve_forecasting_cli_mode(selection_cfg, args.mode)
        selection = resolve_forecasting_well_selection(
            selection_cfg,
            mode,
            args.well,
        )
        ds_kwargs["mode"] = selection.well_mode
        if selection.well_mode == "per_well":
            ds_kwargs["well_name"] = selection.selected_wells[0]

    campaign_metadata = build_campaign_metadata(
        campaign_id=args.campaign_id,
        preprocessing_profile=args.preprocessing_profile,
        evaluation_track=args.evaluation_track,
    )
    if dataset_name in {"ganymede", "spe_berg", "volve", "inner_mongolia"}:
        if track_filter_shutdowns(campaign_metadata.get("evaluation_track")):
            ds_kwargs["filter_shutdowns"] = True

    run_and_save(
        model_name=args.model,
        dataset_name=dataset_name,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        device=args.device,
        use_mlflow=not args.no_mlflow,
        output_dir=args.output_dir,
        dataset_kwargs=ds_kwargs if ds_kwargs else None,
        campaign_metadata=campaign_metadata,
        preprocessing_profile=args.preprocessing_profile,
        screening_only=args.screening_only,
    )


if __name__ == "__main__":
    main()
