"""Production training: LSTM, DeepONet, PatchTST on 3W with feature extraction.

Uses ``ThreeWFeatureDataset`` which compresses each ``(720, 27)`` raw
window into ``(14, 27)`` statistical features before feeding to models.
This follows published 3W literature where feature extraction +
classification achieves 87–95 % F1 (Fernandes Junior et al., 2024).

Usage::

    python scripts/run_production_3w_features.py --device cuda
    python scripts/run_production_3w_features.py --max-epochs 1 --device cpu  # smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import numbers
import sys
import time
import traceback
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, Protocol, TypeGuard, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.datasets import (
    ThreeWFeatureDataset,
    ThreeWPhysicsDataset,
    ThreeWWindowDataset,
    ThreeWWaveletDataset,
)
from offshore_dl.data.feature_extractor import N_FEATURES
from offshore_dl.evaluation.aggregation import (
    JsonValue,
    MetricContainerInput,
    aggregate_scalar_fold_metrics,
    direct_metric_summary,
    format_direct_metrics,
    read_direct_metric,
)
from offshore_dl.evaluation.cv import HoldoutSplitter, StratifiedGroupKFoldSKLearn
from offshore_dl.evaluation.classification_evaluation import (
    ClassificationObservations,
)
from offshore_dl.evaluation.scalar_metric import parse_metric_json_object
from offshore_dl.evaluation.event_detection import (
    canonical_class_label_array,
    canonical_instance_id_array,
)
from offshore_dl.evaluation.three_w_prediction_contract import CLASS_LABELS
from offshore_dl.models.base import BaseModel
from offshore_dl.models.deeponet import DeepONetModel
from offshore_dl.models.lstm import LSTMModel
from offshore_dl.models.tirex_classifier import (
    fit_evaluate_random_forest_classification,
)

try:
    from offshore_dl.models.patchtst import PatchTSTModel
except ImportError:
    PatchTSTModel = None

# MLflow functionality entirely commented/remains filed below
from offshore_dl.training.experiment import (
    ExperimentRunner,
    ModelKwarg,
    NestedRunResult,
)
from offshore_dl.training.hpo_random_forest_schema import (
    RandomForestKwargs,
    random_forest_kwargs,
)
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.results import resolve_results_dir
from offshore_dl.utils.serialization import make_serializable as _make_serializable

if TYPE_CHECKING:
    from offshore_dl.data.datasets import ThreeWDataset

try:
    from offshore_dl.models.fkmad import FKMADModel
except Exception as _fkmad_err:  # noqa: BLE001
    import logging as _logging_fkmad

    _logging_fkmad.getLogger(__name__).warning(
        "FKMADModel import failed: %r", _fkmad_err
    )
    FKMADModel = None

try:
    from offshore_dl.models.mambasl import MambaSLModel
except Exception as _mambasl_err:  # noqa: BLE001
    import logging as _logging_mambasl

    _logging_mambasl.getLogger(__name__).warning(
        "MambaSLModel import failed: %r", _mambasl_err
    )
    MambaSLModel = None

try:
    from offshore_dl.models.convtimenet import ConvTimeNetModel
except Exception as _convtimenet_err:  # noqa: BLE001
    import logging as _logging_convtimenet

    _logging_convtimenet.getLogger(__name__).warning(
        "ConvTimeNetModel import failed: %r", _convtimenet_err
    )
    ConvTimeNetModel = None

from offshore_dl.models.hydra_rocket import (
    HydraRocketSpecification,
    fit_evaluate_hydra_classification,
)

try:
    from offshore_dl.models.convtran import ConvTranModel
except ImportError:
    ConvTranModel = None

try:
    from offshore_dl.models.inception_time import InceptionTimeModel
except ImportError:
    InceptionTimeModel = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Model registry — same models, tuned for the shorter (14, 27) input
# ═══════════════════════════════════════════════════════════════════

ModelEntry = TypedDict(
    "ModelEntry",
    {
        "class": type[BaseModel] | None,
        "config": str,
        "overrides": dict[str, ModelKwarg],
        "dataset_config": NotRequired[str],
        "window_size": NotRequired[int],
    },
)


class ProductionArgs(argparse.Namespace):
    device: str = "cuda"
    max_epochs: int = 100
    batch_size: int = 256
    no_mlflow: bool = False
    stage2_fixed: bool = False
    models: list[str] | None = None
    results_dir: str = str(resolve_results_dir(for_write=True))


class ClassificationWindowDataset(Protocol):
    n_vars: int
    window_size: int

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, object]: ...


class SummaryEntry(TypedDict):
    status: str
    elapsed: NotRequired[float]
    test_metrics: NotRequired[dict[str, JsonValue]]
    cv_aggregate: NotRequired[JsonValue]
    n_train: NotRequired[int]
    n_test: NotRequired[int]
    n_cv_folds: NotRequired[int]
    error: NotRequired[str]


MODELS: dict[str, ModelEntry] = {
    "lstm": {
        "class": LSTMModel,
        "config": "configs/models/lstm.yaml",
        "overrides": {
            # Smaller net — only 14 timesteps, not 720
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": 0.3,
            "bidirectional": True,
            "lr": 1e-3,
        },
    },
    "deeponet": {
        "class": DeepONetModel,
        "config": "configs/models/deeponet.yaml",
        "overrides": {
            "rank": 64,
            "dropout": 0.077,
            "lr": 0.00135,
            "branch_hidden": [64, 64],
        },
    },
    "patchtst": {
        "class": PatchTSTModel,
        "config": "configs/models/patchtst.yaml",
        "overrides": {
            # Patch size ≤ seq_len (14); stride ≤ patch_size
            "patch_len": 7,
            "stride": 4,
            "d_model": 128,
            "d_ff": 256,
            "n_heads": 4,
            "n_layers": 2,
            "lr": 5e-4,
        },
    },
    "wavelet_rf": {
        "class": None,
        "config": "configs/models/random_forest.yaml",
        "overrides": {},
        "dataset_config": "configs/data/3w_wavelet.yaml",
        "window_size": 18,
    },
    "wavelet_deeponet": {
        "class": DeepONetModel,
        "config": "configs/models/deeponet.yaml",
        "overrides": {
            "rank": 64,
            "dropout": 0.077,
            "lr": 0.00135,
            "branch_hidden": [64, 64],
        },
        "dataset_config": "configs/data/3w_wavelet.yaml",
        "window_size": 18,
    },
    "physics_rf": {
        "class": None,
        "config": "configs/models/random_forest.yaml",
        "overrides": {},
        "dataset_config": "configs/data/3w_physics.yaml",
        "window_size": 14,
    },
    "physics_deeponet": {
        "class": DeepONetModel,
        "config": "configs/models/deeponet.yaml",
        "overrides": {
            "rank": 64,
            "dropout": 0.077,
            "lr": 0.00135,
            "branch_hidden": [64, 64],
        },
        "dataset_config": "configs/data/3w_physics.yaml",
        "window_size": 14,
    },
    "window360_rf": {
        "class": None,
        "config": "configs/models/random_forest.yaml",
        "overrides": {},
        "dataset_config": "configs/data/3w_window_360.yaml",
        "window_size": 360,
    },
    "window1440_rf": {
        "class": None,
        "config": "configs/models/random_forest.yaml",
        "overrides": {},
        "dataset_config": "configs/data/3w_window_1440.yaml",
        "window_size": 1440,
    },
}

if FKMADModel is not None:
    MODELS["fkmad"] = {
        "class": FKMADModel,
        "config": "configs/models/fkmad.yaml",
        "overrides": {
            "d_model": 256,
            "n_mamba_layers": 2,
            "dropout": 0.39228800977342004,
            "d_state": 32,
            "n_fourier_freqs": 15,
            "fourier_rank": 32,
            "gamma_z_init": 2.6634386107304193,
        },
    }

if MambaSLModel is not None:
    MODELS["mambasl"] = {
        "class": MambaSLModel,
        "config": "configs/models/mambasl.yaml",
        "overrides": {
            "d_model": 64,
            "d_state": 16,
            "d_ff": 256,
            "d_conv": 8,
            "expand": 4,
            "n_heads": 1,
            "dropout": 0.05441608345844953,
        },
    }

if ConvTimeNetModel is not None:
    MODELS["convtimenet"] = {
        "class": ConvTimeNetModel,
        "config": "configs/models/convtimenet.yaml",
        "overrides": {
            "d_model": 128,
            "d_ff": 512,
            "patch_size": 8,
            "patch_stride": 4,
            "dw_ks": [7, 13, 19],
            "dropout": 0.1234,
            "pooling_tp": "max",
        },
    }

if ConvTranModel is not None:
    MODELS["convtran"] = {
        "class": ConvTranModel,
        "config": "configs/models/convtran.yaml",
        "overrides": {},
    }

# InceptionTime feature-variant removed from 3w-features table — the compressed
# (14, 27) input is too short for InceptionTime's wide-kernel multi-scale design
# (val loss plateaus at log(10)≈random). Use `inception_time_raw` (720×27 raw
# windows) instead — that's the substrate the architecture was designed for.

TREE_MODELS = ["random_forest"]
HYDRA_MODELS = ["hydra_rocket"]
RAW_MODELS = [
    "fkmad_raw",
    "mambasl_raw",
    "convtimenet_raw",
    "convtran_raw",
    "inception_time_raw",
]
MULTISCALE_MODELS = ["multiscale_rf", "multiscale_deeponet"]
WAVELET_MODELS = ["wavelet_rf", "wavelet_deeponet"]
PHYSICS_MODELS = ["physics_rf", "physics_deeponet"]
WINDOW_MODELS = ["window360_rf", "window1440_rf"]
# ALL_MODELS is built strictly from registered models + the standalone
# training paths (RF, hydra_rocket, multiscale, …).  If a CUDA-only import
# fails, the name is correctly excluded from --models validation instead of
# raising a misleading KeyError inside the main loop.
ALL_MODELS = list(
    dict.fromkeys(
        list(MODELS.keys())
        + TREE_MODELS
        + HYDRA_MODELS
        + RAW_MODELS
        + MULTISCALE_MODELS
        + WAVELET_MODELS
        + PHYSICS_MODELS
        + WINDOW_MODELS
    )
)

results_dir = resolve_results_dir(for_write=True)
CLASSIFICATION_METRICS = (
    "accuracy",
    "f1_macro",
    "f1_weighted",
    "auc_pr",
    "edr",
)
class ClassificationMetricContractError(TypeError):
    __slots__: tuple[str, ...] = ()


def _is_json_value_object(value: object) -> TypeGuard[JsonValue]:
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, list):
        return all(_is_json_value_object(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(name, str) and _is_json_value_object(item)
            for name, item in value.items()
        )
    return False


def _is_metric_container_input(value: object) -> TypeGuard[MetricContainerInput]:
    if _is_json_value_object(value):
        return True
    if isinstance(value, (numbers.Real, np.integer, np.floating, np.bool_)):
        return True
    if isinstance(value, Mapping):
        entries = tuple(value.items())
        return all(
            isinstance(name, str) and _is_metric_container_input(item)
            for name, item in entries
        ) or all(
            isinstance(name, Hashable) and _is_json_value_object(item)
            for name, item in entries
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return all(_is_metric_container_input(item) for item in value)
    return False


def _is_model_kwarg(value: object) -> TypeGuard[ModelKwarg]:
    if _is_json_value_object(value) or isinstance(value, torch.Tensor):
        return True
    return isinstance(value, tuple) and all(
        item is None or isinstance(item, (str, int, float, bool)) for item in value
    )


def _string_mapping(
    value: object,
) -> dict[str, MetricContainerInput] | None:
    if not isinstance(value, Mapping):
        return None
    normalized: dict[str, MetricContainerInput] = {}
    for name, item in value.items():
        if not isinstance(name, str):
            return None
        if not _is_metric_container_input(item):
            return None
        normalized[name] = item
    return normalized


def _result_metrics(
    result: object,
) -> dict[str, MetricContainerInput] | None:
    if not isinstance(result, Mapping):
        return None
    return _string_mapping(result.get("test_metrics"))


def metric_summary(result: object) -> dict[str, JsonValue]:
    return direct_metric_summary(_result_metrics(result), CLASSIFICATION_METRICS)


def metric_text(result: object) -> str:
    return format_direct_metrics(
        _result_metrics(result), CLASSIFICATION_METRICS, precision=4
    )


def _successful_summary(result: object, elapsed: float) -> SummaryEntry:
    entry: SummaryEntry = {
        "status": "ok",
        "elapsed": round(elapsed, 1),
        "test_metrics": metric_summary(result),
    }
    if not isinstance(result, Mapping):
        return entry
    aggregate = result.get("cv_aggregate")
    if _is_json_value_object(aggregate):
        entry["cv_aggregate"] = aggregate
    for field in ("n_train", "n_test", "n_cv_folds"):
        value = result.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            if field == "n_train":
                entry["n_train"] = value
            elif field == "n_test":
                entry["n_test"] = value
            else:
                entry["n_cv_folds"] = value
    return entry


def _model_kwarg_mapping(value: object) -> dict[str, ModelKwarg]:
    if not isinstance(value, Mapping):
        raise ClassificationMetricContractError("model kwargs must be a mapping")
    normalized: dict[str, ModelKwarg] = {}
    for name, item in value.items():
        if not isinstance(name, str):
            raise ClassificationMetricContractError(
                "model kwarg names must be strings"
            )
        if not _is_model_kwarg(item):
            raise ClassificationMetricContractError(
                f"model kwarg {name!r} has an unsupported value"
            )
        normalized[name] = item
    return normalized


def _config_value(config: DictConfig, path: str) -> object:
    return OmegaConf.select(config, path, default=None)


def _required_config_int(config: DictConfig, path: str) -> int:
    value = _config_value(config, path)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ClassificationMetricContractError(
            f"{path} must be an integer"
        )
    return value


def _configure_classification_run(
    config: DictConfig,
    *,
    max_epochs: int,
    batch_size: int,
    device: str,
) -> None:
    OmegaConf.update(config, "training.max_epochs", max_epochs, merge=False)
    OmegaConf.update(config, "training.batch_size", batch_size, merge=False)
    OmegaConf.update(config, "device", device, merge=False)
    OmegaConf.update(config, "training.scheduler", "cosine", merge=False)


def _configured_scalar(config: DictConfig, path: str) -> ModelKwarg | None:
    value = _config_value(config, path)
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    raise ClassificationMetricContractError(
        f"{path} must be a JSON scalar"
    )


def _configured_architecture(config: DictConfig) -> dict[str, ModelKwarg]:
    architecture = _config_value(config, "model.architecture")
    if architecture is None:
        return {}
    if not isinstance(architecture, DictConfig):
        raise ClassificationMetricContractError(
            "model.architecture must be a mapping"
        )
    return _model_kwarg_mapping(OmegaConf.to_container(architecture, resolve=True))


def _configured_random_forest(
    architecture: dict[str, ModelKwarg],
) -> RandomForestKwargs:
    payload = parse_metric_json_object(json.dumps(architecture, allow_nan=False))
    return random_forest_kwargs(payload)


def _apply_configured_model_kwargs(
    model_kwargs: dict[str, ModelKwarg],
    config: DictConfig,
    *,
    extra_fields: tuple[str, ...] = (),
) -> None:
    model_kwargs.update(_configured_architecture(config))
    for field in extra_fields:
        value = _configured_scalar(config, f"model.{field}")
        if value is not None:
            model_kwargs[field] = value
    for field in ("lr", "weight_decay"):
        value = _configured_scalar(config, f"model.training.{field}")
        if value is not None:
            model_kwargs[field] = value


def _required_model_class(entry: ModelEntry, model_name: str) -> type[BaseModel]:
    model_class = entry["class"]
    if model_class is None:
        raise ClassificationMetricContractError(
            f"{model_name} does not declare a trainable model class"
        )
    return model_class


def _required_dataset_config(entry: ModelEntry, model_name: str) -> str:
    dataset_config = entry.get("dataset_config")
    if dataset_config is None:
        raise ClassificationMetricContractError(
            f"{model_name} does not declare a dataset config"
        )
    return dataset_config


def _required_window_size(entry: ModelEntry, model_name: str) -> int:
    window_size = entry.get("window_size")
    if window_size is None:
        raise ClassificationMetricContractError(
            f"{model_name} does not declare a window size"
        )
    return window_size


def _compute_class_weights(
    y_train: NDArray[np.int64], n_classes: int
) -> torch.Tensor:
    counts = np.bincount(y_train.astype(np.int64), minlength=n_classes)
    counts = np.maximum(counts, 1)
    weights = len(y_train) / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def _stack_raw_windows(
    dataset: ClassificationWindowDataset,
    indices: NDArray[np.int64],
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    X = np.empty((len(indices), dataset.window_size, dataset.n_vars), dtype=np.float32)
    y = np.empty(len(indices), dtype=np.int64)
    for out_idx, ds_idx in enumerate(indices):
        x_i, y_i, _ = dataset[int(ds_idx)]
        X[out_idx] = x_i.numpy()
        y[out_idx] = int(y_i)
    return X, y


def _three_w_identity_arrays(
    dataset: ThreeWDataset | ThreeWFeatureDataset | ThreeWPhysicsDataset,
) -> tuple[NDArray[np.int64], NDArray[np.object_]]:
    labels = canonical_class_label_array(
        [dataset.target_item(index) for index in range(len(dataset))],
        "targets",
    )
    instance_ids = canonical_instance_id_array(
        [
            dataset.prediction_item(index)[1]["instance_id"]
            for index in range(len(dataset))
        ]
    )
    return labels, np.asarray(instance_ids, dtype=object)


def _run_rf_model(
    dataset: ClassificationWindowDataset,
    labels: NDArray[np.int64],
    groups: NDArray[np.object_],
    train_pool: NDArray[np.int64],
    test_indices: NDArray[np.int64],
    use_mlflow: bool = True,
    n_jobs: int | None = None,
) -> dict[str, MetricContainerInput]:
    """Run Random Forest with nested CV: inner stratified-group CV → retrain → test.

    Flattens (14, 27) → 378-dim feature vector for sklearn RandomForestClassifier.
    """
    set_global_seed(42)

    model_cfg = OmegaConf.load("configs/models/random_forest.yaml")
    if not isinstance(model_cfg, DictConfig):
        raise ClassificationMetricContractError(
            "random_forest config must be a mapping"
        )
    arch = _configured_architecture(model_cfg)
    if n_jobs is not None:
        arch["n_jobs"] = n_jobs

    n = len(dataset)
    sample_shape = dataset[0][0].numpy().reshape(-1).shape[0]
    X_all = np.empty((n, sample_shape), dtype=np.float32)
    Y_all = np.empty(n, dtype=np.int64)
    for i in range(n):
        x, y, _ = dataset[i]
        X_all[i] = np.asarray(x.detach().cpu(), dtype=np.float32).reshape(-1)
        Y_all[i] = int(y)

    X_train_pool, Y_train_pool = X_all[train_pool], Y_all[train_pool]
    X_test, Y_test = X_all[test_indices], Y_all[test_indices]

    # Inner 5-fold stratified-group CV
    pool_labels = labels[train_pool]
    pool_groups = groups[train_pool]
    inner_cv = StratifiedGroupKFoldSKLearn(
        n_folds=5,
        labels=pool_labels,
        groups=pool_groups,
        seed=42,
    )
    inner_splits = inner_cv.get_splits(len(train_pool))
    cv_fold_results = []

    # Setup MLflow.  On singularity, cwd /app is read-only — avoid the default
    # ``./mlruns`` directory.  Honour ``MLFLOW_TRACKING_URI`` when set (e.g.
    # ``http://localhost:5000`` from the slurm wrapper).  Fall back to a
    # writable path under ``results/`` when the env var is absent.  Any
    # failure to connect is downgraded to a warning so RF still trains.
    import os

    mlflow = None
    if use_mlflow:
        try:
            import mlflow as _mlflow

            env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
            if env_uri:
                _mlflow.set_tracking_uri(env_uri)
            else:
                local_mlruns = results_dir / "mlruns"
                local_mlruns.mkdir(parents=True, exist_ok=True)
                _mlflow.set_tracking_uri(local_mlruns.resolve().as_uri())
            _mlflow.set_experiment("3w-random-forest")
            mlflow = _mlflow
        except (ImportError, OSError, PermissionError) as _mlflow_err:
            logger.warning(
                "MLflow disabled for random_forest: %s", _mlflow_err
            )
            mlflow = None

    for fold_idx, (local_train, local_val) in enumerate(inner_splits):
        logger.info(
            "  ── random_forest inner fold %d/%d", fold_idx + 1, len(inner_splits)
        )
        X_tr, Y_tr = X_train_pool[local_train], Y_train_pool[local_train]
        X_va, Y_va = X_train_pool[local_val], Y_train_pool[local_val]

        fold_evaluation = fit_evaluate_random_forest_classification(
            _configured_random_forest(arch),
            X_tr,
            Y_tr,
            X_va,
            ClassificationObservations(
                targets=Y_va,
                instance_ids=pool_groups[local_val],
                class_labels=CLASS_LABELS,
            ),
        )
        metrics = fold_evaluation.metrics
        cv_fold_results.append({"fold_idx": fold_idx, "metrics": metrics})
        logger.info(
            "    fold %d: %s",
            fold_idx,
            format_direct_metrics(metrics, ("accuracy", "f1_macro"), precision=4),
        )
        if mlflow:
            try:
                for name in ("accuracy", "f1_macro"):
                    metric = read_direct_metric(metrics, name)
                    if metric.available and metric.value is not None:
                        mlflow.log_metric(f"cv_fold_{fold_idx}_{name}", metric.value)
            except Exception as _mlflow_log_err:  # noqa: BLE001
                logger.warning("MLflow log_metric failed: %s", _mlflow_log_err)
                mlflow = None

    cv_agg = aggregate_scalar_fold_metrics(cv_fold_results)

    # Retrain on full training pool, evaluate on held-out test
    logger.info(
        "  ── random_forest: retrain on full train pool (%d samples)", len(train_pool)
    )
    test_evaluation = fit_evaluate_random_forest_classification(
        _configured_random_forest(arch),
        X_train_pool,
        Y_train_pool,
        X_test,
        ClassificationObservations(
            targets=Y_test,
            instance_ids=groups[test_indices],
            class_labels=CLASS_LABELS,
        ),
    )
    test_metrics = test_evaluation.metrics
    test_output = test_evaluation.inference

    if mlflow:
        try:
            for name in CLASSIFICATION_METRICS:
                metric = read_direct_metric(test_metrics, name)
                if metric.available and metric.value is not None:
                    mlflow.log_metric(f"test_{name}", metric.value)
            mlflow.end_run()
        except Exception as _mlflow_log_err:  # noqa: BLE001
            logger.warning(
                "MLflow final log/end_run failed: %s", _mlflow_log_err
            )

    result: dict[str, MetricContainerInput] = {
        "test_metrics": test_metrics,
        "test_probability_columns": list(test_output.scores.column_labels),
        "test_predictions": test_output.predictions.tolist(),
        "test_probabilities": test_output.scores.values.tolist(),
        "test_targets": Y_test.tolist(),
        "test_instance_ids": groups[test_indices].tolist(),
        "cv_aggregate": cv_agg,
        "cv_fold_results": cv_fold_results,
        "n_train": len(train_pool),
        "n_test": len(test_indices),
        "n_cv_folds": len(inner_splits),
    }

    metric_str = format_direct_metrics(
        test_metrics, CLASSIFICATION_METRICS, precision=4
    )
    print("\n  RANDOM FOREST on 3W features")
    print(f"  TEST: {metric_str}")

    return result


def _run_model(
    model_name: str,
    dataset: ThreeWFeatureDataset,
    max_epochs: int,
    batch_size: int,
    device: str,
    labels: NDArray[np.int64],
    groups: NDArray[np.object_],
    train_pool: NDArray[np.int64],
    test_indices: NDArray[np.int64],
    use_mlflow: bool = True,
) -> NestedRunResult:
    """Train one model with nested CV: inner CV on train pool → retrain → test."""
    set_global_seed(42)

    entry = MODELS[model_name]
    model_class = entry["class"]

    cfg = load_merged_config(
        "configs/base.yaml",
        entry.get("dataset_config", "configs/data/3w.yaml"),
        entry["config"],
    )

    _configure_classification_run(
        cfg,
        max_epochs=max_epochs,
        batch_size=batch_size,
        device=device,
    )

    # ── Inner CV strategy (applied within train_pool only) ──
    # Labels/groups are remapped to train_pool indices inside run_nested.
    pool_labels = labels[train_pool]
    pool_groups = groups[train_pool]

    inner_cv = StratifiedGroupKFoldSKLearn(
        n_folds=5,
        labels=pool_labels,
        groups=pool_groups,
        seed=42,
    )

    # window_size = N_FEATURES (14) — the feature sequence length
    model_kwargs: dict[str, ModelKwarg] = {
        "task": "classification",
        "n_vars": dataset.n_vars,
        "n_classes": _required_config_int(cfg, "data.n_classes"),
        "window_size": dataset.window_size,
    }

    train_class_weights = _compute_class_weights(
        pool_labels, _required_config_int(cfg, "data.n_classes")
    )
    model_kwargs["class_weights"] = train_class_weights

    _apply_configured_model_kwargs(
        model_kwargs,
        cfg,
        extra_fields=("loss_type", "focal_gamma"),
    )

    # Apply per-model overrides for feature-based training
    model_kwargs.update(entry["overrides"])

    model_class = _required_model_class(entry, model_name)

    runner = ExperimentRunner(
        model_class=model_class,
        dataset=dataset,
        cv_strategy=inner_cv,
        cfg=cfg,
        model_kwargs=model_kwargs,
    )

    return runner.run_nested(
        train_pool=train_pool,
        test_indices=test_indices,
        use_mlflow=use_mlflow,
    )


def _run_hydra_rocket_model(
    dataset: ClassificationWindowDataset,
    labels: NDArray[np.int64],
    groups: NDArray[np.object_],
    train_pool: NDArray[np.int64],
    test_indices: NDArray[np.int64],
) -> dict[str, MetricContainerInput]:
    """Run Hydra+MultiROCKET with nested CV on raw 3W windows."""
    set_global_seed(42)

    pool_labels = labels[train_pool]
    pool_groups = groups[train_pool]
    inner_cv = StratifiedGroupKFoldSKLearn(
        n_folds=5,
        labels=pool_labels,
        groups=pool_groups,
        seed=42,
    )
    inner_splits = inner_cv.get_splits(len(train_pool))
    cv_fold_results = []

    for fold_idx, (local_train, local_val) in enumerate(inner_splits):
        logger.info(
            "  ── hydra_rocket inner fold %d/%d", fold_idx + 1, len(inner_splits)
        )
        fold_train_idx = train_pool[local_train]
        fold_val_idx = train_pool[local_val]
        X_tr, y_tr = _stack_raw_windows(dataset, fold_train_idx)
        X_va, y_va = _stack_raw_windows(dataset, fold_val_idx)

        fold_evaluation = fit_evaluate_hydra_classification(
            HydraRocketSpecification(n_kernels=8192, random_state=42),
            X_tr,
            y_tr,
            X_va,
            ClassificationObservations(
                targets=y_va,
                instance_ids=groups[fold_val_idx],
                class_labels=CLASS_LABELS,
            ),
        )
        fold_output = fold_evaluation.inference
        metrics = fold_evaluation.metrics
        cv_fold_results.append(
            {
                "fold_idx": fold_idx,
                "metrics": metrics,
                "predictions": fold_output.predictions.tolist(),
                "probabilities": fold_output.scores.values.tolist(),
                "probability_columns": list(fold_output.scores.column_labels),
            }
        )

    cv_agg = aggregate_scalar_fold_metrics(cv_fold_results)

    logger.info(
        "  ── hydra_rocket: retrain on full train pool (%d samples)", len(train_pool)
    )
    X_train_pool, y_train_pool = _stack_raw_windows(dataset, train_pool)
    X_test, y_test = _stack_raw_windows(dataset, test_indices)
    test_evaluation = fit_evaluate_hydra_classification(
        HydraRocketSpecification(n_kernels=8192, random_state=42),
        X_train_pool,
        y_train_pool,
        X_test,
        ClassificationObservations(
            targets=y_test,
            instance_ids=groups[test_indices],
            class_labels=CLASS_LABELS,
        ),
    )
    test_output = test_evaluation.inference
    test_metrics = test_evaluation.metrics

    return {
        "test_metrics": test_metrics,
        "test_predictions": test_output.predictions.tolist(),
        "test_probability_columns": list(test_output.scores.column_labels),
        "test_probabilities": test_output.scores.values.tolist(),
        "test_instance_ids": groups[test_indices].tolist(),
        "cv_aggregate": cv_agg,
        "cv_fold_results": cv_fold_results,
        "n_train": len(train_pool),
        "n_test": len(test_indices),
        "n_cv_folds": len(inner_splits),
    }


def main() -> None:
    global results_dir
    # Do NOT add set_global_seed() here: each model function resets it independently
    # so that model weight initialisation is unaffected by prior dataset loading.
    parser = argparse.ArgumentParser(
        description="Production training: 3 models on 3W feature-extracted data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _ = parser.add_argument("--device", type=str, default="cuda", help="Compute device")
    _ = parser.add_argument("--stage2-fixed", action="store_true",
                            help="Granted CPU single-shot cache/publication envelope")
    _ = parser.add_argument(
        "--max-epochs", type=int, default=100, help="Max training epochs"
    )
    _ = parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    _ = parser.add_argument(
        "--no-mlflow", action="store_true", help="Disable MLflow tracking"
    )
    _ = parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Models to run (default: all). Choices: " + ", ".join(ALL_MODELS),
    )
    _ = parser.add_argument(
        "--results-dir",
        default=str(results_dir),
        help="Output root for repaired result JSONs (default: results/post_fix)",
    )

    args = parser.parse_args(namespace=ProductionArgs())
    if args.stage2_fixed:
        if args.device != "cpu" or not args.models or len(args.models) != 1:
            parser.error("--stage2-fixed requires --device cpu and one granted model")
        from scripts.lib.stage2_cpu import run_fixed

        run_fixed(args.models[0], Path(args.results_dir), _run_rf_model)
        return
    results_dir = resolve_results_dir(args.results_dir, for_write=True)

    # Validate --models filter
    valid_all = set(ALL_MODELS)
    if args.models:
        unknown = [m for m in args.models if m not in valid_all]
        if unknown:
            logger.error("Unknown model(s): %s. Available: %s", unknown, ALL_MODELS)
            sys.exit(1)
        models_to_run = args.models
    else:
        models_to_run = ALL_MODELS

    # ── Detect which dataset variants are required ──
    non_feature_models = set(RAW_MODELS + HYDRA_MODELS + MULTISCALE_MODELS)
    non_feature_models.update(WAVELET_MODELS)
    non_feature_models.update(WINDOW_MODELS)
    needs_feature_dataset = any(
        (m not in non_feature_models) and (m not in PHYSICS_MODELS)
        for m in models_to_run
    )
    needs_physics_dataset = any(m in PHYSICS_MODELS for m in models_to_run)

    logger.info("═" * 70)
    logger.info("3W FEATURE-BASED TRAINING — nested CV (inner 5-fold + held-out test)")
    logger.info(
        "  device=%s  max_epochs=%d  batch_size=%d",
        args.device,
        args.max_epochs,
        args.batch_size,
    )
    logger.info("  Features: (720, 27) → (%d, 27) statistical descriptors", N_FEATURES)
    logger.info("═" * 70)

    feature_dataset: ThreeWFeatureDataset | None = None
    physics_dataset: ThreeWPhysicsDataset | None = None
    dataset: ThreeWFeatureDataset | None = None
    _raw_ds_shared: ThreeWDataset | None = None
    raw_dataset: ThreeWDataset | None = None
    raw_dataset_sl: ThreeWDataset | None = None
    labels: NDArray[np.int64] | None = None
    groups: NDArray[np.object_] | None = None
    if needs_feature_dataset:
        logger.info("Loading 3W dataset with feature extraction …")
        ds_start = time.time()
        feature_dataset = ThreeWFeatureDataset(
            "configs/data/3w.yaml", cache_in_memory=False
        )
        logger.info(
            "  3W loaded: %d samples (%.1fs)",
            len(feature_dataset),
            time.time() - ds_start,
        )

        # ── Compute labels and groups once for all feature models ──
        labels, groups = _three_w_identity_arrays(feature_dataset)
        dataset = feature_dataset

    if needs_physics_dataset:
        logger.info("Loading 3W dataset with physics features …")
        ds_start = time.time()
        physics_dataset = ThreeWPhysicsDataset("configs/data/3w_physics.yaml")
        logger.info(
            "  3W physics loaded: %d samples (%.1fs)",
            len(physics_dataset),
            time.time() - ds_start,
        )
        if labels is None or groups is None:
            labels, groups = _three_w_identity_arrays(physics_dataset)
        if feature_dataset is None:
            dataset = physics_dataset

    if labels is None or groups is None:
        # Raw-only mode: load ThreeWDataset with cache_in_memory=False
        # (caches feature arrays ~8 GB but NOT DataFrames ~17 GB).
        # This dataset is reused directly by the fkmad_raw block below.
        logger.info("Raw-only mode — loading 3W dataset for holdout + training …")
        ds_start = time.time()
        from offshore_dl.data.datasets import ThreeWDataset as _ThreeWDataset

        _raw_ds_shared = _ThreeWDataset("configs/data/3w.yaml", cache_in_memory=False)
        logger.info(
            "  3W loaded: %d samples (%.1fs)",
            len(_raw_ds_shared),
            time.time() - ds_start,
        )

        labels, groups = _three_w_identity_arrays(_raw_ds_shared)
        dataset = None  # no feature dataset

    # ── Outer holdout split: 80% train pool, 20% held-out test ──
    holdout = HoldoutSplitter(
        test_ratio=0.2,
        mode="stratified_group",
        labels=labels,
        groups=groups,
        seed=42,
    )
    train_pool, test_indices = holdout.split(len(labels))
    logger.info(
        "Holdout split: train_pool=%d, test=%d",
        len(train_pool),
        len(test_indices),
    )

    sweep_start = time.time()
    summary: dict[str, SummaryEntry] = {}

    for model_name in models_to_run:
        # WAVELET/PHYSICS/WINDOW/MULTISCALE/RAW/HYDRA variants have dedicated
        # training blocks further down.  ``wavelet_rf``/``physics_rf``/
        # ``window*_rf`` have ``class: None`` because they are trained via
        # ``_run_rf_model`` rather than the generic ``_run_model`` path.
        if (
            model_name in RAW_MODELS
            or model_name in HYDRA_MODELS
            or model_name in MULTISCALE_MODELS
            or model_name in WINDOW_MODELS
            or model_name in WAVELET_MODELS
            or model_name in PHYSICS_MODELS
        ):
            continue

        dataset_for_model = dataset
        if dataset_for_model is None:
            raise ClassificationMetricContractError(
                f"{model_name} requires the feature dataset"
            )

        logger.info("─" * 60)
        logger.info("TRAINING: %s on 3W features", model_name.upper())
        logger.info("─" * 60)

        start = time.time()
        try:
            is_tree = model_name in TREE_MODELS
            if is_tree:
                results = _run_rf_model(
                    dataset=dataset_for_model,
                    labels=labels,
                    groups=groups,
                    train_pool=train_pool,
                    test_indices=test_indices,
                    use_mlflow=not args.no_mlflow,
                )
            else:
                results = _run_model(
                    model_name=model_name,
                    dataset=dataset_for_model,
                    max_epochs=args.max_epochs,
                    batch_size=args.batch_size,
                    device=args.device,
                    labels=labels,
                    groups=groups,
                    train_pool=train_pool,
                    test_indices=test_indices,
                    use_mlflow=not args.no_mlflow,
                )
            elapsed = time.time() - start

            out_path = results_dir / model_name / "3w.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            _ = out_path.write_text(
                json.dumps(_make_serializable(results), indent=2, allow_nan=False)
            )
            logger.info("  Results saved: %s", out_path)

            metric_str = metric_text(results)
            if "N/A (" in metric_str:
                logger.warning("  %s has unavailable test metrics: %s", model_name, metric_str)
            summary[model_name] = _successful_summary(results, elapsed)
            logger.info("✓ %s: %s (%.1fs)", model_name, metric_str, elapsed)

        except Exception as e:
            elapsed = time.time() - start
            summary[model_name] = {
                "status": "error",
                "elapsed": round(elapsed, 1),
                "error": str(e),
            }
            logger.error("✗ %s failed: %s (%.1fs)", model_name, e, elapsed)
            traceback.print_exc()

    total_elapsed = time.time() - sweep_start

    print(f"\n{'═' * 70}")
    print("  3W FEATURE-BASED TRAINING COMPLETE (nested CV + held-out test)")
    print(f"{'═' * 70}")
    print(f"  Total time: {total_elapsed:.0f}s ({total_elapsed / 60:.1f} min)")
    print(f"  Train pool: {len(train_pool)}, Held-out test: {len(test_indices)}")
    for model_name, s in summary.items():
        if s["status"] == "ok":
            tm = s.get("test_metrics")
            metric_str = format_direct_metrics(
                tm,
                CLASSIFICATION_METRICS,
                precision=4,
            )
            if "N/A (" in metric_str:
                logger.warning("  %s summary has unavailable metrics: %s", model_name, metric_str)
            elapsed_summary = s.get("elapsed", 0.0)
            print(
                f"    {model_name:12s} ✓ {elapsed_summary:8.1f}s  TEST: {metric_str}"
            )
        else:
            elapsed_summary = s.get("elapsed", 0.0)
            print(
                f"    {model_name:12s} ✗ {elapsed_summary:8.1f}s  ERROR: "
                + s.get("error", "unknown")
            )
    print(f"{'═' * 70}\n")

    summary_path = results_dir / "summary_production_3w_features.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    _ = summary_path.write_text(
        json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
    )
    logger.info("Summary saved: %s", summary_path)

    run_multiscale = any(
        (args.models is None) or (m in args.models) for m in MULTISCALE_MODELS
    )
    if run_multiscale:
        logger.info("─" * 60)
        logger.info("MULTI-SCALE FEATURE CLASSIFICATION (360+720 → 28×27)")
        logger.info("─" * 60)
        try:
            if dataset is not None:
                dataset = None
            if _raw_ds_shared is not None:
                _raw_ds_shared = None
            import gc

            _ = gc.collect()
            from offshore_dl.data.datasets import ThreeWMultiScaleDataset

            ms_start = time.time()
            ms_dataset = ThreeWMultiScaleDataset("configs/data/3w_multiscale.yaml")
            logger.info(
                "  MultiScale loaded: %d samples (%.1fs)",
                len(ms_dataset),
                time.time() - ms_start,
            )
            ms_labels = canonical_class_label_array(
                [ms_dataset[i][1] for i in range(len(ms_dataset))],
                "targets",
            )
            ms_groups = np.asarray(
                canonical_instance_id_array(
                    [
                        ms_dataset[i][2]["instance_id"]
                        for i in range(len(ms_dataset))
                    ]
                ),
                dtype=object,
            )
            pool_labels_ms = ms_labels[train_pool]
            pool_groups_ms = ms_groups[train_pool]
            inner_cv_ms = StratifiedGroupKFoldSKLearn(
                n_folds=5,
                labels=pool_labels_ms,
                groups=pool_groups_ms,
                seed=42,
            )
            ms_models_to_run = [
                m
                for m in MULTISCALE_MODELS
                if (args.models is None) or (m in args.models)
            ]
            for ms_name in ms_models_to_run:
                if ms_name == "multiscale_rf":
                    ms_model_cls = None
                    ms_cfg_path = "configs/models/random_forest.yaml"
                elif ms_name == "multiscale_deeponet":
                    ms_model_cls = DeepONetModel
                    ms_cfg_path = "configs/models/deeponet.yaml"
                else:
                    continue
                ms_item_start = time.time()
                if ms_name == "multiscale_rf":
                    ms_results = _run_rf_model(
                        dataset=ms_dataset,
                        labels=ms_labels,
                        groups=ms_groups,
                        train_pool=train_pool,
                        test_indices=test_indices,
                        use_mlflow=False,
                    )
                else:
                    if ms_model_cls is None:
                        raise ClassificationMetricContractError(
                            f"{ms_name} does not declare a trainable model class"
                        )
                    ms_cfg = load_merged_config(
                        "configs/base.yaml",
                        "configs/data/3w_multiscale.yaml",
                        ms_cfg_path,
                    )
                    _configure_classification_run(
                        ms_cfg,
                        max_epochs=args.max_epochs,
                        batch_size=args.batch_size,
                        device=args.device,
                    )
                    ms_mkw: dict[str, ModelKwarg] = {
                        "task": "classification",
                        "n_vars": 27,
                        "n_classes": _required_config_int(
                            ms_cfg, "data.n_classes"
                        ),
                        "window_size": ms_dataset.n_features,
                    }
                    _apply_configured_model_kwargs(ms_mkw, ms_cfg)
                    ms_runner = ExperimentRunner(
                        model_class=ms_model_cls,
                        dataset=ms_dataset,
                        cv_strategy=inner_cv_ms,
                        cfg=ms_cfg,
                        model_kwargs=ms_mkw,
                    )
                    ms_results = ms_runner.run_nested(
                        train_pool=train_pool,
                        test_indices=test_indices,
                        use_mlflow=False,
                    )
                ms_elapsed = time.time() - ms_item_start
                ms_out = results_dir / ms_name / "3w.json"
                ms_out.parent.mkdir(parents=True, exist_ok=True)
                _ = ms_out.write_text(
                    json.dumps(
                        _make_serializable(ms_results), indent=2, allow_nan=False
                    )
                )
                ms_str = metric_text(ms_results)
                if "N/A (" in ms_str:
                    logger.warning("  %s has unavailable test metrics: %s", ms_name, ms_str)
                summary[ms_name] = _successful_summary(ms_results, ms_elapsed)
                logger.info("✓ %s: %s (%.1fs)", ms_name, ms_str, ms_elapsed)
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )
        except Exception as e:
            logger.error("✗ multi-scale failed: %s", e)
            traceback.print_exc()
            for ms_name in MULTISCALE_MODELS:
                summary[ms_name] = {"status": "error", "error": str(e)}
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )

    run_wavelet = any(
        (args.models is None) or (m in args.models) for m in WAVELET_MODELS
    )
    if run_wavelet:
        logger.info("─" * 60)
        logger.info("WAVELET FEATURE CLASSIFICATION (14 stats + 4 wavelet → 18×27)")
        logger.info("─" * 60)
        try:
            if dataset is not None:
                dataset = None
            if _raw_ds_shared is not None:
                _raw_ds_shared = None
            import gc

            _ = gc.collect()

            wavelet_start = time.time()
            wavelet_dataset = ThreeWWaveletDataset("configs/data/3w_wavelet.yaml")
            logger.info(
                "  Wavelet loaded: %d samples (%.1fs)",
                len(wavelet_dataset),
                time.time() - wavelet_start,
            )
            wavelet_labels, wavelet_groups = _three_w_identity_arrays(
                wavelet_dataset
            )
            wavelet_models_to_run = [
                m for m in WAVELET_MODELS if (args.models is None) or (m in args.models)
            ]
            for wavelet_name in wavelet_models_to_run:
                wavelet_item_start = time.time()
                if wavelet_name == "wavelet_rf":
                    wavelet_results = _run_rf_model(
                        dataset=wavelet_dataset,
                        labels=wavelet_labels,
                        groups=wavelet_groups,
                        train_pool=train_pool,
                        test_indices=test_indices,
                        use_mlflow=False,
                    )
                elif wavelet_name == "wavelet_deeponet":
                    set_global_seed(42)
                    wavelet_entry = MODELS[wavelet_name]
                    wavelet_cfg = load_merged_config(
                        "configs/base.yaml",
                        _required_dataset_config(wavelet_entry, wavelet_name),
                        wavelet_entry["config"],
                    )
                    _configure_classification_run(
                        wavelet_cfg,
                        max_epochs=args.max_epochs,
                        batch_size=args.batch_size,
                        device=args.device,
                    )
                    wavelet_kwargs: dict[str, ModelKwarg] = {
                        "task": "classification",
                        "n_vars": 27,
                        "n_classes": _required_config_int(
                            wavelet_cfg, "data.n_classes"
                        ),
                        "window_size": _required_window_size(
                            wavelet_entry, wavelet_name
                        ),
                    }
                    _apply_configured_model_kwargs(
                        wavelet_kwargs,
                        wavelet_cfg,
                    )
                    wavelet_kwargs["class_weights"] = _compute_class_weights(
                        wavelet_labels[train_pool],
                        _required_config_int(wavelet_cfg, "data.n_classes"),
                    )
                    wavelet_kwargs.update(wavelet_entry.get("overrides", {}))
                    wavelet_inner_cv = StratifiedGroupKFoldSKLearn(
                        n_folds=5,
                        labels=wavelet_labels[train_pool],
                        groups=wavelet_groups[train_pool],
                        seed=42,
                    )
                    wavelet_runner = ExperimentRunner(
                        model_class=_required_model_class(
                            wavelet_entry, wavelet_name
                        ),
                        dataset=wavelet_dataset,
                        cv_strategy=wavelet_inner_cv,
                        cfg=wavelet_cfg,
                        model_kwargs=wavelet_kwargs,
                    )
                    wavelet_results = wavelet_runner.run_nested(
                        train_pool=train_pool,
                        test_indices=test_indices,
                        use_mlflow=False,
                    )
                else:
                    continue
                wavelet_elapsed = time.time() - wavelet_item_start
                wavelet_out = results_dir / wavelet_name / "3w.json"
                wavelet_out.parent.mkdir(parents=True, exist_ok=True)
                _ = wavelet_out.write_text(
                    json.dumps(
                        _make_serializable(wavelet_results), indent=2, allow_nan=False
                    )
                )
                summary[wavelet_name] = _successful_summary(
                    wavelet_results, wavelet_elapsed
                )
                if "N/A (" in metric_text(wavelet_results):
                    logger.warning(
                        "  %s has unavailable test metrics: %s",
                        wavelet_name,
                        metric_text(wavelet_results),
                    )
                logger.info(
                    "✓ %s completed (%.1fs): %s",
                    wavelet_name,
                    wavelet_elapsed,
                    metric_text(wavelet_results),
                )
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )
        except Exception as e:
            logger.error("✗ wavelet failed: %s", e)
            traceback.print_exc()
            for wavelet_name in WAVELET_MODELS:
                summary[wavelet_name] = {"status": "error", "error": str(e)}
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )

    run_physics = any(
        (args.models is None) or (m in args.models) for m in PHYSICS_MODELS
    )
    if run_physics:
        logger.info("─" * 60)
        logger.info("PHYSICS FEATURE CLASSIFICATION (14 stats + physics → 14×27)")
        logger.info("─" * 60)
        try:
            if physics_dataset is None:
                physics_dataset = ThreeWPhysicsDataset("configs/data/3w_physics.yaml")
                logger.info(
                    "  Physics loaded: %d samples", len(physics_dataset)
                )
            physics_labels, physics_groups = _three_w_identity_arrays(
                physics_dataset
            )
            physics_models_to_run = [
                m for m in PHYSICS_MODELS if (args.models is None) or (m in args.models)
            ]
            for physics_name in physics_models_to_run:
                physics_item_start = time.time()
                if physics_name == "physics_rf":
                    physics_results = _run_rf_model(
                        dataset=physics_dataset,
                        labels=physics_labels,
                        groups=physics_groups,
                        train_pool=train_pool,
                        test_indices=test_indices,
                        use_mlflow=False,
                    )
                elif physics_name == "physics_deeponet":
                    set_global_seed(42)
                    physics_entry = MODELS[physics_name]
                    physics_cfg = load_merged_config(
                        "configs/base.yaml",
                        _required_dataset_config(physics_entry, physics_name),
                        physics_entry["config"],
                    )
                    _configure_classification_run(
                        physics_cfg,
                        max_epochs=args.max_epochs,
                        batch_size=args.batch_size,
                        device=args.device,
                    )
                    physics_kwargs: dict[str, ModelKwarg] = {
                        "task": "classification",
                        "n_vars": physics_dataset.n_vars,
                        "n_classes": _required_config_int(
                            physics_cfg, "data.n_classes"
                        ),
                        "window_size": _required_window_size(
                            physics_entry, physics_name
                        ),
                    }
                    _apply_configured_model_kwargs(
                        physics_kwargs,
                        physics_cfg,
                    )
                    physics_kwargs["class_weights"] = _compute_class_weights(
                        physics_labels[train_pool],
                        _required_config_int(physics_cfg, "data.n_classes"),
                    )
                    physics_kwargs.update(physics_entry.get("overrides", {}))
                    physics_inner_cv = StratifiedGroupKFoldSKLearn(
                        n_folds=5,
                        labels=physics_labels[train_pool],
                        groups=physics_groups[train_pool],
                        seed=42,
                    )
                    physics_runner = ExperimentRunner(
                        model_class=_required_model_class(
                            physics_entry, physics_name
                        ),
                        dataset=physics_dataset,
                        cv_strategy=physics_inner_cv,
                        cfg=physics_cfg,
                        model_kwargs=physics_kwargs,
                    )
                    physics_results = physics_runner.run_nested(
                        train_pool=train_pool,
                        test_indices=test_indices,
                        use_mlflow=False,
                    )
                else:
                    continue
                physics_elapsed = time.time() - physics_item_start
                physics_out = results_dir / physics_name / "3w.json"
                physics_out.parent.mkdir(parents=True, exist_ok=True)
                _ = physics_out.write_text(
                    json.dumps(
                        _make_serializable(physics_results), indent=2, allow_nan=False
                    )
                )
                summary[physics_name] = _successful_summary(
                    physics_results, physics_elapsed
                )
                if "N/A (" in metric_text(physics_results):
                    logger.warning(
                        "  %s has unavailable test metrics: %s",
                        physics_name,
                        metric_text(physics_results),
                    )
                logger.info(
                    "✓ %s completed (%.1fs): %s",
                    physics_name,
                    physics_elapsed,
                    metric_text(physics_results),
                )
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )
        except Exception as e:
            logger.error("✗ physics failed: %s", e)
            traceback.print_exc()
            for physics_name in PHYSICS_MODELS:
                summary[physics_name] = {"status": "error", "error": str(e)}
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )

    run_window = any((args.models is None) or (m in args.models) for m in WINDOW_MODELS)
    if run_window:
        logger.info("─" * 60)
        logger.info("WINDOW-SIZE FEATURE CLASSIFICATION (RF on 3W feature matrices)")
        logger.info("─" * 60)
        try:
            for window_name in WINDOW_MODELS:
                if (args.models is not None) and (window_name not in args.models):
                    continue
                window_entry = MODELS[window_name]
                window_start = time.time()
                window_dataset = ThreeWWindowDataset(
                    _required_dataset_config(window_entry, window_name),
                    window_size=_required_window_size(window_entry, window_name),
                )
                window_labels, window_groups = _three_w_identity_arrays(
                    window_dataset
                )
                window_holdout = HoldoutSplitter(
                    test_ratio=0.2,
                    mode="stratified_group",
                    labels=window_labels,
                    groups=window_groups,
                    seed=42,
                )
                window_train_pool, window_test_indices = window_holdout.split(
                    len(window_labels)
                )
                window_results = _run_rf_model(
                    dataset=window_dataset,
                    labels=window_labels,
                    groups=window_groups,
                    train_pool=window_train_pool,
                    test_indices=window_test_indices,
                    use_mlflow=False,
                )
                window_elapsed = time.time() - window_start
                window_out = results_dir / window_name / "3w.json"
                window_out.parent.mkdir(parents=True, exist_ok=True)
                _ = window_out.write_text(
                    json.dumps(
                        _make_serializable(window_results), indent=2, allow_nan=False
                    )
                )
                summary[window_name] = _successful_summary(
                    window_results, window_elapsed
                )
                if "N/A (" in metric_text(window_results):
                    logger.warning(
                        "  %s has unavailable test metrics: %s",
                        window_name,
                        metric_text(window_results),
                    )
                logger.info(
                    "✓ %s completed (%.1fs): %s",
                    window_name,
                    window_elapsed,
                    metric_text(window_results),
                )
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )
        except Exception as e:
            logger.error("✗ window-size sweep failed: %s", e)
            traceback.print_exc()
            for window_name in WINDOW_MODELS:
                summary[window_name] = {"status": "error", "error": str(e)}
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )

    run_hydra_rocket = (args.models is None) or ("hydra_rocket" in args.models)
    if run_hydra_rocket:
        logger.info("─" * 60)
        logger.info("HYDRA_ROCKET CLASSIFICATION (720×27 raw windows)")
        logger.info("─" * 60)
        hydra_start = time.time()
        try:
            from offshore_dl.data.datasets import ThreeWDataset

            if _raw_ds_shared is not None:
                hydra_dataset = _raw_ds_shared
                logger.info(
                    "  Reusing raw dataset from holdout phase: %d samples",
                    len(hydra_dataset),
                )
            else:
                hydra_dataset = ThreeWDataset(
                    "configs/data/3w.yaml", cache_in_memory=False
                )
                logger.info(
                    "  Raw 3W loaded for hydra_rocket: %d samples", len(hydra_dataset)
                )

            hydra_results = _run_hydra_rocket_model(
                dataset=hydra_dataset,
                labels=labels,
                groups=groups,
                train_pool=train_pool,
                test_indices=test_indices,
            )
            hydra_elapsed = time.time() - hydra_start
            hydra_path = results_dir / "hydra_rocket" / "3w.json"
            hydra_path.parent.mkdir(parents=True, exist_ok=True)
            _ = hydra_path.write_text(
                json.dumps(_make_serializable(hydra_results), indent=2, allow_nan=False)
            )
            summary["hydra_rocket"] = _successful_summary(
                hydra_results, hydra_elapsed
            )
            if "N/A (" in metric_text(hydra_results):
                logger.warning(
                    "  hydra_rocket has unavailable test metrics: %s",
                    metric_text(hydra_results),
                )
            logger.info(
                "✓ hydra_rocket completed (%.1fs): %s",
                hydra_elapsed,
                metric_text(hydra_results),
            )
        except Exception as e:
            hydra_elapsed = time.time() - hydra_start
            summary["hydra_rocket"] = {
                "status": "error",
                "elapsed": round(hydra_elapsed, 1),
                "error": str(e),
            }
            logger.error("✗ hydra_rocket failed: %s (%.1fs)", e, hydra_elapsed)
            traceback.print_exc()

    # ── FKM-AD Raw Classification (720×27 windows, Mamba backbone) ──
    # Uses raw 3W windows instead of feature-extracted data.
    # Reuses the same holdout split (train_pool/test_indices) from the
    # feature dataset — sample ordering is identical.
    run_fkmad_raw = (args.models is None) or ("fkmad_raw" in args.models)
    if run_fkmad_raw and FKMADModel is not None:
        logger.info("─" * 60)
        logger.info("FKMAD_RAW CLASSIFICATION (720×27 raw windows)")
        logger.info("─" * 60)
        try:
            # ── Free feature dataset to reclaim memory before loading raw ──
            if dataset is not None:
                dataset = None
            import gc

            _ = gc.collect()

            from offshore_dl.data.datasets import ThreeWDataset

            # Reuse raw dataset from raw-only mode if available,
            # otherwise load fresh with cache_in_memory=False to avoid
            # the ~17 GB DataFrame cache that caused OOM on 30 GB RAM.
            if _raw_ds_shared is not None:
                raw_dataset = _raw_ds_shared
                logger.info(
                    "  Reusing raw dataset from holdout phase: %d samples",
                    len(raw_dataset),
                )
            else:
                raw_dataset = ThreeWDataset(
                    "configs/data/3w.yaml", cache_in_memory=False
                )
                logger.info(
                    "  Raw 3W loaded: %d samples (cache_in_memory=False)",
                    len(raw_dataset),
                )

            raw_labels, raw_groups = _three_w_identity_arrays(raw_dataset)

            # Inner CV within train_pool (reuse same holdout split)
            pool_labels_raw = raw_labels[train_pool]
            pool_groups_raw = raw_groups[train_pool]
            inner_cv_raw = StratifiedGroupKFoldSKLearn(
                n_folds=5,
                labels=pool_labels_raw,
                groups=pool_groups_raw,
                seed=42,
            )

            cfg_raw = load_merged_config(
                "configs/base.yaml",
                "configs/data/3w.yaml",
                "configs/models/fkmad.yaml",
            )
            _configure_classification_run(
                cfg_raw,
                max_epochs=args.max_epochs,
                batch_size=32,
                device=args.device,
            )

            model_kwargs_raw: dict[str, ModelKwarg] = {
                "task": "classification",
                "n_vars": 27,
                "n_classes": _required_config_int(cfg_raw, "data.n_classes"),
                "window_size": 720,
            }

            _apply_configured_model_kwargs(model_kwargs_raw, cfg_raw)

            fkmad_raw_start = time.time()
            runner_raw = ExperimentRunner(
                model_class=FKMADModel,
                dataset=raw_dataset,
                cv_strategy=inner_cv_raw,
                cfg=cfg_raw,
                model_kwargs=model_kwargs_raw,
            )

            fkmad_raw_results = runner_raw.run_nested(
                train_pool=train_pool,
                test_indices=test_indices,
                use_mlflow=not args.no_mlflow,
            )
            fkmad_raw_elapsed = time.time() - fkmad_raw_start

            out_path_raw = results_dir / "fkmad_raw" / "3w.json"
            out_path_raw.parent.mkdir(parents=True, exist_ok=True)
            _ = out_path_raw.write_text(
                json.dumps(
                    _make_serializable(fkmad_raw_results), indent=2, allow_nan=False
                )
            )
            logger.info("  Results saved: %s", out_path_raw)

            metric_str_raw = metric_text(fkmad_raw_results)
            if "N/A (" in metric_str_raw:
                logger.warning("  fkmad_raw has unavailable test metrics: %s", metric_str_raw)
            summary["fkmad_raw"] = _successful_summary(
                fkmad_raw_results, fkmad_raw_elapsed
            )
            logger.info("✓ fkmad_raw: %s (%.1fs)", metric_str_raw, fkmad_raw_elapsed)

            # Re-save summary with fkmad_raw
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )

        except Exception as e:
            logger.error("✗ fkmad_raw failed: %s", e)
            traceback.print_exc()
            summary["fkmad_raw"] = {"status": "error", "error": str(e)}
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )
    elif run_fkmad_raw and FKMADModel is None:
        logger.warning("FKMADModel not available (CUDA required) — skipping fkmad_raw")
        summary["fkmad_raw"] = {
            "status": "skipped",
            "error": "FKMADModel import failed (CUDA required)",
        }
        _ = summary_path.write_text(
            json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
        )

    # ── MambaSL Raw Classification (720×27 windows, single-layer Mamba) ──
    # Uses raw 3W windows instead of feature-extracted data.
    # Reuses the same holdout split (train_pool/test_indices) from the
    # feature dataset — sample ordering is identical.
    run_mambasl_raw = (args.models is None) or ("mambasl_raw" in args.models)
    if run_mambasl_raw and MambaSLModel is not None:
        logger.info("─" * 60)
        logger.info("MAMBASL_RAW CLASSIFICATION (720×27 raw windows)")
        logger.info("─" * 60)
        try:
            # ── Free feature dataset to reclaim memory before loading raw ──
            if dataset is not None:
                dataset = None
            import gc

            _ = gc.collect()

            from offshore_dl.data.datasets import ThreeWDataset

            # Reuse raw dataset from holdout phase or fkmad_raw if available,
            # otherwise load fresh with cache_in_memory=False to avoid
            # the ~17 GB DataFrame cache that caused OOM on 30 GB RAM.
            if _raw_ds_shared is not None:
                raw_dataset_sl = _raw_ds_shared
                logger.info(
                    "  Reusing raw dataset from holdout phase: %d samples",
                    len(raw_dataset_sl),
                )
            elif raw_dataset is not None:
                raw_dataset_sl = raw_dataset
                logger.info(
                    "  Reusing raw dataset from fkmad_raw: %d samples",
                    len(raw_dataset_sl),
                )
            else:
                raw_dataset_sl = ThreeWDataset(
                    "configs/data/3w.yaml", cache_in_memory=False
                )
                logger.info(
                    "  Raw 3W loaded: %d samples (cache_in_memory=False)",
                    len(raw_dataset_sl),
                )

            sl_raw_labels, sl_raw_groups = _three_w_identity_arrays(raw_dataset_sl)

            # Inner CV within train_pool (reuse same holdout split)
            pool_labels_sl = sl_raw_labels[train_pool]
            pool_groups_sl = sl_raw_groups[train_pool]
            inner_cv_sl = StratifiedGroupKFoldSKLearn(
                n_folds=5,
                labels=pool_labels_sl,
                groups=pool_groups_sl,
                seed=42,
            )

            cfg_sl = load_merged_config(
                "configs/base.yaml",
                "configs/data/3w.yaml",
                "configs/models/mambasl.yaml",
            )
            _configure_classification_run(
                cfg_sl,
                max_epochs=args.max_epochs,
                batch_size=32,
                device=args.device,
            )

            model_kwargs_sl: dict[str, ModelKwarg] = {
                "task": "classification",
                "n_vars": 27,
                "n_classes": _required_config_int(cfg_sl, "data.n_classes"),
                "window_size": 720,
            }

            _apply_configured_model_kwargs(model_kwargs_sl, cfg_sl)

            mambasl_raw_start = time.time()
            runner_sl_raw = ExperimentRunner(
                model_class=MambaSLModel,
                dataset=raw_dataset_sl,
                cv_strategy=inner_cv_sl,
                cfg=cfg_sl,
                model_kwargs=model_kwargs_sl,
            )

            mambasl_raw_results = runner_sl_raw.run_nested(
                train_pool=train_pool,
                test_indices=test_indices,
                use_mlflow=not args.no_mlflow,
            )
            mambasl_raw_elapsed = time.time() - mambasl_raw_start

            out_path_sl_raw = results_dir / "mambasl_raw" / "3w.json"
            out_path_sl_raw.parent.mkdir(parents=True, exist_ok=True)
            _ = out_path_sl_raw.write_text(
                json.dumps(
                    _make_serializable(mambasl_raw_results), indent=2, allow_nan=False
                )
            )
            logger.info("  Results saved: %s", out_path_sl_raw)

            metric_str_sl_raw = metric_text(mambasl_raw_results)
            if "N/A (" in metric_str_sl_raw:
                logger.warning(
                    "  mambasl_raw has unavailable test metrics: %s", metric_str_sl_raw
                )
            summary["mambasl_raw"] = _successful_summary(
                mambasl_raw_results, mambasl_raw_elapsed
            )
            logger.info(
                "✓ mambasl_raw: %s (%.1fs)", metric_str_sl_raw, mambasl_raw_elapsed
            )

            # Re-save summary with mambasl_raw
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )

        except Exception as e:
            logger.error("✗ mambasl_raw failed: %s", e)
            traceback.print_exc()
            summary["mambasl_raw"] = {"status": "error", "error": str(e)}
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )
    elif run_mambasl_raw and MambaSLModel is None:
        logger.warning(
            "MambaSLModel not available (CUDA required) — skipping mambasl_raw"
        )
        summary["mambasl_raw"] = {
            "status": "skipped",
            "error": "MambaSLModel import failed (CUDA required)",
        }
        _ = summary_path.write_text(
            json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
        )

    # ── ConvTimeNet Raw Classification (720×27 windows, CPU-native) ──
    # Uses raw 3W windows instead of feature-extracted data.
    # ConvTimeNet is CPU-native (no CUDA-only deps) — runs on any device.
    # Reuses the same holdout split (train_pool/test_indices) from the
    # feature dataset — sample ordering is identical.
    run_convtimenet_raw = (args.models is None) or ("convtimenet_raw" in args.models)
    if run_convtimenet_raw and ConvTimeNetModel is not None:
        logger.info("─" * 60)
        logger.info("CONVTIMENET_RAW CLASSIFICATION (720×27 raw windows)")
        logger.info("─" * 60)
        try:
            # ── Free feature dataset to reclaim memory before loading raw ──
            if dataset is not None:
                dataset = None
            import gc

            _ = gc.collect()

            from offshore_dl.data.datasets import ThreeWDataset

            # Reuse raw dataset from holdout phase or prior raw blocks if available,
            # otherwise load fresh with cache_in_memory=False to avoid OOM.
            if _raw_ds_shared is not None:
                raw_dataset_ct = _raw_ds_shared
                logger.info(
                    "  Reusing raw dataset from holdout phase: %d samples",
                    len(raw_dataset_ct),
                )
            elif raw_dataset_sl is not None:
                raw_dataset_ct = raw_dataset_sl
                logger.info(
                    "  Reusing raw dataset from mambasl_raw: %d samples",
                    len(raw_dataset_ct),
                )
            elif raw_dataset is not None:
                raw_dataset_ct = raw_dataset
                logger.info(
                    "  Reusing raw dataset from fkmad_raw: %d samples",
                    len(raw_dataset_ct),
                )
            else:
                raw_dataset_ct = ThreeWDataset(
                    "configs/data/3w.yaml", cache_in_memory=False
                )
                logger.info(
                    "  Raw 3W loaded: %d samples (cache_in_memory=False)",
                    len(raw_dataset_ct),
                )

            ct_raw_labels, ct_raw_groups = _three_w_identity_arrays(raw_dataset_ct)

            # Inner CV within train_pool (reuse same holdout split)
            pool_labels_ct = ct_raw_labels[train_pool]
            pool_groups_ct = ct_raw_groups[train_pool]
            inner_cv_ct = StratifiedGroupKFoldSKLearn(
                n_folds=5,
                labels=pool_labels_ct,
                groups=pool_groups_ct,
                seed=42,
            )

            cfg_ct = load_merged_config(
                "configs/base.yaml",
                "configs/data/3w.yaml",
                "configs/models/convtimenet.yaml",
            )
            _configure_classification_run(
                cfg_ct,
                max_epochs=args.max_epochs,
                batch_size=32,
                device=args.device,
            )

            model_kwargs_ct: dict[str, ModelKwarg] = {
                "task": "classification",
                "n_vars": 27,
                "n_classes": _required_config_int(cfg_ct, "data.n_classes"),
                "window_size": 720,
            }

            _apply_configured_model_kwargs(model_kwargs_ct, cfg_ct)

            convtimenet_raw_start = time.time()
            runner_ct_raw = ExperimentRunner(
                model_class=ConvTimeNetModel,
                dataset=raw_dataset_ct,
                cv_strategy=inner_cv_ct,
                cfg=cfg_ct,
                model_kwargs=model_kwargs_ct,
            )

            convtimenet_raw_results = runner_ct_raw.run_nested(
                train_pool=train_pool,
                test_indices=test_indices,
                use_mlflow=not args.no_mlflow,
            )
            convtimenet_raw_elapsed = time.time() - convtimenet_raw_start

            out_path_ct_raw = results_dir / "convtimenet_raw" / "3w.json"
            out_path_ct_raw.parent.mkdir(parents=True, exist_ok=True)
            _ = out_path_ct_raw.write_text(
                json.dumps(
                    _make_serializable(convtimenet_raw_results),
                    indent=2,
                    allow_nan=False,
                )
            )
            logger.info("  Results saved: %s", out_path_ct_raw)

            metric_str_ct_raw = metric_text(convtimenet_raw_results)
            if "N/A (" in metric_str_ct_raw:
                logger.warning(
                    "  convtimenet_raw has unavailable test metrics: %s",
                    metric_str_ct_raw,
                )
            summary["convtimenet_raw"] = _successful_summary(
                convtimenet_raw_results, convtimenet_raw_elapsed
            )
            logger.info(
                "✓ convtimenet_raw: %s (%.1fs)",
                metric_str_ct_raw,
                convtimenet_raw_elapsed,
            )

            # Re-save summary with convtimenet_raw
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )

        except Exception as e:
            logger.error("✗ convtimenet_raw failed: %s", e)
            traceback.print_exc()
            summary["convtimenet_raw"] = {"status": "error", "error": str(e)}
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )
    elif run_convtimenet_raw and ConvTimeNetModel is None:
        logger.warning("ConvTimeNetModel not available — skipping convtimenet_raw")
        summary["convtimenet_raw"] = {
            "status": "skipped",
            "error": "ConvTimeNetModel import failed",
        }
        _ = summary_path.write_text(
            json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
        )

    # InceptionTime dropped entirely — both feature and raw variants collapse to
    # a single-class predictor under this training setup (val loss never
    # improves past epoch 1). See notes above the MODELS dict.
    RAW_DL_MODELS = {
        "convtran_raw": (ConvTranModel, "configs/models/convtran.yaml"),
    }
    for raw_name, (raw_cls, raw_cfg_path) in RAW_DL_MODELS.items():
        run_this = (args.models is None) or (raw_name in args.models)
        if not run_this or raw_cls is None:
            continue
        logger.info("─" * 60)
        logger.info("%s CLASSIFICATION (720×27 raw windows)", raw_name.upper())
        logger.info("─" * 60)
        try:
            if dataset is not None:
                dataset = None
            import gc

            _ = gc.collect()
            from offshore_dl.data.datasets import ThreeWDataset

            if _raw_ds_shared is not None:
                _raw_ds = _raw_ds_shared
            elif raw_dataset is not None:
                _raw_ds = raw_dataset
            else:
                _raw_ds = ThreeWDataset(
                    "configs/data/3w.yaml", cache_in_memory=False
                )
            _raw_labels, _raw_groups = _three_w_identity_arrays(_raw_ds)
            _pool_labels = _raw_labels[train_pool]
            _pool_groups = _raw_groups[train_pool]
            _inner_cv = StratifiedGroupKFoldSKLearn(
                n_folds=5,
                labels=_pool_labels,
                groups=_pool_groups,
                seed=42,
            )
            _cfg = load_merged_config(
                "configs/base.yaml", "configs/data/3w.yaml", raw_cfg_path
            )
            _configure_classification_run(
                _cfg,
                max_epochs=args.max_epochs,
                batch_size=64,
                device=args.device,
            )
            _mkw: dict[str, ModelKwarg] = {
                "task": "classification",
                "n_vars": 27,
                "n_classes": _required_config_int(_cfg, "data.n_classes"),
                "window_size": 720,
            }
            _apply_configured_model_kwargs(_mkw, _cfg)
            _start = time.time()
            _runner = ExperimentRunner(
                model_class=raw_cls,
                dataset=_raw_ds,
                cv_strategy=_inner_cv,
                cfg=_cfg,
                model_kwargs=_mkw,
            )
            _results = _runner.run_nested(
                train_pool=train_pool,
                test_indices=test_indices,
                use_mlflow=not args.no_mlflow,
            )
            _elapsed = time.time() - _start
            _out = results_dir / raw_name / "3w.json"
            _out.parent.mkdir(parents=True, exist_ok=True)
            _ = _out.write_text(
                json.dumps(_make_serializable(_results), indent=2, allow_nan=False)
            )
            logger.info("  Results saved: %s", _out)
            _ms = metric_text(_results)
            if "N/A (" in _ms:
                logger.warning("  %s has unavailable test metrics: %s", raw_name, _ms)
            summary[raw_name] = _successful_summary(_results, _elapsed)
            logger.info("✓ %s: %s (%.1fs)", raw_name, _ms, _elapsed)
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )
        except Exception as e:
            logger.error("✗ %s failed: %s", raw_name, e)
            traceback.print_exc()
            summary[raw_name] = {"status": "error", "error": str(e)}
            _ = summary_path.write_text(
                json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
            )

    # ── TiRex Classification (embedding + RF) ──
    # TiRex uses raw windows, not feature-extracted — loads its own dataset.
    # Uses the SAME holdout split (train_pool/test_indices) as trained models
    # to ensure comparable evaluation on identical test samples.
    # Inner CV within train_pool, then retrain RF on full train_pool, test on held-out.
    # Skip if --models filter is active and tirex is not in the list.
    run_tirex = (args.models is None) or ("tirex" in args.models)
    if run_tirex:
        logger.info("─" * 60)
        logger.info("TIREX CLASSIFICATION (nested: inner CV + held-out test)")
        logger.info("─" * 60)
        try:
            from offshore_dl.models.tirex_classifier import (
                TiRexClassifier,
                is_available,
            )

            if is_available():
                from offshore_dl.data.datasets import ThreeWDataset

                raw_dataset = ThreeWDataset(
                    "configs/data/3w.yaml", cache_in_memory=False
                )
                logger.info(
                    "  Raw 3W loaded: %d samples (cache_in_memory=False)",
                    len(raw_dataset),
                )

                # Extract ALL embeddings once using a single TiRex instance
                n = len(raw_dataset)
                clf = TiRexClassifier(
                    n_vars=27,
                    n_classes=10,
                    device=args.device,
                    batch_size=32,
                )
                all_indices = np.arange(n, dtype=np.int64)
                raw_embeddings, raw_labels = clf.extract_all_embeddings(
                    raw_dataset, all_indices
                )
                all_embeddings = np.asarray(raw_embeddings, dtype=np.float32)
                all_labels = canonical_class_label_array(raw_labels, "targets")
                logger.info("  Embeddings extracted: %s", all_embeddings.shape)

                # Free GPU memory — TiRex model no longer needed
                del clf
                import gc

                _ = gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                _, tirex_groups = _three_w_identity_arrays(raw_dataset)

                # ── Use same holdout split as trained models ──
                # The holdout was computed on the feature dataset with the same
                # labels and groups. Since both datasets have identical sample
                # ordering (same underlying 3W instances), indices are directly
                # reusable.
                tirex_train_pool = train_pool
                tirex_test_indices = test_indices
                tirex_test_groups = tirex_groups[tirex_test_indices]

                # Inner CV within train_pool
                pool_labels_tirex = all_labels[tirex_train_pool]
                pool_groups_tirex = tirex_groups[tirex_train_pool]
                tirex_inner_cv = StratifiedGroupKFoldSKLearn(
                    n_folds=5,
                    labels=pool_labels_tirex,
                    groups=pool_groups_tirex,
                    seed=42,
                )
                tirex_inner_splits = tirex_inner_cv.get_splits(
                    len(tirex_train_pool)
                )

                tirex_start = time.time()
                tirex_cv_fold_results: list[
                    dict[str, MetricContainerInput]
                ] = []
                class_labels = CLASS_LABELS

                rf_kwargs: RandomForestKwargs = {
                    "n_estimators": 500,
                    "max_depth": None,
                    "min_samples_split": 2,
                    "min_samples_leaf": 1,
                    "max_features": "sqrt",
                    "class_weight": "balanced",
                    "n_jobs": -1,
                    "random_state": 42,
                }

                # ── Inner CV folds (for variance estimates) ──
                for fold_idx, (local_train, local_val) in enumerate(tirex_inner_splits):
                    global_train = tirex_train_pool[local_train]
                    global_val = tirex_train_pool[local_val]
                    logger.info(
                        "  TiRex inner fold %d/%d (train=%d, val=%d)",
                        fold_idx + 1,
                        len(tirex_inner_splits),
                        len(global_train),
                        len(global_val),
                    )

                    fold_evaluation = fit_evaluate_random_forest_classification(
                        rf_kwargs,
                        all_embeddings[global_train],
                        all_labels[global_train],
                        all_embeddings[global_val],
                        ClassificationObservations(
                            targets=all_labels[global_val],
                            instance_ids=tirex_groups[global_val],
                            class_labels=CLASS_LABELS,
                        ),
                    )
                    fold_metrics = fold_evaluation.metrics

                    tirex_cv_fold_results.append(
                        {
                            "fold_idx": fold_idx,
                            "metrics": fold_metrics,
                        }
                    )
                    logger.info(
                        "    inner: %s",
                        format_direct_metrics(
                            fold_metrics,
                            ("accuracy", "f1_macro", "auc_pr"),
                            precision=4,
                        ),
                    )

                # ── Retrain RF on full train_pool ──
                logger.info(
                    "  Retraining RF on full train pool (%d samples)",
                    len(tirex_train_pool),
                )
                X_train_full = all_embeddings[tirex_train_pool]
                y_train_full = all_labels[tirex_train_pool]

                # ── Evaluate on held-out test ──
                X_test = all_embeddings[tirex_test_indices]
                y_test = all_labels[tirex_test_indices]
                test_evaluation = fit_evaluate_random_forest_classification(
                    rf_kwargs,
                    X_train_full,
                    y_train_full,
                    X_test,
                    ClassificationObservations(
                        targets=y_test,
                        instance_ids=tirex_test_groups,
                        class_labels=class_labels,
                    ),
                )
                test_metrics = test_evaluation.metrics

                tirex_cv_agg = aggregate_scalar_fold_metrics(
                    tirex_cv_fold_results
                )

                tirex_elapsed = time.time() - tirex_start

                tirex_results: dict[str, MetricContainerInput] = {
                    "test_metrics": test_metrics,
                    "test_instance_ids": tirex_test_groups.tolist(),
                    "cv_aggregate": tirex_cv_agg,
                    "cv_fold_results": tirex_cv_fold_results,
                    "n_train": len(tirex_train_pool),
                    "n_test": len(tirex_test_indices),
                    "n_cv_folds": len(tirex_inner_splits),
                    "embedding_dim": all_embeddings.shape[1],
                    "n_estimators": 500,
                }

                out_path = results_dir / "tirex" / "3w.json"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                _ = out_path.write_text(
                    json.dumps(
                        _make_serializable(tirex_results), indent=2, allow_nan=False
                    )
                )

                metric_str = metric_text(tirex_results)
                if "N/A (" in metric_str:
                    logger.warning("  tirex has unavailable test metrics: %s", metric_str)
                logger.info("✓ tirex TEST: %s (%.1fs)", metric_str, tirex_elapsed)
                summary["tirex"] = _successful_summary(
                    tirex_results, tirex_elapsed
                )
            else:
                logger.warning("TiRex not available — skipping classification")
                summary["tirex"] = {"status": "skipped", "error": "TiRex not installed"}
        except Exception as e:
            logger.error("✗ tirex failed: %s", e)
            traceback.print_exc()
            summary["tirex"] = {"status": "error", "error": str(e)}

        # Re-save summary with TiRex
        _ = summary_path.write_text(
            json.dumps(_make_serializable(summary), indent=2, allow_nan=False)
        )
        logger.info("Updated summary saved: %s", summary_path)


if __name__ == "__main__":
    main()
