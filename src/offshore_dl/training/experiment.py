"""Experiment orchestration: CV folds × Trainer × MLflow × Optuna.

``ExperimentRunner.run()`` is the single entry point downstream model
slices call. Wires model + dataset + CV + metrics + Trainer + MLflow.
"""

from __future__ import annotations

import logging
import numbers
import os
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeVar,
    final,
)

import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset, Subset
from typing_extensions import override

from offshore_dl.data.classification_transforms import (
    FittedClassificationWindowTransform,
    fit_classification_window_transform,
    normalize_classification_profile,
)
from offshore_dl.data.feature_schema import (
    FeatureSchema,
    FeatureSchemaContractError,
    append_feature_schema_channels,
)
from offshore_dl.data.forecasting_transforms import (
    FittedForecastingWindowTransform,
    fit_forecasting_window_transform,
    normalize_window_profile,
)
from offshore_dl.evaluation._classification_score_math import (
    macro_average_precision_statistics,
)
from offshore_dl.evaluation.aggregation import (
    CvAggregate,
    aggregate_scalar_fold_metrics,
)
from offshore_dl.evaluation.classification_evaluation import (
    batch_instance_id_values,
    instance_id_array,
)
from offshore_dl.evaluation.classification_scores import (
    AucPrInputError,
    ClassificationScoreArtifact,
    ClassificationScoreKind,
    validated_score_matrix,
)
from offshore_dl.evaluation.event_detection import (
    EventDetectionInputError,
    canonical_class_label_array,
    require_canonical_instance_id_values,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    MetricPayload,
    metric_payload,
)
from offshore_dl.evaluation.three_w_prediction_builder import (
    sorted_fold_prediction,
    sorted_heldout_prediction_with_targets,
    validated_probability_rows,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    ProbabilityRows,
    ThreeWPredictionMaterial,
    ThreeWPredictionMetadata,
)
from offshore_dl.models.base import BaseModel, FixedFitBatch, model_summary
from offshore_dl.models.zero_shot_forecasting import RawTargetSubset, RawZeroShotModel
from offshore_dl.training.numeric_health import NumericBoundary, NumericHealthError
from offshore_dl.training.stage1_rng_state import capture_rng_state, restore_rng_state
from offshore_dl.training.trainer import (
    CostResults,
    FixedEpochHistory,
    FixedFitDataLoader,
    ObservedTargetValues,
    Trainer,
    TrainingHistory,
    observed_target_values,
    zero_cost_results,
)
from offshore_dl.utils.serialization import make_serializable_mapping

_NormalizationTarget_co = TypeVar("_NormalizationTarget_co", covariant=True)
_NormalizationMetadata_co = TypeVar("_NormalizationMetadata_co", covariant=True)


class NormalizationSamples(Protocol[_NormalizationTarget_co, _NormalizationMetadata_co]):
    def __getitem__(
        self, index: int, /
    ) -> tuple[torch.Tensor, _NormalizationTarget_co, _NormalizationMetadata_co]: ...

if TYPE_CHECKING:
    from offshore_dl.evaluation.three_w_split_authority import ThreeWProducerPlan

logger = logging.getLogger(__name__)

ZERO_SHOT_ANOMALY_EXPERIMENT_RUNNER_ERROR = (
    "Zero-shot anomaly evaluation via ExperimentRunner is unsupported; "
    "use a raw-scale zero-shot sweep path"
)


@final
class ExperimentTaskError(ValueError):
    __slots__ = ()


ModelKwargScalar: TypeAlias = str | int | float | bool | None
ModelKwarg: TypeAlias = (
    JsonValue
    | tuple[ModelKwargScalar, ...]
    | torch.Tensor
)
FeatureTransform: TypeAlias = (
    FittedClassificationWindowTransform | FittedForecastingWindowTransform
)
FeatureTransformMetadata: TypeAlias = JsonObject
ThreeWPredictionFoldValue: TypeAlias = (
    JsonValue
    | Sequence[JsonValue]
    | Sequence[Sequence[JsonValue]]
    | NDArray[np.generic]
    | ClassificationScoreArtifact
)
ThreeWPredictionFoldInput: TypeAlias = Mapping[str, ThreeWPredictionFoldValue]


class RunFoldHistory(TypedDict):
    epochs_run: int
    best_epoch: int | None
    stopped_early: bool
    final_train_loss: float | None
    final_val_loss: float | None


class PredictionGovernance(TypedDict):
    negative_before_policy_count: int


class RunFoldResult(TypedDict):
    fold_idx: int
    metrics: MetricPayload
    sample_indices: NDArray[np.generic]
    instance_ids: NDArray[np.str_] | NDArray[np.int64] | None
    predictions: NDArray[np.generic]
    targets: NDArray[np.generic]
    history: RunFoldHistory
    cost: CostResults
    mase_seasonal_period: int
    target_normalization_metadata: dict[str, str | bool | None] | None
    preprocessing_metadata: FeatureTransformMetadata | None
    model_shape_metadata: dict[str, ModelKwarg] | None
    validation_indices: NotRequired[NDArray[np.generic]]
    validation_targets: NotRequired[NDArray[np.generic]]
    validation_probabilities: NotRequired[NDArray[np.float64] | None]
    validation_probability_columns: NotRequired[NDArray[np.int64]]
    validation_score_matrix: NotRequired[ClassificationScoreArtifact | None]
    observed_target_mask: NotRequired[NDArray[np.bool_]]
    target_observation_count: NotRequired[int]
    target_exclusion_count: NotRequired[int]
    forecasting_metric_evidence: NotRequired[MetricPayload]
    prediction_governance: NotRequired[PredictionGovernance]


class FinalFitMetadata(TypedDict):
    final_fit_metadata_version: int
    fit_mode: str
    train_pool_size: int
    epoch_budget: int | None
    epoch_reducer: str | None
    state_selection: str | None
    scheduler_identity: str | None
    scheduler_policy: str | None
    validation_used: bool
    epochs_run: int
    final_train_loss: float | None


# The resume seam retains the complete prediction-bearing fold, not only metrics.
FoldResult: TypeAlias = RunFoldResult


@dataclass(frozen=True)
class FinalFitState:
    """Trusted checkpoint payload captured after fitting, before held-out iteration."""

    model_state_dict: Mapping[str, torch.Tensor]
    retrain_history: FixedEpochHistory | None
    retrain_metadata: FinalFitMetadata
    retrain_feature_transform: FeatureTransform | None
    mean: torch.Tensor | None
    std: torch.Tensor | None
    input_imputer_state: dict[str, object]
    class_weights: torch.Tensor | None
    rng_state: bytes


class MetricFold(TypedDict):
    metrics: MetricPayload


class RunResult(TypedDict):
    fold_results: list[RunFoldResult]
    aggregate: CvAggregate
    cost: dict[str, float]
    experiment_name: str
    n_folds: int
    runtime_adjustments: JsonObject
    mase_seasonal_period: int
    split_protocol: NotRequired[str]
    split_metadata: NotRequired[JsonObject]


class NestedRunResult(TypedDict):
    test_metrics: MetricPayload
    test_indices: NDArray[np.int64]
    test_instance_ids: NDArray[np.str_] | NDArray[np.int64] | None
    test_predictions: NDArray[np.generic]
    test_probabilities: NDArray[np.float64] | None
    test_probability_columns: NDArray[np.int64] | None
    test_targets: NDArray[np.generic]
    cv_aggregate: CvAggregate
    cv_fold_results: list[RunFoldResult]
    retrain_history: FinalFitMetadata
    n_train: int
    n_test: int
    n_cv_folds: int
    mase_seasonal_period: int
    experiment_name: str
    runtime_adjustments: JsonObject
    target_normalization_metadata: dict[str, str | bool | None] | None
    preprocessing_metadata: FeatureTransformMetadata | None
    model_shape_metadata: dict[str, ModelKwarg] | None
    status: NotRequired[str]
    prediction_material: NotRequired[ThreeWPredictionMaterial]
    forecasting_metric_evidence: NotRequired[MetricPayload]
    prediction_governance: NotRequired[PredictionGovernance]


class NormalizedSubset(Dataset):
    """Subset with per-feature z-score normalization.

    Computes mean/std from training indices, then normalizes both
    train and val subsets with the same statistics.  Optionally applies
    training-time augmentation (jitter + magnitude scaling).

    Forecasting targets remain on their raw physical scale.
    """

    def __init__(
        self,
        dataset,
        indices: list[int],
        mean: torch.Tensor,
        std: torch.Tensor,
        augment: bool = False,
        feature_transform: Any | None = None,
    ) -> None:
        self.dataset = dataset
        self.indices = indices
        self.mean = mean
        self.std = std
        self.augment = augment
        self.feature_transform = feature_transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        features, target, metadata = self.dataset[self.indices[idx]]
        if self.feature_transform is not None:
            if isinstance(
                self.feature_transform, FittedForecastingWindowTransform
            ):
                features = self.feature_transform.transform_tensor(features, metadata)
            else:
                features = self.feature_transform.transform_tensor(features)
            if (
                isinstance(self.feature_transform, FittedForecastingWindowTransform)
                and self.feature_transform.target_transform is not None
            ):
                target = self.feature_transform.target_transform.forward_tensor(target)
        # z-score normalize features: (x - mean) / std
        # For near-constant features (std was ~0), mean and std are set to
        # 0 and 1 respectively, so the raw value passes through unchanged.
        features = (features - self.mean) / self.std

        # For anomaly task, target is the same window as input —
        # normalize with the same per-sensor stats so the reconstruction
        # error is scale-invariant.
        if (
            isinstance(target, torch.Tensor)
            and target.shape == features.shape
        ):
            target = (target - self.mean) / self.std

        if self.augment:
            features = self._apply_augmentation(features)

        return features, target, metadata

    @staticmethod
    def _apply_augmentation(x: torch.Tensor) -> torch.Tensor:
        """Apply stochastic augmentations to a single sample.

        Three augmentations, each applied with 50% probability:
        - Gaussian jitter: ``x += N(0, 0.05)``
        - Magnitude scaling: ``x *= uniform(0.8, 1.2)``
        - Channel dropout: zero out 1-2 random channels entirely

        Args:
            x: Feature tensor ``(window, n_vars)``.

        Returns:
            Augmented tensor (same shape).
        """
        if torch.rand(1).item() < 0.5:
            x = x + torch.randn_like(x) * 0.05

        if torch.rand(1).item() < 0.5:
            n_vars = x.shape[1]
            scale = 0.8 + 0.4 * torch.rand(1, n_vars)
            x = x * scale

        if torch.rand(1).item() < 0.3:
            n_vars = x.shape[1]
            n_drop = min(2, max(1, int(torch.randint(1, 3, (1,)).item())))
            drop_idx = torch.randperm(n_vars)[:n_drop]
            x[:, drop_idx] = 0.0

        return x


    @staticmethod
    def compute_stats(
        dataset: NormalizationSamples[_NormalizationTarget_co, _NormalizationMetadata_co],
        indices: list[int],
        max_samples: int = 10000,
        feature_transform: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute normalization statistics from a subset of training samples.

        For raw windows ``(W, n_vars)`` where W is large (e.g. 720): computes
        per-sensor mean/std collapsed across both samples and timesteps →
        returns shape ``(n_vars,)``.

        For feature matrices ``(F, n_vars)`` where F is small (e.g. 14):
        computes per-feature-per-sensor mean/std collapsed across samples
        only → returns shape ``(F, n_vars)``.  This prevents averaging
        different-scale features (mean, std, energy, …) together.

        The threshold ``F ≤ 30`` distinguishes feature matrices from raw
        windows.
        """
        rng = np.random.RandomState(42)
        if len(indices) > max_samples:
            sample_idx = rng.choice(len(indices), max_samples, replace=False)
        else:
            sample_idx = np.arange(len(indices))

        all_features = []
        for i in sample_idx:
            feat, _, metadata = dataset[indices[i]]
            if feature_transform is not None:
                if isinstance(feature_transform, FittedForecastingWindowTransform):
                    transform_metadata = None
                    if isinstance(metadata, Mapping):
                        well_name = metadata.get("well_name")
                        if isinstance(well_name, str):
                            transform_metadata = {"well_name": well_name}
                    feat = feature_transform.transform_tensor(
                        feat, transform_metadata
                    )
                else:
                    feat = feature_transform.transform_tensor(feat)
            all_features.append(feat)

        stacked = torch.stack(all_features)  # [N, window, n_vars]
        _, seq_len, _ = stacked.shape

        if seq_len <= 30:
            # Feature matrix: normalize per (feature_row, sensor) across samples
            mean = stacked.mean(dim=0)  # [seq_len, n_vars]
            std = stacked.std(dim=0)  # [seq_len, n_vars]
        else:
            # Raw window: normalize per sensor across samples + timesteps
            mean = stacked.mean(dim=(0, 1))  # [n_vars]
            std = stacked.std(dim=(0, 1))  # [n_vars]

        # For near-constant features (std ≈ 0), disable normalization by
        # setting mean=0, std=1 so raw values pass through unchanged.
        # This prevents dividing sparse non-zero values by tiny std.
        near_constant = std < 1e-3
        mean[near_constant] = 0.0
        std[near_constant] = 1.0
        return mean, std


class PredictionItemDataset(Protocol):
    def prediction_item(
        self,
        index: int,
    ) -> tuple[torch.Tensor, ThreeWPredictionMetadata]: ...


class PredictionFeatureTransform(Protocol):
    def transform_tensor(self, features: torch.Tensor) -> torch.Tensor: ...


@final
class PredictionNormalizedSubset(
    Dataset[tuple[torch.Tensor, ThreeWPredictionMetadata]]
):
    def __init__(
        self,
        dataset: PredictionItemDataset,
        indices: list[int],
        mean: torch.Tensor,
        std: torch.Tensor,
        feature_transform: PredictionFeatureTransform | None = None,
    ) -> None:
        self.dataset = dataset
        self.indices = indices
        self.mean = mean
        self.std = std
        self.feature_transform = feature_transform

    def __len__(self) -> int:
        return len(self.indices)

    @override
    def __getitem__(
        self,
        offset: int,
    ) -> tuple[torch.Tensor, ThreeWPredictionMetadata]:
        features, metadata = self.dataset.prediction_item(self.indices[offset])
        if self.feature_transform is not None:
            features = self.feature_transform.transform_tensor(features)
        return (features - self.mean) / self.std, metadata


def _setup_mlflow(cfg: DictConfig) -> bool:
    """Configure MLflow tracking. Returns True if available."""
    try:
        import mlflow

        # Prefer MLFLOW_TRACKING_URI env var (set by Docker Compose)
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not tracking_uri:
            tracking_uri = (
                cfg.mlflow.tracking_uri if hasattr(cfg, "mlflow") else "mlruns"
            )
        mlflow.set_tracking_uri(tracking_uri)
        logger.info("MLflow tracking URI: %s", tracking_uri)
        return True
    except ImportError:
        logger.warning("mlflow not installed — runs will not be tracked")
        return False


class ExperimentRunner:
    """Orchestrates model training across CV folds with tracking.

    Usage::

        runner = ExperimentRunner(
            model_class=LSTMModel,
            dataset=my_dataset,
            cv_strategy=my_cv,
            cfg=cfg,
        )
        results = runner.run()

    Args:
        model_class: BaseModel subclass (not instance).
        dataset: Dataset instance.
        cv_strategy: BaseCVStrategy instance.
        cfg: Merged OmegaConf config.
        model_kwargs: Extra kwargs passed to model_class constructor.
    """

    def __init__(
        self,
        model_class: type,
        dataset: Any,
        cv_strategy: Any,
        cfg: DictConfig,
        model_kwargs: Mapping[str, ModelKwarg] | None = None,
        runtime_adjustments: JsonObject | None = None,
        forecasting_preprocessing_profile: str | None = None,
        classification_preprocessing_profile: str | None = None,
    ) -> None:
        self.model_class = model_class
        self.dataset = dataset
        self.cv_strategy = cv_strategy
        self.cfg = cfg
        self.model_kwargs: dict[str, ModelKwarg] = dict(model_kwargs or {})
        feature_schema = getattr(dataset, "feature_schema", None)
        self.feature_schema = (
            feature_schema if isinstance(feature_schema, FeatureSchema) else None
        )
        if self.feature_schema is not None:
            self.model_kwargs["n_vars"] = len(
                self.feature_schema.ordered_feature_names
            )
        self.runtime_adjustments: JsonObject = dict(runtime_adjustments or {})
        self.mase_seasonal_period = self._resolve_mase_seasonal_period()
        normalized_profile = (
            normalize_window_profile(forecasting_preprocessing_profile)
            if forecasting_preprocessing_profile
            else None
        )
        self.forecasting_preprocessing_profile = (
            None if normalized_profile == "A0_current_baseline" else normalized_profile
        )
        normalized_classification_profile = (
            normalize_classification_profile(classification_preprocessing_profile)
            if classification_preprocessing_profile
            else None
        )
        self.classification_preprocessing_profile = (
            None
            if normalized_classification_profile == "A0_current_baseline"
            else normalized_classification_profile
        )
        if self.forecasting_preprocessing_profile:
            current = self.runtime_adjustments.get("forecasting_preprocessing")
            if not isinstance(current, dict):
                current = {}
            current["preprocessing_profile"] = self.forecasting_preprocessing_profile
            current["transform_fit_scope"] = "train_only"
            self.runtime_adjustments["forecasting_preprocessing"] = current
        if self.classification_preprocessing_profile:
            current = self.runtime_adjustments.get("classification_preprocessing")
            if not isinstance(current, dict):
                current = {}
            current["preprocessing_profile"] = (
                self.classification_preprocessing_profile
            )
            current["transform_fit_scope"] = "train_only"
            self.runtime_adjustments["classification_preprocessing"] = current

    def _resolve_mase_seasonal_period(self) -> int:
        period = OmegaConf.select(
            self.cfg,
            "data.forecasting.mase_seasonal_period",
            default=1,
        )
        period_int = int(period)
        if period_int < 1:
            msg = "data.forecasting.mase_seasonal_period must be >= 1"
            raise ValueError(msg)
        return period_int

    def _target_scale_metadata(
        self,
        task: str,
    ) -> dict[str, str | bool | None] | None:
        if task != "forecasting":
            return None
        if self.forecasting_preprocessing_profile == "A3_log_target":
            return {
                "policy": "log1p_nonnegative_training_target",
                "evaluation_policy": "raw_physical_target",
                "target_column": OmegaConf.select(self.cfg, "data.target_column"),
                "target_identity": OmegaConf.select(
                    self.cfg,
                    "data.preprocessing_contract.target.identity",
                ),
                "target_unit": OmegaConf.select(
                    self.cfg,
                    "data.preprocessing_contract.target.unit",
                ),
                "target_normalization_enabled": True,
                "inverse_transform": True,
                "val_loss_space": "log1p_nonnegative",
            }
        return {
            "policy": "raw_physical_target",
            "target_column": OmegaConf.select(self.cfg, "data.target_column"),
            "target_identity": OmegaConf.select(
                self.cfg,
                "data.preprocessing_contract.target.identity",
            ),
            "target_unit": OmegaConf.select(
                self.cfg,
                "data.preprocessing_contract.target.unit",
            ),
            "target_normalization_enabled": False,
            "inverse_transform": False,
        }

    @staticmethod
    def _is_mlflow_metric_value(value: Any) -> bool:
        """MLflow metrics must be finite, real, non-bool scalars."""
        if isinstance(value, (bool, np.bool_)):
            return False
        if not isinstance(value, numbers.Real):
            return False
        return bool(np.isfinite(value))

    @staticmethod
    def _log_mlflow_metric_or_param(mlflow: Any, key: str, value: Any) -> None:
        """Log numeric metrics separately from string/bool provenance params."""
        if ExperimentRunner._is_mlflow_metric_value(value):
            try:
                mlflow.log_metric(key[:250], float(value))
            except Exception as exc:  # pragma: no cover - defensive tracking path
                logger.debug("MLflow metric logging skipped for %s: %s", key, exc)
            return

        if isinstance(value, (str, bool, np.bool_)):
            try:
                mlflow.log_param(key[:250], str(value)[:250])
            except Exception as exc:  # pragma: no cover - defensive tracking path
                logger.debug("MLflow param logging skipped for %s: %s", key, exc)

    @staticmethod
    def _log_mlflow_values(mlflow: Any, prefix: str, values: dict) -> None:
        """Log a metric/provenance dictionary to MLflow with an optional prefix."""
        for key, value in values.items():
            full_key = f"{prefix}_{key}" if prefix else key
            ExperimentRunner._log_mlflow_metric_or_param(mlflow, full_key, value)

    @staticmethod
    def _zero_epoch_history() -> TrainingHistory:
        """History shape used when a zero-shot model intentionally skips fit."""
        return {
            "train_loss": [],
            "val_loss": [],
            "val_metrics": [],
            "epochs_run": 0,
            "best_epoch": None,
            "best_metric_name": "",
            "best_metric_mode": "min",
            "best_metric": None,
            "stopped_early": False,
            "cost": zero_cost_results(),
        }

    def _fit_feature_transform(
        self,
        indices: list[int],
        task: str,
        max_samples: int = 10000,
    ):
        """Fit an optional task-specific transform from train indices only."""
        if task == "forecasting" and self.forecasting_preprocessing_profile:
            return fit_forecasting_window_transform(
                self.dataset,
                indices,
                profile=self.forecasting_preprocessing_profile,
                max_samples=max_samples,
            )
        if task == "classification" and self.classification_preprocessing_profile:
            return fit_classification_window_transform(
                self.dataset,
                indices,
                profile=self.classification_preprocessing_profile,
                sensor_columns=self._classification_sensor_columns(),
                max_samples=max_samples,
            )
        return None

    def _classification_sensor_columns(self) -> list[str] | None:
        """Return configured 3W sensor columns for continuous/state policy."""
        if not hasattr(self.cfg, "data") or not hasattr(
            self.cfg.data, "sensor_columns"
        ):
            return None
        columns = OmegaConf.to_container(self.cfg.data.sensor_columns, resolve=True)
        if not isinstance(columns, list) or not all(
            isinstance(col, str) for col in columns
        ):
            return None
        return list(columns)

    def _model_kwargs_for_feature_transform(
        self,
        feature_transform: Any | None = None,
    ) -> dict[str, Any]:
        """Return model kwargs adjusted for shape-changing feature transforms."""
        kwargs = dict(self.model_kwargs)
        output_n_vars = getattr(feature_transform, "output_n_vars", None)
        if output_n_vars is not None and "n_vars" in kwargs:
            kwargs["n_vars"] = int(output_n_vars)
        branch_mode = getattr(feature_transform, "branch_mode", None)
        if branch_mode not in (None, "single"):
            kwargs["branch_mode"] = str(branch_mode)
        raw_n_vars = getattr(feature_transform, "raw_n_vars", None)
        if raw_n_vars is not None:
            kwargs["raw_n_vars"] = int(raw_n_vars)
        profile_n_vars = getattr(feature_transform, "profile_n_vars", None)
        if profile_n_vars is not None:
            kwargs["profile_n_vars"] = int(profile_n_vars)
        profile_name = getattr(feature_transform, "profile_name", None)
        if profile_name is not None:
            kwargs["profile_name"] = str(profile_name)
        if (
            isinstance(feature_transform, FittedForecastingWindowTransform)
            and feature_transform.profile == "A2_per_well_robust"
            and self.model_class.__module__ == "offshore_dl.models.patchtst"
            and self.model_class.__name__ == "PatchTSTModel"
        ):
            # Channel independence and per-channel scaling make constant one-hot
            # identity inert unless PatchTST mixes channels without scaling them.
            kwargs["channel_attention"] = True
            kwargs["scaling"] = False
        return kwargs

    def _raw_zero_shot_model_for_task(self, task: str) -> BaseModel | None:
        if task not in {"forecasting", "anomaly"}:
            return None
        if not getattr(self.model_class, "is_zero_shot", False):
            return None
        if task == "anomaly":
            raise RuntimeError(ZERO_SHOT_ANOMALY_EXPERIMENT_RUNNER_ERROR)
        return self.model_class(**self.model_kwargs)

    def _feature_stats(
        self,
        indices: list[int],
        feature_transform: Any | None = None,
        max_samples: int = 10000,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return feature normalization stats after optional preprocessing."""
        if feature_transform is not None and getattr(
            feature_transform, "handles_feature_scaling", False
        ):
            sample_features, _target, sample_metadata = self.dataset[indices[0]]
            if isinstance(feature_transform, FittedForecastingWindowTransform):
                sample_features = feature_transform.transform_tensor(
                    sample_features, sample_metadata
                )
            else:
                sample_features = feature_transform.transform_tensor(sample_features)
            if sample_features.ndim >= 2 and sample_features.shape[0] <= 30:
                mean = torch.zeros_like(sample_features)
                std = torch.ones_like(sample_features)
                return mean, std
            n_vars = sample_features.shape[-1]
            mean = torch.zeros(n_vars, dtype=sample_features.dtype)
            std = torch.ones(n_vars, dtype=sample_features.dtype)
            return mean, std
        return NormalizedSubset.compute_stats(
            self.dataset,
            indices,
            max_samples=max_samples,
            feature_transform=feature_transform,
        )

    def _model_shape_metadata(
        self,
        feature_transform: Any | None = None,
    ) -> dict[str, ModelKwarg]:
        """Return shape-sensitive model metadata for result JSONs."""
        if hasattr(self.dataset, "prediction_item"):
            sample_features, sample_metadata = self.dataset.prediction_item(0)
        else:
            sample_features, _target, sample_metadata = self.dataset[0]
        if feature_transform is not None:
            if isinstance(feature_transform, FittedForecastingWindowTransform):
                sample_features = feature_transform.transform_tensor(
                    sample_features, sample_metadata
                )
            else:
                sample_features = feature_transform.transform_tensor(sample_features)
        effective_kwargs = self._model_kwargs_for_feature_transform(feature_transform)
        metadata: dict[str, ModelKwarg] = {
            "n_vars": int(effective_kwargs.get("n_vars", sample_features.shape[-1])),
            "input_n_vars": int(
                getattr(feature_transform, "input_n_vars", sample_features.shape[-1])
            ),
            "output_n_vars": int(sample_features.shape[-1]),
            "window_size": int(
                effective_kwargs.get("window_size", sample_features.shape[0])
            ),
            "horizon": int(effective_kwargs.get("horizon", 0) or 0),
            "target_channel": effective_kwargs.get("target_channel"),
        }
        for key in (
            "raw_n_vars",
            "profile_n_vars",
            "profile_name",
            "branch_mode",
            "channel_attention",
            "scaling",
        ):
            value = effective_kwargs.get(key)
            if value is not None:
                metadata[key] = value
        return metadata

    @staticmethod
    def _classification_augmentation_enabled(task: str, mean: torch.Tensor) -> bool:
        """Enable augmentation only for raw classification windows.

        Feature-matrix datasets use 2-D normalization stats ``(features,
        channels)``; stochastic jitter/dropout would mutate engineered FK-MAD
        feature rows and become a hidden protocol change.
        """
        return task == "classification" and mean.dim() == 1

    def run(
        self,
        experiment_name: str | None = None,
        use_mlflow: bool = True,
        fold_callback: Callable[[int, list[RunFoldResult]], None] | None = None,
        *,
        completed_fold_results: Sequence[RunFoldResult] | None = None,
        fold_checkpoint: Callable[[int, list[RunFoldResult]], None] | None = None,
    ) -> RunResult:
        """Run the full experiment across CV folds.

        Args:
            experiment_name: MLflow experiment name override.
            use_mlflow: Enable/disable MLflow logging.
            fold_callback: Optional callback invoked after each completed fold
                with ``(fold_idx, cumulative_fold_results)``. HPO uses this to
                report intermediate values and prune weak trials.
            completed_fold_results: Saved contiguous prefix of completed folds.
                These folds are aggregated but never rerun or reported again.
            fold_checkpoint: Called with cumulative results after the callback
                accepts each new fold. Hook exceptions propagate to the caller.

        Returns:
            Dict with 'fold_results' (list of per-fold dicts),
            'aggregate' (mean±std metrics), and 'cost' (aggregated costs).
        """
        mlflow_available = False
        if use_mlflow:
            mlflow_available = _setup_mlflow(self.cfg)

        splits = self.cv_strategy.get_splits(len(self.dataset))
        if completed_fold_results is not None or fold_checkpoint is not None:
            planned_fold_count = getattr(
                self.cv_strategy, "n_folds",
                getattr(self.cv_strategy, "n_splits", len(splits)),
            )
            if planned_fold_count != len(splits):
                raise ValueError("Planned fold count does not match CV splits")
            if completed_fold_results is not None and len(completed_fold_results) > len(splits):
                raise ValueError("Completed fold count exceeds CV splits")

        if len(splits) == 0:
            logger.error(
                "CV strategy produced 0 splits — check fold/data compatibility"
            )
            return {
                "fold_results": [],
                "aggregate": self._aggregate_folds([]),
                "cost": {},
                "experiment_name": experiment_name or "unknown",
                "n_folds": 0,
                "mase_seasonal_period": self.mase_seasonal_period,
                "runtime_adjustments": self.runtime_adjustments,
            }

        task = self._configured_task("classification")
        aggregate_names = (
            ("mae", "rmse", "mase", "r2", "r2_prod")
            if task == "forecasting"
            else None
        )

        if experiment_name is None:
            prefix = (
                self.cfg.mlflow.experiment_prefix
                if hasattr(self.cfg, "mlflow")
                else "offshore-dl"
            )
            model_name = self.model_class.__name__
            ds_name = type(self.dataset).__name__
            experiment_name = f"{prefix}/{model_name}/{ds_name}"

        fold_results: list[RunFoldResult] = list(completed_fold_results or ())
        all_costs: list[CostResults] = [
            fold["cost"] for fold in fold_results if "cost" in fold
        ]
        next_fold = len(fold_results)

        parent_run = None
        mlflow = None
        if mlflow_available:
            import mlflow as _mlflow

            try:
                mlflow = _mlflow
                mlflow.set_experiment(experiment_name)
                parent_run = mlflow.start_run(run_name="experiment")
            except Exception as _mlflow_err:
                logger.warning(
                    "MLflow unavailable (%s) — proceeding without tracking", _mlflow_err
                )
                mlflow = None

        try:
            for fold_idx, (train_idx, val_idx) in enumerate(splits):
                if fold_idx < next_fold:
                    continue
                logger.info("═══ Fold %d/%d ═══", fold_idx + 1, len(splits))

                fold_result = self._run_fold(
                    fold_idx,
                    train_idx,
                    val_idx,
                    task,
                    mlflow=mlflow,
                    parent_run=parent_run,
                )
                fold_results.append(fold_result)
                if "cost" in fold_result:
                    all_costs.append(fold_result["cost"])
                if fold_callback is not None:
                    fold_callback(fold_idx, fold_results)
                if fold_checkpoint is not None:
                    fold_checkpoint(fold_idx, fold_results)

        finally:
            if parent_run and mlflow:
                agg = self._aggregate_folds(fold_results, aggregate_names)
                self._log_mlflow_values(mlflow, "", agg)
                mlflow.end_run()

        aggregate = self._aggregate_folds(fold_results, aggregate_names)

        return {
            "fold_results": fold_results,
            "aggregate": aggregate,
            "cost": self._aggregate_costs(all_costs),
            "experiment_name": experiment_name,
            "n_folds": len(splits),
            "mase_seasonal_period": self.mase_seasonal_period,
            "runtime_adjustments": self.runtime_adjustments,
        }

    def run_nested(
        self,
        train_pool: NDArray[np.int64],
        test_indices: NDArray[np.int64],
        experiment_name: str | None = None,
        use_mlflow: bool = False,
        prediction_plan: ThreeWProducerPlan | None = None,
        *,
        completed_final_fold_results: Sequence[FoldResult] | None = None,
        final_fold_checkpoint: Callable[[int, list[FoldResult], list[int]], None] | None = None,
        after_final_fit: Callable[[FinalFitState], None] | None = None,
        restore_final_fit: FinalFitState | None = None,
        after_prediction: Callable[[JsonObject], None] | None = None,
    ) -> NestedRunResult:
        """Nested evaluation: inner CV on training pool → retrain → test.

        Protocol:
          1. Run inner K-fold CV within ``train_pool`` (for variance
             estimates and model-selection diagnostics).
          2. Fit a fresh trainable model on every ``train_pool`` sample for
             the lower-median inner-fold best-epoch budget, without another
             validation or model-selection split. Zero-shot models skip fit.
          3. Evaluate the retrained model on the held-out ``test_indices``.

        The **test metrics** are the primary reported numbers. Inner CV
        metrics are retained for diagnostics (fold variance, convergence).

        Args:
            train_pool: Indices into the dataset for training + inner CV.
            test_indices: Held-out test indices (never used during training).
            experiment_name: Optional name for tracking.
            use_mlflow: Enable/disable MLflow logging.

        Returns:
            Dict with 'test_metrics', 'cv_aggregate' (inner CV mean±std),
            'cv_fold_results', 'retrain_history', and metadata.
        """
        task = self._configured_task("classification")

        mlflow = None
        if use_mlflow:
            mlflow_available = _setup_mlflow(self.cfg)
            if mlflow_available:
                import mlflow as _mlflow

                try:
                    mlflow = _mlflow
                    exp_name = experiment_name or f"offshore-dl-{task}-nested"
                    mlflow.set_experiment(exp_name)
                    logger.info("MLflow tracking enabled: experiment=%s", exp_name)
                except Exception as _mlflow_err:
                    logger.warning(
                        "MLflow unavailable (%s) — proceeding without tracking",
                        _mlflow_err,
                    )
                    mlflow = None

        # Remap global indices to local [0, len(train_pool)) for the CV
        # strategy, then map back to global for _run_fold.
        train_pool_list = [int(index) for index in train_pool.tolist()]
        test_index_list = [int(index) for index in test_indices.tolist()]
        pool_dataset = Subset(self.dataset, train_pool_list)

        if prediction_plan is not None:
            if tuple(train_pool_list) != prediction_plan.training_indices:
                raise ValueError("prediction plan training indices differ")
            if tuple(test_index_list) != prediction_plan.heldout_indices:
                raise ValueError("prediction plan heldout indices differ")
            inner_splits = [
                (
                    np.asarray(fold.training_indices, dtype=np.int64),
                    np.asarray(fold.validation_indices, dtype=np.int64),
                )
                for fold in prediction_plan.folds
            ]
        else:
            cv_strategy = self.cv_strategy
            if hasattr(cv_strategy, "subset"):
                cv_strategy = cv_strategy.subset(train_pool)
            inner_splits = cv_strategy.get_splits(len(pool_dataset))
        logger.info(
            "═══ Nested CV: %d inner folds on %d training samples, "
            "%d held-out test samples ═══",
            len(inner_splits),
            len(train_pool),
            len(test_indices),
        )

        cv_fold_results = list(completed_final_fold_results or ())
        if len(cv_fold_results) > len(inner_splits) or any(
            fold["fold_idx"] != index for index, fold in enumerate(cv_fold_results)
        ):
            raise ValueError("completed final folds must be a contiguous prefix")
        if restore_final_fit is not None and len(cv_fold_results) != len(inner_splits):
            raise ValueError("restored final fit requires every completed final fold")
        best_epochs: list[int | float | None] = [
            fold["history"]["best_epoch"] for fold in cv_fold_results
        ]
        parent_run_ctx = None
        parent_run = None

        if mlflow is not None:
            parent_run_ctx = mlflow.start_run(run_name=f"{task}-nested")
            parent_run_ctx.__enter__()
            parent_run = mlflow.active_run()
            mlflow.log_params(
                {
                    f"model_{k}": v
                    for k, v in self.model_kwargs.items()
                    if isinstance(v, (str, int, float, bool))
                }
            )
            mlflow.log_param("n_train", len(train_pool))
            mlflow.log_param("n_test", len(test_indices))
            mlflow.log_param("n_cv_folds", len(inner_splits))

        for fold_idx, (local_train, local_val) in enumerate(inner_splits):
            if fold_idx < len(cv_fold_results):
                continue
            logger.info("── Inner fold %d/%d ──", fold_idx + 1, len(inner_splits))
            if prediction_plan is not None:
                global_train = local_train
                global_val = local_val
            else:
                global_train = train_pool[local_train]
                global_val = train_pool[local_val]
            fold_result = self._run_fold(
                fold_idx,
                global_train,
                global_val,
                task,
                mlflow=mlflow,
                parent_run=parent_run,
                retain_prediction_evidence=prediction_plan is not None,
            )
            cv_fold_results.append(fold_result)
            best_epochs.append(fold_result["history"]["best_epoch"])
            if final_fold_checkpoint is not None:
                final_fold_checkpoint(
                    fold_idx, list(cv_fold_results),
                    [int(epoch) for epoch in best_epochs if epoch is not None],
                )

        cv_aggregate = self._aggregate_folds(
            cv_fold_results,
            ("mae", "rmse", "mase", "r2", "r2_prod")
            if task == "forecasting"
            else None,
        )
        logger.info("Inner CV aggregate: %s", cv_aggregate)

        logger.info("═══ Final fit on full training pool (%d samples) ═══", len(train_pool))

        model: BaseModel | None = self._raw_zero_shot_model_for_task(task)
        is_zero_shot = model is not None
        device = getattr(self.cfg, "device", "cpu")
        trainer = Trainer(
            cfg=self.cfg,
            device=device,
            mase_seasonal_period=self.mase_seasonal_period,
        )
        target_normalization_metadata = self._target_scale_metadata(task)
        batch_size = (
            self.cfg.training.batch_size if hasattr(self.cfg, "training") else 32
        )
        fit_input_imputer = getattr(
            self.dataset,
            "fit_input_imputer_for_samples",
            None,
        )
        if callable(fit_input_imputer) and restore_final_fit is None:
            fit_input_imputer(train_pool_list)

        class_weights: torch.Tensor | None = None
        retrain_metadata: FinalFitMetadata
        if restore_final_fit is not None:
            state = restore_final_fit
            if any(not torch.isfinite(value).all() for value in state.model_state_dict.values()):
                raise ValueError("restored final state dict contains nonfinite tensors")
            retrain_feature_transform = deepcopy(state.retrain_feature_transform)
            mean, std = state.mean, state.std
            retrain_history = deepcopy(state.retrain_history)
            retrain_metadata = deepcopy(state.retrain_metadata)
            is_zero_shot = retrain_metadata["fit_mode"] == "zero_shot_no_fit"
            if retrain_metadata["train_pool_size"] != len(train_pool_list):
                raise ValueError("restored final fit training pool differs")
            for name, value in state.input_imputer_state.items():
                setattr(self.dataset, name, deepcopy(value))
            model = self._construct_model(
                self._model_kwargs_for_feature_transform(retrain_feature_transform)
            )
            class_weights = state.class_weights
            if class_weights is not None:
                model.set_class_weights(class_weights)
            _ = model.load_state_dict(state.model_state_dict, strict=True)
            _ = model.to(trainer.device)
        elif model is not None:
            retrain_feature_transform = None
            mean, std = None, None
            _ = model.to(trainer.device)
            retrain_history = None
            retrain_metadata = {
                "final_fit_metadata_version": 1,
                "fit_mode": "zero_shot_no_fit",
                "train_pool_size": len(train_pool_list),
                "epoch_budget": None,
                "epoch_reducer": None,
                "state_selection": None,
                "scheduler_identity": None,
                "scheduler_policy": None,
                "validation_used": False,
                "epochs_run": 0,
                "final_train_loss": None,
            }
        else:
            epoch_budget = Trainer.fixed_epoch_budget(best_epochs)
            scheduler_identity, scheduler_policy = (
                trainer.fixed_epoch_scheduler_metadata()
            )
            retrain_feature_transform = self._fit_feature_transform(
                train_pool_list,
                task,
                max_samples=len(train_pool_list),
            )
            mean, std = self._feature_stats(
                train_pool_list,
                retrain_feature_transform,
                max_samples=len(train_pool_list),
            )
            use_augment = self._classification_augmentation_enabled(task, mean)
            model = self._construct_model(
                self._model_kwargs_for_feature_transform(retrain_feature_transform)
            )
            train_subset = NormalizedSubset(
                self.dataset,
                train_pool_list,
                mean,
                std,
                augment=use_augment,
                feature_transform=retrain_feature_transform,
            )

            train_loader: FixedFitDataLoader = DataLoader[FixedFitBatch](
                train_subset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=True,
                drop_last=False,
            )

            if task == "classification":
                n_classes = self._configured_n_classes()
                class_weights = self._compute_class_weights(
                    self.dataset,
                    train_pool_list,
                    max_samples=len(train_pool_list),
                    n_classes=n_classes,
                )
                if class_weights is not None:
                    model.set_class_weights(class_weights)

            retrain_history = trainer.fit_fixed_epochs(
                model,
                train_loader,
                epoch_budget=epoch_budget,
            )
            retrain_metadata = {
                "final_fit_metadata_version": 1,
                "fit_mode": "full_pool_fixed_budget",
                "train_pool_size": len(train_pool_list),
                "epoch_budget": epoch_budget,
                "epoch_reducer": "lower_median_best_epoch_plus_one",
                "state_selection": "last_epoch",
                "scheduler_identity": scheduler_identity,
                "scheduler_policy": scheduler_policy,
                "validation_used": False,
                "epochs_run": retrain_history["epochs_run"],
                "final_train_loss": (
                    retrain_history["train_loss"][-1]
                    if retrain_history["train_loss"]
                    else None
                ),
            }

        if after_final_fit is not None and restore_final_fit is None:
            # ThreeWFeatureDataset keeps a fitted imputer; forecasting datasets
            # materialize its output in _arrays. Preserve either without refitting.
            imputer_attributes = ("_input_imputer", "imputation_metadata")
            if callable(fit_input_imputer) and not hasattr(self.dataset, "_input_imputer"):
                imputer_attributes += ("_arrays",)
            after_final_fit(FinalFitState(
                model_state_dict=deepcopy(model.state_dict()),
                retrain_history=deepcopy(retrain_history),
                retrain_metadata=deepcopy(retrain_metadata),
                retrain_feature_transform=deepcopy(retrain_feature_transform),
                mean=deepcopy(mean), std=deepcopy(std),
                input_imputer_state={
                    name: deepcopy(getattr(self.dataset, name))
                    for name in imputer_attributes if hasattr(self.dataset, name)
                },
                class_weights=deepcopy(class_weights),
                rng_state=capture_rng_state(),
            ))

        if mlflow is not None and retrain_history is not None:
            for epoch, train_loss in enumerate(retrain_history["train_loss"]):
                mlflow.log_metric("retrain_train_loss", train_loss, step=epoch)

        logger.info(
            "═══ Evaluating on held-out test set (%d samples) ═══", len(test_indices)
        )

        prediction_only = prediction_plan is not None and task == "classification"
        if is_zero_shot and task == "forecasting":
            subset_type = RawTargetSubset if isinstance(model, RawZeroShotModel) else Subset
            test_subset = subset_type(self.dataset, test_index_list)
        elif prediction_only:
            assert mean is not None and std is not None
            test_subset = PredictionNormalizedSubset(
                self.dataset,
                test_index_list,
                mean,
                std,
                feature_transform=retrain_feature_transform,
            )
        else:
            assert mean is not None and std is not None
            test_subset = NormalizedSubset(
                self.dataset,
                test_index_list,
                mean,
                std,
                feature_transform=retrain_feature_transform,
            )
        test_loader = DataLoader(
            test_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )

        eval_device = trainer.device
        final_eval_device = os.environ.get("OFFSHORE_DL_FINAL_EVAL_DEVICE")
        if final_eval_device:
            eval_device = torch.device(final_eval_device)
            logger.info("Final held-out evaluation device override: %s", eval_device)
            _ = model.to(eval_device)

        eval_progress_every = int(
            os.environ.get("OFFSHORE_DL_EVAL_PROGRESS_EVERY", "0") or 0
        )

        _ = model.eval()
        all_preds: list[torch.Tensor] = []
        all_targets: list[torch.Tensor] = []
        all_raw_forecasting_preds: list[torch.Tensor] = []
        all_raw_forecasting_targets: list[torch.Tensor] = []
        all_classification_scores: list[NDArray[np.float64]] = []
        classification_class_labels = self._classification_class_labels(task)
        all_instance_ids: list[str | None] = []
        all_groups: list[np.ndarray] = []
        all_orders: list[np.ndarray] = []
        target_transform = (
            retrain_feature_transform.target_transform
            if isinstance(
                retrain_feature_transform, FittedForecastingWindowTransform
            )
            else None
        )
        prediction_negative_count = 0
        evaluation_offset = 0
        # Construct model and loader objects first. The iterator itself consumes
        # Torch RNG even with shuffle=False, and must be created AFTER restore.
        if restore_final_fit is not None:
            restore_rng_state(restore_final_fit.rng_state)
        for batch_idx, batch in enumerate(test_loader, start=1):
            batch = tuple(
                t.to(eval_device) if isinstance(t, torch.Tensor) else t for t in batch
            )
            if prediction_only:
                features, metadata = batch
                targets = None
            else:
                features, targets, metadata = batch
            if model.fail_closed_numeric_health and not torch.isfinite(features).all():
                raise NumericHealthError(
                    NumericBoundary.NORMALIZED_INPUT,
                    "features",
                )
            if task == "classification":
                with torch.no_grad():
                    outputs = model.forward(features)
                if model.fail_closed_numeric_health and not torch.isfinite(
                    outputs
                ).all():
                    raise NumericHealthError(
                        NumericBoundary.HELDOUT_LOGITS,
                        "model_outputs",
                    )
                raw_score_values: NDArray[np.generic] = (
                    outputs.detach().cpu().numpy()
                )
                score_values = validated_score_matrix(
                    raw_score_values
                )
                if (
                    score_values.ndim != 2
                    or classification_class_labels is None
                    or score_values.shape[1] != len(classification_class_labels)
                ):
                    raise AucPrInputError(
                        "prediction_scores",
                        "score column count mismatch",
                    )
                all_classification_scores.append(score_values)
                prediction_values = np.asarray(
                    classification_class_labels,
                    dtype=np.int64,
                )[np.argmax(score_values, axis=1)]
                preds = torch.as_tensor(prediction_values, dtype=torch.int64)
            else:
                with torch.no_grad():
                    outputs = model.forward(features)
                preds = model._extract_predictions(outputs)
            if task == "forecasting":
                if not isinstance(targets, torch.Tensor):
                    raise TypeError("forecasting evaluation requires tensor targets")
                batch_size_actual = int(targets.shape[0])
                if target_transform is not None:
                    raw_targets = self._raw_forecasting_target_batch(
                        test_index_list[
                            evaluation_offset : evaluation_offset + batch_size_actual
                        ]
                    ).to(eval_device)
                    inverse = target_transform.inverse_tensor(preds)
                    preds = inverse.values
                    prediction_negative_count += (
                        inverse.negative_before_policy_count
                    )
                else:
                    raw_targets = targets
                evaluation_offset += batch_size_actual
                observed = observed_target_values(preds, raw_targets, metadata)
                all_raw_forecasting_preds.append(preds.cpu())
                all_raw_forecasting_targets.append(raw_targets.cpu())
                all_preds.append(observed.predictions.cpu())
                all_targets.append(observed.targets.cpu())
            else:
                all_preds.append(preds.cpu())
            if task == "classification":
                all_instance_ids.extend(
                    batch_instance_id_values(metadata, int(preds.shape[0]))
                )
            if task == "forecasting":
                group_ids = self._ids_for_observed_targets(
                    self._extract_group_ids(metadata),
                    observed,
                )
                if group_ids is not None:
                    all_groups.append(group_ids)
                order_ids = self._ids_for_observed_targets(
                    self._extract_order_ids(metadata),
                    observed,
                )
                if order_ids is not None:
                    all_orders.append(order_ids)
            if task != "forecasting" and isinstance(targets, torch.Tensor):
                all_targets.append(targets.cpu())
            elif task != "forecasting" and targets is not None:
                all_targets.append(torch.tensor(targets))
            if eval_progress_every and (
                batch_idx % eval_progress_every == 0 or batch_idx == len(test_loader)
            ):
                logger.info(
                    "Held-out evaluation progress: %d/%d batches",
                    batch_idx,
                    len(test_loader),
                )

        predictions = torch.cat(all_preds).numpy()
        classification_scores = (
            np.concatenate(all_classification_scores)
            if all_classification_scores
            else None
        )
        logger.info("Held-out prediction loop complete: %d samples", len(predictions))
        if prediction_only:
            targets = canonical_class_label_array(
                [self.dataset.target_item(index) for index in test_index_list],
                "targets",
            )
        else:
            targets = torch.cat(all_targets).numpy()
        raw_forecasting_predictions = (
            torch.cat(all_raw_forecasting_preds).numpy()
            if all_raw_forecasting_preds
            else None
        )
        raw_forecasting_targets = (
            torch.cat(all_raw_forecasting_targets).numpy()
            if all_raw_forecasting_targets
            else None
        )
        instance_ids = (
            instance_id_array(all_instance_ids)
            if task == "classification"
            else None
        )
        if prediction_plan is not None:
            expected_instance_values = require_canonical_instance_id_values(
                tuple(
                    prediction_plan.instance_ids_by_index[index]
                    for index in test_index_list
                )
            )
            observed_instance_ids = instance_ids
            if observed_instance_ids is None:
                raise EventDetectionInputError(
                    "instance_ids",
                    "missing_instance_ids",
                )
            observed_values = require_canonical_instance_id_values(
                observed_instance_ids
            )
            if observed_values != expected_instance_values:
                raise ValueError("heldout instance IDs differ from prediction plan")
            instance_ids = np.asarray(expected_instance_values, dtype=object)
        groups = (
            np.concatenate(all_groups)
            if all_groups and sum(len(x) for x in all_groups) == len(predictions)
            else None
        )
        orders = (
            np.concatenate(all_orders)
            if all_orders and sum(len(x) for x in all_orders) == len(predictions)
            else None
        )

        # Collect training targets for MASE denominator deterministically.
        y_train_for_mase = None
        y_train_groups_for_mase = None
        y_train_order_for_mase = None
        if task == "forecasting":
            try:
                logger.info(
                    "Collecting forecasting MASE context from %d training samples",
                    len(train_pool),
                )
                (
                    y_train_for_mase,
                    y_train_groups_for_mase,
                    y_train_order_for_mase,
                ) = self._collect_forecasting_mase_context(train_pool)
            except (IndexError, TypeError, AttributeError) as exc:
                logger.warning(
                    "Could not collect deterministic y_train for MASE denominator: %s; MASE will be marked unavailable if metadata is insufficient.",
                    exc,
                )
            else:
                logger.info("Forecasting MASE context collection complete")

        test_metrics: MetricPayload
        if task == "classification":
            if classification_scores is None or classification_class_labels is None:
                raise AucPrInputError(
                    "prediction_scores",
                    "classification scores unavailable",
                )
            target_values = canonical_class_label_array(targets, "targets")
            test_metrics = MetricRegistry.compute_classification(
                predictions,
                target_values,
                class_labels=classification_class_labels,
                instance_ids=instance_ids,
            )
            statistics = macro_average_precision_statistics(
                target_values,
                classification_class_labels,
                classification_scores,
                classification_class_labels,
            )
            test_metrics.update(
                {
                    "auc_pr": statistics.value,
                    "auc_pr_valid": statistics.value is not None,
                    "auc_pr_expected_class_count": statistics.expected_count,
                    "auc_pr_valid_class_count": statistics.valid_count,
                    "auc_pr_coverage": statistics.coverage,
                    "auc_pr_unavailable_reason": statistics.reason,
                }
            )
        elif task == "forecasting":
            if raw_forecasting_predictions is None or raw_forecasting_targets is None:
                raise ValueError("forecasting held-out population is unavailable")
            forecasting_context = self._forecasting_metric_context(test_index_list)
            test_metrics = MetricRegistry.compute_forecasting(
                raw_forecasting_predictions,
                raw_forecasting_targets,
                seasonal_period=self.mase_seasonal_period,
                y_train=y_train_for_mase,
                groups=groups,
                y_train_groups=y_train_groups_for_mase,
                order=orders,
                y_train_order=y_train_order_for_mase,
                observed_target_mask=forecasting_context["observed_target_mask"],
                production_state=forecasting_context["production_state"],
                forecast_point_identity=forecasting_context["forecast_point_identity"],
                production_state_policy=forecasting_context["production_state_policy"],
                production_state_source=forecasting_context["production_state_source"],
                split_fingerprint=forecasting_context["split_fingerprint"],
                data_fingerprint=forecasting_context["data_fingerprint"],
                raw_target_identity=forecasting_context["raw_target_identity"],
                raw_target_unit=forecasting_context["raw_target_unit"],
            )
        elif task == "anomaly":
            test_metrics = metric_payload(
                MetricRegistry.compute_anomaly(predictions, targets)
            )
        else:
            raise ExperimentTaskError(f"Unknown task: {task!r}")

        prediction_scores = (
            self._probability_artifact_from_logits(
                classification_scores,
                classification_class_labels,
                "heldout_probabilities",
            )
            if classification_scores is not None
            and classification_class_labels is not None
            else None
        )

        logger.info(
            "Test metrics: %s",
            {
                k: f"{v:.4f}" if isinstance(v, float) else v
                for k, v in test_metrics.items()
            },
        )

        if mlflow is not None:
            self._log_mlflow_values(mlflow, "cv", cv_aggregate)
            self._log_mlflow_values(mlflow, "test", test_metrics)
            logger.info("MLflow run logged successfully")
            if parent_run_ctx is not None:
                parent_run_ctx.__exit__(None, None, None)

        result: NestedRunResult = {
            "test_metrics": test_metrics,
            "test_indices": test_indices.copy(),
            "test_instance_ids": (
                instance_ids.copy() if instance_ids is not None else None
            ),
            "test_predictions": (
                raw_forecasting_predictions
                if raw_forecasting_predictions is not None
                else predictions
            ),
            "test_probabilities": (
                prediction_scores.values if prediction_scores is not None else None
            ),
            "test_probability_columns": (
                np.asarray(prediction_scores.column_labels, dtype=np.int64)
                if prediction_scores is not None
                else None
            ),
            "test_targets": (
                raw_forecasting_targets if raw_forecasting_targets is not None else targets
            ),
            "cv_aggregate": cv_aggregate,
            "cv_fold_results": cv_fold_results,
            "retrain_history": retrain_metadata,
            "n_train": len(train_pool),
            "n_test": len(test_indices),
            "n_cv_folds": len(inner_splits),
            "mase_seasonal_period": self.mase_seasonal_period,
            "experiment_name": experiment_name or "unknown",
            "runtime_adjustments": self.runtime_adjustments,
            "target_normalization_metadata": target_normalization_metadata,
            "preprocessing_metadata": (
                make_serializable_mapping(retrain_feature_transform.metadata())
                if retrain_feature_transform is not None
                else (
                    {"imputation_channels": list(self.dataset.imputation_metadata)}
                    if getattr(self.dataset, "imputation_metadata", None)
                    else None
                )
            ),
            "model_shape_metadata": self._model_shape_metadata(
                retrain_feature_transform
            ),
        }
        if task == "forecasting":
            if target_transform is not None:
                result["prediction_governance"] = {
                    "negative_before_policy_count": prediction_negative_count,
                }
            evidence = test_metrics.get("forecasting_metric_evidence")
            if isinstance(evidence, dict):
                result["forecasting_metric_evidence"] = evidence
        if after_prediction is not None:
            # Fold checkpoints retain their typed score artifacts separately.
            after_prediction(make_serializable_mapping({
                key: value for key, value in result.items() if key != "cv_fold_results"
            }))
        if prediction_plan is not None:
            result["prediction_material"] = self.three_w_prediction_material(
                prediction_plan,
                cv_fold_results,
                test_index_list,
                prediction_scores,
                targets,
            )
        return result

    def _run_fold(
        self,
        fold_idx: int,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        task: str,
        mlflow: Any = None,
        parent_run: Any = None,
        retain_prediction_evidence: bool = False,
    ) -> RunFoldResult:
        """Train and evaluate on a single fold."""
        train_indices = train_idx.tolist()
        val_indices = val_idx.tolist()

        overlap = set(train_indices) & set(val_indices)
        if overlap:
            raise ValueError(
                f"LeakageGuard: {len(overlap)} indices overlap between train and val"
            )

        fit_input_imputer = getattr(
            self.dataset,
            "fit_input_imputer_for_samples",
            None,
        )
        if callable(fit_input_imputer):
            fit_input_imputer(train_indices)

        model = self._raw_zero_shot_model_for_task(task)
        is_zero_shot = model is not None
        if is_zero_shot:
            feature_transform = None
            mean, std = None, None
            use_augment = False
        else:
            feature_transform = self._fit_feature_transform(train_indices, task)
            mean, std = self._feature_stats(train_indices, feature_transform)
            # Disable augmentation for feature-based datasets (short sequences)
            # — jitter on statistical features would corrupt the signal.
            use_augment = self._classification_augmentation_enabled(task, mean)

        target_normalization_metadata = self._target_scale_metadata(task)

        if not is_zero_shot:
            model = self._construct_model(
                self._model_kwargs_for_feature_transform(feature_transform)
            )

        if is_zero_shot and task == "forecasting":
            subset_type = RawTargetSubset if isinstance(model, RawZeroShotModel) else Subset
            train_subset = subset_type(self.dataset, train_indices)
            val_subset = subset_type(self.dataset, val_indices)
        else:
            train_subset = NormalizedSubset(
                self.dataset,
                train_indices,
                mean,
                std,
                augment=use_augment,
                feature_transform=feature_transform,
            )
            val_subset = NormalizedSubset(
                self.dataset,
                val_indices,
                mean,
                std,
                feature_transform=feature_transform,
            )

        batch_size = (
            self.cfg.training.batch_size if hasattr(self.cfg, "training") else 32
        )
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )

        if task == "classification":
            n_classes = self._configured_n_classes()
            class_weights = self._compute_class_weights(
                self.dataset,
                train_indices,
                n_classes=n_classes,
            )
            if class_weights is not None:
                model.set_class_weights(class_weights)
                logger.info(
                    "Applied class weights: %s",
                    [f"{w:.3f}" for w in class_weights.tolist()],
                )

        child_run = None
        if mlflow and parent_run:
            child_run = mlflow.start_run(
                run_name=f"fold_{fold_idx}",
                nested=True,
            )
            try:
                flat = OmegaConf.to_container(self.cfg, resolve=True)
                flat_params = _flatten_dict(flat)
                # MLflow has a param length limit — truncate keys
                for k, v in list(flat_params.items())[:100]:
                    try:
                        mlflow.log_param(k[:250], str(v)[:250])
                    except Exception:
                        pass
            except Exception:
                pass
            mlflow.log_param("fold_idx", fold_idx)
            summary = model_summary(model)
            for k, v in summary.items():
                mlflow.log_param(f"model_{k}", v)

        try:
            device = getattr(self.cfg, "device", "cpu")
            trainer = Trainer(
                cfg=self.cfg,
                device=device,
                mase_seasonal_period=self.mase_seasonal_period,
            )
            _ = model.to(trainer.device)
            if getattr(model, "is_zero_shot", False):
                history = self._zero_epoch_history()
            else:
                checkpoint_feature_schema = self.feature_schema
                if (
                    checkpoint_feature_schema is not None
                    and isinstance(
                        feature_transform, FittedForecastingWindowTransform
                    )
                    and feature_transform.profile == "A2_per_well_robust"
                    and feature_transform.append_well_identity
                ):
                    checkpoint_feature_schema = append_feature_schema_channels(
                        checkpoint_feature_schema,
                        appended_feature_names=tuple(
                            f"well_identity::{well}"
                            for well in feature_transform.well_order
                        ),
                        model_input_shape=(
                            *checkpoint_feature_schema.model_input_shape[:-1],
                            feature_transform.output_n_vars,
                        ),
                    )
                history = trainer.fit(
                    model,
                    train_loader,
                    val_loader,
                    max_epochs=self.cfg.training.max_epochs
                    if hasattr(self.cfg, "training")
                    else 5,
                    classification_class_labels=self._classification_class_labels(
                        task
                    ),
                    feature_schema_metadata=(
                        checkpoint_feature_schema.checkpoint_metadata()
                        if checkpoint_feature_schema is not None
                        else None
                    ),
                )

            if mlflow and child_run:
                for epoch, (tl, vl) in enumerate(
                    zip(history["train_loss"], history["val_loss"])
                ):
                    mlflow.log_metrics({"train_loss": tl, "val_loss": vl}, step=epoch)
                mlflow.log_metric("best_epoch", history.get("best_epoch", 0))
                mlflow.log_metric("epochs_run", history.get("epochs_run", 0))
                mlflow.log_metric(
                    "stopped_early", int(history.get("stopped_early", False))
                )

            _ = model.eval()
            all_preds: list[torch.Tensor] = []
            all_targets: list[torch.Tensor] = []
            all_classification_scores: list[NDArray[np.float64]] = []
            classification_class_labels = self._classification_class_labels(task)
            all_instance_ids: list[str | None] = []
            all_groups: list[np.ndarray] = []
            all_orders: list[np.ndarray] = []
            all_target_masks: list[torch.Tensor] = []
            all_raw_forecasting_preds: list[torch.Tensor] = []
            all_raw_forecasting_targets: list[torch.Tensor] = []
            explicit_target_mask: bool | None = None
            target_observation_count = 0
            target_exclusion_count = 0
            target_transform = (
                feature_transform.target_transform
                if isinstance(feature_transform, FittedForecastingWindowTransform)
                else None
            )
            prediction_negative_count = 0
            evaluation_offset = 0
            for batch in val_loader:
                batch = tuple(
                    t.to(trainer.device) if isinstance(t, torch.Tensor) else t
                    for t in batch
                )
                features, targets, metadata = batch
                if task == "classification":
                    with torch.no_grad():
                        outputs = model.forward(features)
                    raw_score_values: NDArray[np.generic] = (
                        outputs.detach().cpu().numpy()
                    )
                    score_values = validated_score_matrix(
                        raw_score_values
                    )
                    if (
                        score_values.ndim != 2
                        or classification_class_labels is None
                        or score_values.shape[1] != len(classification_class_labels)
                    ):
                        raise AucPrInputError(
                            "prediction_scores",
                            "score column count mismatch",
                        )
                    all_classification_scores.append(score_values)
                    prediction_values = np.asarray(
                        classification_class_labels,
                        dtype=np.int64,
                    )[np.argmax(score_values, axis=1)]
                    preds = torch.as_tensor(prediction_values, dtype=torch.int64)
                else:
                    with torch.no_grad():
                        outputs = model.forward(features)
                    preds = model._extract_predictions(outputs)
                if task == "classification":
                    all_preds.append(preds.cpu())
                    all_instance_ids.extend(
                        batch_instance_id_values(metadata, int(preds.shape[0]))
                    )
                    all_targets.append(targets.cpu())
                if task == "forecasting":
                    batch_size_actual = int(targets.shape[0])
                    if target_transform is not None:
                        raw_targets = self._raw_forecasting_target_batch(
                            val_indices[
                                evaluation_offset : evaluation_offset + batch_size_actual
                            ]
                        ).to(trainer.device)
                        inverse = target_transform.inverse_tensor(preds)
                        preds = inverse.values
                        prediction_negative_count += (
                            inverse.negative_before_policy_count
                        )
                    else:
                        raw_targets = targets
                    evaluation_offset += batch_size_actual
                    all_raw_forecasting_preds.append(preds.cpu())
                    all_raw_forecasting_targets.append(raw_targets.cpu())
                    observed = observed_target_values(preds, raw_targets, metadata)
                    if explicit_target_mask is None:
                        explicit_target_mask = observed.explicit_mask
                    elif explicit_target_mask != observed.explicit_mask:
                        raise FeatureSchemaContractError(
                            "state_mismatch",
                            "observed_target_mask",
                            "all evaluation batches must use the same mask contract",
                        )
                    all_preds.append(observed.predictions.cpu())
                    all_targets.append(observed.targets.cpu())
                    target_observation_count += observed.observed_count
                    target_exclusion_count += observed.excluded_count
                    if observed.explicit_mask:
                        all_target_masks.append(observed.mask.cpu())
                    group_ids = self._ids_for_observed_targets(
                        self._extract_group_ids(metadata),
                        observed,
                    )
                    if group_ids is not None:
                        all_groups.append(group_ids)
                    order_ids = self._ids_for_observed_targets(
                        self._extract_order_ids(metadata),
                        observed,
                    )
                    if order_ids is not None:
                        all_orders.append(order_ids)
                if task == "anomaly" and not isinstance(targets, torch.Tensor):
                    all_targets.append(torch.tensor(targets))
                elif task == "anomaly":
                    all_preds.append(preds.cpu())
                    all_targets.append(targets.cpu())

            predictions = torch.cat(all_preds).numpy()
            targets = torch.cat(all_targets).numpy()
            combined_target_mask = (
                torch.cat(all_target_masks).numpy()
                if explicit_target_mask
                else None
            )
            raw_forecasting_predictions = (
                torch.cat(all_raw_forecasting_preds).numpy()
                if all_raw_forecasting_preds
                else None
            )
            raw_forecasting_targets = (
                torch.cat(all_raw_forecasting_targets).numpy()
                if all_raw_forecasting_targets
                else None
            )
            classification_scores = (
                np.concatenate(all_classification_scores)
                if all_classification_scores
                else None
            )
            instance_ids = (
                instance_id_array(all_instance_ids)
                if task == "classification"
                else None
            )
            if task == "forecasting":
                expected_predictions = (
                    target_observation_count
                    if explicit_target_mask
                    else len(val_idx)
                )
                if len(predictions) != expected_predictions:
                    raise ValueError(
                        "forecasting validation predictions differ from split population"
                    )
            groups = (
                np.concatenate(all_groups)
                if all_groups and sum(len(x) for x in all_groups) == len(predictions)
                else None
            )
            orders = (
                np.concatenate(all_orders)
                if all_orders and sum(len(x) for x in all_orders) == len(predictions)
                else None
            )

            y_train_for_mase = None
            y_train_groups_for_mase = None
            y_train_order_for_mase = None
            if task == "forecasting":
                try:
                    (
                        y_train_for_mase,
                        y_train_groups_for_mase,
                        y_train_order_for_mase,
                    ) = self._collect_forecasting_mase_context(train_idx)
                except (IndexError, TypeError, AttributeError) as exc:
                    logger.warning(
                        "Could not collect deterministic y_train for MASE: %s; MASE will be marked unavailable if metadata is insufficient.",
                        exc,
                    )

            metrics: MetricPayload
            if task == "classification":
                if classification_scores is None or classification_class_labels is None:
                    raise AucPrInputError(
                        "prediction_scores",
                        "classification scores unavailable",
                    )
                target_values = canonical_class_label_array(targets, "targets")
                metrics = MetricRegistry.compute_classification(
                    predictions,
                    target_values,
                    class_labels=classification_class_labels,
                    instance_ids=instance_ids,
                )
                statistics = macro_average_precision_statistics(
                    target_values,
                    classification_class_labels,
                    classification_scores,
                    classification_class_labels,
                )
                metrics.update(
                    {
                        "auc_pr": statistics.value,
                        "auc_pr_valid": statistics.value is not None,
                        "auc_pr_expected_class_count": statistics.expected_count,
                        "auc_pr_valid_class_count": statistics.valid_count,
                        "auc_pr_coverage": statistics.coverage,
                        "auc_pr_unavailable_reason": statistics.reason,
                    }
                )
            elif task == "forecasting":
                if raw_forecasting_predictions is None or raw_forecasting_targets is None:
                    raise ValueError("forecasting validation population is unavailable")
                forecasting_context = self._forecasting_metric_context(val_indices)
                metrics = MetricRegistry.compute_forecasting(
                    raw_forecasting_predictions,
                    raw_forecasting_targets,
                    seasonal_period=self.mase_seasonal_period,
                    y_train=y_train_for_mase,
                    groups=groups,
                    y_train_groups=y_train_groups_for_mase,
                    order=orders,
                    y_train_order=y_train_order_for_mase,
                    observed_target_mask=forecasting_context["observed_target_mask"],
                    production_state=forecasting_context["production_state"],
                    forecast_point_identity=forecasting_context["forecast_point_identity"],
                    production_state_policy=forecasting_context["production_state_policy"],
                    production_state_source=forecasting_context["production_state_source"],
                    split_fingerprint=forecasting_context["split_fingerprint"],
                    data_fingerprint=forecasting_context["data_fingerprint"],
                    raw_target_identity=forecasting_context["raw_target_identity"],
                    raw_target_unit=forecasting_context["raw_target_unit"],
                )
            elif task == "anomaly":
                metrics = metric_payload(
                    MetricRegistry.compute_anomaly(predictions, targets)
                )
            else:
                raise ExperimentTaskError(f"Unknown task: {task!r}")

            prediction_scores = (
                self._probability_artifact_from_logits(
                    classification_scores,
                    classification_class_labels,
                    "validation_probabilities",
                )
                if classification_scores is not None
                and classification_class_labels is not None
                else None
            )

            if mlflow and child_run:
                self._log_mlflow_values(mlflow, "val", metrics)

            fold_result: RunFoldResult = {
                "fold_idx": fold_idx,
                "metrics": metrics,
                "sample_indices": val_idx.copy(),
                "instance_ids": (
                    val_idx.astype(np.int64, copy=True)
                    if task == "forecasting"
                    else instance_ids.copy()
                    if instance_ids is not None
                    else None
                ),
                "predictions": (
                    raw_forecasting_predictions
                    if raw_forecasting_predictions is not None
                    else predictions
                ),
                "targets": (
                    raw_forecasting_targets if raw_forecasting_targets is not None else targets
                ),
                "history": {
                    "epochs_run": history["epochs_run"],
                    "best_epoch": history["best_epoch"],
                    "stopped_early": history["stopped_early"],
                    "final_train_loss": history["train_loss"][-1]
                    if history["train_loss"]
                    else None,
                    "final_val_loss": history["val_loss"][-1]
                    if history["val_loss"]
                    else None,
                },
                "cost": history.get("cost", zero_cost_results()),
                "mase_seasonal_period": self.mase_seasonal_period,
                "target_normalization_metadata": target_normalization_metadata,
                "preprocessing_metadata": (
                    make_serializable_mapping(feature_transform.metadata())
                    if feature_transform is not None
                    else (
                        {"imputation_channels": list(self.dataset.imputation_metadata)}
                        if getattr(self.dataset, "imputation_metadata", None)
                        else None
                    )
                ),
                "model_shape_metadata": self._model_shape_metadata(feature_transform),
            }
            if combined_target_mask is not None:
                if not combined_target_mask.all():
                    fold_result["predictions"] = predictions
                    fold_result["targets"] = targets
                    row_counts = combined_target_mask.reshape(
                        combined_target_mask.shape[0], -1
                    ).sum(axis=1)
                    fold_result["instance_ids"] = np.repeat(
                        val_idx.astype(np.int64, copy=True),
                        row_counts.astype(np.int64, copy=False),
                    )
                fold_result["observed_target_mask"] = combined_target_mask
                fold_result["target_observation_count"] = target_observation_count
                fold_result["target_exclusion_count"] = target_exclusion_count
            if task == "forecasting":
                if target_transform is not None:
                    fold_result["prediction_governance"] = {
                        "negative_before_policy_count": prediction_negative_count,
                    }
                evidence = metrics.get("forecasting_metric_evidence")
                if isinstance(evidence, dict):
                    fold_result["forecasting_metric_evidence"] = evidence
            if task == "classification" and retain_prediction_evidence:
                fold_result["validation_indices"] = val_idx.copy()
                fold_result["validation_targets"] = targets.copy()
                fold_result["validation_probabilities"] = (
                    prediction_scores.values.copy()
                    if prediction_scores is not None
                    else None
                )
                fold_result["validation_probability_columns"] = np.asarray(
                    prediction_scores.column_labels
                    if prediction_scores is not None
                    else (),
                    dtype=np.int64,
                )
                fold_result["validation_score_matrix"] = prediction_scores
        finally:
            if mlflow and child_run:
                mlflow.end_run()

        return fold_result

    @staticmethod
    def _probability_rows(
        value: NDArray[np.float64],
        field: str,
    ) -> ProbabilityRows:
        matrix = validated_score_matrix(value, field)
        return tuple(
            tuple(
                float(matrix[row_index, column_index])
                for column_index in range(matrix.shape[1])
            )
            for row_index in range(matrix.shape[0])
        )

    @staticmethod
    def require_probability_score_matrix(
        value: (
            ClassificationScoreArtifact
            | NDArray[np.generic]
            | Sequence[Sequence[float]]
            | None
        ),
        field: str,
    ) -> ClassificationScoreArtifact:
        if not isinstance(value, ClassificationScoreArtifact):
            raise AucPrInputError(field, "ClassificationScoreArtifact required")
        try:
            _ = value.values
        except AucPrInputError as error:
            raise AucPrInputError(field, error.reason) from error
        if value.source_kind is not ClassificationScoreKind.PROBABILITIES:
            raise AucPrInputError(field, "probability scores required")
        return value

    @staticmethod
    def _probability_artifact_from_logits(
        logits: NDArray[np.float64],
        column_labels: tuple[int, ...],
        field: str,
    ) -> ClassificationScoreArtifact:
        validated_logits = validated_score_matrix(logits, field)
        if validated_logits.shape[1] != len(column_labels):
            raise AucPrInputError(field, "score column count mismatch")
        probabilities: NDArray[np.float64] = np.asarray(
            torch.softmax(
                torch.tensor(validated_logits, dtype=torch.float64),
                dim=1,
            ).numpy(),
            dtype=np.float64,
        )
        return ClassificationScoreArtifact.from_values(
            probabilities,
            column_labels,
            ClassificationScoreKind.PROBABILITIES,
        )

    @classmethod
    def three_w_prediction_material(
        cls,
        plan: ThreeWProducerPlan,
        fold_results: (
            Sequence[RunFoldResult] | Sequence[ThreeWPredictionFoldInput]
        ),
        heldout_indices: list[int],
        heldout_probabilities: ClassificationScoreArtifact | None,
        heldout_targets: NDArray[np.generic] | Sequence[JsonValue],
    ) -> ThreeWPredictionMaterial:
        if len(fold_results) != len(plan.folds):
            raise ValueError("prediction fold count differs from witness")
        if tuple(heldout_indices) != plan.heldout_indices:
            raise ValueError("heldout indices differ from witness")
        heldout_target_values = canonical_class_label_array(
            heldout_targets,
            "targets",
        )
        heldout_instance_ids = require_canonical_instance_id_values(
            tuple(plan.instance_ids_by_index[index] for index in heldout_indices)
        )
        folds = []
        for expected, fold_result in zip(plan.folds, fold_results, strict=True):
            raw_indices = fold_result.get("validation_indices")
            if raw_indices is None:
                raise ValueError("validation indices are required")
            index_values = np.asarray(
                raw_indices,
                dtype=np.int64,
            ).reshape(-1)
            indices = tuple(
                int(index_values[index]) for index in range(index_values.size)
            )
            if indices != expected.validation_indices:
                raise ValueError("validation indices differ from witness")
            raw_targets = fold_result.get("validation_targets")
            if raw_targets is None:
                raise EventDetectionInputError("targets", "values required")
            if isinstance(raw_targets, (str, bytes)) or not isinstance(
                raw_targets,
                (np.ndarray, Sequence),
            ):
                raise EventDetectionInputError(
                    "targets",
                    "one-dimensional values required",
                )
            target_values = canonical_class_label_array(raw_targets, "targets")
            targets = tuple(
                int(target_values[index]) for index in range(target_values.size)
            )
            raw_instance_ids = fold_result["instance_ids"]
            if not isinstance(raw_instance_ids, (np.ndarray, Sequence)):
                raise EventDetectionInputError(
                    "instance_ids",
                    "one-dimensional values required",
                )
            instance_values = require_canonical_instance_id_values(raw_instance_ids)
            expected_instance_ids = require_canonical_instance_id_values(
                tuple(plan.instance_ids_by_index[index] for index in indices)
            )
            if instance_values != expected_instance_ids:
                raise ValueError("validation instance IDs differ from prediction plan")
            raw_fold_scores = fold_result.get("validation_score_matrix")
            if not isinstance(raw_fold_scores, ClassificationScoreArtifact):
                raise AucPrInputError(
                    "validation_probabilities",
                    "ClassificationScoreArtifact required",
                )
            fold_scores = cls.require_probability_score_matrix(
                raw_fold_scores,
                "validation_probabilities",
            )
            rows = cls._probability_rows(
                fold_scores.values,
                "validation_probabilities",
            )
            columns = fold_scores.column_labels
            folds.append(
                sorted_fold_prediction(
                    expected.fold_index,
                    tuple(plan.sample_ids_by_index[index] for index in indices),
                    targets,
                    validated_probability_rows(
                        rows,
                        columns,
                        "validation_probabilities",
                    ),
                    columns,
                    expected_instance_ids,
                )
            )
        if heldout_probabilities is None:
            raise AucPrInputError(
                "heldout_probabilities",
                "ClassificationScoreArtifact required",
            )
        heldout_probabilities = cls.require_probability_score_matrix(
            heldout_probabilities,
            "heldout_probabilities",
        )
        rows = cls._probability_rows(
            heldout_probabilities.values,
            "heldout_probabilities",
        )
        heldout, targets = sorted_heldout_prediction_with_targets(
            tuple(plan.sample_ids_by_index[index] for index in heldout_indices),
            tuple(
                int(heldout_target_values[index])
                for index in range(heldout_target_values.size)
            ),
            validated_probability_rows(
                rows,
                heldout_probabilities.column_labels,
                "heldout_probabilities",
            ),
            heldout_probabilities.column_labels,
            heldout_instance_ids,
        )
        return ThreeWPredictionMaterial(tuple(folds), heldout, targets)

    @classmethod
    def _three_w_prediction_material(
        cls,
        plan: ThreeWProducerPlan,
        fold_results: Sequence[RunFoldResult],
        heldout_indices: list[int],
        heldout_probabilities: ClassificationScoreArtifact | None,
        heldout_targets: NDArray[np.generic] | Sequence[JsonValue],
    ) -> ThreeWPredictionMaterial:
        return cls.three_w_prediction_material(
            plan,
            fold_results,
            heldout_indices,
            heldout_probabilities,
            heldout_targets,
        )

    @staticmethod
    def _aggregate_folds(
        fold_results: Sequence[MetricFold],
        metric_names: Sequence[str] | None = None,
    ) -> CvAggregate:
        scalar_folds = [{"metrics": fold["metrics"]} for fold in fold_results]
        return aggregate_scalar_fold_metrics(
            scalar_folds,
            metric_names=metric_names,
        )

    def _configured_task(self, default: str) -> str:
        task = self.model_kwargs.get("task", default)
        if isinstance(task, str):
            return task
        return default

    def _configured_n_classes(self) -> int | None:
        n_classes = self.model_kwargs.get("n_classes")
        if isinstance(n_classes, bool):
            return None
        if isinstance(n_classes, int):
            return n_classes
        return None

    def _classification_class_labels(
        self,
        task: str,
    ) -> tuple[int, ...] | None:
        if task != "classification":
            return None
        n_classes = self._configured_n_classes()
        if n_classes is None or n_classes < 1:
            raise AucPrInputError(
                "class_labels",
                "explicit classification output labels required",
            )
        return tuple(range(n_classes))

    def _construct_model(self, model_kwargs: dict[str, ModelKwarg]) -> BaseModel:
        if isinstance(model := self.model_class(**model_kwargs), BaseModel):
            return model
        msg = "model_class must construct a BaseModel instance"
        raise TypeError(msg)

    def _raw_forecasting_target_batch(
        self,
        indices: Sequence[int],
    ) -> torch.Tensor:
        """Read immutable raw targets for exact evaluation sample indices."""
        rows: list[NDArray[np.float32]] = []
        for index in indices:
            well_index, start = self.dataset._samples[index]
            target_start = start + self.dataset.input_window + self.dataset.gap
            rows.append(
                self.dataset._raw_targets[well_index][
                    target_start : target_start + self.dataset.horizon
                ]
            )
        return torch.from_numpy(np.stack(rows).copy())

    def _collect_forecasting_mase_context(
        self,
        indices: np.ndarray | list[int],
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Collect deterministic ordered training targets for MASE.

        Previous code used a random subsample.  Benchmark artifacts now derive
        the denominator from the exact split's training indices in dataset order
        so repeated runs produce the same MASE provenance.

        The dataset returns raw targets, so the denominator uses those values
        directly without a target transformation.
        """
        train_targets = []
        train_groups = []
        train_orders = []
        for idx in np.asarray(indices, dtype=np.int64):
            _features, target, metadata = self.dataset[int(idx)]
            if isinstance(target, torch.Tensor):
                train_targets.append(target.detach().cpu().numpy())
            else:
                train_targets.append(np.asarray(target))
            group_id = self._extract_single_group_id(metadata)
            if group_id is not None:
                train_groups.append(group_id)
            order_id = self._extract_single_order_id(metadata)
            if order_id is not None:
                train_orders.append(order_id)

        if not train_targets:
            return None, None, None

        y_train = np.asarray(train_targets)

        y_train_groups = (
            np.asarray(train_groups, dtype=object)
            if len(train_groups) == len(train_targets)
            else None
        )
        y_train_order = (
            np.asarray(train_orders, dtype=object)
            if len(train_orders) == len(train_targets)
            else None
        )
        return y_train, y_train_groups, y_train_order

    def _forecasting_metric_context(
        self,
        indices: Sequence[int],
    ) -> dict[str, object]:
        masks: list[np.ndarray] = []
        states: list[np.ndarray] = []
        identities: list[dict[str, object]] = []
        policy: dict[str, object] | None = None
        source: str | None = None
        raw_target_identity: str | None = None
        raw_target_unit: str | None = None
        split_fingerprint: str | None = None
        data_fingerprint: str | None = None
        position = 0
        expected_points = 0
        for index in indices:
            _features, target, metadata = self.dataset[int(index)]
            if not isinstance(metadata, dict):
                continue
            target_array = (
                target.detach().cpu().numpy()
                if isinstance(target, torch.Tensor)
                else np.asarray(target)
            )
            expected_points += target_array.size
            mask = np.asarray(metadata.get("observed_target_mask"))
            state = np.asarray(metadata.get("production_state"), dtype=object)
            raw_identities = metadata.get("forecast_point_identity")
            if mask.shape != target_array.shape:
                mask = np.isfinite(target_array)
            masks.append(mask.astype(np.bool_, copy=False))
            if (
                state.shape != target_array.shape
                or not isinstance(raw_identities, Sequence)
                or isinstance(raw_identities, (str, bytes))
                or len(raw_identities) != target_array.size
            ):
                continue
            sample_identities: list[dict[str, object]] = []
            for raw_identity in raw_identities:
                if not isinstance(raw_identity, Mapping):
                    continue
                logical_sample_id = raw_identity.get("logical_sample_id")
                forecast_origin_id = raw_identity.get("forecast_origin_id")
                horizon_offset = raw_identity.get("horizon_offset")
                if (
                    not isinstance(logical_sample_id, str)
                    or not isinstance(forecast_origin_id, str)
                    or isinstance(horizon_offset, bool)
                    or not isinstance(horizon_offset, int)
                ):
                    continue
                sample_identities.append(
                    {
                        "logical_sample_id": logical_sample_id,
                        "forecast_origin_id": forecast_origin_id,
                        "position": position,
                        "horizon_offset": horizon_offset,
                    }
                )
                position += 1
            if len(sample_identities) != target_array.size:
                continue
            states.append(state)
            identities.extend(sample_identities)
            raw_policy = metadata.get("production_state_policy")
            if isinstance(raw_policy, dict):
                policy = raw_policy
            raw_source = metadata.get("production_state_source")
            if isinstance(raw_source, str):
                source = raw_source
            raw_identity = metadata.get("raw_target_identity")
            if isinstance(raw_identity, str):
                raw_target_identity = raw_identity
            raw_unit = metadata.get("raw_target_unit")
            if isinstance(raw_unit, str):
                raw_target_unit = raw_unit
            split_value = metadata.get("split_fingerprint")
            if isinstance(split_value, str):
                split_fingerprint = split_value
            data_value = metadata.get("data_fingerprint")
            if isinstance(data_value, str):
                data_fingerprint = data_value
        return {
            "observed_target_mask": (
                np.asarray(masks)
                if masks and sum(mask.size for mask in masks) == expected_points
                else None
            ),
            "production_state": np.asarray(states, dtype=object) if states else None,
            "forecast_point_identity": identities or None,
            "production_state_policy": policy,
            "production_state_source": source,
            "split_fingerprint": split_fingerprint,
            "data_fingerprint": data_fingerprint,
            "raw_target_identity": raw_target_identity,
            "raw_target_unit": raw_target_unit,
        }

    @staticmethod
    def _ids_for_observed_targets(
        values: np.ndarray | None,
        observed: ObservedTargetValues,
    ) -> np.ndarray | None:
        if values is None or not observed.explicit_mask:
            return values
        mask = observed.mask.detach().cpu()
        row_counts = mask.reshape(mask.shape[0], -1).sum(dim=1).numpy()
        if len(values) != len(row_counts):
            raise FeatureSchemaContractError(
                "shape_mismatch",
                "observed_target_mask",
                "metadata rows must match target-mask rows",
            )
        return np.repeat(values, row_counts.astype(np.int64, copy=False))

    @staticmethod
    def _extract_group_ids(metadata: Any) -> np.ndarray | None:
        """Extract per-sample forecasting group IDs from collated metadata."""
        if isinstance(metadata, dict):
            for key in ("well_id", "well_idx", "well", "group", "instance_id"):
                if key in metadata:
                    values = metadata[key]
                    break
            else:
                return None
        elif isinstance(metadata, list) and metadata and isinstance(metadata[0], dict):
            values = [ExperimentRunner._extract_single_group_id(m) for m in metadata]
        else:
            return None

        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        elif isinstance(values, tuple):
            values = list(values)

        values = np.asarray(values, dtype=object)
        if values.ndim == 0:
            values = values.reshape(1)
        return values

    @staticmethod
    def _extract_single_group_id(metadata: Any) -> object | None:
        """Extract one group ID from uncollated dataset metadata."""
        if not isinstance(metadata, dict):
            return None
        for key in ("well_id", "well_idx", "well", "group", "instance_id"):
            if key in metadata:
                value = metadata[key]
                if isinstance(value, torch.Tensor):
                    if value.numel() == 1:
                        return value.detach().cpu().item()
                    return tuple(value.detach().cpu().numpy().tolist())
                return value
        return None

    @staticmethod
    def _extract_order_ids(metadata: Any) -> np.ndarray | None:
        """Extract per-sample temporal order from collated forecasting metadata."""
        if isinstance(metadata, dict):
            for key in ("target_start", "start_idx", "timestamp"):
                if key in metadata:
                    values = metadata[key]
                    break
            else:
                return None
        elif isinstance(metadata, list) and metadata and isinstance(metadata[0], dict):
            values = [ExperimentRunner._extract_single_order_id(m) for m in metadata]
        else:
            return None

        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        elif isinstance(values, tuple):
            values = list(values)

        values = np.asarray(values, dtype=object)
        if values.ndim == 0:
            values = values.reshape(1)
        return values

    @staticmethod
    def _extract_single_order_id(metadata: Any) -> object | None:
        """Extract one temporal order value from uncollated metadata."""
        if not isinstance(metadata, dict):
            return None
        for key in ("target_start", "start_idx", "timestamp"):
            if key in metadata:
                value = metadata[key]
                if isinstance(value, torch.Tensor):
                    if value.numel() == 1:
                        return value.detach().cpu().item()
                    return tuple(value.detach().cpu().numpy().tolist())
                return value
        return None

    @staticmethod
    def _aggregate_costs(costs: Sequence[CostResults]) -> dict[str, float]:
        """Aggregate cost tracker results."""
        if not costs:
            return {}
        agg: dict[str, float] = {}
        for key in costs[0]:
            values = [c.get(key, 0) for c in costs]
            if isinstance(values[0], (int, float)):
                agg[f"{key}_total"] = sum(values)
                agg[f"{key}_mean"] = float(np.mean(values))
        return agg

    @staticmethod
    def _compute_class_weights(
        dataset: Any,
        train_indices: list[int],
        max_samples: int = 50000,
        n_classes: int | None = None,
    ) -> torch.Tensor | None:
        """Compute inverse-frequency class weights from training labels.

        Samples up to ``max_samples`` training examples to count class
        frequencies, then returns ``1 / freq`` weights normalized so they
        sum to ``n_classes``.

        Args:
            dataset: The full dataset.
            train_indices: Indices of training samples.
            max_samples: Max samples to scan for efficiency.
            n_classes: Expected number of classes (uses max label + 1 if None).

        Returns:
            Weight tensor ``(n_classes,)`` or None on error.
        """
        try:
            from collections import Counter

            rng = np.random.RandomState(42)
            indices = train_indices
            if len(indices) > max_samples:
                sample_idx = rng.choice(len(indices), max_samples, replace=False)
                indices = [train_indices[i] for i in sample_idx]

            labels = []
            for idx in indices:
                _, target, _ = dataset[idx]
                if isinstance(target, torch.Tensor):
                    labels.append(int(target.item()))
                else:
                    labels.append(int(target))

            counts = Counter(labels)
            if not counts:
                return None

            if n_classes is None:
                n_classes = max(counts.keys()) + 1
            total = sum(counts.values())

            weights = torch.ones(n_classes, dtype=torch.float32)
            for cls, count in counts.items():
                if cls < n_classes:
                    weights[cls] = total / (n_classes * count)

            logger.info(
                "Class distribution (train): %s",
                {k: counts.get(k, 0) for k in range(n_classes)},
            )
            return weights
        except Exception:
            logger.warning(
                "Could not compute class weights — using uniform", exc_info=True
            )
            return None


def _flatten_dict(d: dict, prefix: str = "") -> dict:
    """Flatten a nested dict for MLflow param logging."""
    items = {}
    for k, v in d.items():
        new_key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            items.update(_flatten_dict(v, new_key))
        else:
            items[new_key] = v
    return items
