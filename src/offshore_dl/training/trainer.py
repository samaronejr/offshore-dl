"""Training engine: epoch-based train/val loop with early stopping and checkpointing.

Every model trains through ``Trainer.fit()`` — models never touch the
training loop directly.
"""

from __future__ import annotations

import copy
import logging
import numbers
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NotRequired, Protocol, TypedDict, overload

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from typing_extensions import override

from offshore_dl.data.feature_schema import (
    CheckpointMetadata,
    FeatureSchemaContractError,
    normalize_checkpoint_metadata,
    validate_checkpoint_metadata,
)
from offshore_dl.evaluation._classification_score_math import (
    macro_average_precision_statistics,
)
from offshore_dl.evaluation.aggregation import (
    DirectMetricInput,
    format_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.classification_evaluation import (
    batch_instance_id_values,
    instance_id_array,
)
from offshore_dl.evaluation.classification_scores import (
    AucPrInputError,
    canonical_auc_pr_labels,
    validated_score_matrix,
)
from offshore_dl.evaluation.event_detection import (
    EventDetectionInputError,
    canonical_class_label_array,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import MetricPayload, metric_payload
from offshore_dl.models.base import (
    BaseModel,
    FixedFitBatch,
    FixedFitMetadata,
    OptimizerConfiguration,
    ValidationStepResult,
    model_summary,
)
from offshore_dl.training.numeric_health import NumericBoundary, NumericHealthError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ObservedTargetValues:
    predictions: torch.Tensor
    targets: torch.Tensor
    mask: torch.Tensor
    explicit_mask: bool
    observed_count: int
    excluded_count: int


def observed_target_values(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    metadata: FixedFitMetadata,
) -> ObservedTargetValues:
    if not isinstance(metadata, Mapping):
        raise FeatureSchemaContractError(
            "invalid_type",
            "metadata",
            "target metadata must be a mapping",
        )
    if "observed_target_mask" not in metadata:
        if targets.is_floating_point() and not torch.isfinite(targets).all():
            raise FeatureSchemaContractError(
                "missing_mask",
                "observed_target_mask",
                "nonfinite targets require an explicit observation mask",
            )
        mask = torch.ones_like(targets, dtype=torch.bool)
        return ObservedTargetValues(
            predictions,
            targets,
            mask,
            False,
            int(mask.numel()),
            0,
        )
    raw_mask = metadata["observed_target_mask"]
    if isinstance(raw_mask, torch.Tensor):
        mask = raw_mask.to(device=targets.device)
    elif isinstance(raw_mask, (np.ndarray, list, tuple, bool)):
        mask = torch.as_tensor(raw_mask, device=targets.device)
    else:
        raise FeatureSchemaContractError(
            "invalid_type",
            "observed_target_mask",
            "expected boolean tensor or sequence",
        )
    if mask.dtype != torch.bool:
        raise FeatureSchemaContractError(
            "invalid_type",
            "observed_target_mask",
            "expected boolean values",
        )
    if mask.shape != targets.shape:
        raise FeatureSchemaContractError(
            "shape_mismatch",
            "observed_target_mask",
            "mask shape must match targets",
        )
    if predictions.shape != targets.shape:
        raise FeatureSchemaContractError(
            "shape_mismatch",
            "predictions",
            "prediction shape must match masked targets",
        )
    finite_targets = torch.isfinite(targets)
    if not torch.equal(mask, finite_targets):
        raise FeatureSchemaContractError(
            "state_mismatch",
            "observed_target_mask",
            "mask must match finite raw target state",
        )
    observed_count = int(mask.sum().item())
    return ObservedTargetValues(
        predictions[mask],
        targets[mask],
        mask,
        True,
        observed_count,
        int(mask.numel()) - observed_count,
    )


class _FixedFitConfigSelect(Protocol):
    @overload
    def __call__(
        self,
        cfg: DictConfig,
        key: Literal[
            "model.training.lr",
            "model.training.weight_decay",
            "training.lr",
            "training.weight_decay",
        ],
        *,
        default: None,
    ) -> float | None: ...

    @overload
    def __call__(
        self,
        cfg: DictConfig,
        key: Literal["training"],
        *,
        default: None,
    ) -> DictConfig | None: ...

    @overload
    def __call__(
        self,
        cfg: DictConfig,
        key: Literal["training.scheduler"],
        *,
        default: None,
    ) -> str | None: ...

    @overload
    def __call__(
        self,
        cfg: DictConfig,
        key: Literal["training.gradient_clip_val"],
        *,
        default: float,
    ) -> float: ...


_fixed_fit_select: _FixedFitConfigSelect = OmegaConf.select

class FixedFitDataLoader(Protocol):
    @property
    def drop_last(self) -> bool: ...

    def __len__(self) -> int: ...

    def __iter__(self) -> Iterator[FixedFitBatch]: ...


class _FixedSchedulerBuilder(Protocol):
    def __call__(
        self,
        optimizer: torch.optim.Optimizer,
        name: str | None,
        max_epochs: int,
        steps_per_epoch: int,
        cfg_t: DictConfig | None,
    ) -> torch.optim.lr_scheduler.LRScheduler | None: ...


@dataclass(frozen=True, slots=True)
class FinalFitConfigurationError(ValueError):
    """Invalid fixed-budget final-fit configuration."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason


class FixedEpochHistory(TypedDict):
    train_loss: list[float]
    epochs_run: int
    scheduler_identity: str
    scheduler_policy: str


class CostResults(TypedDict):
    wall_time_seconds: float
    gpu_memory_peak_mb: float
    param_count: int
    trainable_params: int
    model_size_mb: float


def zero_cost_results() -> CostResults:
    return {
        "wall_time_seconds": 0,
        "gpu_memory_peak_mb": 0,
        "param_count": 0,
        "trainable_params": 0,
        "model_size_mb": 0,
    }


class TrainingHistory(TypedDict):
    train_loss: list[float]
    val_loss: list[float]
    val_metrics: list[MetricPayload]
    epochs_run: int
    best_epoch: int | None
    best_metric_name: str
    best_metric_mode: str
    best_metric: float | None
    stopped_early: bool
    cost: NotRequired[CostResults]


class CostTracker:
    """Track computational costs during training.

    Usage as a context manager::

        with CostTracker(model) as tracker:
            # ... training ...
        costs = tracker.results
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._start_time: float = 0.0
        self._results: CostResults | None = None

    def __enter__(self) -> "CostTracker":
        self._start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *exc) -> None:
        wall_time = time.time() - self._start_time
        summary = model_summary(self.model)

        gpu_mem_mb = 0.0
        if torch.cuda.is_available():
            try:
                gpu_mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            except RuntimeError:
                pass

        self._results = {
            "wall_time_seconds": round(wall_time, 2),
            "gpu_memory_peak_mb": round(gpu_mem_mb, 2),
            "param_count": summary["param_count"],
            "trainable_params": summary["trainable_params"],
            "model_size_mb": summary["model_size_mb"],
        }

    @property
    def results(self) -> CostResults:
        """Return cost tracking results after context exit."""
        if self._results is None:
            return zero_cost_results()
        return self._results


class EarlyStopping:
    """Stop training when the monitored validation quantity stops improving.

    Args:
        patience: Number of epochs to wait for improvement.
        min_delta: Minimum change to qualify as improvement.
        mode: ``"min"`` for loss-like metrics or ``"max"`` for score-like
            metrics.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min",
    ) -> None:
        if mode not in {"min", "max"}:
            msg = f"Unknown early stopping mode: {mode!r}"
            raise ValueError(msg)
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_value: float = float("inf") if mode == "min" else float("-inf")
        # Backwards-compatible alias used by older code/tests for loss mode.
        self.best_loss: float = self.best_value
        self.counter: int = 0
        self.best_epoch: int | None = None
        self.should_stop: bool = False

    def is_improvement(self, value: float) -> bool:
        """Return whether ``value`` improves over the current best."""
        if value is None or not np.isfinite(value):
            return False
        if self.mode == "min":
            return value < self.best_value - self.min_delta
        return value > self.best_value + self.min_delta

    def step(self, value: float, epoch: int) -> bool:
        """Check if training should stop.

        Args:
            value: Current epoch's monitored validation quantity.
            epoch: Current epoch number.

        Returns:
            True if training should stop.
        """
        if self.is_improvement(value):
            self.best_value = value
            self.best_loss = value
            self.counter = 0
            self.best_epoch = epoch
        else:
            self.counter += 1

        self.should_stop = self.counter >= self.patience
        return self.should_stop


class Trainer:
    """Epoch-based training engine.

    Handles the train/val loop, gradient clipping, early stopping,
    checkpointing, and cost tracking. Models plug in via the
    ``BaseModel`` interface.

    Args:
        cfg: OmegaConf configuration.
        device: Override device (default: from config or CPU).
    """

    def __init__(
        self,
        cfg: DictConfig | None = None,
        device: str | None = None,
        mase_seasonal_period: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.mase_seasonal_period = self._resolve_mase_seasonal_period(
            cfg,
            mase_seasonal_period,
        )
        if device:
            self.device = torch.device(device)
        elif cfg and hasattr(cfg, "device"):
            dev_str = cfg.device
            if dev_str == "cuda" and not torch.cuda.is_available():
                dev_str = "cpu"
            self.device = torch.device(dev_str)
        else:
            self.device = torch.device("cpu")

    @staticmethod
    def _training_loss(
        model: nn.Module,
        batch: FixedFitBatch,
    ) -> torch.Tensor | None:
        features, targets, metadata = batch
        target_contract = observed_target_values(targets, targets, metadata)
        if not target_contract.explicit_mask:
            return model.training_step(batch)
        if not isinstance(model, BaseModel):
            raise FeatureSchemaContractError(
                "unsupported_model",
                "observed_target_mask",
                "masked targets require a BaseModel loss contract",
            )
        if target_contract.observed_count == 0:
            return None
        outputs = model(features)
        observed = observed_target_values(outputs, targets, metadata)
        return model._compute_loss(observed.predictions, observed.targets)

    @staticmethod
    def _validation_result(
        model: nn.Module,
        batch: FixedFitBatch,
    ) -> ValidationStepResult[FixedFitMetadata]:
        features, targets, metadata = batch
        target_contract = observed_target_values(targets, targets, metadata)
        if not target_contract.explicit_mask:
            return model.validation_step(batch)
        if not isinstance(model, BaseModel):
            raise FeatureSchemaContractError(
                "unsupported_model",
                "observed_target_mask",
                "masked targets require a BaseModel loss contract",
            )
        with torch.no_grad():
            outputs = model(features)
            observed = observed_target_values(outputs, targets, metadata)
            loss = (
                model._compute_loss(observed.predictions, observed.targets)
                if observed.observed_count
                else torch.tensor(float("nan"), device=targets.device)
            )
        return {
            "loss": loss,
            "predictions": observed.predictions,
            "targets": observed.targets,
            "metadata": metadata,
        }

    def fit(
        self,
        model: BaseModel,
        train_loader: FixedFitDataLoader,
        val_loader: FixedFitDataLoader,
        max_epochs: int | None = None,
        patience: int | None = None,
        gradient_clip_val: float | None = None,
        checkpoint_dir: str | Path | None = None,
        classification_class_labels: tuple[int, ...] | None = None,
        feature_schema_metadata: CheckpointMetadata | None = None,
    ) -> TrainingHistory:
        """Run the complete training loop.

        Args:
            model: BaseModel instance.
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            max_epochs: Override from config.
            patience: Override early stopping patience.
            gradient_clip_val: Override gradient clipping.
            checkpoint_dir: Directory for saving checkpoints.
            classification_class_labels: Explicit output-column labels supplied by
                the active classification runner.

        Returns:
            Training history dict with per-epoch losses and metrics,
            plus cost tracker results.
        """
        cfg_t = (
            self.cfg.training if self.cfg and hasattr(self.cfg, "training") else None
        )
        if max_epochs is None:
            max_epochs = cfg_t.max_epochs if cfg_t else 10
        if max_epochs < 1:
            msg = "max_epochs must be >= 1"
            raise ValueError(msg)
        if patience is None:
            patience = cfg_t.early_stopping_patience if cfg_t else 10
        if gradient_clip_val is None:
            gradient_clip_val = cfg_t.gradient_clip_val if cfg_t else 1.0
        checkpoint_metric = (
            getattr(cfg_t, "checkpoint_metric", "val_loss") if cfg_t else "val_loss"
        )
        checkpoint_mode = getattr(cfg_t, "checkpoint_mode", None) if cfg_t else None
        if checkpoint_mode is None:
            checkpoint_mode = "min" if checkpoint_metric == "val_loss" else "max"
        if checkpoint_mode not in {"min", "max"}:
            msg = f"Unknown checkpoint_mode: {checkpoint_mode!r}"
            raise ValueError(msg)
        active_class_labels = (
            canonical_auc_pr_labels(classification_class_labels, "class_labels")
            if classification_class_labels is not None
            else None
        )

        _ = model.to(self.device)
        optimizer = model.configure_optimizers(self._optimizer_configuration())
        early_stopping = EarlyStopping(patience=patience, mode=checkpoint_mode)
        best_state = None

        # ── LR scheduler ──
        scheduler_name = None
        if cfg_t and hasattr(cfg_t, "scheduler"):
            scheduler_name = cfg_t.scheduler

        scheduler = self._build_scheduler(
            optimizer,
            scheduler_name,
            max_epochs,
            len(train_loader),
            cfg_t,
        )
        scheduler_per_batch = scheduler_name == "onecycle"

        history: TrainingHistory = {
            "train_loss": [],
            "val_loss": [],
            "val_metrics": [],
            "epochs_run": 0,
            "best_epoch": None,
            "best_metric_name": checkpoint_metric,
            "best_metric_mode": checkpoint_mode,
            "best_metric": None,
            "stopped_early": False,
        }

        with CostTracker(model) as cost_tracker:
            for epoch in range(max_epochs):
                # ── Train ──
                _ = model.train()
                train_losses = []
                for batch in train_loader:
                    batch = self._to_device(batch)
                    features = batch[0]
                    if model.fail_closed_numeric_health and not torch.isfinite(
                        features
                    ).all():
                        raise NumericHealthError(
                            NumericBoundary.NORMALIZED_INPUT,
                            "features",
                        )
                    optimizer.zero_grad()
                    loss = self._training_loss(model, batch)
                    if loss is None:
                        continue
                    if torch.isnan(loss) or torch.isinf(loss):
                        if model.fail_closed_numeric_health:
                            raise NumericHealthError(
                                NumericBoundary.INITIALIZED_LOSS,
                                "loss",
                            )
                        optimizer.zero_grad()
                        continue

                    torch.autograd.backward(loss)
                    if model.fail_closed_numeric_health:
                        for parameter_name, parameter in model.named_parameters():
                            if parameter.grad is not None and not torch.isfinite(
                                parameter.grad
                            ).all():
                                raise NumericHealthError(
                                    NumericBoundary.GRADIENTS,
                                    parameter_name,
                                )

                    if gradient_clip_val > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_val)

                    optimizer.step()
                    if model.fail_closed_numeric_health:
                        for parameter_name, parameter in model.named_parameters():
                            if not torch.isfinite(parameter).all():
                                raise NumericHealthError(
                                    NumericBoundary.POST_STEP_PARAMETERS,
                                    parameter_name,
                                )
                        for parameter, state in optimizer.state.items():
                            for state_name, state_value in state.items():
                                if isinstance(
                                    state_value,
                                    torch.Tensor,
                                ) and not torch.isfinite(state_value).all():
                                    parameter_name = next(
                                        (
                                            name
                                            for name, candidate in model.named_parameters()
                                            if candidate is parameter
                                        ),
                                        "unknown_parameter",
                                    )
                                    raise NumericHealthError(
                                        NumericBoundary.OPTIMIZER_STATE,
                                        f"{parameter_name}.{state_name}",
                                    )

                    # Step per-batch schedulers (OneCycleLR)
                    if scheduler and scheduler_per_batch:
                        scheduler.step()

                    train_losses.append(loss.item())

                avg_train_loss = (
                    float(np.mean(train_losses)) if train_losses else float("nan")
                )

                # ── Validate ──
                _ = model.eval()
                val_losses: list[float] = []
                val_preds: list[torch.Tensor] = []
                val_targets: list[torch.Tensor] = []
                val_score_batches: list[NDArray[np.float64]] = []
                val_score_columns: tuple[int, ...] | None = None
                val_instance_ids: list[str | None] = []
                for batch in val_loader:
                    batch = self._to_device(batch)
                    score_values: NDArray[np.float64] | None = None
                    if model.task == "classification":
                        features, batch_targets, _metadata = batch
                        with torch.no_grad():
                            outputs = model.forward(features)
                        if model.fail_closed_numeric_health and not torch.isfinite(
                            outputs
                        ).all():
                            raise NumericHealthError(
                                NumericBoundary.FOLD_LOGITS,
                                "model_outputs",
                            )
                        raw_score_values: NDArray[np.generic] = (
                            outputs.detach().cpu().numpy()
                        )
                        score_values = validated_score_matrix(
                            raw_score_values
                        )
                        val_loss = model.loss_from_outputs(
                            outputs,
                            batch_targets,
                        )
                        targets = batch_targets
                        if active_class_labels is None:
                            preds = outputs.argmax(dim=-1)
                        else:
                            if outputs.ndim != 2 or outputs.shape[1] != len(
                                active_class_labels
                            ):
                                raise AucPrInputError(
                                    "prediction_scores",
                                    "score column count mismatch",
                                )
                            label_values = torch.as_tensor(
                                active_class_labels,
                                dtype=torch.int64,
                                device=outputs.device,
                            )
                            preds = label_values[outputs.argmax(dim=-1)]
                    else:
                        result = self._validation_result(model, batch)
                        val_loss = result["loss"]
                        preds = result.get("predictions")
                        targets = result.get("targets")
                    val_loss_item = val_loss.item()
                    if not (np.isnan(val_loss_item) or np.isinf(val_loss_item)):
                        val_losses.append(val_loss_item)
                    if checkpoint_metric != "val_loss":
                        val_preds.append(preds.detach().cpu())
                        if score_values is not None and active_class_labels:
                            val_score_columns = active_class_labels
                            val_score_batches.append(score_values)
                        val_targets.append(targets.detach().cpu())
                        val_instance_ids.extend(
                            batch_instance_id_values(
                                batch[2],
                                int(targets.shape[0]),
                            )
                        )

                avg_val_loss = (
                    float(np.mean(val_losses)) if val_losses else float("nan")
                )
                val_metrics = self._compute_validation_metrics(
                    model,
                    checkpoint_metric,
                    val_preds,
                    val_targets,
                    val_instance_ids,
                    val_score_batches,
                    val_score_columns,
                    active_class_labels,
                )
                metric_payload: DirectMetricInput = (
                    {"val_loss": avg_val_loss}
                    if checkpoint_metric == "val_loss"
                    else val_metrics
                )
                monitored_metric = read_direct_metric(
                    metric_payload,
                    checkpoint_metric,
                )
                monitored_value = monitored_metric.value
                if np.isnan(avg_val_loss):
                    logger.warning(
                        "Epoch %d: all validation losses are NaN — "
                        "model may have diverged. Consider reducing lr or adding gradient clipping.",
                        epoch + 1,
                    )

                # Step per-epoch schedulers
                if scheduler and not scheduler_per_batch:
                    if scheduler_name == "reduce_on_plateau":
                        if not np.isnan(avg_val_loss):
                            scheduler.step(avg_val_loss)
                    else:
                        scheduler.step()

                history["train_loss"].append(avg_train_loss)
                history["val_loss"].append(avg_val_loss)
                history["val_metrics"].append(val_metrics)

                logger.info(
                    "Epoch %d/%d — train_loss=%.6f, val_loss=%.6f, %s=%s",
                    epoch + 1,
                    max_epochs,
                    avg_train_loss,
                    avg_val_loss,
                    checkpoint_metric,
                    (
                        format_metric(monitored_metric)
                    ),
                )

                # ── Checkpoint best by configured validation metric ──
                if monitored_value is not None and early_stopping.is_improvement(
                    monitored_value
                ):
                    best_state = copy.deepcopy(model.state_dict())
                    if checkpoint_dir:
                        self.save_checkpoint(
                            model,
                            optimizer,
                            epoch,
                            checkpoint_dir,
                            metadata=feature_schema_metadata,
                        )

                # ── Early stopping ──
                if monitored_value is not None and early_stopping.step(
                    monitored_value, epoch
                ):
                    selected_epoch = early_stopping.best_epoch
                    if selected_epoch is None:
                        raise FinalFitConfigurationError(
                            reason="early stopping requires a selected checkpoint epoch"
                        )
                    logger.info(
                        "Early stopping at epoch %d (best: %d by %s)",
                        epoch + 1,
                        selected_epoch + 1,
                        checkpoint_metric,
                    )
                    history["stopped_early"] = True
                    break

            # Restore best model weights
            if best_state is not None:
                selected_epoch = early_stopping.best_epoch
                if selected_epoch is None:
                    raise FinalFitConfigurationError(
                        reason="checkpoint restoration requires a selected epoch"
                    )
                model.load_state_dict(best_state)
                logger.info("Restored best model from epoch %d", selected_epoch + 1)

            history["epochs_run"] = epoch + 1
            history["best_epoch"] = early_stopping.best_epoch
            if np.isfinite(early_stopping.best_value):
                history["best_metric"] = float(early_stopping.best_value)

        history["cost"] = cost_tracker.results
        return history

    @staticmethod
    def fixed_epoch_budget(best_epochs: Sequence[int | float | None]) -> int:
        """Return the lower median of valid fold ``best_epoch + 1`` budgets."""
        if len(best_epochs) == 0:
            raise FinalFitConfigurationError(
                reason="final-fit best-epoch history must not be empty"
            )

        epoch_budgets: list[int] = []
        for fold_index, best_epoch in enumerate(best_epochs):
            if best_epoch is None:
                continue
            if isinstance(best_epoch, (bool, np.bool_)) or not isinstance(
                best_epoch,
                numbers.Real,
            ):
                raise FinalFitConfigurationError(
                    reason=(
                        "final-fit best epoch must be a real non-boolean number "
                        f"at fold {fold_index}: {best_epoch!r}"
                    )
                )
            numeric_epoch = float(best_epoch)
            if (
                not np.isfinite(numeric_epoch)
                or numeric_epoch < 0
                or not numeric_epoch.is_integer()
            ):
                raise FinalFitConfigurationError(
                    reason=(
                        "final-fit best epoch must be finite, non-negative, and "
                        f"integral at fold {fold_index}: {best_epoch!r}"
                    )
                )
            epoch_budgets.append(int(numeric_epoch) + 1)

        if not epoch_budgets:
            raise FinalFitConfigurationError(
                reason="final-fit history must contain at least one valid checkpoint epoch"
            )
        epoch_budgets.sort()
        return epoch_budgets[(len(epoch_budgets) - 1) // 2]

    def fixed_epoch_scheduler_metadata(self) -> tuple[str, str]:
        """Return the effective fixed-fit scheduler identity and stepping policy."""
        _cfg_t, scheduler_name, _configured_clip = self._fixed_fit_training_config()
        canonical_name = self._canonical_scheduler_name(scheduler_name)
        if canonical_name in {"reduceonplateau", "reducelronplateau"}:
            raise FinalFitConfigurationError(
                reason=(
                    "fixed-budget final fit cannot use validation-dependent "
                    "ReduceLROnPlateau"
                )
            )
        if canonical_name == "onecycle":
            return "onecycle", "per_batch"
        if canonical_name == "cosine":
            return "cosine", "per_epoch"
        return "none", "no_scheduler"

    def fit_fixed_epochs(
        self,
        model: BaseModel,
        train_loader: FixedFitDataLoader,
        epoch_budget: int | float,
        gradient_clip_val: float | None = None,
    ) -> FixedEpochHistory:
        """Fit on one full-pool loader for exactly ``epoch_budget`` epochs."""
        if isinstance(epoch_budget, (bool, np.bool_)) or not isinstance(
            epoch_budget,
            numbers.Real,
        ):
            raise FinalFitConfigurationError(
                reason=f"final-fit epoch budget must be a positive integer: {epoch_budget!r}"
            )
        numeric_budget = float(epoch_budget)
        if (
            not np.isfinite(numeric_budget)
            or numeric_budget < 1
            or not numeric_budget.is_integer()
        ):
            raise FinalFitConfigurationError(
                reason=f"final-fit epoch budget must be a positive integer: {epoch_budget!r}"
            )
        if train_loader.drop_last:
            raise FinalFitConfigurationError(
                reason="fixed-budget final fit requires drop_last=False"
            )

        scheduler_identity, scheduler_policy = self.fixed_epoch_scheduler_metadata()
        epoch_budget_int = int(numeric_budget)
        cfg_t, scheduler_name, configured_clip = self._fixed_fit_training_config()
        clip_value = (
            configured_clip
            if gradient_clip_val is None
            else float(gradient_clip_val)
        )

        _ = model.to(self.device)
        optimizer = model.configure_optimizers(self._optimizer_configuration())
        scheduler = self._fixed_scheduler_builder(
            optimizer,
            scheduler_name,
            epoch_budget_int,
            len(train_loader),
            cfg_t,
        )
        history: FixedEpochHistory = {
            "train_loss": [],
            "epochs_run": epoch_budget_int,
            "scheduler_identity": scheduler_identity,
            "scheduler_policy": scheduler_policy,
        }

        for epoch in range(epoch_budget_int):
            _ = model.train()
            train_losses: list[float] = []
            for features, targets, metadata in train_loader:
                features = features.to(self.device, dtype=torch.float32)
                targets = targets.to(
                    self.device,
                    dtype=(torch.float32 if targets.is_floating_point() else None),
                )
                batch: FixedFitBatch = (features, targets, metadata)
                if model.fail_closed_numeric_health and not torch.isfinite(
                    features
                ).all():
                    raise NumericHealthError(
                        NumericBoundary.NORMALIZED_INPUT,
                        "features",
                    )
                optimizer.zero_grad()
                loss = self._training_loss(model, batch)
                if loss is None:
                    continue
                if torch.isnan(loss) or torch.isinf(loss):
                    if model.fail_closed_numeric_health:
                        raise NumericHealthError(
                            NumericBoundary.INITIALIZED_LOSS,
                            "loss",
                        )
                    optimizer.zero_grad()
                    continue
                torch.autograd.backward(loss)
                if model.fail_closed_numeric_health:
                    for parameter_name, parameter in model.named_parameters():
                        if parameter.grad is not None and not torch.isfinite(
                            parameter.grad
                        ).all():
                            raise NumericHealthError(
                                NumericBoundary.GRADIENTS,
                                parameter_name,
                            )
                if clip_value > 0:
                    _ = nn.utils.clip_grad_norm_(model.parameters(), clip_value)
                optimizer.step()
                if model.fail_closed_numeric_health:
                    for parameter_name, parameter in model.named_parameters():
                        if not torch.isfinite(parameter).all():
                            raise NumericHealthError(
                                NumericBoundary.POST_STEP_PARAMETERS,
                                parameter_name,
                            )
                    for parameter, state in optimizer.state.items():
                        for state_name, state_value in state.items():
                            if isinstance(
                                state_value,
                                torch.Tensor,
                            ) and not torch.isfinite(state_value).all():
                                parameter_name = next(
                                    (
                                        name
                                        for name, candidate in model.named_parameters()
                                        if candidate is parameter
                                    ),
                                    "unknown_parameter",
                                )
                                raise NumericHealthError(
                                    NumericBoundary.OPTIMIZER_STATE,
                                    f"{parameter_name}.{state_name}",
                                )
                if scheduler is not None and scheduler_policy == "per_batch":
                    scheduler.step()
                train_losses.append(float(loss.detach().cpu()))

            history["train_loss"].append(
                float(np.mean(train_losses)) if train_losses else float("nan")
            )
            if scheduler is not None and scheduler_policy == "per_epoch":
                scheduler.step()
            logger.info(
                "Final fit epoch %d/%d — train_loss=%.6f",
                epoch + 1,
                epoch_budget_int,
                history["train_loss"][-1],
            )

        return history

    @staticmethod
    def _resolve_mase_seasonal_period(
        cfg: DictConfig | None,
        explicit_period: int | None,
    ) -> int:
        period = explicit_period
        if period is None and cfg is not None:
            period = OmegaConf.select(
                cfg,
                "data.forecasting.mase_seasonal_period",
                default=1,
            )
        if period is None:
            period = 1
        period_int = int(period)
        if period_int < 1:
            msg = "data.forecasting.mase_seasonal_period must be >= 1"
            raise ValueError(msg)
        return period_int

    def _compute_validation_metrics(
        self,
        model: BaseModel,
        checkpoint_metric: str,
        predictions: list[torch.Tensor],
        targets: list[torch.Tensor],
        instance_ids: list[str | None] | None = None,
        classification_score_batches: list[NDArray[np.float64]] | None = None,
        classification_score_columns: tuple[int, ...] | None = None,
        classification_class_labels: tuple[int, ...] | None = None,
    ) -> MetricPayload:
        """Compute epoch validation metrics needed for checkpoint selection."""
        if checkpoint_metric == "val_loss" or not predictions or not targets:
            return {}

        task = model.task

        try:
            pred_np = torch.cat(predictions).numpy()
            target_np = torch.cat(targets).numpy()
            identity_values = (
                instance_id_array(instance_ids)
                if instance_ids
                else None
            )
            if task == "classification":
                target_labels = canonical_class_label_array(target_np, "targets")
                if classification_class_labels is None:
                    return metric_payload(
                        MetricRegistry.compute_classification(
                            pred_np,
                            target_labels,
                            instance_ids=identity_values,
                        )
                    )
                labels = classification_class_labels
                metrics = MetricRegistry.compute_classification(
                    pred_np,
                    target_labels,
                    instance_ids=identity_values,
                    class_labels=labels,
                )
                if classification_score_batches and classification_score_columns:
                    statistics = macro_average_precision_statistics(
                        target_labels,
                        labels,
                        np.concatenate(tuple(classification_score_batches)),
                        classification_score_columns,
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
                metrics = MetricRegistry.compute_forecasting(
                    pred_np,
                    target_np,
                    seasonal_period=self.mase_seasonal_period,
                )
            elif task == "anomaly":
                metrics = metric_payload(
                    MetricRegistry.compute_anomaly(pred_np, target_np)
                )
            else:
                return {}
            return metrics
        except (AucPrInputError, EventDetectionInputError):
            raise
        except Exception as exc:
            logger.warning(
                "Could not compute validation metric %s for checkpointing: %s",
                checkpoint_metric,
                exc,
            )
            return {}

    def _to_device(self, batch: FixedFitBatch) -> FixedFitBatch:
        """Move batch tensors to the training device."""
        features, targets, metadata = batch

        features = features.to(self.device, dtype=torch.float32)

        if targets.is_floating_point():
            targets = targets.to(self.device, dtype=torch.float32)
        else:
            targets = targets.to(self.device)

        if isinstance(metadata, Mapping):
            metadata = {
                key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                for key, value in metadata.items()
            }

        return features, targets, metadata

    @staticmethod
    def _build_scheduler(
        optimizer: torch.optim.Optimizer,
        name: str | None,
        max_epochs: int,
        steps_per_epoch: int,
        cfg_t: Any = None,
    ) -> Any:
        """Build an LR scheduler from config.

        Supported schedulers:
        - ``"onecycle"``: OneCycleLR with per-batch stepping.
        - ``"cosine"``: CosineAnnealingLR with per-epoch stepping.
        - ``"reduce_on_plateau"``: ReduceLROnPlateau (per-epoch, on val_loss).

        Args:
            optimizer: The optimizer to schedule.
            name: Scheduler name string from config.
            max_epochs: Total training epochs.
            steps_per_epoch: Number of batches per epoch.
            cfg_t: Training config subtree for scheduler params.

        Returns:
            Scheduler instance, or None if name is None/unknown.
        """
        if not name:
            return None

        name = name.lower().replace("_", "").replace("-", "")

        if name == "onecycle":
            max_lr = optimizer.defaults["lr"]
            pct_start = 0.3
            if cfg_t and hasattr(cfg_t, "scheduler_pct_start"):
                pct_start = cfg_t.scheduler_pct_start
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=max_lr,
                epochs=max_epochs,
                steps_per_epoch=steps_per_epoch,
                pct_start=pct_start,
            )

        if name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max_epochs,
            )

        if name in ("reduceonplateau", "reduce_on_plateau"):
            patience = 5
            factor = 0.5
            if cfg_t and hasattr(cfg_t, "scheduler_patience"):
                patience = cfg_t.scheduler_patience
            if cfg_t and hasattr(cfg_t, "scheduler_factor"):
                factor = cfg_t.scheduler_factor
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                patience=patience,
                factor=factor,
            )

        logger.warning("Unknown scheduler %r — training without LR schedule", name)
        return None

    @staticmethod
    def _canonical_scheduler_name(name: str | None) -> str:
        if not name:
            return ""
        return str(name).lower().replace("_", "").replace("-", "")

    def _fixed_fit_training_config(
        self,
    ) -> tuple[DictConfig | None, str | None, float]:
        if self.cfg is None:
            return None, None, 1.0
        cfg_t = _fixed_fit_select(self.cfg, "training", default=None)
        scheduler_name = _fixed_fit_select(
            self.cfg,
            "training.scheduler",
            default=None,
        )
        clip_value = _fixed_fit_select(
            self.cfg,
            "training.gradient_clip_val",
            default=1.0,
        )
        return cfg_t, scheduler_name, clip_value

    @staticmethod
    def save_checkpoint(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        path: str | Path,
        metadata: CheckpointMetadata | None = None,
    ) -> Path:
        """Save model + optimizer state.

        Args:
            model: Model to save.
            optimizer: Optimizer state.
            epoch: Current epoch.
            path: Directory or file path.
            metadata: Optional validated feature-schema metadata.

        Returns:
            Path to saved checkpoint.
        """
        path = Path(path)
        if path.is_dir() or not path.suffix:
            path.mkdir(parents=True, exist_ok=True)
            path = path / "checkpoint.pt"

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
        }
        if metadata is not None:
            checkpoint["metadata"] = normalize_checkpoint_metadata(metadata)
        torch.save(checkpoint, path)

        logger.info("Checkpoint saved: %s", path)
        return path

    @staticmethod
    def load_checkpoint(
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        path: str | Path,
        expected_metadata: CheckpointMetadata | None = None,
    ) -> int:
        """Load model + optimizer state.

        Args:
            model: Model to load into.
            optimizer: Optimizer to load into (optional).
            path: Path to checkpoint file.
            expected_metadata: Optional feature-schema contract required to match.

        Returns:
            Epoch number from checkpoint.
        """
        path = Path(path)
        if path.is_dir():
            path = path / "checkpoint.pt"

        checkpoint = torch.load(path, weights_only=True)
        stored_metadata = checkpoint.get("metadata")
        if expected_metadata is None:
            if stored_metadata is not None:
                normalize_checkpoint_metadata(stored_metadata)
        else:
            validate_checkpoint_metadata(stored_metadata, expected_metadata)
        model.load_state_dict(checkpoint["model_state_dict"])
        if optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        logger.info("Checkpoint loaded: %s (epoch %d)", path, checkpoint["epoch"])
        return checkpoint["epoch"]

    _fixed_scheduler_builder: _FixedSchedulerBuilder = _build_scheduler

    def _optimizer_configuration(self) -> OptimizerConfiguration | None:
        if self.cfg is None:
            return None
        learning_rate = _fixed_fit_select(
            self.cfg,
            "model.training.lr",
            default=None,
        )
        if learning_rate is None:
            learning_rate = _fixed_fit_select(
                self.cfg,
                "training.lr",
                default=None,
            )
        weight_decay = _fixed_fit_select(
            self.cfg,
            "model.training.weight_decay",
            default=None,
        )
        if weight_decay is None:
            weight_decay = _fixed_fit_select(
                self.cfg,
                "training.weight_decay",
                default=None,
            )
        return OptimizerConfiguration(learning_rate, weight_decay)
