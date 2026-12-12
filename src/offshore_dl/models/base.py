"""Abstract base model for all offshore DL architectures.

Every model (LSTM, DeepONet, PatchTST, etc.) inherits ``BaseModel``
and implements the required abstract methods. The training engine
calls these methods — models never touch the training loop directly.

Return format contract:
    - ``training_step(batch)`` → scalar loss tensor
    - ``validation_step(batch)`` → dict with 'loss', 'predictions', 'targets'
    - ``predict(batch)`` → predictions tensor
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Generic, NotRequired, TypeAlias, TypeVar, TypedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

if TYPE_CHECKING:
    from offshore_dl.evaluation.classification_evaluation import (
        ClassificationEvaluation,
        ClassificationInference,
        ClassificationObservations,
    )

from offshore_dl.training.numeric_health import NumericBoundary, NumericHealthError

logger = logging.getLogger(__name__)
FEATURE_MATRIX_LENGTH_THRESHOLD: Final = 30
INSTANCE_NORM_CLAMP_VALUE: Final = 10.0


MetadataT = TypeVar("MetadataT")
BatchMetadataScalar: TypeAlias = str | bytes | int | float | bool | None
BatchMetadataValue: TypeAlias = (
    BatchMetadataScalar
    | torch.Tensor
    | NDArray[np.generic]
    | Sequence["BatchMetadataValue"]
    | Mapping[str, "BatchMetadataValue"]
)
FixedFitMetadata: TypeAlias = Mapping[str, BatchMetadataValue]
ModelBatchMetadata: TypeAlias = FixedFitMetadata | Sequence[FixedFitMetadata]
ModelBatch: TypeAlias = tuple[torch.Tensor, torch.Tensor, ModelBatchMetadata]
FixedFitBatch: TypeAlias = tuple[torch.Tensor, torch.Tensor, FixedFitMetadata]


@dataclass(frozen=True, slots=True)
class OptimizerConfiguration:
    learning_rate: float | None = None
    weight_decay: float | None = None


class ValidationStepResult(TypedDict, Generic[MetadataT]):
    loss: torch.Tensor
    predictions: torch.Tensor
    targets: torch.Tensor
    metadata: MetadataT
    classification_inference: NotRequired[ClassificationInference]


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017).

    Down-weights well-classified examples so the model focuses on hard ones.
    When ``gamma=0`` this reduces exactly to standard cross-entropy.

    Args:
        gamma: Focusing exponent.  Higher values increase focus on hard examples.
        weight: Optional per-class weight tensor (same semantics as
            :class:`torch.nn.CrossEntropyLoss` *weight*).
        reduction: ``"mean"`` (default) or ``"sum"``.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        # Register as buffer so it moves with .to(device) automatically
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight: torch.Tensor | None = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: ``(batch, n_classes)`` raw logits.
            targets: ``(batch,)`` integer class labels.

        Returns:
            Scalar loss.
        """
        # p_t is the true-class probability and must be computed from
        # unweighted CE. Class weights scale the CE term only; folding them
        # into p_t would make the focal modulation depend on class weighting.
        unweighted_ce = F.cross_entropy(logits, targets, reduction="none")
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        p_t = torch.exp(-unweighted_ce)
        # (1 - p_t) is exactly 0 whenever CE underflows on a confidently correct
        # sample. pow's backward is gamma * base ** (gamma - 1), so for gamma < 1
        # that evaluates 0 ** (negative) = inf and produces NaN gradients while
        # the forward loss still reads 0. Clamping the base to the smallest
        # positive normal keeps the derivative finite; for gamma >= 1 the
        # clamped forward value underflows to the same result.
        focal_base = (1.0 - p_t).clamp_min(torch.finfo(p_t.dtype).tiny)
        focal_weight = focal_base.pow(self.gamma)
        loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class BaseModel(nn.Module, ABC):
    """Abstract base for all offshore DL models.

    Args:
        task: One of ``"classification"``, ``"forecasting"``, ``"anomaly"``.
        n_vars: Number of input variables (sensor columns).
        loss_type: Loss function for classification — ``"ce"`` (cross-entropy,
            default) or ``"focal"`` (focal loss).  Ignored for other tasks.
        focal_gamma: Focusing exponent for focal loss.  Only used when
            ``loss_type="focal"``.  Default ``2.0``.
        **kwargs: Passed to nn.Module.
    """

    fail_closed_numeric_health: bool = False

    def __init__(
        self,
        task: str,
        n_vars: int,
        loss_type: str = "ce",
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.0,
        class_weights: torch.Tensor | None = None,
        class_labels: tuple[int, ...] | None = None,
        **kwargs: object,
    ) -> None:
        canonical_class_labels = (
            None if class_labels is None else tuple(class_labels)
        )
        super().__init__(**kwargs)
        self.task = task
        self.n_vars = n_vars
        self.class_labels: tuple[int, ...] | None = canonical_class_labels
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        self._loss_fn = self._build_loss_fn(class_weights=class_weights)

        # Defaults for configure_optimizers; subclasses override in their __init__
        if not hasattr(self, "lr"):
            self.lr = 1e-3
        if not hasattr(self, "weight_decay"):
            self.weight_decay = 1e-4

    def _build_loss_fn(self, class_weights: torch.Tensor | None = None) -> nn.Module:
        """Create the appropriate loss function for this task.

        Args:
            class_weights: Optional class weights for classification.

        Returns:
            Loss module.
        """
        if self.task == "classification":
            if self.loss_type == "ce":
                return nn.CrossEntropyLoss(
                    weight=class_weights,
                    label_smoothing=self.label_smoothing,
                )
            elif self.loss_type == "focal":
                return FocalLoss(gamma=self.focal_gamma, weight=class_weights)
            else:
                msg = f"Unknown loss_type: {self.loss_type!r}. Must be 'ce' or 'focal'."
                raise ValueError(msg)
        elif self.task in ("forecasting", "anomaly"):
            return nn.MSELoss()
        else:
            msg = f"Unknown task: {self.task!r}"
            raise ValueError(msg)

    def set_class_weights(self, weights: torch.Tensor) -> None:
        """Update classification loss with class weights.

        Args:
            weights: Tensor of per-class weights.
        """
        if self.task == "classification":
            param = next(self.parameters(), None)
            if param is not None:
                weights = weights.to(param.device)
            self._loss_fn = self._build_loss_fn(class_weights=weights)

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(batch, window, n_vars)``.

        Returns:
            Model output. Shape depends on task:
                - classification: ``(batch, n_classes)`` logits
                - forecasting: ``(batch, horizon)`` predictions
                - anomaly: ``(batch, window, n_vars)`` reconstruction
        """

    def training_step(self, batch: FixedFitBatch) -> torch.Tensor:
        """Compute training loss for one batch.

        Args:
            batch: Tuple of ``(features, targets, metadata)`` from DataLoader.

        Returns:
            Scalar loss tensor (differentiable).
        """
        features, targets, _metadata = batch
        if self.fail_closed_numeric_health and not torch.isfinite(features).all():
            raise NumericHealthError(
                NumericBoundary.NORMALIZED_INPUT,
                "features",
            )
        outputs = self.forward(features)
        if self.fail_closed_numeric_health and not torch.isfinite(outputs).all():
            raise NumericHealthError(
                NumericBoundary.INITIALIZED_LOGITS,
                "model_outputs",
            )
        loss = self._compute_loss(outputs, targets)
        if self.fail_closed_numeric_health and not torch.isfinite(loss).all():
            raise NumericHealthError(
                NumericBoundary.INITIALIZED_LOSS,
                "loss",
            )
        return loss

    def validation_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, MetadataT],
    ) -> ValidationStepResult[MetadataT]:
        """Compute validation metrics for one batch.

        Args:
            batch: Tuple of ``(features, targets, metadata)`` from DataLoader.

        Returns:
            Dict with 'loss' (scalar), 'predictions' (tensor), 'targets' (tensor).
        """
        features, targets, metadata = batch
        with torch.no_grad():
            outputs = self.forward(features)
            loss = self._compute_loss(outputs, targets)

        classification_inference = (
            self._format_classification_inference(outputs)
            if self.task == "classification"
            else None
        )
        predictions = (
            torch.tensor(classification_inference.predictions, device=outputs.device)
            if classification_inference is not None
            else self._extract_predictions(outputs)
        )
        result: ValidationStepResult[MetadataT] = {
            "loss": loss,
            "predictions": predictions,
            "targets": targets,
            "metadata": metadata,
        }
        if classification_inference is not None:
            result["classification_inference"] = classification_inference
        return result

    def predict(self, batch: ModelBatch) -> torch.Tensor:
        """Generate predictions for a batch (no loss computation).

        Args:
            batch: Tuple of ``(features, targets, metadata)`` from DataLoader.

        Returns:
            Predictions tensor.
        """
        features, _targets, _metadata = batch
        with torch.no_grad():
            outputs = self.forward(features)
        if self.task == "classification":
            inference = self._format_classification_inference(outputs)
            return torch.tensor(inference.predictions, device=outputs.device)
        return self._extract_predictions(outputs)

    def predict_scores(self, batch: ModelBatch) -> torch.Tensor:
        """Generate prediction scores for a batch.

        For classification this returns softmax probabilities. For other tasks
        it returns the raw model outputs unchanged.
        """
        features, _targets, _metadata = batch
        with torch.no_grad():
            outputs = self.forward(features)
        return self._extract_prediction_scores(outputs)

    def configure_optimizers(
        self,
        cfg: OptimizerConfiguration | None = None,
    ) -> torch.optim.Optimizer:
        """Create AdamW optimizer with configurable lr and weight decay.

        Args:
            cfg: OmegaConf config (contains lr, weight_decay, etc.).

        Returns:
            Configured AdamW optimizer.
        """
        lr = self.lr
        wd = self.weight_decay

        if cfg is not None:
            if cfg.learning_rate is not None:
                lr = cfg.learning_rate
            if cfg.weight_decay is not None:
                wd = cfg.weight_decay

        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=wd)

    def _compute_loss(
        self, outputs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute loss with task-aware handling."""
        if self.task == "classification":
            # targets are int class labels
            if targets.dtype in (torch.float32, torch.float64):
                targets = targets.long()
            return self._loss_fn(outputs, targets)
        elif self.task == "forecasting":
            return self._loss_fn(outputs, targets.float())
        elif self.task == "anomaly":
            # Reconstruction: output should match input features
            return self._loss_fn(outputs, targets.float())
        else:
            msg = f"Unknown task: {self.task!r}"
            raise ValueError(msg)

    def loss_from_outputs(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute task loss for outputs already produced by the model."""
        return self._compute_loss(outputs, targets)

    def _extract_predictions(self, outputs: torch.Tensor) -> torch.Tensor:
        """Extract predictions from raw model output."""
        if self.task == "classification":
            return outputs.argmax(dim=-1)
        else:
            return outputs

    def _extract_prediction_scores(self, outputs: torch.Tensor) -> torch.Tensor:
        """Extract score-like outputs for metric computation."""
        if self.task == "classification":
            return torch.softmax(outputs, dim=-1)
        return outputs

    def _format_classification_inference(
        self,
        outputs: torch.Tensor,
    ) -> ClassificationInference:
        from offshore_dl.evaluation.classification_evaluation import (
            ClassificationInference,
        )
        from offshore_dl.evaluation.classification_scores import (
            AucPrInputError,
            ClassificationScoreArtifact,
            ClassificationScoreKind,
            canonical_auc_pr_labels,
            validated_score_matrix,
        )

        if self.task != "classification":
            raise AucPrInputError(
                "prediction_scores",
                "classification output requires a classification model",
            )
        logits = validated_score_matrix(outputs.detach().cpu().numpy())
        labels = (
            tuple(range(len(logits.T)))
            if self.class_labels is None
            else canonical_auc_pr_labels(
                self.class_labels,
                "score_column_labels",
            )
        )
        if logits.shape[1] != len(labels):
            raise AucPrInputError(
                "prediction_scores",
                "score column count mismatch",
            )
        predictions = np.asarray(labels, dtype=np.int64)[np.argmax(logits, axis=1)]
        predictions.setflags(write=False)
        return ClassificationInference(
            predictions,
            ClassificationScoreArtifact.from_values(
                logits,
                labels,
                ClassificationScoreKind.LOGITS,
            ),
        )

    def infer_classification(
        self,
        features: torch.Tensor,
    ) -> ClassificationInference:
        with torch.no_grad():
            return self._format_classification_inference(self.forward(features))

    def evaluate_classification(
        self,
        features: torch.Tensor,
        observations: ClassificationObservations,
    ) -> ClassificationEvaluation:
        from offshore_dl.evaluation.classification_evaluation import (
            ClassificationEvaluation,
        )
        from offshore_dl.evaluation.event_detection import canonical_class_label_array
        from offshore_dl.evaluation.metrics import MetricRegistry
        from offshore_dl.evaluation.scalar_metric import metric_payload

        inference = self.infer_classification(features)
        targets = canonical_class_label_array(observations.targets, "targets")
        metrics = MetricRegistry.compute_classification(
            inference.predictions,
            targets,
            class_labels=observations.class_labels,
            instance_ids=observations.instance_ids,
        )
        return ClassificationEvaluation(
            observations,
            inference,
            metric_payload(metrics),
        )


def instance_normalize(
    x: torch.Tensor, eps: float = 1e-5, clamp_val: float = INSTANCE_NORM_CLAMP_VALUE
) -> torch.Tensor:
    """Per-sample z-score normalization along the sequence dimension.

    Prevents numerical instability from wide-ranging raw sensor values.
    Model-internal so it doesn't leak across CV folds.

    Args:
        x: ``(B, L, n_vars)`` input tensor.
        eps: Minimum std to avoid division by zero.
        clamp_val: Clamp normalized values to ``[-clamp_val, clamp_val]``.

    Returns:
        Normalized tensor of same shape.
    """
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True).clamp(min=eps)
    x = (x - mean) / std
    return x.clamp(-clamp_val, clamp_val)


def normalize_raw_sequence_or_keep_features(
    x: torch.Tensor,
    feature_length_threshold: int = FEATURE_MATRIX_LENGTH_THRESHOLD,
) -> torch.Tensor:
    if x.ndim == 3 and x.shape[1] <= feature_length_threshold:
        return x
    return instance_normalize(x)


def model_summary(model: nn.Module) -> dict:
    """Compute model summary statistics.

    Args:
        model: Any nn.Module.

    Returns:
        Dict with param_count, trainable_params, model_size_mb.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Size in MB (float32 = 4 bytes per param)
    size_mb = total * 4 / (1024 * 1024)

    return {
        "param_count": total,
        "trainable_params": trainable,
        "model_size_mb": round(size_mb, 4),
    }
