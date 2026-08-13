"""MOMENT foundation model for time-series classification.

Uses MOMENT (Goswami et al., 2024) as a frozen feature extractor
with optional LoRA fine-tuning, plus a classification head.

Requires: pip install momentfm
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from numpy.typing import NDArray

from offshore_dl.evaluation.classification_evaluation import (
    collated_classification_loader,
)
from offshore_dl.evaluation._classification_score_math import (
    macro_average_precision_statistics,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.utils.serialization import make_serializable_mapping

if TYPE_CHECKING:
    import torch
    from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class MomentClassificationResult(TypedDict):
    predictions: NDArray[np.int64]
    targets: NDArray[np.int64]
    metrics: JsonObject


_MOMENT_AVAILABLE = False
try:
    from momentfm import MOMENTPipeline

    _MOMENT_AVAILABLE = True
except ImportError:
    pass


def is_available() -> bool:
    """Check if momentfm dependencies are installed."""
    return _MOMENT_AVAILABLE


class MomentClassifier:
    """MOMENT embeddings + classification head.

    Three-stage fine-tuning (Goswami et al.):
    1. Linear probe: freeze encoder, train classification head only
    2. LoRA fine-tuning: add LoRA adapters (rank=4), train with lower LR
    3. Full fine-tuning: unfreeze all (optional, usually not needed)

    Args:
        n_classes: Number of output classes.
        n_vars: Number of input variables (channels).
        window_size: Input sequence length.
        model_name: HuggingFace model ID. Default "AutonLab/MOMENT-1-large".
        mode: "linear_probe", "lora", or "full". Default "linear_probe".
        lora_rank: LoRA rank. Default 4.
    """

    _class_labels: tuple[int, ...]

    def __init__(
        self,
        n_classes: int = 10,
        n_vars: int = 27,
        window_size: int = 14,
        model_name: str = "AutonLab/MOMENT-1-large",
        mode: str = "linear_probe",
        lora_rank: int = 4,
    ) -> None:
        if not _MOMENT_AVAILABLE:
            raise ImportError("MOMENT not installed. Run: pip install momentfm")
        self.n_classes = n_classes
        self.n_vars = n_vars
        self.window_size = window_size
        self.model_name = model_name
        self.mode = mode
        self.lora_rank = lora_rank
        self._class_labels = tuple(range(n_classes))
        self._model = None

    def _load_model(self) -> None:
        """Lazy-load MOMENT model."""
        if self._model is not None:
            return

        self._model = MOMENTPipeline.from_pretrained(
            self.model_name,
            model_kwargs={
                "task_name": "classification",
                "n_channels": self.n_vars,
                "num_class": self.n_classes,
            },
        )
        self._model.init()

        if self.mode == "linear_probe":
            # Freeze encoder, only train head
            for name, param in self._model.named_parameters():
                if "head" not in name.lower() and "classifier" not in name.lower():
                    param.requires_grad = False

        logger.info("MOMENT loaded: %s (mode=%s)", self.model_name, self.mode)

    def run(
        self,
        dataset: Dataset[tuple[torch.Tensor, int, dict[str, str]]],
        train_indices: Sequence[int],
        val_indices: Sequence[int],
        epochs: int = 50,
        batch_size: int = 64,
        lr: float = 1e-4,
        device: str = "cpu",
    ) -> MomentClassificationResult:
        """Train and evaluate MOMENT classifier.

        Returns dict with predictions, targets, metrics.
        """
        import torch
        from torch.utils.data import Subset

        from offshore_dl.evaluation.classification_evaluation import (
            batch_instance_id_values,
            instance_id_array,
        )
        from offshore_dl.evaluation.event_detection import (
            canonical_class_label_array,
        )

        self._load_model()
        model = self._model.to(device)

        # Create data loaders
        train_subset = Subset(dataset, train_indices)
        val_subset = Subset(dataset, val_indices)

        train_loader = collated_classification_loader(
            train_subset, len(train_indices), batch_size, True
        )
        val_loader = collated_classification_loader(
            val_subset, len(val_indices), batch_size, False
        )

        # Train
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
        )
        criterion = torch.nn.CrossEntropyLoss()

        for epoch in range(epochs):
            model.train()
            for features, targets, _meta in train_loader:
                features = features.to(device)
                targets = targets.to(device).long()

                optimizer.zero_grad()
                output = model(features)
                logits = output.logits
                if not isinstance(logits, torch.Tensor):
                    raise TypeError("MOMENT classification logits must be a tensor")
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()

        # Evaluate
        model.eval()
        all_preds: list[torch.Tensor] = []
        all_targets: list[torch.Tensor] = []
        all_scores: list[torch.Tensor] = []
        all_instance_ids: list[str | None] = []
        with torch.no_grad():
            for features, targets, metadata in val_loader:
                features = features.to(device)
                output = model(features)
                logits = output.logits
                if not isinstance(logits, torch.Tensor):
                    raise TypeError("MOMENT classification logits must be a tensor")
                preds = logits.argmax(dim=-1)
                all_preds.append(preds.cpu())
                all_targets.append(targets)
                all_scores.append(logits.cpu())
                all_instance_ids.extend(
                    batch_instance_id_values(metadata, int(targets.shape[0]))
                )

        predictions = canonical_class_label_array(
            torch.cat(all_preds).numpy(),
            "predictions",
        )
        targets = canonical_class_label_array(
            torch.cat(all_targets).numpy(),
            "targets",
        )
        prediction_scores = np.asarray(torch.cat(all_scores).numpy())
        class_labels = self._class_labels

        metrics = MetricRegistry.compute_classification(
            predictions,
            targets,
            instance_ids=instance_id_array(all_instance_ids),
            class_labels=class_labels,
        )
        auc_pr = macro_average_precision_statistics(
            targets,
            class_labels,
            prediction_scores,
            class_labels,
        )
        metrics.update(
            {
                "auc_pr": auc_pr.value,
                "auc_pr_valid": auc_pr.value is not None,
                "auc_pr_expected_class_count": auc_pr.expected_count,
                "auc_pr_valid_class_count": auc_pr.valid_count,
                "auc_pr_coverage": auc_pr.coverage,
                "auc_pr_unavailable_reason": auc_pr.reason,
            }
        )
        return {
            "predictions": predictions,
            "targets": targets,
            "metrics": make_serializable_mapping(metrics),
        }
