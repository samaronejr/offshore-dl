"""Mantis foundation model for time-series classification.

Uses Mantis (Feofanov et al., 2025) as a frozen feature extractor
with a Random Forest classification head. Architecturally similar
to TiRexClassifier.

Requires: pip install mantis-fm (or from github.com/vfeofanov/mantis)
"""

from __future__ import annotations

import logging
import time
from importlib import import_module
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

from offshore_dl.evaluation.aggregation import (
    aggregate_scalar_fold_metrics,
    format_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.classification_scores import AucPrInputError
from offshore_dl.evaluation.classification_evaluation import (
    ClassificationObservations,
    ClassificationSample,
    StandaloneClassificationResult,
    batch_instance_id_values,
)
from offshore_dl.models.tirex_classifier import (
    RandomForestModel,
    fit_evaluate_random_forest_classification_with_model,
    fit_random_forest,
)
from offshore_dl.utils.serialization import make_serializable_mapping

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from torch import Tensor


class _MantisEncoder(Protocol):
    def encode(
        self,
        batch: Tensor,
        /,
    ) -> Tensor | NDArray[np.generic]: ...


@runtime_checkable
class _MantisApi(Protocol):
    def load_pretrained(self, /) -> _MantisEncoder: ...


_mantis_api: _MantisApi | None = None
try:
    candidate = import_module("mantis")
    if not isinstance(candidate, _MantisApi):
        raise TypeError("mantis module does not expose load_pretrained()")
    _mantis_api = candidate
except ImportError:
    pass

_MANTIS_AVAILABLE = _mantis_api is not None


def is_available() -> bool:
    """Check if Mantis dependencies are installed."""
    return _MANTIS_AVAILABLE


class MantisClassifier:
    """Mantis frozen encoder + Random Forest classifier.

    Two-stage pipeline (mirrors TiRexClassifier):
    1. Extract embeddings from Mantis frozen encoder
    2. Train sklearn RandomForestClassifier on embeddings

    Not a BaseModel subclass — this is a standalone pipeline that
    extracts embeddings from a frozen Mantis model and trains a
    scikit-learn Random Forest on top.

    Args:
        n_classes: Number of output classes.
        n_vars: Number of input variables (sensor channels).
        window_size: Input sequence length.
        n_estimators: Number of RF trees. Default 500.
        batch_size: Batch size for embedding extraction.
        device: torch device string.
    """

    _class_labels: tuple[int, ...]

    def __init__(
        self,
        n_classes: int = 10,
        n_vars: int = 27,
        window_size: int = 14,
        n_estimators: int = 500,
        batch_size: int = 256,
        device: str = "cpu",
    ) -> None:
        if not _MANTIS_AVAILABLE:
            raise ImportError(
                "Mantis is not installed. "
                "Install via: pip install mantis-fm  "
                "or see https://github.com/vfeofanov/mantis"
            )
        self.n_classes = n_classes
        self.n_vars = n_vars
        self.window_size = window_size
        self.n_estimators: int = n_estimators
        self.batch_size = batch_size
        self.device = device
        self._class_labels = tuple(range(n_classes))

        self._encoder: _MantisEncoder | None = None
        self._rf: RandomForestModel | None = None
        self._emb_dim: int | None = None

    def _load_encoder(self) -> None:
        """Lazy-load Mantis pre-trained encoder."""
        if self._encoder is not None:
            return
        mantis_api = _mantis_api
        if mantis_api is None:
            raise RuntimeError("Mantis became unavailable after initialization")
        self._encoder = mantis_api.load_pretrained()
        logger.info("Mantis encoder loaded on %s", self.device)

    def extract_all_embeddings(
        self,
        dataset: Dataset[ClassificationSample],
        indices: list[int] | NDArray[np.generic],
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        """Extract Mantis embeddings for all samples in indices.

        Args:
            dataset: ThreeWDataset or compatible dataset with
                ``__getitem__`` returning (features, label, *extra).
            indices: Sample indices to extract.

        Returns:
            Tuple of (embeddings, labels) arrays.
        """
        import torch

        self._load_encoder()
        encoder = self._encoder
        if encoder is None:
            raise RuntimeError("Mantis encoder failed to initialize")

        n = len(indices)
        all_embeddings: list[np.ndarray] = []
        all_labels: list[int] = []

        logger.info(
            "Extracting Mantis embeddings for %d samples (batch_size=%d)…",
            n, self.batch_size,
        )
        start = time.time()

        for batch_start in range(0, n, self.batch_size):
            batch_end = min(batch_start + self.batch_size, n)
            batch_indices = indices[batch_start:batch_end]

            windows = []
            labels = []
            for idx in batch_indices:
                item = dataset[idx]
                feat, label = item[0], item[1]
                windows.append(feat)
                labels.append(label)

            batch_tensor = torch.stack(windows).to(self.device)  # (B, W, n_vars)

            with torch.no_grad():
                embeddings = encoder.encode(batch_tensor)
                if isinstance(embeddings, torch.Tensor):
                    embedding_array = np.asarray(
                        embeddings.cpu().numpy(),
                        dtype=np.float32,
                    )
                else:
                    embedding_array = embeddings.astype(np.float32, copy=False)

            all_embeddings.append(embedding_array)
            all_labels.extend(labels)

            if (batch_start + self.batch_size) % (self.batch_size * 50) == 0:
                elapsed = time.time() - start
                pct = 100 * batch_end / n
                logger.info(
                    "  … %d / %d (%.0f%%) — %.1fs", batch_end, n, pct, elapsed,
                )

        elapsed = time.time() - start
        embeddings_arr = np.concatenate(all_embeddings, axis=0).astype(np.float32)
        labels_arr = np.array(all_labels)
        self._emb_dim = embeddings_arr.shape[1]

        logger.info(
            "Mantis embeddings extracted: (%d, %d) in %.1fs",
            embeddings_arr.shape[0], embeddings_arr.shape[1], elapsed,
        )
        return embeddings_arr, labels_arr

    def fit(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic],
    ) -> None:
        """Train Random Forest on extracted embeddings."""
        logger.info(
            "Training Random Forest (n_estimators=%d) on (%d, %d)…",
            self.n_estimators, X.shape[0], X.shape[1],
        )
        start = time.time()
        classifier = fit_random_forest(
            {
                "n_estimators": self.n_estimators,
                "max_depth": 20,
                "min_samples_split": 2,
                "min_samples_leaf": 5,
                "max_features": "sqrt",
                "class_weight": "balanced",
                "n_jobs": -1,
                "random_state": 42,
            },
            X,
            y,
        )
        self._rf = classifier
        elapsed = time.time() - start
        logger.info("Random Forest trained in %.1fs", elapsed)

    def predict(self, X: NDArray[np.generic]) -> NDArray[np.int64]:
        """Predict classes from embeddings."""
        if self._rf is None:
            raise AucPrInputError("classifier", "fit required before prediction")
        return np.asarray(self._rf.predict(X), dtype=np.int64)

    def predict_proba(self, X: NDArray[np.generic]) -> NDArray[np.float64]:
        if self._rf is None:
            raise AucPrInputError("classifier", "fit required before prediction")
        probabilities = self._rf.predict_proba(X)
        if isinstance(probabilities, list):
            raise AucPrInputError(
                "prediction_scores",
                "single-output classifier probabilities required",
            )
        return np.asarray(probabilities, dtype=np.float64)

    def run(
        self,
        dataset: Dataset[ClassificationSample],
        train_indices: NDArray[np.int64],
        val_indices: NDArray[np.int64],
    ) -> StandaloneClassificationResult:
        """Full pipeline: extract embeddings -> train RF -> evaluate.

        Args:
            dataset: Dataset with ``__getitem__`` returning (features, label, *extra).
            train_indices: Indices for training split.
            val_indices: Indices for validation split.

        Returns:
            Results dict with aggregate metrics matching TiRexClassifier output shape.
        """
        logger.info(
            "Mantis classification: extracting embeddings "
            "(train=%d, val=%d)",
            len(train_indices), len(val_indices),
        )

        X_train, y_train = self.extract_all_embeddings(dataset, train_indices)
        X_val, y_val = self.extract_all_embeddings(dataset, val_indices)

        classes = self._class_labels
        val_instance_ids: list[str | None] = []
        for idx in val_indices:
            metadata = dataset[int(idx)][2]
            val_instance_ids.extend(batch_instance_id_values(metadata, 1))
        instance_ids = (
            None
            if val_instance_ids
            and all(instance_id is None for instance_id in val_instance_ids)
            else np.asarray(val_instance_ids, dtype=object)
        )
        fitted = fit_evaluate_random_forest_classification_with_model(
            {
                "n_estimators": self.n_estimators,
                "max_depth": 20,
                "min_samples_split": 2,
                "min_samples_leaf": 5,
                "max_features": "sqrt",
                "class_weight": "balanced",
                "n_jobs": -1,
                "random_state": 42,
            },
            X_train,
            y_train,
            X_val,
            ClassificationObservations(
                targets=y_val,
                class_labels=classes,
                instance_ids=instance_ids,
            ),
        )
        self._rf = fitted.classifier
        evaluation = fitted.evaluation
        metric_payload = make_serializable_mapping(evaluation.metrics)
        metric_results = {
            name: read_direct_metric(metric_payload, name)
            for name in ("accuracy", "f1_macro", "f1_weighted", "auc_pr")
        }
        edr_result = read_direct_metric(metric_payload, "edr")
        class_detection_result = read_direct_metric(
            metric_payload,
            "class_detection_rate",
        )

        logger.info(
            "Mantis classification: acc=%s, f1_macro=%s, "
            "f1_weighted=%s, auc_pr=%s, edr=%s, class_detection_rate=%s",
            format_metric(metric_results["accuracy"], precision=4),
            format_metric(metric_results["f1_macro"], precision=4),
            format_metric(metric_results["f1_weighted"], precision=4),
            format_metric(metric_results["auc_pr"], precision=4),
            format_metric(edr_result, precision=4),
            format_metric(class_detection_result, precision=4),
        )

        return {
            "metrics": metric_payload,
            "aggregate": aggregate_scalar_fold_metrics(
                [{"metrics": metric_payload}]
            ),
            "n_folds": 1,
            "embedding_dim": self._emb_dim,
            "n_estimators": self.n_estimators,
        }
