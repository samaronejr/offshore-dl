"""TiRex zero-shot classification via embedding extraction.

Uses TiRex as a frozen feature extractor following Auer et al. (2025):
"Pre-trained Forecasting Models: Strong Zero-Shot Feature Extractors
for Time Series Classification."

Pipeline:
1. Feed each sensor channel through TiRex → hidden states (12 layers × 512 dim)
2. Mean-pool over sequence (tokens) dimension
3. Concatenate all layers → per-channel embedding (6144D)
4. Mean-pool across sensor channels → final embedding (6144D)
5. Train a Random Forest on the embeddings

This is NOT a neural network classifier — it uses sklearn RF on frozen
TiRex embeddings.  The ``run()`` method handles the full pipeline.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from offshore_dl.evaluation.aggregation import (
    aggregate_scalar_fold_metrics,
    format_metric,
    read_direct_metric,
)
from offshore_dl.evaluation._classification_score_math import (
    macro_average_precision_statistics,
)
from offshore_dl.evaluation.classification_scores import (
    AucPrInputError,
    ClassificationScoreArtifact,
    ClassificationScoreKind,
    canonical_auc_pr_labels,
    validated_score_matrix,
)
from offshore_dl.evaluation.classification_evaluation import (
    ClassificationEvaluation,
    ClassificationInference,
    ClassificationObservations,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import metric_payload
from offshore_dl.training.hpo_random_forest_schema import RandomForestKwargs
if TYPE_CHECKING:
    from offshore_dl.evaluation.classification_evaluation import (
        ClassificationSample,
        StandaloneClassificationResult,
    )

logger = logging.getLogger(__name__)

_TIREX_AVAILABLE = False
try:
    from tirex import load_model as _tirex_load_model

    _TIREX_AVAILABLE = True
except ImportError:
    pass


def is_available() -> bool:
    """Check if TiRex dependencies are installed."""
    return _TIREX_AVAILABLE


@runtime_checkable
class RandomForestModel(Protocol):
    @property
    def classes_(
        self,
    ) -> NDArray[np.generic] | list[NDArray[np.generic]]: ...

    def fit(
        self,
        features: NDArray[np.generic],
        targets: NDArray[np.generic],
        /,
    ) -> RandomForestModel: ...

    def predict_proba(
        self,
        features: NDArray[np.generic],
        /,
    ) -> NDArray[np.generic] | list[NDArray[np.generic]]: ...

    def predict(
        self,
        features: NDArray[np.generic],
        /,
    ) -> NDArray[np.generic]: ...


class _RandomForestConstructor(Protocol):
    def __call__(
        self,
        *,
        n_estimators: int,
        max_depth: int | None,
        min_samples_split: int = ...,
        min_samples_leaf: int = ...,
        max_features: str | int | float | None = ...,
        class_weight: str | None = ...,
        n_jobs: int | None = ...,
        random_state: int | None = ...,
    ) -> RandomForestModel: ...


@runtime_checkable
class _SklearnEnsemble(Protocol):
    RandomForestClassifier: _RandomForestConstructor


def _load_random_forest_constructor() -> _RandomForestConstructor:
    module = import_module("sklearn.ensemble")
    if not isinstance(module, _SklearnEnsemble):
        raise ImportError("sklearn.ensemble.RandomForestClassifier is unavailable")
    return module.RandomForestClassifier


_RANDOM_FOREST_CONSTRUCTOR: Final[_RandomForestConstructor] = (
    _load_random_forest_constructor()
)


@dataclass(frozen=True, slots=True)
class FittedRandomForestEvaluation:
    evaluation: ClassificationEvaluation
    classifier: RandomForestModel


def fit_random_forest(
    classifier_kwargs: RandomForestKwargs,
    training_features: NDArray[np.generic],
    training_targets: NDArray[np.generic],
) -> RandomForestModel:
    classifier = _RANDOM_FOREST_CONSTRUCTOR(
        n_estimators=classifier_kwargs["n_estimators"],
        max_depth=classifier_kwargs["max_depth"],
        min_samples_split=classifier_kwargs["min_samples_split"],
        min_samples_leaf=classifier_kwargs["min_samples_leaf"],
        max_features=classifier_kwargs["max_features"],
        class_weight=classifier_kwargs["class_weight"],
        n_jobs=classifier_kwargs["n_jobs"],
        random_state=classifier_kwargs["random_state"],
    )
    _ = classifier.fit(training_features, training_targets)
    return classifier


def fit_evaluate_random_forest_classification_with_model(
    classifier_kwargs: RandomForestKwargs,
    training_features: NDArray[np.generic],
    training_targets: NDArray[np.generic],
    evaluation_features: NDArray[np.generic],
    observations: ClassificationObservations,
) -> FittedRandomForestEvaluation:
    classifier = fit_random_forest(
        classifier_kwargs,
        training_features,
        training_targets,
    )
    classes = classifier.classes_
    probabilities = classifier.predict_proba(evaluation_features)
    if isinstance(probabilities, list):
        raise AucPrInputError(
            "prediction_scores",
            "single-output classifier probabilities required",
        )
    if isinstance(classes, list):
        raise AucPrInputError(
            "score_column_labels",
            "single-output classifier classes required",
        )
    values = np.asarray(probabilities)
    labels = canonical_auc_pr_labels(classes, "score_column_labels")
    targets = np.asarray(observations.targets)
    statistics = macro_average_precision_statistics(
        targets,
        observations.class_labels,
        values,
        labels,
    )
    score_values = validated_score_matrix(values)
    target_values = targets.astype(np.int64, copy=False)
    predictions = np.asarray(labels, dtype=np.int64)[
        np.argmax(score_values, axis=1)
    ]
    predictions.setflags(write=False)
    inference = ClassificationInference(
        predictions,
        ClassificationScoreArtifact.from_values(
            score_values,
            labels,
            ClassificationScoreKind.PROBABILITIES,
        ),
    )
    metrics = MetricRegistry.compute_classification(
        predictions,
        target_values,
        class_labels=observations.class_labels,
        instance_ids=observations.instance_ids,
    )
    metrics.update({
        "auc_pr": statistics.value,
        "auc_pr_valid": statistics.value is not None,
        "auc_pr_expected_class_count": statistics.expected_count,
        "auc_pr_valid_class_count": statistics.valid_count,
        "auc_pr_coverage": statistics.coverage,
        "auc_pr_unavailable_reason": statistics.reason,
    })
    return FittedRandomForestEvaluation(
        ClassificationEvaluation(
            observations,
            inference,
            metric_payload(metrics),
        ),
        classifier,
    )


def fit_evaluate_random_forest_classification(
    classifier_kwargs: RandomForestKwargs,
    training_features: NDArray[np.generic],
    training_targets: NDArray[np.generic],
    evaluation_features: NDArray[np.generic],
    observations: ClassificationObservations,
) -> ClassificationEvaluation:
    return fit_evaluate_random_forest_classification_with_model(
        classifier_kwargs,
        training_features,
        training_targets,
        evaluation_features,
        observations,
    ).evaluation


class TiRexClassifier:
    """TiRex embedding + Random Forest classifier for 3W.

    Not a BaseModel subclass — this is a standalone pipeline that
    extracts embeddings from a frozen TiRex model and trains a
    scikit-learn Random Forest on top.

    Args:
        n_vars: Number of input sensors (channels).
        n_classes: Number of output classes.
        max_context: Max context length for TiRex.
        n_estimators: Number of RF trees.
        batch_size: Batch size for embedding extraction.
        device: torch device.
    """

    _class_labels: tuple[int, ...]

    def __init__(
        self,
        n_vars: int = 27,
        n_classes: int = 10,
        max_context: int = 512,
        n_estimators: int = 500,
        batch_size: int = 64,
        device: str = "cuda",
    ) -> None:
        if not _TIREX_AVAILABLE:
            msg = (
                "TiRex is not installed. Requires GPU with CUDA ≥8.0. "
                "Install via: pip install git+https://github.com/NX-AI/tirex"
            )
            raise ImportError(msg)

        self.n_vars = n_vars
        self.n_classes = n_classes
        self.max_context = max_context
        self.n_estimators: int = n_estimators
        self.batch_size = batch_size
        self.device = device
        self._class_labels = tuple(range(n_classes))

        self._tirex = None
        self._rf: RandomForestModel | None = None
        self._emb_dim: int | None = None

    def _load_tirex(self) -> None:
        """Lazy-load TiRex model."""
        if self._tirex is None:
            self._tirex = _tirex_load_model("NX-AI/TiRex")
            self._tirex.eval()
            self._tirex = self._tirex.to(self.device)
            logger.info("TiRex model loaded on %s", self.device)

    @torch.no_grad()
    def _extract_embeddings_batch(
        self, windows: torch.Tensor,
    ) -> np.ndarray:
        """Extract TiRex embeddings for a batch of multivariate windows.

        Args:
            windows: ``(batch, window_size, n_vars)`` tensor.

        Returns:
            Embeddings array ``(batch, emb_dim)`` — mean-pooled across
            channels and layers.
        """
        self._load_tirex()
        batch_size, window_size, n_vars = windows.shape

        # Reshape all channels into one big batch for a single _embed_context call
        # (batch, window, n_vars) → (batch * n_vars, window)
        all_channels = windows.permute(0, 2, 1).reshape(-1, window_size).to(self.device)

        # Truncate to max context
        if all_channels.shape[1] > self.max_context:
            all_channels = all_channels[:, -self.max_context:]

        # Process all channels at once in sub-batches to avoid OOM
        # TiRex handles batches well — use larger sub-batches
        ch_batch_size = min(256, all_channels.shape[0])
        all_hidden = []
        for start in range(0, all_channels.shape[0], ch_batch_size):
            end = min(start + ch_batch_size, all_channels.shape[0])
            hidden = self._tirex._embed_context(all_channels[start:end])
            # hidden: (sub_batch, tokens, layers, hidden_dim)
            # Mean pool over tokens → (sub_batch, layers, hidden_dim)
            pooled = hidden.mean(dim=1)
            # L2 normalize per layer
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            # Concat layers → (sub_batch, layers*hidden_dim)
            flat = pooled.reshape(end - start, -1)
            all_hidden.append(flat)

        # (batch * n_vars, emb_dim_per_channel)
        all_flat = torch.cat(all_hidden, dim=0)

        # Reshape back: (batch, n_vars, emb_dim_per_channel)
        emb_per_ch = all_flat.reshape(batch_size, n_vars, -1)

        # Mean pool across channels → (batch, emb_dim)
        embedding = emb_per_ch.mean(dim=1)

        return embedding.cpu().numpy()

    def extract_all_embeddings(
        self,
        dataset: Dataset[ClassificationSample],
        indices: list[int] | NDArray[np.generic],
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        """Extract embeddings for all samples in indices.

        Args:
            dataset: ThreeWDataset or ThreeWFeatureDataset.
            indices: Sample indices to extract.

        Returns:
            Tuple of (embeddings, labels) arrays.
        """
        n = len(indices)
        all_embeddings = []
        all_labels = []

        logger.info(
            "Extracting TiRex embeddings for %d samples (batch_size=%d)…",
            n, self.batch_size,
        )
        start = time.time()

        for batch_start in range(0, n, self.batch_size):
            batch_end = min(batch_start + self.batch_size, n)
            batch_indices = indices[batch_start:batch_end]

            windows = []
            labels = []
            for idx in batch_indices:
                feat, label, _ = dataset[idx]
                windows.append(feat)
                labels.append(label)

            batch_tensor = torch.stack(windows)  # (B, W, n_vars)
            emb = self._extract_embeddings_batch(batch_tensor)
            all_embeddings.append(emb)
            all_labels.extend(labels)

            if (batch_start + self.batch_size) % (self.batch_size * 50) == 0:
                elapsed = time.time() - start
                pct = 100 * batch_end / n
                logger.info(
                    "  … %d / %d (%.0f%%) — %.1fs", batch_end, n, pct, elapsed,
                )

        elapsed = time.time() - start
        embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32)
        labels = np.array(all_labels)
        self._emb_dim = embeddings.shape[1]

        logger.info(
            "Embeddings extracted: (%d, %d) in %.1fs",
            embeddings.shape[0], embeddings.shape[1], elapsed,
        )
        return embeddings, labels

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

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Predict classes from embeddings."""
        if self._rf is None:
            raise AucPrInputError("classifier", "fit required before prediction")
        return np.asarray(self._rf.predict(X), dtype=np.int64)

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._rf is None:
            raise AucPrInputError("classifier", "fit required before prediction")
        probabilities = self._rf.predict_proba(X)
        if isinstance(probabilities, list):
            raise AucPrInputError(
                "prediction_scores",
                "single-output classifier probabilities required",
            )
        return validated_score_matrix(np.asarray(probabilities))

    def run(
        self,
        dataset: Dataset[ClassificationSample],
        train_indices: NDArray[np.int64],
        val_indices: NDArray[np.int64],
    ) -> StandaloneClassificationResult:
        """Full pipeline: extract embeddings → train RF → evaluate.

        Returns:
            Results dict with aggregate metrics.
        """
        from offshore_dl.evaluation.classification_evaluation import (
            ClassificationObservations,
            batch_instance_id_values,
        )
        from offshore_dl.utils.serialization import make_serializable_mapping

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
            "TiRex classification: acc=%s, f1_macro=%s, "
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
