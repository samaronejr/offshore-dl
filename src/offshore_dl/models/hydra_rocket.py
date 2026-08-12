from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import Protocol, final, runtime_checkable

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from typing_extensions import override

from offshore_dl.evaluation.classification_evaluation import (
    ClassificationEvaluation,
    ClassificationInference,
    ClassificationObservations,
)
from offshore_dl.evaluation._classification_score_math import (
    macro_average_precision_statistics,
)
from offshore_dl.evaluation.classification_scores import (
    ClassificationScoreArtifact,
    ClassificationScoreKind,
    canonical_auc_pr_labels,
    validated_score_matrix,
)
from offshore_dl.evaluation.event_detection import canonical_class_label_array
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import metric_payload
from offshore_dl.models.base import BaseModel, FixedFitBatch, OptimizerConfiguration


@dataclass(frozen=True, slots=True)
class HydraRocketSpecification:
    n_kernels: int = 8192
    random_state: int = 42


class _HydraClassifier(Protocol):
    classes_: NDArray[np.generic]

    def fit(
        self,
        features: NDArray[np.float32],
        targets: NDArray[np.int64],
    ) -> _HydraClassifier: ...

    def predict_proba(
        self,
        features: NDArray[np.float32],
    ) -> NDArray[np.generic]: ...


class _HydraFactory(Protocol):
    def __call__(
        self,
        *,
        n_kernels: int,
        random_state: int,
    ) -> _HydraClassifier: ...


@runtime_checkable
class _HydraModule(Protocol):
    MultiRocketHydraClassifier: _HydraFactory


def _to_numpy(value: torch.Tensor | NDArray[np.generic]) -> NDArray[np.generic]:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def fit_evaluate_hydra_classification(
    specification: HydraRocketSpecification,
    train_features: torch.Tensor | NDArray[np.generic],
    train_targets: torch.Tensor | NDArray[np.generic],
    evaluation_features: torch.Tensor | NDArray[np.generic],
    observations: ClassificationObservations,
) -> ClassificationEvaluation:
    canonical_train_targets = canonical_class_label_array(
        _to_numpy(train_targets),
        "train_targets",
    )
    try:
        module: ModuleType = import_module(
            "aeon.classification.convolution_based"
        )
    except ImportError as error:
        message = (
            "aeon is required for HydraROCKET. Add aeon to the offshore-dl "
            "environment before running HydraROCKET evaluation."
        )
        raise ImportError(message) from error

    if not isinstance(module, _HydraModule):
        message = "aeon HydraROCKET classifier is unavailable."
        raise ImportError(message)
    classifier = module.MultiRocketHydraClassifier(
        n_kernels=specification.n_kernels,
        random_state=specification.random_state,
    )
    _ = classifier.fit(
        np.asarray(_to_numpy(train_features), dtype=np.float32),
        canonical_train_targets,
    )
    score_column_labels = canonical_auc_pr_labels(
        np.asarray(classifier.classes_).copy(),
        "score_column_labels",
    )
    probability_values = validated_score_matrix(
        classifier.predict_proba(
            np.asarray(_to_numpy(evaluation_features), dtype=np.float32)
        )
    )
    statistics = macro_average_precision_statistics(
        observations.targets,
        observations.class_labels,
        probability_values,
        score_column_labels,
    )
    probabilities = probability_values
    predictions = np.asarray(score_column_labels, dtype=np.int64)[
        np.argmax(probabilities, axis=1)
    ]
    predictions.setflags(write=False)
    inference = ClassificationInference(
        predictions,
        ClassificationScoreArtifact.from_values(
            probabilities,
            score_column_labels,
            ClassificationScoreKind.PROBABILITIES,
        ),
    )
    targets = canonical_class_label_array(observations.targets, "targets")
    metrics = MetricRegistry.compute_classification(
        predictions,
        targets,
        class_labels=observations.class_labels,
        instance_ids=observations.instance_ids,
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
    return ClassificationEvaluation(
        observations,
        inference,
        metric_payload(metrics),
    )


@final
class HydraRocketModel(BaseModel):
    def __init__(
        self,
        task: str = "classification",
        n_vars: int = 1,
        n_classes: int = 10,
        n_kernels: int = 8192,
        random_state: int = 42,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        if task != "classification":
            message = "HydraRocketModel only supports classification tasks."
            raise ValueError(message)
        super().__init__(
            task=task,
            n_vars=n_vars,
            loss_type="ce",
            class_weights=class_weights,
        )
        self.n_classes = n_classes
        self.n_kernels = n_kernels
        self.random_state = random_state
        self._dummy_param = nn.Parameter(torch.zeros(1), requires_grad=False)

    def fit(
        self,
        train_features: torch.Tensor | NDArray[np.generic],
        train_targets: torch.Tensor | NDArray[np.generic],
    ) -> HydraRocketModel:
        del train_features, train_targets
        raise NotImplementedError(
            "Use fit_evaluate_hydra_classification for HydraROCKET fitting and scoring."
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        del x
        raise NotImplementedError(
            "Use fit_evaluate_hydra_classification for HydraROCKET fitting and scoring."
        )

    @override
    def training_step(self, batch: FixedFitBatch) -> torch.Tensor:
        del batch
        raise NotImplementedError(
            "HydraROCKET has no gradient-based training step."
        )

    @override
    def configure_optimizers(
        self,
        cfg: OptimizerConfiguration | None = None,
    ) -> torch.optim.Optimizer:
        del cfg
        raise NotImplementedError("HydraROCKET has no optimizer.")
