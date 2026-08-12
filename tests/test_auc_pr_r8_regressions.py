from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from typing_extensions import override

from offshore_dl.evaluation.classification_evaluation import (
    ClassificationInference,
    ClassificationObservations,
    classification_evaluation_payload,
)
from offshore_dl.evaluation.classification_scores import (
    ClassificationScoreArtifact,
    ClassificationScoreKind,
)
from offshore_dl.evaluation.event_detection import EventDetectionInputError
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    ThreeWBenchmarkWitness,
    ThreeWFoldWitness,
    ThreeWPredictionMaterial,
)
from offshore_dl.evaluation.three_w_split_authority import (
    FoldIndices,
    ThreeWProducerPlan,
)
from offshore_dl.evaluation.scalar_metric import JsonValue
from offshore_dl.models.base import BaseModel
from offshore_dl.models.hydra_rocket import HydraRocketModel
from offshore_dl.training.experiment import ExperimentRunner, RunFoldResult
from offshore_dl.training.trainer import zero_cost_results


def _compatibility_prediction_plan() -> ThreeWProducerPlan:
    witness = ThreeWBenchmarkWitness(
        1,
        "0123456789abcdef" * 4,
        "1" * 64,
        "2" * 64,
        42,
        0.5,
        "stratified_group",
        1,
        "stratified_group",
        CLASS_LABELS,
        (10, 11),
        (12, 13),
        (ThreeWFoldWitness(0, (), (10, 11)),),
    )
    return ThreeWProducerPlan(
        witness,
        (10, 11, 12, 13),
        ("event-a", "101", "heldout-a", "heldout-b"),
        (0, 1),
        (1, 1),
        (2, 3),
        (FoldIndices(0, (), (0, 1)),),
    )


class _CompatibleHydraClassifier:
    classes_: NDArray[np.int64] = np.asarray([0, 1], dtype=np.int64)

    @staticmethod
    def predict_proba(features: NDArray[np.generic]) -> NDArray[np.float64]:
        targets = np.asarray(features[:, 0], dtype=np.int64)
        return np.eye(2, dtype=np.float64)[targets]


class _TargetEchoModel(BaseModel):
    def __init__(self) -> None:
        super().__init__(
            task="classification",
            n_vars=2,
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _PredictionMaterialCompatibilityProbe(ExperimentRunner):
    @classmethod
    def legacy_prediction_material(
        cls,
        plan: ThreeWProducerPlan,
        fold_results: Sequence[RunFoldResult],
        heldout_indices: list[int],
        heldout_probabilities: ClassificationScoreArtifact | None,
        heldout_targets: NDArray[np.generic] | Sequence[JsonValue],
    ) -> ThreeWPredictionMaterial:
        return cls._three_w_prediction_material(
            plan,
            fold_results,
            heldout_indices,
            heldout_probabilities,
            heldout_targets,
        )


@pytest.mark.parametrize("api_name", ["compute", "compute_classification"])
def test_public_metric_apis_leave_auc_unavailable(api_name: str) -> None:
    predictions = np.asarray([0, 1, 0, 1], dtype=np.int64)
    if api_name == "compute":
        metrics = MetricRegistry.compute(
            "classification",
            predictions,
            predictions,
            class_labels=(0, 1),
        )
    else:
        metrics = MetricRegistry.compute_classification(
            predictions,
            predictions,
            class_labels=(0, 1),
        )

    assert metrics["auc_pr"] is None
    assert metrics["auc_pr_valid"] is False


def test_public_one_hot_artifact_remains_inert() -> None:
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)
    forged = np.eye(2, dtype=np.float64)[targets]
    payload = classification_evaluation_payload(
        ClassificationInference(
            targets.copy(),
            ClassificationScoreArtifact.from_values(
                forged,
                (0, 1),
                ClassificationScoreKind.PROBABILITIES,
            ),
        ),
        ClassificationObservations(targets, (0, 1), None),
    )

    assert payload["auc_pr"] is None
    assert payload["auc_pr_valid"] is False


def test_public_constructor_projector_chain_cannot_certify_forged_one_hot() -> None:
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)
    forged = np.eye(2, dtype=np.float64)[targets]
    artifact = ClassificationScoreArtifact.from_values(
        forged,
        (0, 1),
        ClassificationScoreKind.PROBABILITIES,
    )
    inference = ClassificationInference(targets.copy(), artifact)

    payload = classification_evaluation_payload(
        inference,
        ClassificationObservations(targets, (0, 1), None),
    )

    assert payload["accuracy"] == 1.0
    assert payload["auc_pr"] is None
    assert payload["auc_pr_valid"] is False
    assert payload["auc_pr_unavailable_reason"] == "prediction_scores_unavailable"


def test_generic_caller_owned_model_cannot_authorize_target_echo_scores() -> None:
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)
    features = torch.as_tensor(np.eye(2, dtype=np.float32)[targets])
    model = _TargetEchoModel()

    evaluation = model.evaluate_classification(
        features,
        ClassificationObservations(targets, (0, 1), None),
    )

    assert evaluation.metrics["auc_pr"] is None
    assert evaluation.metrics["auc_pr_valid"] is False
    assert (
        evaluation.metrics["auc_pr_unavailable_reason"]
        == "prediction_scores_unavailable"
    )


def test_module_name_cannot_promote_caller_model_scores() -> None:
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)
    features = torch.as_tensor(np.eye(2, dtype=np.float32)[targets])
    original_module = _TargetEchoModel.__module__
    _TargetEchoModel.__module__ = "offshore_dl.models.spoof"
    try:
        evaluation = _TargetEchoModel().evaluate_classification(
            features,
            ClassificationObservations(targets, (0, 1), None),
        )
    finally:
        _TargetEchoModel.__module__ = original_module

    assert evaluation.metrics["auc_pr"] is None
    assert evaluation.metrics["auc_pr_valid"] is False


def test_hydra_compatible_container_cannot_authorize_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)
    features = targets.reshape(-1, 1).astype(np.float32)
    model = HydraRocketModel(n_vars=3, n_classes=2, n_kernels=32, random_state=17)
    monkeypatch.setattr(model, "classifier", _CompatibleHydraClassifier(), raising=False)
    monkeypatch.setattr(model, "_fitted_class_labels", (0, 1), raising=False)
    monkeypatch.setattr(model, "_is_fitted", True, raising=False)

    with pytest.raises(NotImplementedError, match="fit_evaluate_hydra_classification"):
        _ = model.evaluate_classification(
            torch.as_tensor(features, dtype=torch.float32),
            ClassificationObservations(targets, (0, 1), None),
        )


def test_hydra_compatible_container_cannot_expose_formatted_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)
    features = targets.reshape(-1, 1).astype(np.float32)
    model = HydraRocketModel(n_vars=3, n_classes=2, n_kernels=32, random_state=17)
    monkeypatch.setattr(model, "classifier", _CompatibleHydraClassifier(), raising=False)
    monkeypatch.setattr(model, "_fitted_class_labels", (0, 1), raising=False)
    monkeypatch.setattr(model, "_is_fitted", True, raising=False)

    with pytest.raises(NotImplementedError, match="fit_evaluate_hydra_classification"):
        _ = model.forward(torch.as_tensor(features, dtype=torch.float32))


@pytest.mark.parametrize(
    "malformed_heldout_targets",
    (
        np.asarray((0.5, 1.0), dtype=np.float64),
        np.asarray((False, True), dtype=np.bool_),
        np.asarray(("0", "1"), dtype=np.str_),
    ),
    ids=("fractional", "boolean", "string"),
)
def test_prediction_material_names_reject_same_malformed_heldout_targets(
    malformed_heldout_targets: NDArray[np.generic],
) -> None:
    plan = _compatibility_prediction_plan()
    probabilities = ClassificationScoreArtifact.from_values(
        np.asarray(((0.8, 0.2), (0.3, 0.7)), dtype=np.float64),
        (0, 1),
        ClassificationScoreKind.PROBABILITIES,
    )
    validation_targets = np.asarray((0, 1), dtype=np.int64)
    fold_results: list[RunFoldResult] = [
        {
            "fold_idx": 0,
            "metrics": MetricRegistry.compute_classification(
                validation_targets,
                validation_targets,
                class_labels=(0, 1),
            ),
            "sample_indices": np.asarray((0, 1), dtype=np.int64),
            "instance_ids": np.asarray(("event-a", "101"), dtype=np.str_),
            "predictions": validation_targets,
            "targets": validation_targets,
            "history": {
                "epochs_run": 1,
                "best_epoch": 0,
                "stopped_early": False,
                "final_train_loss": None,
                "final_val_loss": None,
            },
            "cost": zero_cost_results(),
            "mase_seasonal_period": 1,
            "target_normalization_metadata": None,
            "preprocessing_metadata": None,
            "model_shape_metadata": None,
            "validation_indices": np.asarray((0, 1), dtype=np.int64),
            "validation_targets": validation_targets,
            "validation_probabilities": probabilities.values.copy(),
            "validation_probability_columns": np.asarray((0, 1), dtype=np.int64),
            "validation_score_matrix": probabilities,
        }
    ]
    methods = (
        ExperimentRunner.three_w_prediction_material,
        _PredictionMaterialCompatibilityProbe.legacy_prediction_material,
    )
    errors: list[EventDetectionInputError] = []
    for method in methods:
        with pytest.raises(EventDetectionInputError) as raised:
            _ = method(
                plan,
                fold_results,
                [2, 3],
                probabilities,
                malformed_heldout_targets,
            )
        errors.append(raised.value)

    assert tuple((error.field, error.reason, str(error)) for error in errors) == (
        ("targets", "integer class labels required", "targets: integer class labels required"),
        ("targets", "integer class labels required", "targets: integer class labels required"),
    )
