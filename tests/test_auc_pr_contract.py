from __future__ import annotations

import json
import numpy as np
import pytest
from numpy.typing import NDArray

from offshore_dl.evaluation.classification_evaluation import (
    ClassificationInference,
    ClassificationObservations,
    classification_evaluation_payload,
)
from offshore_dl.evaluation.classification_scores import (
    AucPrInputError,
    ClassificationScoreArtifact,
    ClassificationScoreKind,
)
from offshore_dl.evaluation.event_detection import EventDetectionInputError
from tests.auc_pr_test_support import (
    probability_inference as _probability_inference,
    score_artifact as _score_artifact,
    sklearn_metrics_module,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.models.tirex_classifier import (
    fit_evaluate_random_forest_classification,
)
from offshore_dl.training.hpo_random_forest_schema import RandomForestKwargs
from offshore_dl.utils.serialization import make_serializable_mapping

def _rf_kwargs() -> RandomForestKwargs:
    return {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": None,
        "n_jobs": 1,
        "random_state": 17,
    }


def test_fused_auc_pr_is_perfect_for_separable_classes() -> None:
    features = np.asarray(
        [[0.0], [0.1], [0.4], [0.5], [0.9], [1.0]],
        dtype=np.float64,
    )
    targets = np.asarray([2, 2, 5, 5, 9, 9], dtype=np.int64)
    evaluation = fit_evaluate_random_forest_classification(
        _rf_kwargs(),
        features,
        targets,
        features,
        ClassificationObservations(targets, (2, 5, 9), None),
    )
    columns = evaluation.inference.scores.column_labels
    result = evaluation.metrics

    assert result["auc_pr_valid"] is True
    observed = result["auc_pr"]
    assert isinstance(observed, float)
    assert observed == 1.0
    assert result["auc_pr_valid_class_count"] == len(columns)
    assert result["auc_pr_coverage"] == 1.0


def test_nonperfect_reordered_columns_match_independent_sklearn_oracle() -> None:
    features = np.arange(6, dtype=np.float64).reshape(-1, 1)
    target_items = (2, 5, 2, 5, 2, 5)
    targets: NDArray[np.int64] = np.asarray(target_items, dtype=np.int64)
    declared_labels = (9, 5, 2)
    classifier_kwargs = _rf_kwargs()
    classifier_kwargs.update(
        {
            "n_estimators": 1,
            "max_depth": 1,
            "max_features": None,
        }
    )
    evaluation = fit_evaluate_random_forest_classification(
        classifier_kwargs,
        features,
        targets,
        features,
        ClassificationObservations(targets, declared_labels, None),
    )
    result = evaluation.metrics
    columns = evaluation.inference.scores.column_labels
    score_values = evaluation.inference.scores.values
    column_by_label = {label: column for column, label in enumerate(columns)}
    eligible_labels = tuple(
        label
        for label in declared_labels
        if 0 < target_items.count(label) < len(target_items)
    )
    expected_per_class = tuple(
        sklearn_metrics_module.average_precision_score(
            np.asarray(
                tuple(target == label for target in target_items),
                dtype=np.bool_,
            ),
            score_values[:, column_by_label[label]],
        )
        for label in eligible_labels
    )
    expected_macro = float(sum(expected_per_class) / len(expected_per_class))
    expected_class_count = len(declared_labels)
    valid_class_count = len(expected_per_class)
    expected_coverage = valid_class_count / expected_class_count

    assert expected_macro != 1.0
    assert result["auc_pr"] == expected_macro
    assert result["auc_pr_valid"] is True
    assert result["auc_pr_unavailable_reason"] is None
    assert columns == (2, 5)
    assert columns != tuple(label for label in declared_labels if label in columns)
    assert evaluation.observations.class_labels == declared_labels
    assert result["auc_pr_expected_class_count"] == expected_class_count
    assert result["auc_pr_valid_class_count"] == valid_class_count
    assert result["auc_pr_coverage"] == expected_coverage


def test_public_subset_score_artifact_cannot_change_scoreless_f1() -> None:
    targets = np.asarray([2, 5, 2, 5], dtype=np.int64)
    predictions = np.asarray([2, 5, 5, 5], dtype=np.int64)
    inference = ClassificationInference(
        predictions,
        _score_artifact(
            np.asarray([[0.9], [0.2], [0.8], [0.1]]),
            (2,),
            ClassificationScoreKind.PROBABILITIES,
        ),
    )
    result = classification_evaluation_payload(
        inference,
        ClassificationObservations(targets, tuple(range(10)), None),
    )

    expected_f1 = MetricRegistry.compute_classification(
        predictions,
        targets,
        class_labels=tuple(range(10)),
    )["f1_macro"]
    assert result["auc_pr"] is None
    assert result["auc_pr_valid"] is False
    assert result["auc_pr_unavailable_reason"] == "prediction_scores_unavailable"
    assert result["auc_pr_valid_class_count"] == 0
    assert result["f1_macro"] == expected_f1


def test_no_eligible_classes_is_nullable_and_strict_json_is_null() -> None:
    targets = np.asarray([2, 2, 2], dtype=np.int64)
    training_features = np.asarray([[0.0], [0.1], [0.9], [1.0]])
    evaluation = fit_evaluate_random_forest_classification(
        _rf_kwargs(),
        training_features,
        np.asarray([2, 2, 5, 5], dtype=np.int64),
        np.asarray([[0.0], [0.1], [0.2]]),
        ClassificationObservations(targets, (2, 5), None),
    )
    result = evaluation.metrics

    assert result["auc_pr"] is None
    assert result["auc_pr_unavailable_reason"] == "no_eligible_classes"
    assert result["auc_pr_coverage"] == 0.0
    assert '"auc_pr": null' in json.dumps(
        make_serializable_mapping(result),
        allow_nan=False,
    )


@pytest.mark.parametrize(
    ("values", "columns", "reason"),
    [
        (np.ones((4, 0)), (), "nonempty score columns required"),
        (np.ones((4, 2)), (0, 0), "unique score columns required"),
        (np.ones((4, 2, 1)), (0, 1), "two-dimensional matrix required"),
        (np.ones((4, 1)), (0, 1), "score column count mismatch"),
        (np.asarray([["0.1", "0.9"]] * 4), (0, 1), "finite real scores required"),
        (np.asarray([[0.1, np.nan]] * 4), (0, 1), "finite real scores required"),
        (np.asarray([[0.1, np.inf]] * 4), (0, 1), "finite real scores required"),
        (np.asarray([[True, False]] * 4), (0, 1), "finite real scores required"),
        (np.asarray([[1, 0]] * 4), (0, 1), "finite real scores required"),
    ],
)
def test_private_producer_builder_rejects_malformed_values(
    values: NDArray[np.generic],
    columns: tuple[int, ...],
    reason: str,
) -> None:
    with pytest.raises(AucPrInputError, match=reason):
        _ = _probability_inference(values, columns)


def test_caller_owned_row_count_and_unknown_columns_remain_inert() -> None:
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)
    observations = ClassificationObservations(targets, (0, 1), None)
    short = _probability_inference(np.ones((3, 2)), (0, 1))
    unknown = _probability_inference(np.ones((4, 2)), (0, 7))

    with pytest.raises(EventDetectionInputError, match="target count mismatch"):
        _ = classification_evaluation_payload(short, observations)
    unknown_payload = classification_evaluation_payload(unknown, observations)

    assert unknown_payload["auc_pr"] is None
    assert unknown_payload["auc_pr_valid"] is False


def test_score_artifact_uses_immutable_validated_storage() -> None:
    values = np.asarray([[0.9, 0.1], [0.2, 0.8]])
    artifact = _score_artifact(
        values,
        (0, 1),
        ClassificationScoreKind.PROBABILITIES,
    )
    duplicate = _score_artifact(
        values,
        (0, 1),
        ClassificationScoreKind.PROBABILITIES,
    )

    assert isinstance(artifact, ClassificationScoreArtifact)
    assert artifact.value_bytes == duplicate.value_bytes
    with pytest.raises(ValueError, match="WRITEABLE"):
        artifact.values.setflags(write=True)
    with pytest.raises(ValueError, match="read-only"):
        artifact.values[0, 0] = 0.0


@pytest.mark.parametrize(
    "values",
    (
        np.asarray([[True, False], [False, True]], dtype=np.bool_),
        np.asarray([[1, 0], [0, 1]], dtype=np.int64),
    ),
    ids=("boolean", "integer"),
)
def test_score_artifact_factory_rejects_nonfloating_values(
    values: NDArray[np.generic],
) -> None:
    with pytest.raises(AucPrInputError, match="finite real scores required"):
        _ = ClassificationScoreArtifact.from_values(
            values,
            (0, 1),
            ClassificationScoreKind.PROBABILITIES,
        )
