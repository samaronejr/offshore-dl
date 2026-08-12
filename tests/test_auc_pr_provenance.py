from __future__ import annotations

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest

from offshore_dl.evaluation.classification_evaluation import (
    ClassificationEvaluationBatch,
    ClassificationInference,
    ClassificationObservations,
    classification_evaluation_payload,
    classification_metric_payload,
)
from offshore_dl.evaluation.classification_scores import (
    AucPrInputError,
    ClassificationScoreArtifact,
    ClassificationScoreKind,
    require_classification_score_artifact,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from tests.auc_pr_test_support import probability_inference as _probability_inference


def test_public_metric_surfaces_cannot_certify_caller_supplied_scores() -> None:
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)
    inference = _probability_inference(np.eye(2)[targets], (0, 1))

    payload = classification_evaluation_payload(
        inference,
        ClassificationObservations(targets, (0, 1), None),
    )

    assert payload["accuracy"] == 1.0
    assert payload["auc_pr"] is None
    assert payload["auc_pr_valid"] is False


def test_public_hard_label_metrics_report_auc_unavailable() -> None:
    metrics = MetricRegistry.compute_classification(
        np.asarray([0, 1, 0, 1]),
        np.asarray([0, 1, 0, 1]),
        class_labels=(0, 1),
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["auc_pr"] is None
    assert metrics["auc_pr_valid"] is False
    assert metrics["auc_pr_unavailable_reason"] == "prediction_scores_unavailable"


def test_inert_artifact_constructor_does_not_create_public_auc_path() -> None:
    rows = np.eye(2)[np.asarray([0, 1, 0, 1])].astype(np.float64)
    artifact = ClassificationScoreArtifact.from_values(
        rows,
        (0, 1),
        ClassificationScoreKind.PROBABILITIES,
    )

    assert require_classification_score_artifact(artifact) is artifact
    payload = classification_evaluation_payload(
        ClassificationInference(np.asarray([0, 1, 0, 1]), artifact),
        ClassificationObservations(np.asarray([0, 1, 0, 1]), (0, 1), None),
    )
    assert payload["auc_pr"] is None


def test_integer_origin_bytes_cannot_parse_as_floating_score_artifact() -> None:
    rows = np.asarray([[1, 0], [0, 1]], dtype=np.int64)
    artifact = ClassificationScoreArtifact(
        rows.tobytes(order="C"),
        rows.shape,
        (0, 1),
        ClassificationScoreKind.PROBABILITIES,
    )

    with pytest.raises(AucPrInputError):
        _ = require_classification_score_artifact(artifact)


def test_self_describing_integer_payload_cannot_parse_as_score_artifact() -> None:
    rows = np.asarray([[1, 0], [0, 1]], dtype=np.int64)
    stream = BytesIO()
    np.lib.format.write_array(stream, rows, allow_pickle=False)
    artifact = ClassificationScoreArtifact(
        stream.getvalue(),
        (len(rows), len(rows.T)),
        (0, 1),
        ClassificationScoreKind.PROBABILITIES,
    )

    with pytest.raises(AucPrInputError, match="invalid score artifact"):
        _ = require_classification_score_artifact(artifact)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("value_bytes", b"\x00"),
        ("shape", (4, 3)),
        ("column_labels", (0, 0)),
        ("source_kind", "probabilities"),
    ],
)
def test_artifact_parser_rejects_tampered_binding(
    field: str,
    value: bytes | tuple[int, ...] | str,
) -> None:
    artifact = _probability_inference(np.eye(2), (0, 1)).scores
    tampered = replace(artifact, **{field: value})

    with pytest.raises(AucPrInputError, match="invalid score artifact"):
        _ = require_classification_score_artifact(tampered)


def test_generic_public_payload_never_recomputes_auc() -> None:
    payload = classification_metric_payload(
        ClassificationEvaluationBatch(
            predictions=np.asarray([0, 1]),
            targets=np.asarray([0, 1]),
            instance_ids=None,
            class_labels=(0, 1),
        )
    )

    assert payload["accuracy"] == 1.0
    assert payload["auc_pr"] is None
