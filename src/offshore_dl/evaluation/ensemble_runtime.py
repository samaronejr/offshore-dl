from __future__ import annotations

import hashlib
import math
from typing import final

from offshore_dl.evaluation import metrics
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.evaluation.three_w_identity import canonical_json_bytes
from offshore_dl.evaluation.three_w_prediction_builder import (
    validated_probability_rows,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    REQUIRED_MEMBER_NAMES,
    EnsembleEvaluation,
    EnsembleInputs,
    EnsemblePredictionRun,
    EnsembleProbabilities,
    EvaluationMemberReceipt,
    ExecutionKind,
    MethodEvaluation,
    ProbabilityRows,
    fail_contract,
)

FeatureRows = tuple[tuple[float, ...], ...]


@final
class ExactOOFStacker:
    __slots__ = ("_centroids", "_fit_count", "_labels", "_log_priors", "_state_sha256")

    def __init__(self) -> None:
        self._centroids: FeatureRows | None = None
        self._fit_count = 0
        self._labels: tuple[int, ...] = ()
        self._log_priors: tuple[float, ...] = ()
        self._state_sha256 = ""

    @property
    def fit_count(self) -> int:
        return self._fit_count

    @property
    def state_sha256(self) -> str:
        if not self._state_sha256:
            fail_contract("stacker", "state", "not fitted")
        return self._state_sha256

    def fit(
        self,
        features: FeatureRows,
        targets: tuple[int, ...],
        class_labels: tuple[int, ...],
    ) -> None:
        if self._fit_count:
            fail_contract("fit_count", "stacker", "fit must run exactly once")
        if not features or len(features) != len(targets):
            fail_contract("stacker", "oof", "nonempty aligned rows required")
        width = len(features[0])
        if width == 0 or any(len(row) != width for row in features):
            fail_contract("stacker", "oof", "fixed positive feature width required")
        columns = {label: index for index, label in enumerate(class_labels)}
        sums = [[0.0] * width for _label in class_labels]
        counts = [0] * len(class_labels)
        global_sums = [0.0] * width
        for row, target in zip(features, targets, strict=True):
            class_index = columns.get(target)
            if class_index is None:
                fail_contract("class", "oof_targets", str(target))
            counts[class_index] += 1
            for column, value in enumerate(row):
                sums[class_index][column] += value
                global_sums[column] += value
        global_centroid = tuple(value / len(features) for value in global_sums)
        centroids = tuple(
            tuple(value / counts[index] for value in sums[index])
            if counts[index]
            else global_centroid
            for index in range(len(class_labels))
        )
        denominator = len(features) + len(class_labels)
        log_priors = tuple(
            math.log((count + 1) / denominator) for count in counts
        )
        state: JsonObject = {
            "schema_version": 1,
            "class_labels": list(class_labels),
            "centroids": [list(row) for row in centroids],
            "log_priors": list(log_priors),
        }
        self._labels = class_labels
        self._centroids = centroids
        self._log_priors = log_priors
        self._state_sha256 = hashlib.sha256(canonical_json_bytes(state)).hexdigest()
        self._fit_count = 1

    def predict_proba(self, features: FeatureRows) -> ProbabilityRows:
        if self._centroids is None or self._fit_count != 1:
            fail_contract("stacker", "state", "fit exactly once before predict")
        width = len(self._centroids[0])
        rows: list[tuple[float, ...]] = []
        for row in features:
            if len(row) != width:
                fail_contract("stacker", "heldout", "feature width differs")
            logits = tuple(
                -sum(
                    (value - centroid[column]) ** 2
                    for column, value in enumerate(row)
                )
                / width
                + self._log_priors[index]
                for index, centroid in enumerate(self._centroids)
            )
            maximum = max(logits)
            exponentials = tuple(math.exp(value - maximum) for value in logits)
            total = sum(exponentials)
            rows.append(tuple(value / total for value in exponentials))
        return validated_probability_rows(tuple(rows), self._labels, "stacking")


def _features(matrices: tuple[ProbabilityRows, ...], row_count: int) -> FeatureRows:
    if not matrices or any(len(matrix) != row_count for matrix in matrices):
        fail_contract("alignment", "member_probabilities", "row count differs")
    return tuple(
        tuple(value for matrix in matrices for value in matrix[row])
        for row in range(row_count)
    )


def _soft(matrices: tuple[ProbabilityRows, ...], labels: tuple[int, ...]) -> ProbabilityRows:
    row_count = len(matrices[0])
    rows = tuple(
        tuple(
            sum(matrix[row][column] for matrix in matrices) / len(matrices)
            for column in range(len(labels))
        )
        for row in range(row_count)
    )
    return validated_probability_rows(rows, labels, "soft")


def _majority(
    matrices: tuple[ProbabilityRows, ...],
    labels: tuple[int, ...],
) -> ProbabilityRows:
    rows: list[tuple[float, ...]] = []
    for row in range(len(matrices[0])):
        counts = [0] * len(labels)
        for matrix in matrices:
            winner = max(range(len(labels)), key=lambda column: matrix[row][column])
            counts[winner] += 1
        rows.append(tuple(count / len(matrices) for count in counts))
    return validated_probability_rows(tuple(rows), labels, "majority")


def compute_ensemble_probabilities(inputs: EnsembleInputs) -> EnsemblePredictionRun:
    if tuple(member.name for member in inputs.members) != REQUIRED_MEMBER_NAMES:
        fail_contract("member", "members", "exact ordered members required")
    oof_matrices = tuple(member.oof_probabilities for member in inputs.members)
    heldout_matrices = tuple(
        member.heldout_probabilities for member in inputs.members
    )
    oof_features = _features(oof_matrices, len(inputs.oof_ids))
    heldout_features = _features(heldout_matrices, len(inputs.heldout_ids))
    stacker = ExactOOFStacker()
    stacker.fit(oof_features, inputs.oof_targets, inputs.class_labels)
    stacking = stacker.predict_proba(heldout_features)
    majority = _majority(heldout_matrices, inputs.class_labels)
    soft = _soft(heldout_matrices, inputs.class_labels)
    if stacker.fit_count != 1:
        fail_contract("fit_count", "stacker", str(stacker.fit_count))
    return EnsemblePredictionRun(
        EnsembleProbabilities(stacking, majority, soft),
        stacker.state_sha256,
    )


def _method(
    probabilities: ProbabilityRows,
    targets: tuple[int, ...],
    labels: tuple[int, ...],
) -> MethodEvaluation:
    predictions = tuple(
        labels[max(range(len(labels)), key=lambda column: row[column])]
        for row in probabilities
    )
    macro_f1, matrix = metrics.declared_classification_summary(
        predictions,
        targets,
        labels,
    )
    return MethodEvaluation(labels, macro_f1, matrix, probabilities)


def evaluate_ensemble_probabilities(
    inputs: EnsembleInputs,
    prediction_run: EnsemblePredictionRun,
    targets: tuple[int, ...],
    execution_kind: ExecutionKind,
    witness_sha256: str,
) -> EnsembleEvaluation:
    if len(targets) != len(inputs.heldout_ids):
        fail_contract("alignment", "targets", "heldout count differs")
    actual = execution_kind == "actual"
    members = tuple(
        EvaluationMemberReceipt(
            member.name,
            member.artifact_relative_path,
            member.artifact_sha256,
            member.source_hpo_relative_path,
            member.source_hpo_sha256,
        )
        for member in inputs.members
    )
    probabilities = prediction_run.probabilities
    return EnsembleEvaluation(
        execution_kind,
        actual,
        actual,
        witness_sha256,
        prediction_run.fitted_state_sha256,
        members,
        _method(probabilities.stacking, targets, inputs.class_labels),
        _method(probabilities.majority, targets, inputs.class_labels),
        _method(probabilities.soft, targets, inputs.class_labels),
    )
