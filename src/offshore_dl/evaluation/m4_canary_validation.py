"""Structural completeness validators for M4 canary result artifacts.

These validators answer one question only: *is this canary artifact structurally
complete and internally consistent?* They deliberately contain no scientific
threshold, no model comparison, no ranking and no promotion decision, so they can
never be mistaken for evidence that a canary produced a good result.

``validate_three_w_canary_artifact`` accepts the artifacts written by
``scripts/run_production_3w_features.py`` for ``random_forest`` and
``convtimenet``. ``validate_cdf_canary_artifact`` accepts the trained anomaly
artifact written by ``scripts/run_production_cdf.py`` for ``lstm``.

Both share the ``ExperimentRunner`` nested-result surface; the CDF launcher
additionally attaches ``split_metadata``.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from offshore_dl.campaigns.execution_provenance import (
    ProvenanceBindingError,
    strict_json_loads,
)
from offshore_dl.evaluation.metrics import MetricRegistry

__all__ = [
    "CanaryArtifactValidationError",
    "validate_cdf_canary_artifact",
    "validate_three_w_canary_artifact",
]

VALIDATOR_SCHEMA_VERSION = 1
_MODULE = "offshore_dl.evaluation.m4_canary_validation"


class CanaryArtifactValidationError(ValueError):
    """A canary artifact is missing, malformed or structurally incomplete."""


class _Checks:
    def __init__(self) -> None:
        self._ids: list[str] = []

    def record(self, check_id: str) -> None:
        if check_id in self._ids:
            raise AssertionError(f"duplicate check id: {check_id}")
        self._ids.append(check_id)

    def require(self, check_id: str, condition: bool, message: str) -> None:
        if not condition:
            raise CanaryArtifactValidationError(f"{check_id}: {message}")
        self.record(check_id)

    def as_evidence(self) -> list[dict[str, object]]:
        return [{"id": check_id, "passed": True} for check_id in self._ids]


def _load(path: str | Path) -> tuple[dict[str, Any], str]:
    artifact = Path(path)
    try:
        raw = artifact.read_bytes()
    except OSError as error:
        raise CanaryArtifactValidationError(f"unreadable artifact: {error}") from None
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise CanaryArtifactValidationError(f"artifact is not UTF-8: {error}") from None
    try:
        payload = strict_json_loads(text)
    except ProvenanceBindingError as error:
        raise CanaryArtifactValidationError(f"artifact is not strict JSON: {error}") from None
    if not isinstance(payload, dict):
        raise CanaryArtifactValidationError("artifact root must be a JSON object")
    return payload, digest


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return _is_number(value) and math.isfinite(float(value))


def _nonempty_object(value: object) -> bool:
    return isinstance(value, dict) and bool(value)


def _nonempty_list(value: object) -> bool:
    return isinstance(value, list) and bool(value)


def _positive_int(value: object) -> bool:
    return _is_int(value) and int(value) > 0


def _check_status(checks: _Checks, payload: dict[str, Any]) -> None:
    status = payload.get("status", "ok")
    checks.require(
        "status_ok",
        status == "ok",
        f"status must be absent or 'ok', got {status!r}",
    )


def _check_counts(checks: _Checks, payload: dict[str, Any]) -> tuple[int, int, int]:
    for field in ("n_train", "n_test", "n_cv_folds"):
        checks.require(
            f"{field}_positive_int",
            _positive_int(payload.get(field)),
            f"{field} must be a positive non-boolean integer, got {payload.get(field)!r}",
        )
    return int(payload["n_train"]), int(payload["n_test"]), int(payload["n_cv_folds"])


def _check_folds(checks: _Checks, payload: dict[str, Any], n_cv_folds: int) -> None:
    checks.require(
        "cv_aggregate_nonempty",
        _nonempty_object(payload.get("cv_aggregate")),
        "cv_aggregate must be a nonempty object",
    )
    folds = payload.get("cv_fold_results")
    checks.require(
        "cv_fold_results_nonempty",
        _nonempty_list(folds),
        "cv_fold_results must be a nonempty list",
    )
    assert isinstance(folds, list)
    checks.require(
        "cv_fold_count_matches",
        len(folds) == n_cv_folds,
        f"len(cv_fold_results)={len(folds)} must equal n_cv_folds={n_cv_folds}",
    )
    seen: set[int] = set()
    for position, fold in enumerate(folds):
        if not isinstance(fold, dict):
            raise CanaryArtifactValidationError(
                f"cv_fold_object: fold at index {position} must be an object"
            )
        fold_idx = fold.get("fold_idx")
        if not _is_int(fold_idx):
            raise CanaryArtifactValidationError(
                f"cv_fold_idx_int: fold at index {position} needs a non-boolean integer fold_idx"
            )
        if int(fold_idx) in seen:
            raise CanaryArtifactValidationError(
                f"cv_fold_idx_unique: duplicate fold_idx {fold_idx}"
            )
        seen.add(int(fold_idx))
        if not _nonempty_object(fold.get("metrics")):
            raise CanaryArtifactValidationError(
                f"cv_fold_metrics_nonempty: fold {fold_idx} needs a nonempty metrics object"
            )
    checks.record("cv_fold_object")
    checks.record("cv_fold_idx_int")
    checks.record("cv_fold_idx_unique")
    checks.record("cv_fold_metrics_nonempty")


def _check_row_count(
    checks: _Checks, payload: dict[str, Any], field: str, n_test: int
) -> list[Any]:
    value = payload.get(field)
    checks.require(f"{field}_is_list", isinstance(value, list), f"{field} must be a list")
    assert isinstance(value, list)
    checks.require(
        f"{field}_row_count",
        len(value) == n_test,
        f"{field} has {len(value)} rows but n_test={n_test}",
    )
    return value


def _evidence(
    validator: str,
    artifact_family: str,
    digest: str,
    checks: _Checks,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    evidence: dict[str, object] = {
        "validator_schema_version": VALIDATOR_SCHEMA_VERSION,
        "validator": validator,
        "artifact_family": artifact_family,
        "artifact_sha256": digest,
        "status": "complete",
        "checks": checks.as_evidence(),
        "errors": [],
    }
    if extra:
        evidence.update(extra)
    json.dumps(
        evidence,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return evidence


def validate_three_w_canary_artifact(path: str | Path) -> dict[str, object]:
    """Validate a 3W canary classification artifact for structural completeness."""
    payload, digest = _load(path)
    checks = _Checks()
    _check_status(checks, payload)

    metrics = payload.get("test_metrics")
    checks.require(
        "test_metrics_nonempty",
        _nonempty_object(metrics),
        "test_metrics must be a nonempty object",
    )
    assert isinstance(metrics, dict)
    for metric in ("accuracy", "f1_macro"):
        checks.require(
            f"{metric}_finite",
            _is_finite_number(metrics.get(metric)),
            f"test_metrics.{metric} must be present, numeric, non-boolean and finite",
        )

    _, n_test, n_cv_folds = _check_counts(checks, payload)
    _check_folds(checks, payload, n_cv_folds)

    predictions = _check_row_count(checks, payload, "test_predictions", n_test)
    targets = _check_row_count(checks, payload, "test_targets", n_test)
    _check_row_count(checks, payload, "test_instance_ids", n_test)
    probabilities = _check_row_count(checks, payload, "test_probabilities", n_test)

    columns = payload.get("test_probability_columns")
    checks.require(
        "test_probability_columns_nonempty",
        _nonempty_list(columns),
        "test_probability_columns must be a nonempty list",
    )
    assert isinstance(columns, list)
    width = len(columns)
    for index, row in enumerate(probabilities):
        if not isinstance(row, list):
            raise CanaryArtifactValidationError(
                f"probability_row_is_list: probability row {index} must be a list"
            )
        if len(row) != width:
            raise CanaryArtifactValidationError(
                f"probability_row_width: row {index} has width {len(row)}, expected {width}"
            )
        for column, cell in enumerate(row):
            if not _is_finite_number(cell):
                raise CanaryArtifactValidationError(
                    f"probability_value_finite: row {index} column {column} is not finite"
                )
    checks.record("probability_row_is_list")
    checks.record("probability_row_width")
    checks.record("probability_value_finite")

    for label_field, values in (("test_predictions", predictions), ("test_targets", targets)):
        for index, label in enumerate(values):
            if not _is_int(label):
                raise CanaryArtifactValidationError(
                    f"class_label_int: {label_field}[{index}] must be a non-boolean integer"
                )
    checks.record("class_label_int")

    return _evidence(
        f"{_MODULE}:validate_three_w_canary_artifact",
        "three_w_canary_classification_result",
        digest,
        checks,
    )


def _numeric_array(value: object, field: str) -> np.ndarray:
    if not isinstance(value, list) or not value:
        raise CanaryArtifactValidationError(
            f"{field}_array: {field} must be a nonempty nested list"
        )
    array = np.asarray(value)
    if array.dtype == object:
        raise CanaryArtifactValidationError(
            f"{field}_array: {field} is ragged or non-numeric"
        )
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_):
        raise CanaryArtifactValidationError(
            f"{field}_array: {field} must contain numeric non-boolean values"
        )
    return array.astype(np.float64)


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def validate_cdf_canary_artifact(path: str | Path) -> dict[str, object]:
    """Validate a CDF trained-anomaly canary artifact for structural completeness."""
    payload, digest = _load(path)
    checks = _Checks()
    _check_status(checks, payload)

    metrics = payload.get("test_metrics")
    checks.require(
        "test_metrics_nonempty",
        _nonempty_object(metrics),
        "test_metrics must be a nonempty object",
    )
    assert isinstance(metrics, dict)

    n_train, n_test, n_cv_folds = _check_counts(checks, payload)
    _check_folds(checks, payload, n_cv_folds)

    predictions = _numeric_array(payload.get("test_predictions"), "test_predictions")
    targets = _numeric_array(payload.get("test_targets"), "test_targets")
    checks.record("test_predictions_array")
    checks.record("test_targets_array")
    checks.require(
        "prediction_target_shape",
        predictions.shape == targets.shape,
        f"test_predictions shape {predictions.shape} != test_targets shape {targets.shape}",
    )
    checks.require(
        "prediction_outer_dimension",
        predictions.shape[0] == n_test,
        f"outer dimension {predictions.shape[0]} must equal n_test={n_test}",
    )
    checks.require(
        "prediction_values_finite",
        bool(np.all(np.isfinite(predictions))),
        "test_predictions contains non-finite values",
    )
    checks.require(
        "target_values_finite",
        bool(np.all(np.isfinite(targets))),
        "test_targets contains non-finite values",
    )

    split = payload.get("split_metadata")
    checks.require(
        "split_metadata_object",
        isinstance(split, dict),
        "split_metadata must be an object",
    )
    assert isinstance(split, dict)
    for field, expected in (
        ("n_train", n_train),
        ("n_test", n_test),
        ("n_cv_folds", n_cv_folds),
    ):
        checks.require(
            f"split_{field}_matches",
            split.get(field) == expected,
            f"split_metadata.{field}={split.get(field)!r} must equal top-level {expected}",
        )
    gaps: list[int] = []
    for field in ("cv_gap", "outer_gap", "inner_gap"):
        value = split.get(field)
        checks.require(
            f"split_{field}_valid",
            _is_int(value) and int(value) >= 0,
            f"split_metadata.{field} must be a non-boolean non-negative integer",
        )
        gaps.append(int(value))
    checks.require(
        "split_gaps_consistent",
        gaps[0] == gaps[1] == gaps[2],
        f"cv_gap/outer_gap/inner_gap must agree, got {gaps}",
    )
    checks.require(
        "split_window_size_positive",
        _positive_int(split.get("window_size")),
        "split_metadata.window_size must be a positive non-boolean integer",
    )

    recomputed = MetricRegistry.compute("anomaly", predictions, targets)
    checks.require(
        "test_metrics_matches_recomputation",
        _canonical(recomputed) == _canonical(metrics),
        "test_metrics does not equal the recomputed anomaly metric payload",
    )

    return _evidence(
        f"{_MODULE}:validate_cdf_canary_artifact",
        "cdf_canary_trained_anomaly_result",
        digest,
        checks,
        {"recomputed_metric_keys": sorted(recomputed)},
    )
