"""Unified metric registry for all experimental tracks.

Single entry point: ``MetricRegistry.compute(task, predictions, targets)``
returns a dict of all relevant metrics for the given task type.

Supported tasks:
    - ``"classification"`` — F1-macro, AUC-PR, accuracy, EDR, per-class report
    - ``"forecasting"`` — MAE, RMSE, R², MASE
    - ``"anomaly"`` — reconstruction error distribution statistics
"""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from array import array
from collections.abc import Mapping, Sequence
from typing import Final, Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from offshore_dl.evaluation.classification_scores import (
    AucPrInputError,
    canonical_auc_pr_labels,
)

from offshore_dl.evaluation.event_detection import (
    canonical_class_label_array,
    canonical_instance_id_array,
    class_detection_fields,
    event_detection_fields,
)
from offshore_dl.evaluation.scalar_metric import MetricPayload
from offshore_dl.evaluation.three_w_prediction_contract import ConfusionMatrix

logger = logging.getLogger(__name__)

MASE_DEFINITION_SCHEMA_VERSION: Final = 1
FORECASTING_METRIC_EVIDENCE_SCHEMA_VERSION: Final = 1
PRODUCTION_STATES: Final = ("productive", "nonproductive", "unknown")
ProductionState = Literal["productive", "nonproductive", "unknown"]


class _AucPrFields(TypedDict):
    auc_pr: float | None
    auc_pr_valid: bool
    auc_pr_expected_class_count: int
    auc_pr_valid_class_count: int
    auc_pr_coverage: float
    auc_pr_unavailable_reason: str | None


class ForecastingMetricEvidence(TypedDict):
    schema_version: int
    observed_sample_count: int
    productive_sample_count: int
    observed_target_variance: float | None
    productive_target_variance: float | None
    productive_fraction: float | None
    production_state_source: str | None
    production_state_policy: dict[str, object] | None
    production_state: list[str]
    observed_target_mask: list[bool]
    productive_mask: list[bool]
    productive_mask_policy_hash: str | None
    productive_mask_hash: str | None
    productive_mask_witness: dict[str, object] | None
    observed_predictions: list[float]
    observed_targets: list[float]
    productive_predictions: list[float]
    productive_targets: list[float]


class _R2Availability(TypedDict):
    value: float | None
    valid: bool
    reason: str | None


def _canonical_json_copy(payload: Mapping[str, object]) -> dict[str, object]:
    document = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    value = json.loads(document)
    if not isinstance(value, dict):
        raise TypeError("canonical forecasting policy must be an object")
    return value


def _canonical_sha256(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _unavailable_r2(reason: str) -> _R2Availability:
    return {"value": None, "valid": False, "reason": reason}


def _available_r2(targets: np.ndarray, predictions: np.ndarray) -> _R2Availability:
    if targets.size < 2:
        return _unavailable_r2("fewer_than_two_selected_points")
    if not np.isfinite(predictions).all():
        return _unavailable_r2("nonfinite_selected_prediction")
    variance = float(np.var(targets, ddof=0))
    if not np.isfinite(variance) or variance == 0.0:
        return _unavailable_r2("zero_target_variance")
    value = float(r2_score(targets, predictions))
    if not np.isfinite(value):
        return _unavailable_r2("nonfinite_r2")
    return {"value": value, "valid": True, "reason": None}


def _identity_rows(
    values: Sequence[Mapping[str, object]] | None,
    expected_count: int,
) -> tuple[list[dict[str, object]] | None, str | None]:
    if values is None:
        return None, "forecast_point_identity_missing"
    if len(values) != expected_count:
        return None, "forecast_point_identity_misaligned"
    rows: list[dict[str, object]] = []
    for expected_position, value in enumerate(values):
        logical_sample_id = value.get("logical_sample_id")
        forecast_origin_id = value.get("forecast_origin_id")
        position = value.get("position")
        horizon_offset = value.get("horizon_offset")
        if (
            not isinstance(logical_sample_id, str)
            or not logical_sample_id
            or not isinstance(forecast_origin_id, str)
            or not forecast_origin_id
            or isinstance(position, bool)
            or not isinstance(position, int)
            or position != expected_position
            or isinstance(horizon_offset, bool)
            or not isinstance(horizon_offset, int)
            or horizon_offset < 0
        ):
            return None, "forecast_point_identity_misaligned"
        rows.append(
            {
                "logical_sample_id": logical_sample_id,
                "forecast_origin_id": forecast_origin_id,
                "position": position,
                "horizon_offset": horizon_offset,
            }
        )
    return rows, None


def _int64_values(values: NDArray[np.int64]) -> tuple[int, ...]:
    return tuple(array("q", values.tobytes()))


def _require_declared_members(
    values: NDArray[np.int64],
    labels: tuple[int, ...],
    field: str,
) -> None:
    if set(_int64_values(values)).difference(labels):
        raise AucPrInputError(field, "values outside declared class labels")


def _unavailable_auc_pr(
    reason: str,
    expected_count: int,
    valid_count: int = 0,
) -> _AucPrFields:
    coverage = valid_count / expected_count if expected_count else 0.0
    return {
        "auc_pr": None,
        "auc_pr_valid": False,
        "auc_pr_expected_class_count": expected_count,
        "auc_pr_valid_class_count": valid_count,
        "auc_pr_coverage": float(coverage),
        "auc_pr_unavailable_reason": reason,
    }


class MetricRegistry:
    """Compute evaluation metrics for any experimental track.

    Usage::

        metrics = MetricRegistry.compute("classification", preds, labels)
        # → {"f1_macro": 0.85, "accuracy": 0.90, "auc_pr": None, ...}
    """

    @staticmethod
    def compute(
        task: str,
        predictions: np.ndarray,
        targets: np.ndarray,
        *,
        class_labels: Sequence[int] | None = None,
        seasonal_period: int = 7,
        instance_ids: np.ndarray | None = None,
        y_train: np.ndarray | None = None,
        groups: np.ndarray | None = None,
        y_train_groups: np.ndarray | None = None,
        order: np.ndarray | None = None,
        y_train_order: np.ndarray | None = None,
        mase_aggregation: str = "group_weighted",
        observed_target_mask: np.ndarray | None = None,
        production_state: np.ndarray | None = None,
        forecast_point_identity: Sequence[Mapping[str, object]] | None = None,
        production_state_policy: Mapping[str, object] | None = None,
        production_state_source: str | None = None,
        split_fingerprint: str | None = None,
        data_fingerprint: str | None = None,
        raw_target_identity: str | None = None,
        raw_target_unit: str | None = None,
    ) -> MetricPayload:
        """Compute all metrics for the given task.

        Args:
            task: One of ``"classification"``, ``"forecasting"``, ``"anomaly"``.
            predictions: Model predictions.
            targets: Ground truth targets.
            class_labels: Unique class labels (for classification AUC-PR).
            seasonal_period: Period for MASE naive denominator (forecasting).
            instance_ids: Per-sample instance IDs for EDR computation (classification).
            y_train: Training targets for MASE denominator (forecasting).
            groups: Per-sample forecasting group IDs aligned to predictions/targets.
            y_train_groups: Training group IDs aligned to y_train samples.
            order: Per-sample temporal order aligned to predictions/targets.
            y_train_order: Temporal order aligned to y_train samples.
            mase_aggregation: Primary MASE aggregation when group data is available:
                ``"group_weighted"``, ``"group_macro"``, or ``"flat"``.
        Returns:
            JSON-compatible metrics for the selected task.
        """
        if task == "classification":
            return MetricRegistry.compute_classification(
                predictions,
                targets,
                class_labels=class_labels,
                instance_ids=instance_ids,
            )
        elif task == "forecasting":
            return MetricRegistry.compute_forecasting(
                predictions,
                targets,
                seasonal_period=seasonal_period,
                y_train=y_train,
                groups=groups,
                y_train_groups=y_train_groups,
                order=order,
                y_train_order=y_train_order,
                mase_aggregation=mase_aggregation,
                observed_target_mask=observed_target_mask,
                production_state=production_state,
                forecast_point_identity=forecast_point_identity,
                production_state_policy=production_state_policy,
                production_state_source=production_state_source,
                split_fingerprint=split_fingerprint,
                data_fingerprint=data_fingerprint,
                raw_target_identity=raw_target_identity,
                raw_target_unit=raw_target_unit,
            )
        elif task == "anomaly":
            anomaly_payload: MetricPayload = {}
            anomaly_payload.update(
                MetricRegistry.compute_anomaly(predictions, targets)
            )
            return anomaly_payload
        else:
            msg = f"Unknown task: {task!r}. Expected 'classification', 'forecasting', or 'anomaly'."
            raise ValueError(msg)

    @staticmethod
    def compute_classification(
        predictions: NDArray[np.generic] | Sequence[int | np.integer] | str | bytes,
        targets: NDArray[np.generic] | Sequence[int | np.integer] | str | bytes,
        *,
        class_labels: Sequence[int] | None = None,
        instance_ids: (
            NDArray[np.generic]
            | Sequence[str | int | float | bool | None]
            | None
        ) = None,
    ) -> MetricPayload:
        prediction_values = canonical_class_label_array(
            predictions,
            "predictions",
        )
        target_values = canonical_class_label_array(
            targets,
            "targets",
        )
        identity_values = (
            None
            if instance_ids is None
            else instance_ids
            if isinstance(instance_ids, np.ndarray)
            else canonical_instance_id_array(instance_ids)
        )
        return MetricRegistry._classification_metrics(
            prediction_values,
            target_values,
            class_labels=class_labels,
            instance_ids=identity_values,
        )

    @staticmethod
    def compute_forecasting(
        predictions: np.ndarray,
        targets: np.ndarray,
        *,
        seasonal_period: int = 7,
        y_train: np.ndarray | None = None,
        groups: np.ndarray | None = None,
        y_train_groups: np.ndarray | None = None,
        order: np.ndarray | None = None,
        y_train_order: np.ndarray | None = None,
        mase_aggregation: str = "group_weighted",
        observed_target_mask: np.ndarray | None = None,
        production_state: np.ndarray | None = None,
        forecast_point_identity: Sequence[Mapping[str, object]] | None = None,
        production_state_policy: Mapping[str, object] | None = None,
        production_state_source: str | None = None,
        split_fingerprint: str | None = None,
        data_fingerprint: str | None = None,
        raw_target_identity: str | None = None,
        raw_target_unit: str | None = None,
    ) -> MetricPayload:
        return MetricRegistry._forecasting_metrics(
            predictions,
            targets,
            seasonal_period=seasonal_period,
            y_train=y_train,
            groups=groups,
            y_train_groups=y_train_groups,
            order=order,
            y_train_order=y_train_order,
            mase_aggregation=mase_aggregation,
            observed_target_mask=observed_target_mask,
            production_state=production_state,
            forecast_point_identity=forecast_point_identity,
            production_state_policy=production_state_policy,
            production_state_source=production_state_source,
            split_fingerprint=split_fingerprint,
            data_fingerprint=data_fingerprint,
            raw_target_identity=raw_target_identity,
            raw_target_unit=raw_target_unit,
        )

    @staticmethod
    def compute_anomaly(
        predictions: np.ndarray,
        targets: np.ndarray,
    ) -> dict[str, float]:
        return MetricRegistry._anomaly_metrics(predictions, targets)

    @staticmethod
    def _classification_metrics(
        predictions: NDArray[np.int64],
        targets: NDArray[np.int64],
        class_labels: Sequence[int] | None = None,
        instance_ids: NDArray[np.generic] | None = None,
    ) -> MetricPayload:
        """Compute classification metrics.

        Returns:
            Dict with f1_macro, f1_weighted, auc_pr, accuracy, edr.
        """
        predictions = np.asarray(predictions)
        targets = np.asarray(targets)

        edr_fields = event_detection_fields(predictions, targets, instance_ids)

        declared_class_labels: tuple[int, ...] | None = None
        if class_labels is None:
            inferred: set[int] = {
                int(value) for value in np.asarray(targets).reshape(-1)
            }
            inferred.update(
                int(value) for value in np.asarray(predictions).reshape(-1)
            )
            class_labels = tuple(sorted(inferred))
        else:
            declared_class_labels = canonical_auc_pr_labels(
                class_labels, "class_labels"
            )
            class_labels = declared_class_labels
            _require_declared_members(predictions, class_labels, "predictions")
            _require_declared_members(targets, class_labels, "targets")

        auc_pr_fields = _unavailable_auc_pr(
            "class_labels_unavailable"
            if declared_class_labels is None
            else "prediction_scores_unavailable",
            0 if declared_class_labels is None else len(declared_class_labels),
        )

        class_rate_fields = class_detection_fields(
            predictions, targets, tuple(class_labels)
        )
        core: MetricPayload = {
            "edr": edr_fields["edr"],
            "edr_valid": edr_fields["edr_valid"],
            "edr_event_count": edr_fields["edr_event_count"],
            "edr_detected_event_count": edr_fields["edr_detected_event_count"],
            "edr_unavailable_reason": edr_fields["edr_unavailable_reason"],
            "class_detection_rate": class_rate_fields["class_detection_rate"],
            "class_detection_rate_valid": class_rate_fields[
                "class_detection_rate_valid"
            ],
            "class_detection_rate_expected_class_count": class_rate_fields[
                "class_detection_rate_expected_class_count"
            ],
            "class_detection_rate_eligible_class_count": class_rate_fields[
                "class_detection_rate_eligible_class_count"
            ],
            "class_detection_rate_detected_class_count": class_rate_fields[
                "class_detection_rate_detected_class_count"
            ],
            "class_detection_rate_unavailable_reason": class_rate_fields[
                "class_detection_rate_unavailable_reason"
            ],
            "auc_pr": auc_pr_fields["auc_pr"],
            "auc_pr_valid": auc_pr_fields["auc_pr_valid"],
            "auc_pr_expected_class_count": auc_pr_fields[
                "auc_pr_expected_class_count"
            ],
            "auc_pr_valid_class_count": auc_pr_fields[
                "auc_pr_valid_class_count"
            ],
            "auc_pr_coverage": auc_pr_fields["auc_pr_coverage"],
            "auc_pr_unavailable_reason": auc_pr_fields[
                "auc_pr_unavailable_reason"
            ],
        }

        if targets.size == 0:
            empty_auc_pr = _unavailable_auc_pr(
                "no_observations",
                len(declared_class_labels or ()),
            )
            core["auc_pr"] = empty_auc_pr["auc_pr"]
            core["auc_pr_valid"] = empty_auc_pr["auc_pr_valid"]
            core["auc_pr_expected_class_count"] = empty_auc_pr[
                "auc_pr_expected_class_count"
            ]
            core["auc_pr_valid_class_count"] = empty_auc_pr[
                "auc_pr_valid_class_count"
            ]
            core["auc_pr_coverage"] = empty_auc_pr["auc_pr_coverage"]
            core["auc_pr_unavailable_reason"] = empty_auc_pr[
                "auc_pr_unavailable_reason"
            ]
            empty_result: MetricPayload = {
                **core,
                "f1_macro": None,
                "f1_weighted": None,
                "accuracy": None,
                "f1_macro_valid": False,
                "f1_weighted_valid": False,
                "accuracy_valid": False,
                "f1_macro_unavailable_reason": "no_observations",
                "f1_weighted_unavailable_reason": "no_observations",
                "accuracy_unavailable_reason": "no_observations",
                "confusion_matrix": [
                    [0 for _column in class_labels] for _row in class_labels
                ],
                "class_labels": [int(label) for label in class_labels],
            }
            return empty_result

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f1_macro = float(
                f1_score(
                    targets,
                    predictions,
                    labels=class_labels,
                    average="macro",
                    zero_division="warn",
                )
            )
            f1_weighted = float(
                f1_score(
                    targets,
                    predictions,
                    labels=class_labels,
                    average="weighted",
                    zero_division="warn",
                )
            )
        accuracy = float(accuracy_score(targets, predictions))

        # Confusion matrix (rows=true, cols=predicted)
        cm = confusion_matrix(targets, predictions, labels=class_labels)
        result: MetricPayload = {
            **core,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "accuracy": accuracy,
            "confusion_matrix": [
                [int(cm[row, column]) for column in range(len(class_labels))]
                for row in range(len(class_labels))
            ],
            "class_labels": [int(label) for label in class_labels],
        }
        return result
    @staticmethod
    def _forecasting_metrics(
        predictions: np.ndarray,
        targets: np.ndarray,
        seasonal_period: int = 7,
        y_train: np.ndarray | None = None,
        groups: np.ndarray | None = None,
        y_train_groups: np.ndarray | None = None,
        order: np.ndarray | None = None,
        y_train_order: np.ndarray | None = None,
        mase_aggregation: str = "group_weighted",
        observed_target_mask: np.ndarray | None = None,
        production_state: np.ndarray | None = None,
        forecast_point_identity: Sequence[Mapping[str, object]] | None = None,
        production_state_policy: Mapping[str, object] | None = None,
        production_state_source: str | None = None,
        split_fingerprint: str | None = None,
        data_fingerprint: str | None = None,
        raw_target_identity: str | None = None,
        raw_target_unit: str | None = None,
    ) -> MetricPayload:
        """Compute forecasting metrics.

        Returns:
            Dict with mae, rmse, r2, and explicit MASE aggregation/provenance.
        """
        predictions_raw = np.asarray(predictions, dtype=np.float64)
        targets_raw = np.asarray(targets, dtype=np.float64)
        predictions_flat = predictions_raw.ravel()
        targets_flat = targets_raw.ravel()
        population_size = targets_flat.size

        observed_mask_reason: str | None = None
        if observed_target_mask is None:
            observed_mask = np.isfinite(targets_flat)
            governed_state_inputs = (
                production_state,
                forecast_point_identity,
                production_state_policy,
                production_state_source,
                split_fingerprint,
                data_fingerprint,
                raw_target_identity,
                raw_target_unit,
            )
            if any(value is not None for value in governed_state_inputs) or not np.isfinite(
                targets_flat
            ).all():
                observed_mask_reason = "observed_target_mask_missing"
        else:
            observed_array = np.asarray(observed_target_mask)
            if observed_array.dtype != np.bool_:
                observed_mask = np.zeros(population_size, dtype=np.bool_)
                observed_mask_reason = "observed_target_mask_invalid_dtype"
            elif observed_array.shape != targets_raw.shape:
                observed_mask = np.zeros(population_size, dtype=np.bool_)
                observed_mask_reason = "observed_target_mask_misaligned"
            else:
                observed_mask = observed_array.ravel()
                if not np.array_equal(observed_mask, np.isfinite(targets_flat)):
                    observed_mask_reason = "observed_target_mask_state_mismatch"

        state_reason: str | None = None
        if production_state is None:
            state_values = np.full(population_size, "unknown", dtype=object)
            state_reason = "production_state_missing"
        else:
            state_array = np.asarray(production_state, dtype=object)
            if state_array.shape != targets_raw.shape:
                state_values = np.full(population_size, "unknown", dtype=object)
                state_reason = "production_state_misaligned"
            else:
                state_values = state_array.ravel()
                if any(state not in PRODUCTION_STATES for state in state_values):
                    state_reason = "production_state_invalid"

        policy: dict[str, object] | None = None
        policy_hash: str | None = None
        provenance_reason: str | None = None
        if production_state_policy is None:
            provenance_reason = "production_state_policy_missing"
        else:
            try:
                policy = _canonical_json_copy(production_state_policy)
                policy_hash = _canonical_sha256(policy)
            except (TypeError, ValueError):
                provenance_reason = "production_state_policy_invalid"

        source = None if production_state_source is None else production_state_source.strip()
        if provenance_reason is None and not source:
            provenance_reason = "production_state_source_missing"

        if provenance_reason is None and policy is not None:
            policy_source = policy.get("source")
            policy_target = policy.get("target")
            if not isinstance(policy_source, Mapping) or not isinstance(
                policy_target, Mapping
            ):
                provenance_reason = "production_state_policy_invalid"
            elif (
                raw_target_identity is None
                or raw_target_unit is None
                or policy_source.get("identity") != raw_target_identity
                or policy_target.get("identity") != raw_target_identity
                or policy_source.get("unit") != raw_target_unit
                or policy_target.get("unit") != raw_target_unit
            ):
                provenance_reason = "production_state_source_policy_mismatch"

        if provenance_reason is None and (
            not isinstance(split_fingerprint, str)
            or not split_fingerprint
            or not isinstance(data_fingerprint, str)
            or not data_fingerprint
        ):
            provenance_reason = "production_state_identity_parent_missing"

        identity_rows, identity_reason = _identity_rows(
            forecast_point_identity,
            population_size,
        )
        if provenance_reason is None and identity_reason is not None:
            provenance_reason = identity_reason

        observed_predictions = predictions_flat[observed_mask]
        observed_targets = targets_flat[observed_mask]
        productive_mask = observed_mask & (state_values == "productive")
        productive_predictions = predictions_flat[productive_mask]
        productive_targets = targets_flat[productive_mask]

        r2 = (
            _unavailable_r2(observed_mask_reason)
            if observed_mask_reason is not None
            else _available_r2(observed_targets, observed_predictions)
        )
        if observed_mask_reason is not None:
            r2_prod = _unavailable_r2(observed_mask_reason)
        elif state_reason is not None:
            r2_prod = _unavailable_r2(state_reason)
        elif provenance_reason is not None:
            r2_prod = _unavailable_r2(provenance_reason)
        elif productive_targets.size == 0:
            reason = (
                "unknown_only_productive_population"
                if observed_targets.size > 0
                and np.all(state_values[observed_mask] == "unknown")
                else "no_productive_rows"
            )
            r2_prod = _unavailable_r2(reason)
        else:
            r2_prod = _available_r2(productive_targets, productive_predictions)

        observed_variance = (
            float(np.var(observed_targets, ddof=0))
            if observed_targets.size and np.isfinite(observed_targets).all()
            else None
        )
        productive_variance = (
            float(np.var(productive_targets, ddof=0))
            if productive_targets.size and np.isfinite(productive_targets).all()
            else None
        )

        witness: dict[str, object] | None = None
        productive_mask_hash: str | None = None
        if (
            observed_mask_reason is None
            and state_reason is None
            and provenance_reason is None
            and policy_hash is not None
            and identity_rows is not None
        ):
            points: list[dict[str, object]] = []
            for row, target, observed, state in zip(
                identity_rows,
                targets_flat,
                observed_mask,
                state_values,
                strict=True,
            ):
                points.append(
                    {
                        **row,
                        "raw_target_identity": raw_target_identity,
                        "raw_target_value": float(target) if np.isfinite(target) else None,
                        "observed": bool(observed),
                        "production_state": str(state),
                    }
                )
            witness = {
                "schema_version": 1,
                "productive_mask_policy_hash": policy_hash,
                "split_fingerprint": split_fingerprint,
                "data_fingerprint": data_fingerprint,
                "points": points,
            }
            productive_mask_hash = _canonical_sha256(witness)

        evidence: ForecastingMetricEvidence = {
            "schema_version": FORECASTING_METRIC_EVIDENCE_SCHEMA_VERSION,
            "observed_sample_count": int(observed_targets.size),
            "productive_sample_count": int(productive_targets.size),
            "observed_target_variance": observed_variance,
            "productive_target_variance": productive_variance,
            "productive_fraction": (
                float(productive_targets.size / observed_targets.size)
                if observed_targets.size
                else None
            ),
            "production_state_source": source,
            "production_state_policy": policy,
            "production_state": [str(state) for state in state_values],
            "observed_target_mask": observed_mask.tolist(),
            "productive_mask": productive_mask.tolist(),
            "productive_mask_policy_hash": policy_hash,
            "productive_mask_hash": productive_mask_hash,
            "productive_mask_witness": witness,
            "observed_predictions": observed_predictions.tolist(),
            "observed_targets": observed_targets.tolist(),
            "productive_predictions": productive_predictions.tolist(),
            "productive_targets": productive_targets.tolist(),
        }

        if observed_target_mask is None and np.isfinite(targets_flat).all():
            mae_reason = None
        elif observed_mask_reason is not None:
            mae_reason = observed_mask_reason
        elif observed_targets.size == 0:
            mae_reason = "no_observed_rows"
        elif not np.isfinite(observed_predictions).all():
            mae_reason = "nonfinite_selected_prediction"
        else:
            mae_reason = None
        results: dict[str, object] = {
            "mae": (
                float(mean_absolute_error(observed_targets, observed_predictions))
                if mae_reason is None
                else None
            ),
            "mae_valid": mae_reason is None,
            "mae_reason": mae_reason,
            "mae_unavailable_reason": mae_reason,
            "rmse": (
                float(
                    np.sqrt(
                        mean_squared_error(observed_targets, observed_predictions)
                    )
                )
                if mae_reason is None
                else None
            ),
            "rmse_valid": mae_reason is None,
            "rmse_reason": mae_reason,
            "rmse_unavailable_reason": mae_reason,
            "r2": r2["value"],
            "r2_valid": r2["valid"],
            "r2_reason": r2["reason"],
            "r2_unavailable_reason": r2["reason"],
            "r2_prod": r2_prod["value"],
            "r2_prod_valid": r2_prod["valid"],
            "r2_prod_reason": r2_prod["reason"],
            "r2_prod_unavailable_reason": r2_prod["reason"],
            "forecasting_metric_evidence": evidence,
        }
        results["mase_seasonal_period"] = int(seasonal_period)
        results["mase_definition_schema_version"] = MASE_DEFINITION_SCHEMA_VERSION

        (
            mase_flat,
            flat_source,
            flat_naive_mae,
            flat_scale_n,
        ) = MetricRegistry._compute_mase_flat(
            observed_predictions,
            observed_targets,
            seasonal_period=seasonal_period,
            y_train=y_train,
            groups=groups,
            y_train_groups=y_train_groups,
            order=order,
            y_train_order=y_train_order,
        )
        results["mase_flat"] = mase_flat
        results["mase_flat_naive_mae"] = flat_naive_mae
        results["mase_flat_scale_n"] = flat_scale_n
        results["mase_group_macro"] = float("nan")
        results["mase_group_weighted"] = float("nan")
        results["mase_group_macro_naive_mae"] = float("nan")
        results["mase_group_weighted_naive_mae"] = float("nan")
        results["mase_group_scale_n"] = 0
        results["mase_denominator_source"] = flat_source

        group_metrics = MetricRegistry._compute_grouped_mase(
            observed_predictions,
            observed_targets,
            groups=groups,
            y_train=y_train,
            y_train_groups=y_train_groups,
            order=order,
            y_train_order=y_train_order,
            seasonal_period=seasonal_period,
        )
        if group_metrics is not None:
            grouped_source = group_metrics.pop("mase_denominator_source", None)
            results.update(group_metrics)
            if grouped_source is not None:
                results["mase_denominator_source"] = grouped_source
            if mase_aggregation == "group_macro":
                results["mase"] = results["mase_group_macro"]
                results["mase_naive_mae"] = results["mase_group_macro_naive_mae"]
                results["mase_scale_n"] = results["mase_group_scale_n"]
                results["mase_aggregation"] = "group_macro"
            elif mase_aggregation == "flat":
                results["mase"] = results["mase_flat"]
                results["mase_naive_mae"] = results["mase_flat_naive_mae"]
                results["mase_scale_n"] = results["mase_flat_scale_n"]
                results["mase_aggregation"] = "flat"
            elif mase_aggregation == "group_weighted":
                results["mase"] = results["mase_group_weighted"]
                results["mase_naive_mae"] = results["mase_group_weighted_naive_mae"]
                results["mase_scale_n"] = results["mase_group_scale_n"]
                results["mase_aggregation"] = "group_weighted"
            else:
                msg = "mase_aggregation must be 'group_weighted', 'group_macro', or 'flat'"
                raise ValueError(msg)
        else:
            if not np.isnan(results["mase_flat"]):
                results["mase"] = results["mase_flat"]
                results["mase_naive_mae"] = results["mase_flat_naive_mae"]
                results["mase_scale_n"] = results["mase_flat_scale_n"]
                results["mase_aggregation"] = "flat_fallback"
            else:
                results["mase"] = float("nan")
                results["mase_naive_mae"] = float("nan")
                results["mase_scale_n"] = 0
                results["mase_aggregation"] = "unavailable"

        mase_value = results.get("mase")
        results["mase_valid"] = bool(
            isinstance(mase_value, (int, float)) and np.isfinite(mase_value)
        )
        results["mase_unavailable_reason"] = (
            None if results["mase_valid"] else "mase_nonfinite_or_unavailable"
        )
        results["mase_denominator_sample_size"] = (
            int(np.asarray(y_train).shape[0]) if y_train is not None else 0
        )
        source = str(results.get("mase_denominator_source", "unknown"))
        results["mase_uses_y_train"] = source in {"train_flat", "grouped_train"}
        if not results["mase_valid"]:
            results["mase_warning"] = "mase_nonfinite_or_unavailable"
        elif source.endswith("eval") or source == "eval_flat":
            results["mase_warning"] = "using_evaluation_denominator"
        else:
            results["mase_warning"] = ""

        return results

    @staticmethod
    def _compute_mase_flat(
        predictions: np.ndarray,
        targets: np.ndarray,
        *,
        seasonal_period: int,
        y_train: np.ndarray | None,
        groups: np.ndarray | None,
        y_train_groups: np.ndarray | None,
        order: np.ndarray | None,
        y_train_order: np.ndarray | None,
    ) -> tuple[float, str, float, int]:
        """Compute flat MASE and denominator provenance.

        Flat MASE is valid only for a single chronological series.  It must not
        concatenate shuffled multi-well rows or ravel overlapping horizon
        windows into an artificial denominator.
        """
        if targets.size == 0:
            return float("nan"), "observed_population_unavailable", float("nan"), 0
        scale_data = y_train if y_train is not None else targets
        source = "train_flat" if y_train is not None else "eval_flat"
        scale_order = y_train_order if y_train is not None else order

        for candidate_groups in (groups, y_train_groups):
            if candidate_groups is not None and MetricRegistry._has_missing_values(candidate_groups):
                return float("nan"), "missing_group", float("nan"), 0
            if MetricRegistry._has_multiple_groups(candidate_groups):
                return float("nan"), "multi_group_flat_unavailable", float("nan"), 0

        if scale_order is None:
            return float("nan"), "missing_order", float("nan"), 0

        scale_data = MetricRegistry._ordered_denominator_series(scale_data, scale_order)
        if scale_data is None:
            return float("nan"), "missing_order", float("nan"), 0
        scale_n = int(len(scale_data))
        if len(scale_data) <= seasonal_period:
            return float("inf"), source, 0.0, scale_n
        naive_errors = np.abs(scale_data[seasonal_period:] - scale_data[:-seasonal_period])
        naive_mae = float(np.mean(naive_errors))
        mae = float(mean_absolute_error(targets, predictions))
        if naive_mae <= 1e-12:
            return (0.0 if mae <= 1e-12 else float("inf")), source, naive_mae, scale_n
        return mae / naive_mae, source, naive_mae, scale_n

    @staticmethod
    def _compute_grouped_mase(
        predictions: np.ndarray,
        targets: np.ndarray,
        *,
        groups: np.ndarray | None,
        y_train: np.ndarray | None,
        y_train_groups: np.ndarray | None,
        order: np.ndarray | None,
        y_train_order: np.ndarray | None,
        seasonal_period: int,
    ) -> dict[str, float] | None:
        """Compute macro/weighted group MASE when group metadata is aligned.

        Grouped denominators are sorted inside the metric layer using explicit
        per-sample temporal order.  Missing order makes MASE unavailable rather
        than falling back to arbitrary append order.
        """
        if targets.size == 0:
            return None
        if groups is None:
            return None

        groups = np.asarray(groups)
        n_samples = predictions.shape[0] if predictions.ndim > 0 else len(groups)
        if len(groups) != n_samples:
            logger.warning("Ignoring grouped MASE: groups length does not match samples")
            return None
        if MetricRegistry._has_missing_values(groups):
            logger.warning("Ignoring grouped MASE: groups contain missing values")
            return None

        pred_2d = np.asarray(predictions, dtype=np.float64).reshape(n_samples, -1)
        target_2d = np.asarray(targets, dtype=np.float64).reshape(n_samples, -1)
        order_arr = MetricRegistry._coerce_order(order, n_samples)

        train_by_group: dict[object, np.ndarray] = {}
        train_source_available = False
        if y_train is not None and y_train_groups is not None:
            y_train_arr = np.asarray(y_train, dtype=np.float64)
            y_train_groups_arr = np.asarray(y_train_groups)
            n_train_samples = y_train_arr.shape[0] if y_train_arr.ndim > 0 else len(y_train_groups_arr)
            y_train_order_arr = MetricRegistry._coerce_order(y_train_order, n_train_samples)
            if len(y_train_groups_arr) != n_train_samples:
                logger.warning("Ignoring grouped MASE: y_train_groups length mismatch")
                return None
            if MetricRegistry._has_missing_values(y_train_groups_arr):
                logger.warning("Ignoring grouped MASE: y_train_groups contain missing values")
                return None
            if y_train_order_arr is None:
                logger.warning("Ignoring grouped MASE: missing y_train_order")
                return None
            train_source_available = True
            for group in pd_unique(y_train_groups_arr):
                mask = y_train_groups_arr == group
                series = MetricRegistry._ordered_denominator_series(
                    y_train_arr[mask],
                    y_train_order_arr[mask],
                )
                if series is None:
                    logger.warning(
                        "Ignoring grouped MASE: cannot form ordered training denominator"
                    )
                    return None
                train_by_group[group] = series

        if not train_source_available and order_arr is None:
            logger.warning("Ignoring grouped MASE: missing evaluation order")
            return None

        group_mases = []
        group_weights = []
        group_naive_maes = []
        group_scale_ns = []
        denominator_source = "grouped_train" if train_source_available else "grouped_eval"
        for group in pd_unique(groups):
            mask = groups == group
            group_errors = np.abs(pred_2d[mask] - target_2d[mask]).ravel()
            group_mae = float(np.mean(group_errors))
            scale_data = train_by_group.get(group)
            if scale_data is None:
                if order_arr is None:
                    logger.warning(
                        "Ignoring grouped MASE: no ordered denominator for group %r", group
                    )
                    return None
                scale_data = MetricRegistry._ordered_denominator_series(
                    target_2d[mask],
                    order_arr[mask],
                )
                denominator_source = "grouped_eval"
            if scale_data is None:
                logger.warning("Ignoring grouped MASE: invalid ordered denominator")
                return None
            scale_n = int(len(scale_data))
            if len(scale_data) <= seasonal_period:
                naive_mae = 0.0
                group_mase = float("inf")
            else:
                naive_mae = float(np.mean(np.abs(scale_data[seasonal_period:] - scale_data[:-seasonal_period])))
                group_mase = (
                    0.0 if naive_mae <= 1e-12 and group_mae <= 1e-12
                    else float("inf") if naive_mae <= 1e-12
                    else group_mae / naive_mae
                )
            group_mases.append(group_mase)
            group_weights.append(int(mask.sum()))
            group_naive_maes.append(naive_mae)
            group_scale_ns.append(scale_n)

        if not group_mases:
            return None

        weights = np.asarray(group_weights, dtype=np.float64)
        mases = np.asarray(group_mases, dtype=np.float64)
        naive_maes = np.asarray(group_naive_maes, dtype=np.float64)
        return {
            "mase_group_macro": float(np.mean(mases)),
            "mase_group_weighted": float(np.average(mases, weights=weights)),
            "mase_group_macro_naive_mae": float(np.mean(naive_maes)),
            "mase_group_weighted_naive_mae": float(
                np.average(naive_maes, weights=weights)
            ),
            "mase_group_scale_n": int(np.sum(group_scale_ns)),
            "mase_denominator_source": denominator_source,
        }

    @staticmethod
    def _has_multiple_groups(groups: np.ndarray | None) -> bool:
        if groups is None:
            return False
        values = np.asarray(groups, dtype=object)
        if values.size == 0:
            return False
        values = values.reshape(-1)
        values = np.asarray(
            [v for v in values if not MetricRegistry._is_missing_value(v)],
            dtype=object,
        )
        return len(pd_unique(values)) > 1

    @staticmethod
    def _has_missing_values(values: np.ndarray) -> bool:
        return any(MetricRegistry._is_missing_value(v) for v in np.asarray(values, dtype=object).reshape(-1))

    @staticmethod
    def _is_missing_value(value: object) -> bool:
        if value is None:
            return True
        try:
            if value != value:
                return True
        except (TypeError, ValueError):
            pass
        return False

    @staticmethod
    def _coerce_order(order: np.ndarray | None, n_samples: int) -> np.ndarray | None:
        if order is None:
            return None
        order_arr = np.asarray(order, dtype=object)
        if order_arr.ndim == 0:
            order_arr = order_arr.reshape(1)
        order_arr = order_arr.reshape(-1)
        if len(order_arr) != n_samples:
            logger.warning(
                "Ignoring MASE order: expected %d values, got %d",
                n_samples,
                len(order_arr),
            )
            return None
        if any(MetricRegistry._is_missing_value(v) for v in order_arr):
            logger.warning("Ignoring MASE order: contains missing values")
            return None
        return order_arr

    @staticmethod
    def _ordered_denominator_series(
        values: np.ndarray,
        order: np.ndarray | None,
    ) -> np.ndarray | None:
        """Return one defensible chronological target series for MASE scale.

        For multi-horizon windows, this intentionally uses the first horizon
        value after sorting by sample order instead of raveling all horizons
        into artificial adjacent observations.
        """
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        n_samples = arr.shape[0]
        arr_2d = arr.reshape(n_samples, -1)

        order_arr = MetricRegistry._coerce_order(order, n_samples)
        if order is not None and order_arr is None:
            return None
        if order_arr is not None:
            sort_idx = np.argsort(order_arr, kind="mergesort")
            arr_2d = arr_2d[sort_idx]
        elif arr_2d.shape[1] > 1:
            return None

        return arr_2d[:, 0].astype(np.float64, copy=False)

    @staticmethod
    def _anomaly_metrics(
        predictions: np.ndarray,
        targets: np.ndarray,
    ) -> dict[str, float]:
        """Compute anomaly detection metrics from reconstruction/prediction errors.

        Args:
            predictions: Reconstructed/predicted values.
            targets: Original values (ground truth).

        Returns:
            Dict with error_mean, error_std, error_p50, error_p95, error_p99.
        """
        predictions = np.asarray(predictions, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)

        sq_error = (predictions - targets) ** 2
        timestep_errors = None
        if predictions.ndim == 1:
            errors = np.abs(predictions - targets)
        elif predictions.ndim == 2:
            errors = np.sqrt(np.mean(sq_error, axis=1))
        elif predictions.ndim == 3:
            errors = np.sqrt(np.mean(sq_error, axis=(1, 2)))
            timestep_errors = np.sqrt(np.mean(sq_error, axis=2))
        else:
            errors = np.sqrt(np.mean(sq_error.reshape(sq_error.shape[0], -1), axis=1))

        results: dict[str, float] = {
            "error_mean": float(np.mean(errors)),
            "error_std": float(np.std(errors)),
            "error_p50": float(np.percentile(errors, 50)),
            "error_p95": float(np.percentile(errors, 95)),
            "error_p99": float(np.percentile(errors, 99)),
        }
        if timestep_errors is not None:
            results.update(
                {
                    "timestep_error_mean": float(np.mean(timestep_errors)),
                    "timestep_error_std": float(np.std(timestep_errors)),
                    "timestep_error_p50": float(np.percentile(timestep_errors, 50)),
                    "timestep_error_p95": float(np.percentile(timestep_errors, 95)),
                    "timestep_error_p99": float(np.percentile(timestep_errors, 99)),
                }
            )

        return results


def declared_classification_summary(
    predictions: tuple[int, ...],
    targets: tuple[int, ...],
    class_labels: tuple[int, ...],
) -> tuple[float, ConfusionMatrix]:
    prediction_array = np.asarray(predictions, dtype=np.int64)
    target_array = np.asarray(targets, dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        macro_f1 = float(
            f1_score(
                target_array,
                prediction_array,
                labels=class_labels,
                average="macro",
                zero_division="warn",
            )
        )
    matrix = confusion_matrix(
        target_array,
        prediction_array,
        labels=class_labels,
    )
    return macro_f1, tuple(
        tuple(int(matrix[row, column]) for column in range(len(class_labels)))
        for row in range(len(class_labels))
    )


def pd_unique(values: np.ndarray) -> np.ndarray:
    """Stable unique values for object or numeric group arrays without pandas."""
    return np.asarray(list(dict.fromkeys(np.asarray(values).tolist())), dtype=object)


def format_metrics(results: dict[str, float], task: str = "") -> str:
    """Format a metrics dict as a human-readable string.

    Args:
        results: Dict of metric name → float value.
        task: Optional task name for the header.

    Returns:
        Formatted string with one metric per line.
    """
    lines = []
    if task:
        lines.append(f"  Task: {task}")
    for key, val in sorted(results.items()):
        if isinstance(val, float):
            lines.append(f"  {key:>20s}: {val:.6f}")
        else:
            lines.append(f"  {key:>20s}: {val}")
    return "\n".join(lines)
