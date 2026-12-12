from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Final, TypedDict

from ..evaluation.aggregation import (
    FORECASTING_METRIC_NAMES,
    read_direct_metric,
)
from .forecasting_split_identity import ContractValue


class StandardCvFoldEvidence(TypedDict):
    fold_idx: int
    metrics: dict[str, ContractValue]


_COUNT_FOLD_FIELDS: Final = frozenset({"fold_idx", "metrics", "n_train", "n_val"})
_INDEX_FOLD_FIELDS: Final = frozenset({"fold_idx", "metrics", "sample_indices"})
_DETAILED_FOLD_FIELDS: Final = frozenset(
    {
        "fold_idx",
        "metrics",
        "sample_indices",
        "instance_ids",
        "predictions",
        "targets",
        "history",
        "cost",
        "mase_seasonal_period",
        "target_normalization_metadata",
        "preprocessing_metadata",
        "model_shape_metadata",
    }
)
_DETAILED_FOLD_FIELDS_WITH_METRIC_EVIDENCE: Final = frozenset(
    {*_DETAILED_FOLD_FIELDS, "forecasting_metric_evidence"}
)
_DETAILED_FORECASTING_FOLD_FIELDS: Final = frozenset(
    {
        *_DETAILED_FOLD_FIELDS,
        "observed_target_mask",
        "target_observation_count",
        "target_exclusion_count",
    }
)
_DETAILED_FORECASTING_FOLD_FIELDS_WITH_METRIC_EVIDENCE: Final = frozenset(
    {*_DETAILED_FORECASTING_FOLD_FIELDS, "forecasting_metric_evidence"}
)
_DETAILED_A3_FOLD_FIELDS: Final = frozenset(
    {*_DETAILED_FORECASTING_FOLD_FIELDS, "prediction_governance"}
)
_DETAILED_A3_FOLD_FIELDS_WITH_METRIC_EVIDENCE: Final = frozenset(
    {*_DETAILED_A3_FOLD_FIELDS, "forecasting_metric_evidence"}
)
_DETAILED_FIELD_SETS: Final = (
    _DETAILED_FOLD_FIELDS,
    _DETAILED_FOLD_FIELDS_WITH_METRIC_EVIDENCE,
    _DETAILED_FORECASTING_FOLD_FIELDS,
    _DETAILED_FORECASTING_FOLD_FIELDS_WITH_METRIC_EVIDENCE,
    _DETAILED_A3_FOLD_FIELDS,
    _DETAILED_A3_FOLD_FIELDS_WITH_METRIC_EVIDENCE,
)
_FOLD_FIELD_SETS: Final = (
    _COUNT_FOLD_FIELDS,
    _INDEX_FOLD_FIELDS,
    *_DETAILED_FIELD_SETS,
)


def positive_int(value: ContractValue) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def nonnegative_int(value: ContractValue) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def parse_successful_metrics(
    value: ContractValue,
) -> dict[str, ContractValue] | None:
    if not isinstance(value, Mapping) or not value:
        return None
    metrics: dict[str, ContractValue] = dict(value)
    base_names = {name for name in FORECASTING_METRIC_NAMES if name in metrics}
    if not base_names:
        return None
    available = False
    for name in base_names:
        parsed = read_direct_metric(metrics, name)
        if parsed.available:
            available = True
            continue
        reason = metrics.get(f"{name}_unavailable_reason")
        if (
            metrics.get(f"{name}_valid") is not False
            or metrics[name] is not None
            or not isinstance(reason, str)
            or not reason.strip()
            or parsed.unavailable_reason != reason
        ):
            return None
    return metrics if available else None


def finite_forecast_rows(
    value: ContractValue,
    expected_rows: int,
    horizon: int,
) -> bool:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != expected_rows
    ):
        return False
    return all(
        isinstance(row, Sequence)
        and not isinstance(row, (str, bytes))
        and len(row) == horizon
        and all(
            not isinstance(item, bool)
            and isinstance(item, (int, float))
            and math.isfinite(item)
            for item in row
        )
        for row in value
    )


def _valid_instance_ids(
    value: ContractValue,
    expected_indices: tuple[int, ...],
) -> bool:
    expected_rows = len(expected_indices)
    if not (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == expected_rows
        and all(
            (isinstance(item, str) and bool(item))
            or (isinstance(item, int) and not isinstance(item, bool))
            for item in value
        )
    ):
        return False
    if len(set(value)) != expected_rows:
        return False
    if all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        return tuple(value) == expected_indices
    return True


def successful_fold(
    value: ContractValue,
    horizon: int,
) -> StandardCvFoldEvidence | None:
    if not isinstance(value, Mapping):
        return None
    fields = frozenset(value)
    if fields not in _FOLD_FIELD_SETS:
        return None
    fold_idx = nonnegative_int(value.get("fold_idx"))
    metrics = parse_successful_metrics(value.get("metrics"))
    if fold_idx is None or metrics is None:
        return None
    if fields == _COUNT_FOLD_FIELDS:
        if (
            positive_int(value.get("n_train")) is None
            or positive_int(value.get("n_val")) is None
        ):
            return None
        return {"fold_idx": fold_idx, "metrics": metrics}
    sample_indices = value.get("sample_indices")
    if (
        not isinstance(sample_indices, Sequence)
        or isinstance(sample_indices, (str, bytes))
        or not sample_indices
    ):
        return None
    parsed_indices = tuple(nonnegative_int(item) for item in sample_indices)
    if any(item is None for item in parsed_indices):
        return None
    indices = tuple(item for item in parsed_indices if item is not None)
    if len(set(indices)) != len(indices):
        return None
    if fields in _DETAILED_FIELD_SETS:
        row_count = len(indices)
        if (
            not _valid_instance_ids(value.get("instance_ids"), indices)
            or not finite_forecast_rows(value.get("predictions"), row_count, horizon)
            or not finite_forecast_rows(value.get("targets"), row_count, horizon)
            or not isinstance(value.get("history"), Mapping)
            or not isinstance(value.get("cost"), Mapping)
            or positive_int(value.get("mase_seasonal_period")) is None
            or not isinstance(value.get("model_shape_metadata"), Mapping)
            or (
                "forecasting_metric_evidence" in fields
                and not isinstance(value.get("forecasting_metric_evidence"), Mapping)
            )
            or (
                "prediction_governance" in fields
                and not isinstance(value.get("prediction_governance"), Mapping)
            )
        ):
            return None
    return {"fold_idx": fold_idx, "metrics": metrics}
