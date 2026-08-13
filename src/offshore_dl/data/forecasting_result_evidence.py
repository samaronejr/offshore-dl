from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal, TypeAlias, TypedDict

from offshore_dl.data.forecasting_split_identity import ContractValue
from offshore_dl.evaluation.aggregation import (
    FORECASTING_METRIC_NAMES,
    read_direct_metric,
)


class EnsembleStackEvidence(TypedDict):
    kind: Literal["ensemble_stack"]
    model_count: int


class ChronosFinetuneEvidence(TypedDict):
    kind: Literal["chronos_finetune"]
    checkpoint_directory: str


SuccessfulResultEvidence: TypeAlias = EnsembleStackEvidence | ChronosFinetuneEvidence


def parse_successful_result_evidence(
    value: ContractValue,
) -> SuccessfulResultEvidence | None:
    if not isinstance(value, Mapping):
        return None
    kind = value.get("kind")
    if kind == "ensemble_stack":
        model_count = value.get("model_count")
        if (
            set(value) != {"kind", "model_count"}
            or isinstance(model_count, bool)
            or not isinstance(model_count, int)
            or model_count < 1
        ):
            return None
        return {"kind": "ensemble_stack", "model_count": model_count}
    if kind == "chronos_finetune":
        checkpoint_directory = value.get("checkpoint_directory")
        if (
            set(value) != {"kind", "checkpoint_directory"}
            or not isinstance(checkpoint_directory, str)
            or not checkpoint_directory.strip()
        ):
            return None
        return {
            "kind": "chronos_finetune",
            "checkpoint_directory": checkpoint_directory,
        }
    return None


class StandardCvFoldEvidence(TypedDict):
    fold_idx: int
    metrics: dict[str, ContractValue]


_COUNT_FOLD_FIELDS = {"fold_idx", "metrics", "n_train", "n_val"}
_INDEX_FOLD_FIELDS = {"fold_idx", "metrics", "sample_indices"}
_DETAILED_FOLD_FIELDS = {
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
_DETAILED_FOLD_FIELDS_WITH_METRIC_EVIDENCE = {
    *_DETAILED_FOLD_FIELDS,
    "forecasting_metric_evidence",
}


def _positive_int(value: ContractValue) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _nonnegative_int(value: ContractValue) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def parse_successful_metrics(
    value: ContractValue,
) -> dict[str, ContractValue] | None:
    if not isinstance(value, Mapping) or not value:
        return None
    metrics = dict(value)
    base_names = {name for name in FORECASTING_METRIC_NAMES if name in metrics}
    if not base_names:
        return None
    available = False
    for name in base_names:
        if name not in metrics:
            return None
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


def _finite_forecast_rows(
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


def parse_successful_heldout_evidence(
    payload: Mapping[str, ContractValue],
    declared_count: ContractValue,
    horizon: int,
) -> tuple[int, ...] | None:
    """Parse a required complete held-out block with exact row identity."""
    fields = {"test_indices", "test_predictions", "test_targets"}
    present = fields.intersection(payload)
    if not present:
        return None
    count = _positive_int(declared_count)
    indices_value = payload.get("test_indices")
    if (
        present != fields
        or count is None
        or not isinstance(indices_value, Sequence)
        or isinstance(indices_value, (str, bytes))
        or len(indices_value) != count
    ):
        return None
    parsed = tuple(_nonnegative_int(item) for item in indices_value)
    if any(item is None for item in parsed):
        return None
    indices = tuple(item for item in parsed if item is not None)
    if len(set(indices)) != count:
        return None
    if not _finite_forecast_rows(payload.get("test_predictions"), count, horizon):
        return None
    if not _finite_forecast_rows(payload.get("test_targets"), count, horizon):
        return None
    return indices


def _successful_fold(
    value: ContractValue,
    horizon: int,
) -> StandardCvFoldEvidence | None:
    if not isinstance(value, Mapping):
        return None
    fields = set(value)
    if fields not in (
        _COUNT_FOLD_FIELDS,
        _INDEX_FOLD_FIELDS,
        _DETAILED_FOLD_FIELDS,
        _DETAILED_FOLD_FIELDS_WITH_METRIC_EVIDENCE,
    ):
        return None
    fold_idx = _nonnegative_int(value.get("fold_idx"))
    metrics = parse_successful_metrics(value.get("metrics"))
    if fold_idx is None or metrics is None:
        return None
    if fields == _COUNT_FOLD_FIELDS:
        n_train = value.get("n_train")
        n_val = value.get("n_val")
        if _positive_int(n_train) is None or _positive_int(n_val) is None:
            return None
        return {"fold_idx": fold_idx, "metrics": metrics}
    sample_indices = value.get("sample_indices")
    if (
        not isinstance(sample_indices, Sequence)
        or isinstance(sample_indices, (str, bytes))
        or not sample_indices
    ):
        return None
    parsed_indices = tuple(_nonnegative_int(item) for item in sample_indices)
    if any(item is None for item in parsed_indices):
        return None
    indices = tuple(item for item in parsed_indices if item is not None)
    if len(set(indices)) != len(indices):
        return None
    if fields in (
        _DETAILED_FOLD_FIELDS,
        _DETAILED_FOLD_FIELDS_WITH_METRIC_EVIDENCE,
    ):
        row_count = len(indices)
        if (
            not _valid_instance_ids(value.get("instance_ids"), indices)
            or not _finite_forecast_rows(value.get("predictions"), row_count, horizon)
            or not _finite_forecast_rows(value.get("targets"), row_count, horizon)
            or not isinstance(value.get("history"), Mapping)
            or not isinstance(value.get("cost"), Mapping)
            or _positive_int(value.get("mase_seasonal_period")) is None
            or not isinstance(value.get("model_shape_metadata"), Mapping)
            or (
                fields == _DETAILED_FOLD_FIELDS_WITH_METRIC_EVIDENCE
                and not isinstance(value.get("forecasting_metric_evidence"), Mapping)
            )
        ):
            return None
    return {"fold_idx": fold_idx, "metrics": metrics}


def parse_successful_cv_results(
    value: ContractValue,
    declared_count: ContractValue,
    horizon: int,
) -> tuple[StandardCvFoldEvidence, ...] | None:
    count = _positive_int(declared_count)
    if (
        count is None
        or not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != count
    ):
        return None
    folds: list[StandardCvFoldEvidence] = []
    for item in value:
        fold = _successful_fold(item, horizon)
        if fold is None:
            return None
        folds.append(fold)
    if tuple(sorted(fold["fold_idx"] for fold in folds)) != tuple(range(count)):
        return None
    return tuple(folds)
