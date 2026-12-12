from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, TypeAlias, TypedDict

from .forecasting_fold_evidence import StandardCvFoldEvidence
from .forecasting_fold_evidence import (
    finite_forecast_rows as _finite_forecast_rows,
)
from .forecasting_fold_evidence import nonnegative_int as _nonnegative_int
from .forecasting_fold_evidence import (
    parse_successful_metrics as _parse_successful_metrics,
)
from .forecasting_fold_evidence import positive_int as _positive_int
from .forecasting_fold_evidence import successful_fold as _successful_fold
from .forecasting_split_identity import ContractValue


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


def parse_successful_metrics(
    value: ContractValue,
) -> dict[str, ContractValue] | None:
    return _parse_successful_metrics(value)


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
