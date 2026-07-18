from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NotRequired, Protocol, TypeAlias, TypedDict

from offshore_dl.evaluation.aggregation import (
    CvAggregate,
    FoldResult,
    JsonValue,
    aggregate_scalar_fold_metrics,
    parse_cv_aggregate,
)

JsonPrimitive: TypeAlias = str | int | float | bool | None
TrialAttributeValue: TypeAlias = JsonValue | list[str]


class TrialStateWithName(Protocol):
    name: str


class TrialWithCvAttrs(Protocol):
    number: int
    value: float | None
    params: Mapping[str, JsonValue]
    state: TrialStateWithName | JsonPrimitive
    user_attrs: Mapping[str, TrialAttributeValue]

    def set_user_attr(self, key: str, value: TrialAttributeValue) -> None: ...


class StudyWithTrials(Protocol):
    trials: Sequence[TrialWithCvAttrs]


class TrialMetricSummary(TypedDict):
    number: int
    state: str
    value: float | None
    params: dict[str, JsonValue]
    cv_aggregate: NotRequired[CvAggregate]
    cv_metric_names: NotRequired[list[str]]
    planned_fold_count: NotRequired[int]
    observed_fold_count: NotRequired[int]


def _metric_names_from_aggregate(aggregate: Mapping[str, JsonValue]) -> list[str]:
    names: set[str] = set()
    for key in aggregate:
        for suffix in ("_mean", "_std", "_valid_count", "_invalid_count"):
            if key.endswith(suffix):
                names.add(key[: -len(suffix)])
                break
    return sorted(names)


def aggregate_cv_fold_metrics(fold_results: Sequence[FoldResult]) -> CvAggregate:
    return aggregate_scalar_fold_metrics(fold_results)


def store_trial_cv_aggregate(
    trial: TrialWithCvAttrs,
    aggregate: Mapping[str, JsonValue],
) -> None:
    payload = parse_cv_aggregate(dict(aggregate))
    assert payload is not None
    trial.set_user_attr("cv_aggregate", payload)
    trial.set_user_attr("cv_metric_names", _metric_names_from_aggregate(payload))


def trial_metric_summaries(study: StudyWithTrials) -> list[TrialMetricSummary]:
    summaries: list[TrialMetricSummary] = []
    for trial in study.trials:
        value = trial.value
        summary: TrialMetricSummary = {
            "number": int(trial.number),
            "state": str(getattr(trial.state, "name", trial.state)),
            "value": (
                float(value)
                if value is not None and math.isfinite(float(value))
                else None
            ),
            "params": dict(trial.params),
        }
        cv_aggregate = trial.user_attrs.get("cv_aggregate")
        if isinstance(cv_aggregate, dict):
            parsed_aggregate = parse_cv_aggregate(cv_aggregate)
            assert parsed_aggregate is not None
            summary["cv_aggregate"] = parsed_aggregate
        cv_metric_names = trial.user_attrs.get("cv_metric_names")
        if isinstance(cv_metric_names, list):
            summary["cv_metric_names"] = [str(name) for name in cv_metric_names]
        planned_fold_count = trial.user_attrs.get("planned_fold_count")
        if isinstance(planned_fold_count, int) and not isinstance(
            planned_fold_count, bool
        ):
            summary["planned_fold_count"] = planned_fold_count
        observed_fold_count = trial.user_attrs.get("observed_fold_count")
        if isinstance(observed_fold_count, int) and not isinstance(
            observed_fold_count, bool
        ):
            summary["observed_fold_count"] = observed_fold_count
        summaries.append(summary)
    return summaries
