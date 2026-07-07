from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import NotRequired, Protocol, TypeAlias, TypedDict

MetricScalar: TypeAlias = int | float
JsonPrimitive: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
MetricInputValue: TypeAlias = JsonValue | numbers.Real
MetricAggregate: TypeAlias = dict[str, MetricScalar]


class TrialStateWithName(Protocol):
    name: str


class TrialWithCvAttrs(Protocol):
    number: int
    value: float | None
    params: Mapping[str, JsonValue]
    state: TrialStateWithName | JsonPrimitive
    user_attrs: Mapping[str, MetricInputValue]

    def set_user_attr(self, key: str, value: JsonValue) -> None: ...


class StudyWithTrials(Protocol):
    trials: Sequence[TrialWithCvAttrs]


class TrialMetricSummary(TypedDict):
    number: int
    state: str
    value: float | None
    params: dict[str, JsonValue]
    cv_aggregate: NotRequired[MetricAggregate]
    cv_metric_names: NotRequired[list[str]]


def _json_numeric_mapping(mapping: Mapping[str, MetricInputValue]) -> MetricAggregate:
    payload: MetricAggregate = {}
    for key, value in mapping.items():
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            continue
        if not math.isfinite(float(value)):
            continue
        if isinstance(value, numbers.Integral):
            payload[str(key)] = int(value)
        else:
            payload[str(key)] = float(value)
    return payload


def _metric_names_from_aggregate(aggregate: Mapping[str, MetricScalar]) -> list[str]:
    names: set[str] = set()
    for key in aggregate:
        for suffix in ("_mean", "_std", "_valid_count", "_invalid_count"):
            if key.endswith(suffix):
                names.add(key[: -len(suffix)])
                break
    return sorted(names)


def aggregate_cv_fold_metrics(fold_results: list[dict]) -> MetricAggregate:
    from offshore_dl.training.experiment import ExperimentRunner

    return ExperimentRunner._aggregate_folds(fold_results)


def store_trial_cv_aggregate(
    trial: TrialWithCvAttrs,
    aggregate: Mapping[str, MetricInputValue],
) -> None:
    payload = _json_numeric_mapping(aggregate)
    if not payload:
        return
    trial.set_user_attr("cv_aggregate", payload)
    trial.set_user_attr("cv_metric_names", _metric_names_from_aggregate(payload))


def trial_metric_summaries(study: StudyWithTrials) -> list[TrialMetricSummary]:
    summaries: list[TrialMetricSummary] = []
    for trial in study.trials:
        value = trial.value
        summary = {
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
        if isinstance(cv_aggregate, Mapping):
            summary["cv_aggregate"] = _json_numeric_mapping(cv_aggregate)
        cv_metric_names = trial.user_attrs.get("cv_metric_names")
        if isinstance(cv_metric_names, list):
            summary["cv_metric_names"] = [str(name) for name in cv_metric_names]
        summaries.append(summary)
    return summaries
