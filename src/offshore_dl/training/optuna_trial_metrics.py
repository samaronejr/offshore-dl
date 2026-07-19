from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Final, NotRequired, Protocol, TypeAlias, TypedDict

from offshore_dl.evaluation.aggregation import (
    CvAggregate,
    FoldMetrics,
    FoldResult,
    JsonValue,
    aggregate_scalar_fold_metrics,
    parse_cv_aggregate,
)
from offshore_dl.training.trial_metric_provenance import (
    CV_METRIC_PROVENANCE_SCHEMA_VERSION,
    CvMetricProvenance,
    MASE_PROVENANCE_KEYS,
    MASE_SCORE_KEYS,
    MetricProvenanceContractError,
    build_cv_metric_provenance,
    parse_cv_metric_provenance,
)

JsonPrimitive: TypeAlias = str | int | float | bool | None
TrialAttributeValue: TypeAlias = JsonValue | list[str]
TRIAL_SCORE_METRIC_KEYS: Final = frozenset(
    {
        "accuracy", "auc_pr", "edr", "f1_macro", "f1_weighted",
        "error_mean", "error_p50", "error_p95", "error_p99", "error_std",
        "mae", "mase", "mase_flat", "mase_group_macro", "mase_group_weighted",
        "r2", "r2_prod", "rmse", "val_loss",
        "timestep_error_mean", "timestep_error_p50", "timestep_error_p95",
        "timestep_error_p99", "timestep_error_std",
    }
)


class TrialStateWithName(Protocol):
    name: str


class TrialWithCvAttrsRead(Protocol):
    @property
    def number(self) -> int: ...

    @property
    def value(self) -> float | None: ...

    @property
    def params(self) -> Mapping[str, JsonValue]: ...

    @property
    def state(self) -> TrialStateWithName | JsonPrimitive: ...

    @property
    def user_attrs(self) -> Mapping[str, TrialAttributeValue]: ...


class TrialWithCvAttrs(Protocol):
    def set_user_attr(self, key: str, value: TrialAttributeValue) -> None: ...


class StudyWithTrials(Protocol):
    @property
    def trials(self) -> Sequence[TrialWithCvAttrsRead]: ...


class TrialMetricSummary(TypedDict):
    number: int
    state: str
    value: float | None
    params: dict[str, JsonValue]
    cv_aggregate: NotRequired[CvAggregate]
    cv_metric_names: NotRequired[list[str]]
    cv_metric_provenance: NotRequired[CvMetricProvenance]
    planned_fold_count: NotRequired[int]
    observed_fold_count: NotRequired[int]
    aggregate_stage: NotRequired[str]


@unique
class AggregateStage(StrEnum):
    PARTIAL = "partial"
    PRUNED = "pruned"
    COMPLETE = "complete"
    INVALID_PROVENANCE = "invalid_provenance"


@dataclass(frozen=True, slots=True)
class TrialMetricContext:
    primary_metric: str
    planned_fold_count: int
    aggregate_stage: AggregateStage


@dataclass(frozen=True, slots=True)
class InvalidMetricProvenanceContext:
    planned_fold_count: int
    observed_fold_count: int


def _metric_names_from_aggregate(aggregate: Mapping[str, JsonValue]) -> list[str]:
    names: set[str] = set()
    for key in aggregate:
        for suffix in ("_mean", "_std", "_valid_count", "_invalid_count"):
            if key.endswith(suffix):
                names.add(key[: -len(suffix)])
                break
    return sorted(names)


def _fold_metrics(fold: FoldResult) -> FoldMetrics:
    metrics = fold.get("metrics")
    return {} if metrics is None else metrics


def score_only_fold_results(folds: Sequence[FoldResult]) -> list[FoldResult]:
    selected_folds: list[FoldResult] = []
    for fold in folds:
        metrics = _fold_metrics(fold)
        selected = {
            key: metrics[key]
            for key in sorted(TRIAL_SCORE_METRIC_KEYS)
            if key in metrics
        }
        selected_folds.append({"metrics": selected})
    return selected_folds


def aggregate_cv_fold_metrics(fold_results: Sequence[FoldResult]) -> CvAggregate:
    return aggregate_scalar_fold_metrics(score_only_fold_results(fold_results))


def store_trial_cv_aggregate(
    trial: TrialWithCvAttrs,
    aggregate: Mapping[str, JsonValue],
) -> None:
    payload = parse_cv_aggregate(dict(aggregate))
    assert payload is not None
    trial.set_user_attr("cv_aggregate", payload)
    trial.set_user_attr("cv_metric_names", _metric_names_from_aggregate(payload))


def set_trial_aggregate_stage(
    trial: TrialWithCvAttrs,
    stage: AggregateStage,
) -> None:
    trial.set_user_attr("aggregate_stage", stage.value)


def reset_trial_metric_attrs(trial: TrialWithCvAttrs) -> None:
    for key in (
        "cv_aggregate", "cv_metric_names", "cv_metric_provenance",
        "planned_fold_count", "observed_fold_count", "aggregate_stage",
        "objective_unavailable_reason",
    ):
        trial.set_user_attr(key, None)


def _invalid_metric_provenance(
    error: MetricProvenanceContractError,
    context: InvalidMetricProvenanceContext,
) -> CvMetricProvenance:
    return {
        "cv_metric_provenance_schema_version": CV_METRIC_PROVENANCE_SCHEMA_VERSION,
        "status": "invalid",
        "reason_code": error.code,
        "reason_field": error.field,
        "reason_detail": error.detail,
        "planned_fold_count": context.planned_fold_count,
        "observed_fold_count": context.observed_fold_count,
        "aggregate_stage": "invalid_provenance",
        "consistent_across_folds": False,
    }


def _invalidate_primary_score(
    trial: TrialWithCvAttrs,
    error: MetricProvenanceContractError,
    context: TrialMetricContext,
    observed_fold_count: int,
) -> None:
    trial.set_user_attr(
        "cv_metric_provenance",
        _invalid_metric_provenance(
            error,
            InvalidMetricProvenanceContext(
                planned_fold_count=context.planned_fold_count,
                observed_fold_count=observed_fold_count,
            ),
        ),
    )
    store_trial_cv_aggregate(trial, aggregate_scalar_fold_metrics([]))
    set_trial_aggregate_stage(trial, AggregateStage.INVALID_PROVENANCE)


def require_primary_metric_provenance(
    primary_metric: str,
    provenance: CvMetricProvenance | None,
) -> None:
    if provenance is None:
        if primary_metric not in MASE_SCORE_KEYS:
            return
        raise MetricProvenanceContractError(
            "missing_provenance", primary_metric, "MASE provenance is required"
        )
    provenance = parse_cv_metric_provenance(provenance)
    if provenance.get("status") == "invalid":
        raise MetricProvenanceContractError(
            "invalid_provenance",
            primary_metric,
            f"{provenance.get('reason_code')}:{provenance.get('reason_field')}",
        )
    if primary_metric not in MASE_SCORE_KEYS:
        return
    inconsistent = [
        field
        for field in MASE_PROVENANCE_KEYS
        if provenance[f"{field}_consistent"] is not True
    ]
    if inconsistent:
        raise MetricProvenanceContractError(
            "inconsistent_provenance", primary_metric, ",".join(inconsistent)
        )


def store_trial_metric_snapshot(
    trial: TrialWithCvAttrs,
    fold_results: Sequence[FoldResult],
    context: TrialMetricContext,
) -> CvAggregate:
    trial.set_user_attr("planned_fold_count", context.planned_fold_count)
    trial.set_user_attr("observed_fold_count", len(fold_results))
    set_trial_aggregate_stage(trial, context.aggregate_stage)
    try:
        provenance = build_cv_metric_provenance(fold_results)
    except MetricProvenanceContractError as error:
        _invalidate_primary_score(trial, error, context, len(fold_results))
        raise
    if provenance is not None:
        trial.set_user_attr("cv_metric_provenance", provenance)
    try:
        require_primary_metric_provenance(context.primary_metric, provenance)
    except MetricProvenanceContractError as error:
        _invalidate_primary_score(trial, error, context, len(fold_results))
        raise
    aggregate = aggregate_cv_fold_metrics(fold_results)
    store_trial_cv_aggregate(trial, aggregate)
    return aggregate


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
        cv_metric_provenance = trial.user_attrs.get("cv_metric_provenance")
        if isinstance(cv_metric_provenance, dict):
            summary["cv_metric_provenance"] = parse_cv_metric_provenance(
                cv_metric_provenance
            )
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
        aggregate_stage = trial.user_attrs.get("aggregate_stage")
        if isinstance(aggregate_stage, str):
            summary["aggregate_stage"] = aggregate_stage
        summaries.append(summary)
    return summaries
