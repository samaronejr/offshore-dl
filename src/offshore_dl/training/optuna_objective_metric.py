"""Resolve a declared Optuna metric without numeric substitution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import final

import optuna

from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    CvAggregate,
    FoldResult,
    JsonValue,
    MetricInputValue,
    parse_cv_aggregate,
    parse_cv_aggregate_state,
    fold_metrics,
)
from offshore_dl.evaluation.scalar_metric import finite_json_float, is_json_value
from offshore_dl.training.optuna_trial_metrics import TRIAL_SCORE_METRIC_KEYS
from offshore_dl.training.trial_metric_provenance import (
    CvMetricProvenance,
    MASE_SCORE_KEYS,
)
from offshore_dl.training.trial_metric_provenance_schema import (
    parse_cv_metric_provenance,
    require_primary_metric_provenance,
)


@final
class UnknownObjectiveMetricError(ValueError):
    """Configured primary metric is not a supported trial score."""

    __slots__ = ("metric",)

    metric: str

    def __init__(self, metric: str) -> None:
        self.metric = metric
        super().__init__(f"Unknown primary metric: {metric!r}")


@dataclass(frozen=True, slots=True)
class ObjectiveMetricCoverage:
    planned_fold_count: int
    observed_fold_count: int
    require_planned_coverage: bool


@final
class ObjectiveMetricUnavailable(optuna.TrialPruned):
    """Declared aggregate mean has no finite JSON-float representation."""

    __slots__ = ("coverage",)

    coverage: ObjectiveMetricCoverage

    def __init__(self, message: str, coverage: ObjectiveMetricCoverage) -> None:
        super().__init__(message)
        self.coverage = coverage


@dataclass(frozen=True, slots=True)
class AggregateObjectiveInput:
    aggregate: JsonValue | None
    planned_fold_count: JsonValue | None
    observed_fold_count: JsonValue | None
    metric_provenance: JsonValue | None


@dataclass(frozen=True, slots=True)
class AggregateObjectiveSnapshot:
    aggregate: CvAggregate
    coverage: ObjectiveMetricCoverage
    metric_provenance: CvMetricProvenance | None
    unavailable_metric_fields: tuple[str, ...]


def _required_fold_count(value: JsonValue | None, field: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    code = "missing_fold_coverage" if value is None else "invalid_fold_coverage"
    raise AggregationContractError(code, field, "expected an explicit non-negative integer")


def _validated_coverage(planned: int, observed: int) -> ObjectiveMetricCoverage:
    if observed > planned:
        detail = f"observed/planned={observed}/{planned}"
        raise AggregationContractError("invalid_fold_coverage", "observed_fold_count", detail)
    return ObjectiveMetricCoverage(planned, observed, True)


def complete_fold_coverage(
    independently_planned: int | None,
    reported_planned: JsonValue | None,
    observed: int,
) -> ObjectiveMetricCoverage:
    planned = independently_planned
    if planned is None:
        planned = _required_fold_count(reported_planned, "planned_fold_count")
    else:
        planned = _required_fold_count(planned, "planned_fold_count")
    if reported_planned is not None:
        reported = _required_fold_count(reported_planned, "planned_fold_count")
        if reported != planned:
            detail = f"independent/reported={planned}/{reported}"
            raise AggregationContractError("inconsistent_fold_coverage", "planned_fold_count", detail)
    return _validated_coverage(planned, observed)


def _snapshot_context(
    source: AggregateObjectiveInput,
    primary_metric: str,
) -> tuple[ObjectiveMetricCoverage, CvMetricProvenance | None]:
    observed = _required_fold_count(source.observed_fold_count, "observed_fold_count")
    coverage = complete_fold_coverage(None, source.planned_fold_count, observed)
    provenance = (
        None
        if source.metric_provenance is None
        else parse_cv_metric_provenance(source.metric_provenance)
    )
    if provenance is not None or primary_metric in MASE_SCORE_KEYS:
        require_primary_metric_provenance(
            primary_metric,
            provenance,
            observed_fold_count=coverage.observed_fold_count,
        )
    return coverage, provenance


def aggregate_objective_snapshot(
    source: AggregateObjectiveInput,
    primary_metric: str,
) -> AggregateObjectiveSnapshot:
    state = parse_cv_aggregate_state(source.aggregate)
    if state is None:
        detail = "declared objective requires a canonical aggregate"
        raise AggregationContractError("missing_aggregate", "cv_aggregate", detail)
    aggregate, unavailable = state
    coverage, provenance = _snapshot_context(source, primary_metric)
    _ = parse_cv_aggregate_state(
        source.aggregate,
        observed_fold_count=coverage.observed_fold_count,
    )
    primary_error = next(
        (
            error
            for error in unavailable
            if error.field.rsplit("_", maxsplit=1)[0] == primary_metric
        ),
        None,
    )
    if primary_error is not None:
        diagnostic_aggregate = (
            source.aggregate if isinstance(source.aggregate, dict) else aggregate
        )
        raise ObjectiveMetricUnavailable(
            _unavailable_message(
                primary_metric,
                diagnostic_aggregate,
                coverage,
                primary_error.detail,
            ),
            coverage,
        ) from primary_error
    return AggregateObjectiveSnapshot(
        aggregate,
        coverage,
        provenance,
        tuple(error.field for error in unavailable),
    )


def validate_declared_objective_metric(primary_metric: str) -> None:
    if primary_metric not in TRIAL_SCORE_METRIC_KEYS:
        raise UnknownObjectiveMetricError(primary_metric)


def canonicalize_objective_folds(
    fold_results: Sequence[FoldResult],
) -> list[FoldResult]:
    canonical: list[FoldResult] = []
    for fold in fold_results:
        metrics: dict[str, MetricInputValue] = {}
        for key, value in fold_metrics(fold).items():
            if key == "val_loss":
                continue
            numeric = finite_json_float(value) if key in TRIAL_SCORE_METRIC_KEYS else None
            metrics[key] = (
                numeric
                if numeric is not None
                else value if is_json_value(value) else None
            )
        history = fold_metrics(fold, "history")
        val_loss = finite_json_float(history.get("final_val_loss"))
        if val_loss is not None:
            metrics["val_loss"] = val_loss
        canonical_fold = dict(fold)
        canonical_fold["metrics"] = metrics
        canonical.append(canonical_fold)
    return canonical


def _coverage_counts(
    expected_value: JsonValue,
    coverage: ObjectiveMetricCoverage,
) -> tuple[int, int, int | None]:
    expected = (
        expected_value
        if isinstance(expected_value, int) and not isinstance(expected_value, bool)
        else None
    )
    observed = coverage.observed_fold_count
    planned = coverage.planned_fold_count
    if (
        isinstance(observed, bool)
        or isinstance(planned, bool)
        or observed < 0
        or planned < 0
        or observed > planned
    ):
        raise AggregationContractError(
            "invalid_fold_coverage",
            "objective",
            f"observed/planned={observed}/{planned}",
        )
    return planned, observed, expected


def _unavailable_message(
    primary_metric: str,
    aggregate: CvAggregate,
    coverage: ObjectiveMetricCoverage,
    reason: str | None = None,
) -> str:
    planned = coverage.planned_fold_count
    observed = coverage.observed_fold_count
    fold_coverage = observed / planned if planned else 0.0
    detail = f"; reason={reason}" if reason is not None else ""
    counts = "/".join(
        str(aggregate.get(f"{primary_metric}_{kind}_count"))
        for kind in ("valid", "missing", "invalid")
    )
    return " ".join(
        (
            f"Primary metric {primary_metric!r} is unavailable;",
            f"observed/planned fold coverage={observed}/{planned}",
            f"({fold_coverage:.6f}); metric valid/missing/invalid={counts};",
            f"available aggregate keys={sorted(aggregate)}{detail}",
        )
    )


def declared_objective_value(
    primary_metric: str,
    aggregate: CvAggregate | None,
    coverage: ObjectiveMetricCoverage,
) -> float:
    parsed = parse_cv_aggregate(aggregate, observed_fold_count=coverage.observed_fold_count)
    if parsed is None:
        raise AggregationContractError(
            "missing_aggregate",
            "cv_aggregate",
            "declared objective requires a canonical aggregate",
        )

    metric_key = f"{primary_metric}_mean"
    expected_value = parsed.get(f"{primary_metric}_expected_count")
    planned, observed, expected = _coverage_counts(expected_value, coverage)
    if expected is not None and expected != observed:
        raise AggregationContractError(
            "inconsistent_objective_coverage",
            primary_metric,
            f"aggregate/observed={expected}/{observed}",
        )

    value = finite_json_float(parsed.get(metric_key))
    valid = parsed.get(f"{primary_metric}_valid_count")
    invalid = parsed.get(f"{primary_metric}_invalid_count")
    missing = parsed.get(f"{primary_metric}_missing_count")
    full_observed_coverage = (
        expected == observed and valid == observed and invalid == 0 and missing == 0
    )
    full_planned_coverage = not coverage.require_planned_coverage or observed == planned
    if value is not None and full_observed_coverage and full_planned_coverage:
        return value

    raise optuna.TrialPruned(_unavailable_message(primary_metric, parsed, coverage))
