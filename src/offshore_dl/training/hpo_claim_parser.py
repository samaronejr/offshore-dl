from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Never, final

from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    CvAggregate,
    MetricUnavailableContractError,
    parse_cv_aggregate,
    read_cv_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    finite_json_float,
    is_json_object,
    json_values_equal,
)
from offshore_dl.training.trial_metric_provenance import (
    MetricProvenanceContractError,
)
from offshore_dl.training.trial_metric_provenance_schema import (
    parse_cv_metric_provenance,
    require_primary_metric_provenance,
)

_PRIMARY_METRIC_BY_DATASET: Final[Mapping[str, str]] = {
    "3w": "f1_macro",
    "ganymede": "mae",
    "spe_berg": "mae",
    "volve": "mae",
}
_TRIAL_STATES: Final = frozenset(
    {"COMPLETE", "PRUNED", "FAIL", "RUNNING", "WAITING"}
)


@final
class HpoClaimContractError(Exception):
    __slots__ = ("code", "field", "detail")

    def __init__(self, code: str, field: str, detail: str) -> None:
        super().__init__(f"{code}: {field}: {detail}")
        self.code = code
        self.field = field
        self.detail = detail


@dataclass(frozen=True, slots=True)
class CompleteTrialEvidence:
    number: int
    value: float
    params: JsonObject


@dataclass(frozen=True, slots=True)
class ParsedHpoClaimFields:
    primary_metric: str
    complete_trials: tuple[CompleteTrialEvidence, ...]
    cv_aggregate: CvAggregate
    best_params: JsonObject
    best_value: float
    trial_count: int


def _fail(code: str, field: str, detail: str) -> Never:
    raise HpoClaimContractError(code, field, detail)


def _object(value: JsonValue | None, field: str, *, nonempty: bool) -> JsonObject:
    if not is_json_object(value):
        _fail("invalid_type", field, "expected object")
    if nonempty and not value:
        _fail("empty_object", field, "expected non-empty object")
    return value


def _integer(value: JsonValue | None, field: str, *, minimum: int) -> int:
    if isinstance(value, bool):
        _fail("invalid_type", field, "boolean is not an integer")
    if not isinstance(value, int):
        _fail("invalid_type", field, "expected integer")
    if value < minimum:
        _fail("invalid_value", field, f"expected integer >= {minimum}")
    return value


def _primary_metric(dataset: str) -> str:
    metric = _PRIMARY_METRIC_BY_DATASET.get(dataset)
    if metric is None:
        _fail("unsupported_dataset", "dataset", dataset)
    return metric


def _parsed_aggregate(
    value: JsonValue | None,
    *,
    field: str,
    observed_fold_count: int,
) -> CvAggregate:
    try:
        aggregate = parse_cv_aggregate(
            value,
            observed_fold_count=observed_fold_count,
        )
    except (AggregationContractError, MetricUnavailableContractError) as error:
        raise HpoClaimContractError(error.code, f"{field}.{error.field}", error.detail) from error
    if aggregate is None or len(aggregate) <= 2:
        _fail("missing_aggregate", field, "expected a non-empty metric aggregate")
    return aggregate


def _complete_trial(
    trial: JsonObject,
    primary_metric: str,
    trial_index: int,
    trial_number: int,
) -> CompleteTrialEvidence:
    prefix = f"hpo.trials[{trial_index}]"
    planned = _integer(trial.get("planned_fold_count"), f"{prefix}.planned_fold_count", minimum=1)
    observed = _integer(trial.get("observed_fold_count"), f"{prefix}.observed_fold_count", minimum=1)
    if observed != planned:
        _fail("partial_fold_coverage", prefix, f"observed/planned={observed}/{planned}")
    if trial.get("aggregate_stage") != "complete":
        _fail("invalid_aggregate_stage", f"{prefix}.aggregate_stage", "expected complete")
    raw_names = trial.get("cv_metric_names")
    if not isinstance(raw_names, list):
        _fail("invalid_type", f"{prefix}.cv_metric_names", "expected string array")
    names: list[str] = []
    for name in raw_names:
        if not isinstance(name, str):
            _fail("invalid_type", f"{prefix}.cv_metric_names", "expected string array")
        names.append(name)
    if names != sorted(set(names)) or primary_metric not in names:
        _fail("missing_primary_metric", f"{prefix}.cv_metric_names", primary_metric)
    aggregate = _parsed_aggregate(
        trial.get("cv_aggregate"),
        field=f"{prefix}.cv_aggregate",
        observed_fold_count=observed,
    )
    metric = read_cv_metric(
        aggregate,
        primary_metric,
        observed_fold_count=observed,
    )
    if not metric.available or metric.value is None:
        _fail("unusable_primary_metric", prefix, metric.unavailable_reason or primary_metric)
    raw_provenance = trial.get("cv_metric_provenance")
    try:
        provenance = parse_cv_metric_provenance(raw_provenance)
        require_primary_metric_provenance(
            primary_metric,
            provenance,
            observed_fold_count=observed,
        )
    except MetricProvenanceContractError as error:
        raise HpoClaimContractError(error.code, f"{prefix}.{error.field}", error.detail) from error
    value = finite_json_float(trial.get("value"))
    if value is None or value != metric.value:
        _fail("inconsistent_trial_value", f"{prefix}.value", primary_metric)
    params = _object(trial.get("params"), f"{prefix}.params", nonempty=False)
    return CompleteTrialEvidence(
        number=trial_number,
        value=value,
        params=params,
    )


def parse_complete_trial_evidence(
    value: JsonValue | None,
    primary_metric: str,
) -> tuple[CompleteTrialEvidence, ...]:
    if not isinstance(value, list):
        _fail("invalid_type", "hpo.trials", "expected array")
    complete: list[CompleteTrialEvidence] = []
    seen_numbers: set[int] = set()
    for index, raw_trial in enumerate(value):
        trial = _object(raw_trial, f"hpo.trials[{index}]", nonempty=True)
        number = _integer(trial.get("number"), f"hpo.trials[{index}].number", minimum=0)
        if number in seen_numbers:
            _fail("duplicate_trial_number", f"hpo.trials[{index}].number", str(number))
        seen_numbers.add(number)
        state = trial.get("state")
        if not isinstance(state, str) or state not in _TRIAL_STATES:
            _fail("invalid_trial_state", f"hpo.trials[{index}].state", str(state))
        if state == "COMPLETE":
            complete.append(
                _complete_trial(trial, primary_metric, index, number)
            )
    if not complete:
        _fail("no_complete_trials", "hpo.trials", "at least one COMPLETE trial is required")
    return tuple(complete)


def parse_hpo_claim_fields(payload: JsonObject, dataset: str) -> ParsedHpoClaimFields:
    primary_metric = _primary_metric(dataset)
    if payload.get("selection_metric") != primary_metric:
        _fail("wrong_primary_metric", "selection_metric", primary_metric)
    hpo = _object(payload.get("hpo"), "hpo", nonempty=True)
    trials_value = hpo.get("trials")
    complete = parse_complete_trial_evidence(trials_value, primary_metric)
    if not isinstance(trials_value, list):
        _fail("invalid_type", "hpo.trials", "expected array")
    n_trials = _integer(hpo.get("n_trials"), "hpo.n_trials", minimum=1)
    if n_trials != len(trials_value):
        _fail("inconsistent_trial_count", "hpo.n_trials", f"declared/observed={n_trials}/{len(trials_value)}")
    if "best_trial" not in hpo:
        _fail(
            "missing_best_trial",
            "hpo.best_trial",
            "explicit selected COMPLETE trial number is required",
        )
    best_trial = _integer(hpo.get("best_trial"), "hpo.best_trial", minimum=0)
    best_params = _object(hpo.get("best_params"), "hpo.best_params", nonempty=True)
    best_value = read_direct_metric(hpo, "best_value")
    if not best_value.available or best_value.value is None:
        _fail("unusable_best_value", "hpo.best_value", best_value.unavailable_reason or "missing")
    selected = next(
        (item for item in complete if item.number == best_trial),
        None,
    )
    if selected is None:
        _fail(
            "missing_best_trial",
            "hpo.best_trial",
            f"selected COMPLETE trial {best_trial} is absent",
        )
    if selected.value != best_value.value or not json_values_equal(
        selected.params,
        best_params,
    ):
        _fail(
            "unproven_best_trial",
            "hpo.best_trial",
            "selected COMPLETE trial does not match best value and params",
        )
    test_metrics = _object(payload.get("test_metrics"), "test_metrics", nonempty=True)
    test_metric = read_direct_metric(test_metrics, primary_metric)
    if not test_metric.available:
        _fail("unusable_test_metric", f"test_metrics.{primary_metric}", test_metric.unavailable_reason or "missing")
    split = _object(payload.get("split_metadata"), "split_metadata", nonempty=True)
    _ = _integer(split.get("n_train"), "split_metadata.n_train", minimum=0)
    _ = _integer(split.get("n_test"), "split_metadata.n_test", minimum=0)
    folds = _integer(split.get("n_cv_folds"), "split_metadata.n_cv_folds", minimum=1)
    aggregate = _parsed_aggregate(
        payload.get("cv_aggregate"),
        field="cv_aggregate",
        observed_fold_count=folds,
    )
    cv_metric = read_cv_metric(aggregate, primary_metric, observed_fold_count=folds)
    if not cv_metric.available:
        _fail("unusable_cv_metric", f"cv_aggregate.{primary_metric}", cv_metric.unavailable_reason or "missing")
    return ParsedHpoClaimFields(
        primary_metric=primary_metric,
        complete_trials=complete,
        cv_aggregate=aggregate,
        best_params=best_params,
        best_value=best_value.value,
        trial_count=n_trials,
    )
