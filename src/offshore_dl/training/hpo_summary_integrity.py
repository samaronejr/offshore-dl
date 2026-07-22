from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import Path
from typing import Callable, Final, Never, Protocol, final

from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    JsonValue,
    MetricUnavailableContractError,
    parse_cv_aggregate,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    finite_json_float,
    is_json_object,
    json_values_equal,
)
from offshore_dl.training.hpo_artifact_writer import base_artifact_path, current_artifact_path
from offshore_dl.training.hpo_result_schema import (
    ClaimGradeHpoResult, HPO_SCHEMA_VERSION, IncompleteHpoResult,
    ResultContractError, TRIAL_METRIC_SCHEMA_VERSION, assess_hpo_model_result,
)
from offshore_dl.training.trial_metric_provenance import MetricProvenanceContractError
from offshore_dl.training.trial_metric_provenance_schema import parse_cv_metric_provenance

TRIAL_METRICS_POINTER: Final = "/hpo/trials"


@unique
class TrialState(StrEnum):
    COMPLETE = "COMPLETE"
    PRUNED = "PRUNED"
    FAIL = "FAIL"
    RUNNING = "RUNNING"
    WAITING = "WAITING"


@final
@dataclass(frozen=True, slots=True)
class ResolvedTrialMetrics:
    source_path: Path
    payload: JsonObject
    reference: JsonObject
    best_params: JsonObject
    best_value: float
    trial_count: int
    cv_aggregate: JsonObject


@final
@dataclass(frozen=True, slots=True)
class SummaryArtifact:
    model: str
    dataset: str
    summary_path: Path
    source_path: Path


@dataclass(frozen=True, slots=True)
class _SourceSnapshot:
    path: Path
    content: bytes


TRIAL_METRICS_FIELDS: Final = (
    "artifact_path", "artifact_kind", "hpo_schema_version",
    "trial_metric_schema_version", "sha256", "json_pointer",
    "best_trial_number", "trial_count", "complete_trial_count", "state_counts",
    "complete_trials_with_cv_aggregate", "coverage", "best_trial_cv_aggregate",
    "best_trial_cv_metric_provenance",
)
TRIAL_STATE_FIELDS: Final = tuple(state.value for state in TrialState)


class _StrictJsonLoader(Protocol):
    def __call__(
        self,
        document: str,
        /,
        *,
        parse_constant: Callable[[str], Never],
    ) -> JsonValue: ...


_strict_json_loader: _StrictJsonLoader = json.loads


def _fail(code: str, field: str, detail: str) -> Never:
    raise ResultContractError(code, field, detail)


def _reject_nonfinite(token: str) -> Never:
    _fail("nonfinite_json", "artifact", token)


def _read_source(path: Path) -> _SourceSnapshot:
    try:
        return _SourceSnapshot(path=path, content=path.read_bytes())
    except FileNotFoundError:
        _fail("source_missing", "trial_metrics.artifact_path", str(path))
    except OSError as error:
        _fail("source_unreadable", "trial_metrics.artifact_path", str(error))


def _parse_source(source_bytes: bytes, dataset: str) -> tuple[JsonObject, ClaimGradeHpoResult]:
    try:
        document = source_bytes.decode("utf-8")
        value = _strict_json_loader(document, parse_constant=_reject_nonfinite)
    except UnicodeDecodeError as error:
        _fail("invalid_source_encoding", "artifact", str(error))
    except json.JSONDecodeError as error:
        _fail("invalid_source_json", "artifact", str(error))
    if not is_json_object(value):
        _fail("invalid_json_root", "artifact", "expected object")
    assessment = assess_hpo_model_result(value, dataset=dataset)
    if isinstance(assessment, IncompleteHpoResult):
        issue = assessment.issues[0]
        _fail(issue.code, issue.field, issue.detail)
    return value, assessment


def _hpo_trials(payload: JsonObject) -> tuple[JsonObject, tuple[JsonObject, ...]]:
    hpo = payload.get("hpo")
    if not is_json_object(hpo):
        _fail("invalid_type", "hpo", "expected object")
    raw_trials = hpo.get("trials")
    if not isinstance(raw_trials, list):
        _fail("invalid_type", "hpo.trials", "expected array")
    trials: list[JsonObject] = []
    for index, value in enumerate(raw_trials):
        if not is_json_object(value):
            _fail("invalid_type", f"hpo.trials[{index}]", "expected object")
        trials.append(value)
    return hpo, tuple(trials)


def _trial_number(value: JsonValue | None, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("invalid_type", field, "expected integer")
    if value < 0:
        _fail("invalid_value", field, "expected non-negative integer")
    return value


def _trial_state(trial: JsonObject, field: str) -> TrialState:
    value = trial.get("state")
    if not isinstance(value, str):
        _fail("invalid_type", field, "expected string")
    try:
        return TrialState(value)
    except ValueError:
        _fail("invalid_trial_state", field, value)


def _selected_number(
    hpo: JsonObject,
    trials: tuple[JsonObject, ...],
    claim: ClaimGradeHpoResult,
) -> int:
    if "best_trial" in hpo:
        return _trial_number(hpo["best_trial"], "hpo.best_trial")
    matches = [
        _trial_number(trial.get("number"), "hpo.trials.number")
        for trial in trials
        if _trial_state(trial, "hpo.trials.state") is TrialState.COMPLETE
        and finite_json_float(trial.get("value")) == claim.best_value
        and json_values_equal(trial.get("params"), claim.best_params)
    ]
    if len(matches) != 1:
        _fail("ambiguous_best_trial", "hpo.best_trial", f"matching_trials={matches}")
    return matches[0]


def _require_current_source(path: Path, dataset: str) -> None:
    _ = dataset
    latest = current_artifact_path(base_artifact_path(path))
    if latest.resolve() != path.resolve():
        _fail("stale_source", "trial_metrics.artifact_path", str(latest))


def _relative_artifact_path(artifact: SummaryArtifact) -> str:
    relative = os.path.relpath(
        artifact.source_path.absolute(),
        artifact.summary_path.parent.absolute(),
    )
    return Path(relative).as_posix()


def _selected_evidence(selected: JsonObject) -> tuple[JsonObject, JsonObject]:
    observed = _trial_number(
        selected.get("observed_fold_count"),
        "hpo.best_trial.observed_fold_count",
    )
    if observed < 1:
        _fail("invalid_value", "hpo.best_trial.observed_fold_count", "expected >= 1")
    try:
        aggregate = parse_cv_aggregate(
            selected.get("cv_aggregate"),
            observed_fold_count=observed,
        )
    except (AggregationContractError, MetricUnavailableContractError) as error:
        _fail(error.code, f"hpo.best_trial.cv_aggregate.{error.field}", error.detail)
    if aggregate is None:
        _fail("invalid_type", "hpo.best_trial.cv_aggregate", "expected object")
    provenance_value = selected.get("cv_metric_provenance")
    try:
        provenance = parse_cv_metric_provenance(provenance_value)
    except MetricProvenanceContractError as error:
        _fail(error.code, f"hpo.best_trial.cv_metric_provenance.{error.field}", error.detail)
    return dict(aggregate), dict(provenance)


def _summarize_source(
    artifact: SummaryArtifact,
    source: _SourceSnapshot,
) -> ResolvedTrialMetrics:
    payload, claim = _parse_source(source.content, artifact.dataset)
    _require_current_source(source.path, artifact.dataset)
    hpo, trials = _hpo_trials(payload)
    by_number: dict[int, JsonObject] = {}
    counts: dict[str, int] = {
        "COMPLETE": 0,
        "PRUNED": 0,
        "FAIL": 0,
        "RUNNING": 0,
        "WAITING": 0,
    }
    for index, trial in enumerate(trials):
        number = _trial_number(trial.get("number"), f"hpo.trials[{index}].number")
        if number in by_number:
            _fail("duplicate_trial_number", f"hpo.trials[{index}].number", str(number))
        by_number[number] = trial
        state = _trial_state(trial, f"hpo.trials[{index}].state")
        counts[state.value] += 1
    selected_number = _selected_number(hpo, trials, claim)
    selected = by_number.get(selected_number)
    if selected is None:
        _fail("missing_best_trial", "hpo.best_trial", str(selected_number))
    if _trial_state(selected, "hpo.best_trial.state") is not TrialState.COMPLETE:
        _fail("noncomplete_best_trial", "hpo.best_trial", str(selected_number))
    if finite_json_float(selected.get("value")) != claim.best_value:
        _fail("inconsistent_best_trial", "hpo.best_trial.value", str(selected_number))
    if not json_values_equal(selected.get("params"), claim.best_params):
        _fail("inconsistent_best_trial", "hpo.best_trial.params", str(selected_number))
    aggregate, provenance = _selected_evidence(selected)
    complete_count = counts[TrialState.COMPLETE.value]
    if complete_count != claim.complete_trial_count:
        _fail("inconsistent_complete_count", "hpo.trials", str(complete_count))
    reference: JsonObject = {
        "artifact_path": _relative_artifact_path(artifact),
        "artifact_kind": "hpo_model_result",
        "hpo_schema_version": HPO_SCHEMA_VERSION,
        "trial_metric_schema_version": TRIAL_METRIC_SCHEMA_VERSION,
        "sha256": hashlib.sha256(source.content).hexdigest(),
        "json_pointer": TRIAL_METRICS_POINTER,
        "best_trial_number": selected_number,
        "trial_count": len(trials),
        "complete_trial_count": complete_count,
        "state_counts": dict(counts),
        "complete_trials_with_cv_aggregate": complete_count,
        "coverage": complete_count / complete_count,
        "best_trial_cv_aggregate": aggregate,
        "best_trial_cv_metric_provenance": provenance,
    }
    return ResolvedTrialMetrics(
        source_path=source.path,
        payload=payload,
        reference=reference,
        best_params=claim.best_params,
        best_value=claim.best_value,
        trial_count=claim.trial_count,
        cv_aggregate=dict(claim.cv_aggregate),
    )


def build_trial_metrics_reference(artifact: SummaryArtifact) -> ResolvedTrialMetrics:
    return _summarize_source(artifact, _read_source(artifact.source_path))
