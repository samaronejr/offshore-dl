from __future__ import annotations

import math
from pathlib import PurePosixPath

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object
from offshore_dl.evaluation.three_w_effective_execution import (
    parse_effective_execution,
)
from offshore_dl.evaluation.three_w_prediction_builder import validated_probability_rows
from offshore_dl.evaluation.three_w_prediction_contract import (
    ProbabilityRows,
    SelectionReceipt,
    TrialStateCounts,
    fail_contract,
)


def object_with_fields(
    value: JsonValue | None,
    field: str,
    expected: frozenset[str],
) -> JsonObject:
    if not is_json_object(value):
        fail_contract("type", field, "expected object")
    missing = expected - value.keys()
    additional = value.keys() - expected
    if missing or additional:
        fail_contract(
            "fields",
            field,
            f"missing={sorted(missing)} additional={sorted(additional)}",
        )
    return value


def text(value: JsonValue | None, field: str) -> str:
    if not isinstance(value, str) or not value:
        fail_contract("type", field, "expected non-empty string")
    return value


def integer(value: JsonValue | None, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        fail_contract("type", field, "expected integer")
    return value


def nonnegative_integer(value: JsonValue | None, field: str) -> int:
    result = integer(value, field)
    if result < 0:
        fail_contract("range", field, "expected nonnegative integer")
    return result


def number(value: JsonValue | None, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail_contract("type", field, "expected number")
    result = float(value)
    if not math.isfinite(result):
        fail_contract("nonfinite", field, "finite number required")
    return result


def boolean(value: JsonValue | None, field: str) -> bool:
    if not isinstance(value, bool):
        fail_contract("type", field, "expected boolean")
    return value


def digest(value: JsonValue | None, field: str, length: int = 64) -> str:
    result = text(value, field)
    if len(result) != length or any(
        character not in "0123456789abcdef" for character in result
    ):
        fail_contract("digest", field, result)
    return result


def relative_path(value: JsonValue | None, field: str) -> str:
    result = text(value, field)
    path = PurePosixPath(result)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in result
        or path.as_posix() != result
    ):
        fail_contract("path", field, result)
    return result


def array(value: JsonValue | None, field: str) -> list[JsonValue]:
    if not isinstance(value, list):
        fail_contract("type", field, "expected array")
    return value


def integer_tuple(value: JsonValue | None, field: str) -> tuple[int, ...]:
    return tuple(integer(item, field) for item in array(value, field))


def probability_rows(
    value: JsonValue | None,
    field: str,
    labels: tuple[int, ...],
) -> ProbabilityRows:
    rows = tuple(
        tuple(number(item, field) for item in array(row, field))
        for row in array(value, field)
    )
    return validated_probability_rows(rows, labels, field)


def parse_selection(value: JsonValue | None) -> SelectionReceipt:
    payload = object_with_fields(
        value,
        "selection",
        frozenset(
            {
                "source_hpo_relative_path",
                "source_hpo_sha256",
                "source_json_pointer",
                "selection_json_pointer",
                "result_kind",
                "result_schema_version",
                "trial_metric_schema_version",
                "source_commit",
                "repository_snapshot_sha256",
                "invocation_id",
                "campaign_id",
                "planned_trial_count",
                "observed_trial_count",
                "complete_trial_count",
                "state_counts",
                "best_trial_number",
                "selection_metric",
                "best_value",
                "best_params",
                "planned_fold_count",
                "observed_fold_count",
                "effective_execution",
            }
        ),
    )
    raw_counts = object_with_fields(
        payload.get("state_counts"),
        "state_counts",
        frozenset({"COMPLETE", "PRUNED", "FAIL", "RUNNING", "WAITING"}),
    )
    counts = TrialStateCounts(
        complete=nonnegative_integer(raw_counts.get("COMPLETE"), "COMPLETE"),
        pruned=nonnegative_integer(raw_counts.get("PRUNED"), "PRUNED"),
        fail=nonnegative_integer(raw_counts.get("FAIL"), "FAIL"),
        running=nonnegative_integer(raw_counts.get("RUNNING"), "RUNNING"),
        waiting=nonnegative_integer(raw_counts.get("WAITING"), "WAITING"),
    )
    best_params = payload.get("best_params")
    if not is_json_object(best_params):
        fail_contract("type", "best_params", "expected object")
    planned_trials = nonnegative_integer(
        payload.get("planned_trial_count"), "planned_trial_count"
    )
    observed_trials = nonnegative_integer(
        payload.get("observed_trial_count"), "observed_trial_count"
    )
    complete_trials = nonnegative_integer(
        payload.get("complete_trial_count"), "complete_trial_count"
    )
    total_states = (
        counts.complete
        + counts.pruned
        + counts.fail
        + counts.running
        + counts.waiting
    )
    if observed_trials != total_states or complete_trials != counts.complete:
        fail_contract("selection", "state_counts", "trial counts disagree")
    if observed_trials > planned_trials or complete_trials == 0:
        fail_contract("selection", "trial_counts", "incomplete selection")
    planned_folds = nonnegative_integer(
        payload.get("planned_fold_count"), "planned_fold_count"
    )
    observed_folds = nonnegative_integer(
        payload.get("observed_fold_count"), "observed_fold_count"
    )
    if planned_folds == 0 or planned_folds != observed_folds:
        fail_contract("selection", "fold_count", "complete folds required")
    return SelectionReceipt(
        source_hpo_relative_path=relative_path(
            payload.get("source_hpo_relative_path"), "source_hpo_relative_path"
        ),
        source_hpo_sha256=digest(
            payload.get("source_hpo_sha256"), "source_hpo_sha256"
        ),
        source_json_pointer=text(
            payload.get("source_json_pointer"), "source_json_pointer"
        ),
        selection_json_pointer=text(
            payload.get("selection_json_pointer"), "selection_json_pointer"
        ),
        result_kind=text(payload.get("result_kind"), "result_kind"),
        result_schema_version=nonnegative_integer(
            payload.get("result_schema_version"), "result_schema_version"
        ),
        trial_metric_schema_version=nonnegative_integer(
            payload.get("trial_metric_schema_version"),
            "trial_metric_schema_version",
        ),
        source_commit=digest(payload.get("source_commit"), "source_commit", 40),
        repository_snapshot_sha256=digest(
            payload.get("repository_snapshot_sha256"),
            "repository_snapshot_sha256",
        ),
        invocation_id=text(payload.get("invocation_id"), "invocation_id"),
        campaign_id=text(payload.get("campaign_id"), "campaign_id"),
        planned_trial_count=planned_trials,
        observed_trial_count=observed_trials,
        complete_trial_count=complete_trials,
        state_counts=counts,
        best_trial_number=nonnegative_integer(
            payload.get("best_trial_number"), "best_trial_number"
        ),
        selection_metric=text(payload.get("selection_metric"), "selection_metric"),
        best_value=number(payload.get("best_value"), "best_value"),
        best_params=dict(best_params),
        planned_fold_count=planned_folds,
        observed_fold_count=observed_folds,
        effective_execution=parse_effective_execution(
            payload.get("effective_execution")
        ),
    )
