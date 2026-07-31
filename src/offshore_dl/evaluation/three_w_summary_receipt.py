from __future__ import annotations

from pathlib import PurePosixPath

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    json_values_equal,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    PREDICTION_ARTIFACT_SCHEMA_VERSION,
    PredictionArtifactReceipt,
    SelectionReceipt,
    TrialStateCounts,
    fail_contract,
)
from offshore_dl.evaluation.three_w_effective_execution import (
    parse_effective_execution,
)
from offshore_dl.evaluation.three_w_wire_fields import (
    digest,
    integer,
    nonnegative_integer,
    number,
    object_with_fields,
    text,
)
from offshore_dl.training.hpo_summary_integrity import (
    SummaryArtifact,
    build_trial_metrics_reference,
)

_RECEIPT_FIELDS = frozenset(
    (
        "relative_path artifact_kind schema_version sha256 witness_relative_path "
        "witness_sha256 source_hpo_relative_path source_hpo_sha256"
    ).split()
)


def parse_prediction_artifact_receipt(
    value: JsonValue | None,
) -> PredictionArtifactReceipt:
    payload = object_with_fields(value, "prediction_artifact", _RECEIPT_FIELDS)
    artifact_kind = text(payload.get("artifact_kind"), "artifact_kind")
    if artifact_kind != "prediction_model_result":
        fail_contract("artifact_kind", "prediction_artifact", artifact_kind)
    schema_version = integer(payload.get("schema_version"), "schema_version")
    if schema_version != PREDICTION_ARTIFACT_SCHEMA_VERSION:
        fail_contract(
            "unsupported_schema_version",
            "schema_version",
            f"expected {PREDICTION_ARTIFACT_SCHEMA_VERSION}, got {schema_version}",
        )
    relative_path = text(payload.get("relative_path"), "relative_path")
    witness_relative_path = text(
        payload.get("witness_relative_path"), "witness_relative_path"
    )
    source_hpo_relative_path = text(
        payload.get("source_hpo_relative_path"),
        "source_hpo_relative_path",
    )
    for field, relative in (
        ("relative_path", relative_path),
        ("witness_relative_path", witness_relative_path),
        ("source_hpo_relative_path", source_hpo_relative_path),
    ):
        _validate_relative_path(relative, field)
    return PredictionArtifactReceipt(
        relative_path=relative_path,
        artifact_kind=artifact_kind,
        schema_version=schema_version,
        sha256=digest(payload.get("sha256"), "sha256"),
        witness_relative_path=witness_relative_path,
        witness_sha256=digest(
            payload.get("witness_sha256"), "witness_sha256"
        ),
        source_hpo_relative_path=source_hpo_relative_path,
        source_hpo_sha256=digest(
            payload.get("source_hpo_sha256"), "source_hpo_sha256"
        ),
    )


def _validate_relative_path(relative_path: str, field: str) -> None:
    path = PurePosixPath(relative_path)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in relative_path
        or path.as_posix() != relative_path
    ):
        fail_contract("path", field, relative_path)


def _object(value: JsonValue | None, field: str) -> JsonObject:
    if not is_json_object(value):
        fail_contract("type", field, "expected object")
    return value


def _selected_trial(hpo: JsonObject, selected_number: int) -> JsonObject:
    trials = hpo.get("trials")
    if not isinstance(trials, list):
        fail_contract("type", "hpo.trials", "expected array")
    for index, value in enumerate(trials):
        trial = _object(value, f"hpo.trials[{index}]")
        if integer(trial.get("number"), f"hpo.trials[{index}].number") == selected_number:
            return trial
    fail_contract("selection", "hpo.best_trial", "selected trial missing")


def _state_counts(reference: JsonObject) -> TrialStateCounts:
    counts = _object(reference.get("state_counts"), "trial_metrics.state_counts")
    return TrialStateCounts(
        complete=nonnegative_integer(counts.get("COMPLETE"), "state.COMPLETE"),
        pruned=nonnegative_integer(counts.get("PRUNED"), "state.PRUNED"),
        fail=nonnegative_integer(counts.get("FAIL"), "state.FAIL"),
        running=nonnegative_integer(counts.get("RUNNING"), "state.RUNNING"),
        waiting=nonnegative_integer(counts.get("WAITING"), "state.WAITING"),
    )


def build_selection_receipt(artifact: SummaryArtifact) -> SelectionReceipt:
    resolved = build_trial_metrics_reference(artifact)
    source, reference = resolved.payload, resolved.reference
    hpo = _object(source.get("hpo"), "hpo")
    selected_number = nonnegative_integer(
        reference.get("best_trial_number"),
        "trial_metrics.best_trial_number",
    )
    selected = _selected_trial(hpo, selected_number)
    effective_execution = parse_effective_execution(
        source.get("effective_execution")
    )
    best_params = _object(hpo.get("best_params"), "hpo.best_params")
    final_model_kwargs = _object(source.get("best_kwargs"), "best_kwargs")
    if not json_values_equal(
        effective_execution.selected_hpo_kwargs,
        best_params,
    ):
        fail_contract(
            "config_binding",
            "effective_execution.selected_hpo_kwargs",
            "selected HPO kwargs differ",
        )
    if not json_values_equal(
        effective_execution.final_model_kwargs,
        final_model_kwargs,
    ):
        fail_contract(
            "config_binding",
            "effective_execution.final_model_kwargs",
            "final model kwargs differ",
        )
    source_path = text(reference.get("artifact_path"), "trial_metrics.artifact_path")
    _validate_relative_path(source_path, "trial_metrics.artifact_path")
    observed_trials = nonnegative_integer(
        reference.get("trial_count"),
        "trial_metrics.trial_count",
    )
    planned_trials = nonnegative_integer(hpo.get("n_trials"), "hpo.n_trials")
    if planned_trials < observed_trials:
        fail_contract("selection", "hpo.n_trials", "less than observed trials")
    return SelectionReceipt(
        source_hpo_relative_path=source_path,
        source_hpo_sha256=digest(reference.get("sha256"), "trial_metrics.sha256"),
        source_json_pointer="/hpo",
        selection_json_pointer="/hpo/best_trial",
        result_kind=text(source.get("artifact_kind"), "artifact_kind"),
        result_schema_version=nonnegative_integer(
            source.get("hpo_schema_version"), "hpo_schema_version"
        ),
        trial_metric_schema_version=nonnegative_integer(
            source.get("trial_metric_schema_version"),
            "trial_metric_schema_version",
        ),
        source_commit=digest(source.get("source_commit"), "source_commit", 40),
        repository_snapshot_sha256=digest(
            source.get("repository_snapshot_sha256"),
            "repository_snapshot_sha256",
        ),
        invocation_id=text(hpo.get("invocation_id"), "hpo.invocation_id"),
        campaign_id=text(source.get("campaign_id"), "campaign_id"),
        planned_trial_count=planned_trials,
        observed_trial_count=observed_trials,
        complete_trial_count=nonnegative_integer(
            reference.get("complete_trial_count"),
            "trial_metrics.complete_trial_count",
        ),
        state_counts=_state_counts(reference),
        best_trial_number=selected_number,
        selection_metric=text(source.get("selection_metric"), "selection_metric"),
        best_value=number(hpo.get("best_value"), "hpo.best_value"),
        best_params=dict(best_params),
        planned_fold_count=nonnegative_integer(
            selected.get("planned_fold_count"),
            "hpo.best_trial.planned_fold_count",
        ),
        observed_fold_count=nonnegative_integer(
            selected.get("observed_fold_count"),
            "hpo.best_trial.observed_fold_count",
        ),
        effective_execution=effective_execution,
    )
