from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from offshore_dl.analysis.fkmad_a1_common import (
    DecisionInputError,
    JsonMapping,
    JsonObject,
    JsonValue,
    load_json_object,
)
from offshore_dl.analysis.fkmad_confirmatory_evidence import (
    normal_hydrate_errors,
    per_class_from_confusion,
)
from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    MetricAvailability,
    MetricUnavailableContractError,
    format_metric,
    parse_cv_aggregate,
    read_direct_metric,
)

CLAIM_BOUNDARY_PARAGRAPH: Final = (
    "This report freezes only the A1 normalization-gate campaign decision. "
    "No model-improvement claim is made, no README/dissertation update is "
    "authorized, and no full HPO or dual-branch confirmation campaign was "
    "submitted."
)
FUTURE_WORK: Final = (
    "Non-actionable research context remains in "
    "reports/fkmad_improvement/fkmad_aggressive_research.md."
)
SMOKE_REJECTION_REASON: Final = "missing hpo.best_params.input_norm_mode"
SMOKE_REASON_PRIORITY: Final = (
    SMOKE_REJECTION_REASON,
    "validator_failure_log_present",
    "smoke_status_error",
    "smoke_f1_below_a0_mean",
    "smoke_mode_never_submits_full_hpo_or_promotes",
)


@dataclass(frozen=True, slots=True)
class SmokeProvenanceRecord:
    job_id: str
    array_task: str
    evidence_paths: list[str]


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json_or_none(path: Path) -> JsonObject | None:
    if not path.exists():
        return None
    try:
        return load_json_object(path)
    except (DecisionInputError, OSError):
        return None


def _as_mapping(value: JsonValue | None) -> JsonMapping | None:
    return value if isinstance(value, Mapping) else None


def _text(value: JsonValue | None) -> str | None:
    return value if isinstance(value, str) and value else None


def _valid_status_record(campaign: str) -> SmokeProvenanceRecord | None:
    evidence_root = Path(".omo/evidence")
    if not evidence_root.exists():
        return None
    for path in sorted(evidence_root.glob("*.json")):
        status = _json_or_none(path)
        if status is None or status.get("campaign") != campaign:
            continue
        job_id = _text(status.get("job_id"))
        array_task = _text(status.get("array_task"))
        if job_id is None or array_task is None:
            continue
        if not array_task.startswith(f"{job_id}_"):
            continue
        state = _text(status.get("last_known_state"))
        exit_code = _text(status.get("last_known_exit_code"))
        if state != "COMPLETED" or exit_code != "0:0":
            continue
        evidence_paths = [str(path)]
        monitor_artifact = _text(status.get("monitor_artifact"))
        if monitor_artifact is not None and Path(monitor_artifact).exists():
            evidence_paths.append(monitor_artifact)
        return SmokeProvenanceRecord(
            job_id=job_id,
            array_task=array_task,
            evidence_paths=evidence_paths,
        )
    return None


def smoke_metrics(source: JsonMapping) -> JsonObject:
    metrics = _as_mapping(source.get("test_metrics")) or {}
    out: JsonObject = {}
    for name in ("accuracy", "auc_pr", "f1_macro", "f1_weighted"):
        result = read_direct_metric(metrics, name)
        out[name] = result.value
        out[f"{name}_reason"] = result.unavailable_reason
    return out


def _canonical_cv(source: JsonMapping) -> tuple[JsonObject | None, str | None]:
    try:
        parsed = parse_cv_aggregate(source.get("cv_aggregate"))
    except (AggregationContractError, MetricUnavailableContractError) as error:
        return None, f"{error.code}:{error.field}"
    return (dict(parsed), None) if parsed is not None else (None, "missing_cv_aggregate")


def smoke_diagnostics(source: JsonMapping) -> JsonObject:
    metrics = _as_mapping(source.get("test_metrics")) or {}
    return {
        "normal_hydrate_errors": normal_hydrate_errors(dict(metrics)),
        "per_class": per_class_from_confusion(dict(metrics))
        if metrics.get("confusion_matrix") is not None
        else [],
    }


def smoke_provenance(
    source_result: str | Path,
    validator_log: str | Path | None,
    a0_final_status: str | Path,
) -> JsonObject:
    campaign = Path(source_result).parent.name
    status = _valid_status_record(campaign)
    return {
        "a0_final_status": str(a0_final_status),
        "array_task": status.array_task if status is not None else None,
        "evidence_paths": status.evidence_paths if status is not None else [],
        "job_id": status.job_id if status is not None else None,
        "log_paths": [str(path) for path in sorted(Path("logs").glob(f"*{campaign}*"))]
        if status is not None
        else [],
        "smoke_result": str(source_result),
        "smoke_validator_log": str(validator_log)
        if validator_log is not None
        else None,
    }


def _smoke_rejection_reason(result: JsonMapping) -> str:
    failures = result.get("failed_thresholds")
    if isinstance(failures, list):
        failure_set = {item for item in failures if isinstance(item, str)}
        for reason in SMOKE_REASON_PRIORITY:
            if reason in failure_set:
                return reason
    return "smoke_rejection"


def enrich_smoke_result(
    result: JsonObject,
    source: JsonMapping,
    source_result: str | Path,
    validator_log: str | Path | None,
    a0_final_status: str | Path,
) -> JsonObject:
    cv_aggregate, cv_reason = _canonical_cv(source)
    result.update(
        {
            "claim_boundary_paragraph": CLAIM_BOUNDARY_PARAGRAPH,
            "cv_aggregate": cv_aggregate,
            "cv_aggregate_reason": cv_reason,
            "future_work": FUTURE_WORK,
            "metrics": smoke_metrics(source),
            "smoke_diagnostics": smoke_diagnostics(source),
            "provenance": smoke_provenance(
                source_result, validator_log, a0_final_status
            ),
            "smoke_rejection_reason": _smoke_rejection_reason(result),
            "smoke_result_sha256": _sha256(source_result),
            "split_metadata": source.get("split_metadata")
            if isinstance(source.get("split_metadata"), dict)
            else None,
        }
    )
    return result


def _strings(value: JsonValue | None) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def write_markdown(result: JsonMapping, output: Path) -> Path:
    metrics = _as_mapping(result.get("metrics")) or {}
    provenance = _as_mapping(result.get("provenance")) or {}
    diagnostics = _as_mapping(result.get("smoke_diagnostics")) or {}
    job_id = provenance.get("job_id")
    array_task = provenance.get("array_task")
    smoke_job = (
        f"`{job_id}` / `{array_task}`"
        if isinstance(job_id, str) and isinstance(array_task, str)
        else "`unverified` / `unverified`"
    )
    rendered_metrics: dict[str, str] = {}
    for name in ("f1_macro", "accuracy", "auc_pr", "f1_weighted"):
        parsed = read_direct_metric(metrics, name)
        reason = metrics.get(f"{name}_reason")
        if parsed.value is None and isinstance(reason, str) and reason:
            parsed = MetricAvailability(None, reason)
        rendered_metrics[name] = format_metric(parsed)
    lines = [
        "# FK-MAD A1 normalization-gate final status",
        "",
        f"- Decision: `{result.get('decision')}`",
        f"- Smoke rejection reason: {result.get('smoke_rejection_reason', 'n/a')}",
        f"- Smoke result SHA256: `{result.get('smoke_result_sha256', 'n/a')}`",
        f"- F1-macro: `{rendered_metrics['f1_macro']}`",
        f"- Accuracy: `{rendered_metrics['accuracy']}`",
        f"- AUC-PR: `{rendered_metrics['auc_pr']}`",
        f"- Weighted-F1: `{rendered_metrics['f1_weighted']}`",
        f"- Smoke job: {smoke_job}",
        "",
        "## Claim boundary",
        str(result.get("claim_boundary_paragraph", "")),
        "",
        "## Smoke evidence paths",
        *(f"- `{path}`" for path in _strings(provenance.get("evidence_paths"))),
        *(f"- `{path}`" for path in _strings(provenance.get("log_paths"))),
        "",
        "## Normal↔Hydrate diagnostics",
        "```json",
        json.dumps(
            diagnostics.get("normal_hydrate_errors"),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        "```",
        "",
        "## CV aggregate",
        "```json",
        json.dumps(
            result.get("cv_aggregate"), indent=2, sort_keys=True, allow_nan=False
        ),
        "```",
        "",
        "## Split metadata",
        "```json",
        json.dumps(
            result.get("split_metadata"), indent=2, sort_keys=True, allow_nan=False
        ),
        "```",
        "",
        "## Future work",
        str(result.get("future_work", "")),
        "",
    ]
    report = output.with_suffix(".md")
    report.write_text("\n".join(lines))
    return report
