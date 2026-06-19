from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from offshore_dl.analysis.fkmad_confirmatory_evidence import (
    normal_hydrate_errors,
    per_class_from_confusion,
)

CLAIM_BOUNDARY_PARAGRAPH = "This report freezes only the A1 normalization-gate campaign decision. No model-improvement claim is made, no README/dissertation update is authorized, and no full HPO or dual-branch confirmation campaign was submitted."
FUTURE_WORK = "Non-actionable research context remains in reports/fkmad_improvement/fkmad_aggressive_research.md."
SMOKE_REJECTION_REASON = "missing hpo.best_params.input_norm_mode"


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    return data if isinstance(data, dict) else {}


def _metric(data: dict[str, Any], key: str) -> float | None:
    value = data.get(key)
    return float(value) if isinstance(value, int | float) else None


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json_or_empty(path: Path) -> dict[str, Any]:
    return _load_json(path) if path.exists() else {}


def _todo7_evidence_paths() -> list[str]:
    candidates = [
        ".omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-adversarial-verify.json",
        ".omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-remote-validation-happy.txt",
        ".omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-remote-validation-failure.txt",
        ".omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-remote-result-inspection.txt",
        ".omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-verify-result-inspection.txt",
        ".omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-verify-no-full-hpo.txt",
    ]
    return [path for path in candidates if Path(path).exists()]


def smoke_metrics(source: dict[str, Any]) -> dict[str, float | None]:
    metrics = (
        source.get("test_metrics")
        if isinstance(source.get("test_metrics"), dict)
        else {}
    )
    return {
        "accuracy": _metric(metrics, "accuracy"),
        "auc_pr": _metric(metrics, "auc_pr"),
        "f1_macro": _metric(metrics, "f1_macro"),
        "f1_weighted": _metric(metrics, "f1_weighted"),
    }


def smoke_diagnostics(source: dict[str, Any]) -> dict[str, Any]:
    metrics = (
        source.get("test_metrics")
        if isinstance(source.get("test_metrics"), dict)
        else {}
    )
    return {
        "normal_hydrate_errors": normal_hydrate_errors(metrics),
        "per_class": per_class_from_confusion(metrics)
        if metrics.get("confusion_matrix") is not None
        else [],
    }


def smoke_provenance(
    source_result: str | Path,
    validator_log: str | Path | None,
    a0_final_status: str | Path,
) -> dict[str, Any]:
    campaign = Path(source_result).parent.name
    job = _json_or_empty(
        Path(".omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-remote-job.txt")
    )
    status = _json_or_empty(
        Path(
            ".omo/evidence/task-7-fkmad-a1-concrete-campaign-20260619-remote-sixth-status.json"
        )
    )
    return {
        "a0_final_status": str(a0_final_status),
        "array_task": status.get("array_task", "6546_0"),
        "evidence_paths": _todo7_evidence_paths(),
        "job_id": job.get("job_id", status.get("job_id", "6546")),
        "log_paths": [str(path) for path in sorted(Path("logs").glob(f"*{campaign}*"))],
        "smoke_result": str(source_result),
        "smoke_validator_log": str(validator_log)
        if validator_log is not None
        else None,
    }


def enrich_smoke_result(
    result: dict[str, Any],
    source: dict[str, Any],
    source_result: str | Path,
    validator_log: str | Path | None,
    a0_final_status: str | Path,
) -> dict[str, Any]:
    result.update(
        {
            "claim_boundary_paragraph": CLAIM_BOUNDARY_PARAGRAPH,
            "cv_aggregate": source.get("cv_aggregate")
            if isinstance(source.get("cv_aggregate"), dict)
            else None,
            "future_work": FUTURE_WORK,
            "metrics": smoke_metrics(source),
            "smoke_diagnostics": smoke_diagnostics(source),
            "provenance": smoke_provenance(
                source_result, validator_log, a0_final_status
            ),
            "smoke_rejection_reason": SMOKE_REJECTION_REASON,
            "smoke_result_sha256": _sha256(source_result),
            "split_metadata": source.get("split_metadata")
            if isinstance(source.get("split_metadata"), dict)
            else None,
        }
    )
    return result


def write_markdown(result: dict[str, Any], output: Path) -> Path:
    metrics = result.get("metrics", {})
    provenance = result.get("provenance", {})
    diagnostics = result.get("smoke_diagnostics", {})
    lines = [
        "# FK-MAD A1 normalization-gate final status",
        "",
        f"- Decision: `{result['decision']}`",
        f"- Smoke rejection reason: {result.get('smoke_rejection_reason', 'n/a')}",
        f"- Smoke result SHA256: `{result.get('smoke_result_sha256', 'n/a')}`",
        f"- F1-macro: `{metrics.get('f1_macro')}`",
        f"- Accuracy: `{metrics.get('accuracy')}`",
        f"- AUC-PR: `{metrics.get('auc_pr')}`",
        f"- Weighted-F1: `{metrics.get('f1_weighted')}`",
        f"- Smoke job: `{provenance.get('job_id')}` / `{provenance.get('array_task')}`",
        "",
        "## Claim boundary",
        str(result.get("claim_boundary_paragraph", "")),
        "",
        "## Smoke evidence paths",
        *(f"- `{path}`" for path in provenance.get("evidence_paths", [])),
        *(f"- `{path}`" for path in provenance.get("log_paths", [])),
        "",
        "## Normal↔Hydrate diagnostics",
        "```json",
        json.dumps(diagnostics.get("normal_hydrate_errors"), indent=2, sort_keys=True),
        "```",
        "",
        "## CV aggregate",
        "```json",
        json.dumps(result.get("cv_aggregate"), indent=2, sort_keys=True),
        "```",
        "",
        "## Split metadata",
        "```json",
        json.dumps(result.get("split_metadata"), indent=2, sort_keys=True),
        "```",
        "",
        "## Future work",
        str(result.get("future_work", "")),
        "",
    ]
    report = output.with_suffix(".md")
    report.write_text("\n".join(lines))
    return report
