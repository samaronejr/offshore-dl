"""Parse status-framed Santos Dumont inventory and environment probes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from typing_extensions import override

from ..evaluation.scalar_metric import JsonObject, JsonValue

INVENTORY_FIELDS: Final = (
    "login_host",
    "scheduler_version",
    "gpu_partitions",
    "gpu_node_types",
    "gpu_model",
    "gpus_per_node",
    "vram",
    "host_ram",
    "cpus",
    "wall_time_limits",
    "queue_state",
    "expected_delay",
    "account_project_allocation",
    "container_runtime_version",
    "cuda",
    "nvidia_driver",
    "scratch_fs",
    "persistent_project_fs",
    "local_nvme",
    "shared_data_visibility",
    "outbound_connectivity",
    "transfer_speed",
    "max_job_array_size",
    "max_concurrent_jobs",
)
ENVIRONMENT_COMPONENTS: Final = (
    "python",
    "torch",
    "transformers",
    "cuda",
    "container_digest",
)
INVENTORY_PREFIX: Final = "SD_INVENTORY"
ENVIRONMENT_PREFIX: Final = "SD_ENV"


@dataclass(frozen=True, slots=True)
class SDReportError(ValueError):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class SDReportRequest:
    raw_path: Path
    out_json: Path
    out_md: Path
    source_label: str
    require_complete: bool
    require_environment_parity: bool


def _inventory_marker(parts: list[str], fields: JsonObject) -> None:
    if len(parts) != 4:
        raise SDReportError("malformed SD_INVENTORY marker")
    _, name, status, value = parts
    if name not in INVENTORY_FIELDS:
        raise SDReportError(f"unknown inventory field: {name}")
    if name in fields:
        raise SDReportError(f"duplicate inventory field: {name}")
    if status not in {"measured", "unavailable"}:
        raise SDReportError(f"{name}: invalid status {status!r}")
    if not value.strip():
        raise SDReportError(f"{name}: empty value")
    fields[name] = {"status": status, "value": value.strip()}


def _environment_marker(parts: list[str], components: JsonObject) -> None:
    if len(parts) != 4:
        raise SDReportError("malformed SD_ENV marker")
    _, name, expected, found = parts
    if name not in ENVIRONMENT_COMPONENTS:
        raise SDReportError(f"unknown environment component: {name}")
    if name in components:
        raise SDReportError(f"duplicate environment component: {name}")
    status = "match" if expected == found else "mismatch"
    components[name] = {
        "expected": expected,
        "found": found,
        "status": status,
    }


def _field_status(value: JsonValue | None) -> str:
    if not isinstance(value, dict):
        raise SDReportError("inventory field is not an object")
    status = value.get("status")
    if not isinstance(status, str):
        raise SDReportError("inventory field status is not text")
    return status


def _component_status(value: JsonValue | None) -> str:
    if not isinstance(value, dict):
        raise SDReportError("environment component is not an object")
    status = value.get("status")
    if not isinstance(status, str):
        raise SDReportError("environment component status is not text")
    return status


def parse_sd_probe(document: str) -> JsonObject:
    """Parse raw probe output into a complete, status-explicit report."""
    fields: JsonObject = {}
    components: JsonObject = {}
    for line in document.splitlines():
        parts = line.split("\t", 3)
        if parts[0] == INVENTORY_PREFIX:
            _inventory_marker(parts, fields)
        elif parts[0] == ENVIRONMENT_PREFIX:
            _environment_marker(parts, components)
    for name in INVENTORY_FIELDS:
        if name not in fields:
            fields[name] = {
                "status": "unavailable",
                "value": "probe marker absent",
            }
    for name in ENVIRONMENT_COMPONENTS:
        if name not in components:
            components[name] = {
                "expected": "unavailable",
                "found": "unavailable",
                "status": "unavailable",
            }
    statuses = tuple(_component_status(components[name]) for name in ENVIRONMENT_COMPONENTS)
    verdict = (
        "mismatch"
        if "mismatch" in statuses
        else "unavailable"
        if "unavailable" in statuses
        else "match"
    )
    report: JsonObject = {
        "schema": "offshore_dl.santos_dumont_inventory",
        "schema_version": 1,
        "fields": fields,
        "environment_parity": {
            "verdict": verdict,
            "components": components,
        },
    }
    report["report_sha256"] = hashlib.sha256(
        json.dumps(report, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    return report


def _strict_error(report: JsonObject, require_complete: bool, require_parity: bool) -> str | None:
    fields = report["fields"]
    if not isinstance(fields, dict):
        raise SDReportError("fields: expected object")
    unavailable = [
        name for name in INVENTORY_FIELDS if _field_status(fields.get(name)) == "unavailable"
    ]
    if require_complete and unavailable:
        return f"inventory unavailable fields: {', '.join(unavailable)}"
    parity = report["environment_parity"]
    if not isinstance(parity, dict):
        raise SDReportError("environment_parity: expected object")
    components = parity.get("components")
    if not isinstance(components, dict):
        raise SDReportError("environment_parity.components: expected object")
    differences: list[str] = []
    for name in ENVIRONMENT_COMPONENTS:
        component = components.get(name)
        if not isinstance(component, dict):
            raise SDReportError(f"environment component missing: {name}")
        if component.get("status") != "match":
            differences.append(
                f"{name}: expected={component.get('expected')} found={component.get('found')}"
            )
    if require_parity and differences:
        return "environment parity failure: " + "; ".join(differences)
    return None


def write_sd_report(request: SDReportRequest) -> JsonObject:
    """Parse a probe file and atomically publish JSON and Markdown reports."""
    report = parse_sd_probe(request.raw_path.read_text(encoding="utf-8"))
    report["source_label"] = request.source_label
    _ = report.pop("report_sha256", None)
    report["report_sha256"] = hashlib.sha256(
        json.dumps(report, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    error = _strict_error(
        report,
        request.require_complete,
        request.require_environment_parity,
    )
    if error is not None:
        raise SDReportError(error)
    fields = report["fields"]
    parity = report["environment_parity"]
    if not isinstance(fields, dict) or not isinstance(parity, dict):
        raise SDReportError("invalid internal report shape")
    lines = [
        "# Santos Dumont inventory",
        "",
        f"Source: `{request.source_label}`. Operational fixture only; no performance claim.",
        "",
        "| Field | Status | Value |",
        "| --- | --- | --- |",
    ]
    for name in INVENTORY_FIELDS:
        field = fields[name]
        if not isinstance(field, dict):
            raise SDReportError(f"{name}: expected object")
        value = str(field["value"]).replace("|", "\\|")
        lines.append(f"| `{name}` | `{field['status']}` | `{value}` |")
    lines.extend(("", "## Governed environment parity", "", f"Verdict: `{parity['verdict']}`.", ""))
    request.out_json.parent.mkdir(parents=True, exist_ok=True)
    request.out_md.parent.mkdir(parents=True, exist_ok=True)
    _ = request.out_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _ = request.out_md.write_text("\n".join(lines), encoding="utf-8")
    return report
