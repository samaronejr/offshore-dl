"""Exact split-identity comparison between LightGBM and neural artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, TypedDict

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    json_values_equal,
    parse_json_value,
)
from offshore_dl.utils.atomic_output import atomic_write_text

CHECKED_FIELDS = (
    "split_contract", "split_fingerprint", "selection_fingerprint",
    "data_fingerprint", "input_window", "horizon", "gap", "test_indices",
)


class SplitIdentityCheckReport(TypedDict):
    status: Literal["pass", "fail"]
    lightgbm_artifact: str
    neural_artifact: str
    checked_fields: list[str]
    mismatched_fields: list[str]


class ArtifactFormatError(ValueError):
    """An artifact that is not a JSON object."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"artifact must contain a JSON object: {path}")
        self.path = path


def load_artifact(path: Path) -> JsonObject:
    payload = parse_json_value(path.read_text())
    if not isinstance(payload, dict):
        raise ArtifactFormatError(path)
    return payload


def _comparison_value(payload: JsonObject, field: str) -> tuple[bool, JsonValue]:
    if field in payload:
        return True, payload[field]
    contract = payload.get("split_contract")
    if field == "gap" and isinstance(contract, dict) and field in contract:
        return True, contract[field]
    return False, None


def check_split_identity(
    lightgbm_artifact: Path, neural_artifact: Path,
) -> SplitIdentityCheckReport:
    lightgbm = load_artifact(lightgbm_artifact)
    neural = load_artifact(neural_artifact)
    mismatches: list[str] = []
    for field in CHECKED_FIELDS:
        left_present, left = _comparison_value(lightgbm, field)
        right_present, right = _comparison_value(neural, field)
        if not left_present or not right_present or not json_values_equal(left, right):
            mismatches.append(field)
    return {
        "status": "fail" if mismatches else "pass",
        "lightgbm_artifact": str(lightgbm_artifact.resolve()),
        "neural_artifact": str(neural_artifact.resolve()),
        "checked_fields": list(CHECKED_FIELDS), "mismatched_fields": mismatches,
    }


def write_split_identity_report(
    report: SplitIdentityCheckReport, output_path: Path,
) -> None:
    atomic_write_text(
        output_path,
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
