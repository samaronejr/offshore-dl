from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

import pytest

from offshore_dl.analysis.fkmad_a1_decision import decide
from tests.fkmad_canonical_fixtures import canonical_cv, write_a0_status

ROOT = Path(__file__).resolve().parents[1]


class HpoPayload(TypedDict):
    hpo: dict[str, Any]
    test_metrics: dict[str, Any]
    cv_aggregate: dict[str, Any]


def _write_json(path: Path, payload: HpoPayload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False))
    return path


def _hpo_payload() -> HpoPayload:
    return {
        "hpo": {"best_params": {"d_model": 256}, "n_trials": 2},
        "test_metrics": {
            "accuracy": 0.9636757798386125,
            "auc_pr": 0.9524691776248948,
            "f1_macro": 0.957994623083556,
            "f1_weighted": 0.9638208656430058,
        },
        "cv_aggregate": canonical_cv({"f1_macro": [0.952] * 5}),
    }


def test_smoke_rejection_cli_alias_writes_json_and_md_report(tmp_path: Path) -> None:
    source = _write_json(tmp_path / "smoke.json", _hpo_payload())
    validator_log = tmp_path / "validator.log"
    validator_log.write_text("validator_ok=True\ninput_norm_mode_allowed=False\n")
    output = tmp_path / "final_status.json"
    a0_status = write_a0_status(tmp_path / "a0-status.json")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "offshore_dl.analysis.fkmad_a1_decision",
            "--mode",
            "smoke-rejection",
            "--smoke-result",
            str(source),
            "--smoke-validator-log",
            str(validator_log),
            "--a0-final-status",
            str(a0_status),
            "--output",
            str(output),
            "--write-report",
        ],
        cwd=ROOT,
        env={"PYTHONPATH": "src"},
        check=True,
    )

    result = json.loads(output.read_text())
    report = output.with_suffix(".md").read_text()
    assert result["decision"] == "reject_after_smoke"
    assert result["smoke_rejection_reason"] == "missing hpo.best_params.input_norm_mode"
    assert result["metrics"]["f1_macro"] == pytest.approx(0.957994623083556)
    assert "missing hpo.best_params.input_norm_mode" in report
    assert "No model-improvement claim" in report


def test_smoke_rejection_reason_prefers_f1_after_metadata_is_present(
    tmp_path: Path,
) -> None:
    payload = _hpo_payload()
    payload["hpo"]["best_params"]["input_norm_mode"] = "instance"
    source = _write_json(tmp_path / "smoke.json", payload)

    result = decide(
        mode="smoke-rejection",
        source_result=source,
        a0_final_status=write_a0_status(tmp_path / "a0-status.json"),
        validator_log=None,
    )

    assert result["decision"] == "reject_after_smoke"
    assert result["smoke_rejection_reason"] == "smoke_f1_below_a0_mean"
    assert "missing hpo.best_params.input_norm_mode" not in result["failed_thresholds"]


def test_smoke_rejection_provenance_fails_closed_when_task7_artifacts_are_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_json(
        tmp_path / "fkmad-a1-norm-gate-smoke-20260619" / "fkmad.json",
        _hpo_payload(),
    )
    monkeypatch.chdir(tmp_path)

    result = decide(
        mode="smoke-rejection",
        source_result=source,
        a0_final_status=write_a0_status(tmp_path / "a0-status.json"),
        validator_log=None,
    )

    provenance = result["provenance"]
    assert provenance["job_id"] is None
    assert provenance["array_task"] is None
    assert provenance["evidence_paths"] == []
    assert provenance["log_paths"] == []
