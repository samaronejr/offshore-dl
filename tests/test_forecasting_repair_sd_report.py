from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Protocol, runtime_checkable

import pytest

from src.offshore_dl.analysis.forecasting_repair_sd_report import SDReportRequest
from src.offshore_dl.evaluation.scalar_metric import JsonObject

FIXTURE = Path("tests/fixtures/forecasting_repair_sd/inventory_raw.txt")
EXPECTED_FIELDS = {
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
}


@runtime_checkable
class _ReportModule(Protocol):
    def parse_sd_probe(self, document: str) -> JsonObject: ...

    def write_sd_report(self, request: SDReportRequest) -> JsonObject: ...


def _module() -> _ReportModule:
    module = importlib.import_module(
        "offshore_dl.analysis.forecasting_repair_sd_report"
    )
    assert isinstance(module, _ReportModule)
    return module


def _fixture_text() -> str:
    return FIXTURE.read_text(encoding="utf-8")


def test_parser_emits_exact_twenty_four_statused_inventory_fields() -> None:
    # Given: recorded Santos Dumont probe output with measured and unavailable data.
    module = _module()

    # When: the raw marker stream is parsed.
    report = module.parse_sd_probe(_fixture_text())

    # Then: all 24 governed fields exist and each has an explicit probe status.
    fields = report["fields"]
    assert isinstance(fields, dict)
    assert set(fields) == EXPECTED_FIELDS
    assert len(fields) == 24
    for raw_field in fields.values():
        assert isinstance(raw_field, dict)
        assert raw_field["status"] in {"measured", "unavailable"}
        assert isinstance(raw_field["value"], str)
        assert raw_field["value"]


def test_parser_reports_exact_environment_parity() -> None:
    # Given: fixture environment values equal every governed expected value.
    module = _module()

    # When: the environment marker block is parsed.
    report = module.parse_sd_probe(_fixture_text())

    # Then: parity is machine-readable and component-complete.
    parity = report["environment_parity"]
    assert isinstance(parity, dict)
    assert parity["verdict"] == "match"
    components = parity["components"]
    assert isinstance(components, dict)
    assert set(components) == {
        "python", "torch", "transformers", "cuda", "container_digest"
    }
    assert all(
        isinstance(component, dict) and component["status"] == "match"
        for component in components.values()
    )


def test_require_complete_fails_when_max_array_size_is_missing(
    tmp_path: Path,
) -> None:
    # Given: otherwise valid probe output without the MaxArraySize observation.
    raw = tmp_path / "missing-max-array.txt"
    _ = raw.write_text(
        "\n".join(
            line
            for line in _fixture_text().splitlines()
            if "\tmax_job_array_size\t" not in line
        )
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "inventory.json"
    out_md = tmp_path / "inventory.md"

    # When: the real CLI requires a complete inventory.
    result = subprocess.run(
        (
            sys.executable,
            "scripts/forecasting_repair_sd_report.py",
            "--raw",
            str(raw),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--require-complete",
        ),
        cwd=Path.cwd(),
        env={**os.environ, "PYTHONPATH": "src"},
        check=False,
        capture_output=True,
        text=True,
    )

    # Then: it names the unavailable field and publishes no partial report.
    assert result.returncode == 1
    assert "max_job_array_size" in result.stderr
    assert "unavailable" in result.stderr
    assert not out_json.exists()
    assert not out_md.exists()


def test_environment_mismatch_fails_with_expected_and_found(
    tmp_path: Path,
) -> None:
    # Given: a cluster fixture with a materially different Torch version.
    raw = tmp_path / "mismatch.txt"
    _ = raw.write_text(
        _fixture_text().replace(
            "SD_ENV\ttorch\t2.5.1+cu124\t2.5.1+cu124",
            "SD_ENV\ttorch\t2.5.1+cu124\t2.6.0+cu124",
        ),
        encoding="utf-8",
    )

    # When / Then: strict report generation fails with the exact difference.
    with pytest.raises(
        ValueError,
        match=r"torch.*expected=2\.5\.1\+cu124.*found=2\.6\.0\+cu124",
    ):
        _ = _module().write_sd_report(
            SDReportRequest(
                raw_path=raw,
                out_json=tmp_path / "inventory.json",
                out_md=tmp_path / "inventory.md",
                source_label="mismatch_fixture",
                require_complete=True,
                require_environment_parity=True,
            )
        )


def test_fixture_report_writer_persists_json_and_markdown(tmp_path: Path) -> None:
    # Given: complete fixture output and two report destinations.
    out_json = tmp_path / "inventory.json"
    out_md = tmp_path / "inventory.md"

    # When: report generation succeeds through the library boundary.
    report = _module().write_sd_report(
        SDReportRequest(
            raw_path=FIXTURE,
            out_json=out_json,
            out_md=out_md,
            source_label="recorded_fixture",
            require_complete=True,
            require_environment_parity=True,
        )
    )

    # Then: the JSON is the returned machine report and Markdown is non-empty.
    assert json.loads(out_json.read_text(encoding="utf-8")) == report
    assert out_md.stat().st_size > 0
