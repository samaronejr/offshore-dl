from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/ci.yml"


def baseline_job():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["baseline-vs-head"]


def test_sampler_diagnostic_cannot_replace_required_measurement() -> None:
    job = baseline_job()
    steps = job["steps"]
    diagnostic, = [s for s in steps if s.get("id") == "stage1-sampler-diagnostic"]
    measurement, = [s for s in steps if s.get("id") == "pytest-measurement"]
    assert steps.index(diagnostic) < steps.index(measurement)
    assert diagnostic["continue-on-error"] is True
    assert "stage1-sampler-diagnostic" not in measurement["if"]
    assert measurement["if"] == "steps.install.outcome == 'success' && steps.preflight.outcome == 'success'"
    assert "python scripts/ci/select_hosted_cpu_partition.py run" in measurement["run"]
    assert '--manifest "$PARTITION_MANIFEST"' in measurement["run"]
    assert "test_stage1_trial_segments" not in measurement["run"]
    assert job["runs-on"] == "ubuntu-24.04"
    assert any(s.get("if") == "always()" and 'hosted_baseline_policy.py evaluate' in s.get("run", "")
               for s in steps)
    uploader, = [s for s in steps if s["name"] == "Upload hosted baseline evidence"]
    assert uploader["if"] == "always()"
    assert uploader["with"]["path"] == "${{ env.EVIDENCE_DIR }}/"


@pytest.mark.parametrize("exit_code", [0, 17, 124])
def test_diagnostic_step_retains_exact_exit_and_streams(tmp_path: Path, exit_code: int) -> None:
    binary = tmp_path / "bin"
    binary.mkdir()
    executable = binary / "python"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "print(json.dumps(sys.argv[1:]))\n"
        "print('controlled diagnostic stderr', file=sys.stderr)\n"
        "raise SystemExit(int(os.environ['SYNTHETIC_EXIT']))\n"
    )
    executable.chmod(0o700)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    step, = [s for s in baseline_job()["steps"] if s.get("id") == "stage1-sampler-diagnostic"]
    result = subprocess.run(
        ["bash", "-c", step["run"]], check=False, capture_output=True, timeout=10,
        env={**os.environ, "PATH": f"{binary}{os.pathsep}{os.environ['PATH']}",
             "EVIDENCE_DIR": str(evidence), "SYNTHETIC_EXIT": str(exit_code)},
    )
    assert result.returncode == exit_code
    assert (evidence / "stage1-sampler-diagnostic.exit-code").read_text() == f"{exit_code}\n"
    assert (evidence / "stage1-sampler-diagnostic.stderr").read_text() == "controlled diagnostic stderr\n"
    stdout = (evidence / "stage1-sampler-diagnostic.stdout").read_text()
    assert '"-m", "scripts.ci.stage1_sampler_probe", "--destination"' in stdout
    assert str(evidence / "stage1-sampler-diagnostic") in stdout
