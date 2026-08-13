from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from offshore_dl.analysis.fkmad_confirmatory_evidence import write_confirmatory_report
from tests.fkmad_confirmatory_fixtures import source_result


def test_confirmatory_report_rejects_invalid_report_stem(tmp_path: Path) -> None:
    report = {
        "gate": {},
        "aggregate": {},
        "baseline": {},
        "source_metrics": {},
        "seeds": [],
    }

    for report_stem in ["", "   ", "../escape", "bad/name"]:
        with pytest.raises(ValueError, match="report_stem"):
            write_confirmatory_report(
                report,
                output_dir=tmp_path / "reports",
                report_stem=report_stem,
            )


def test_confirmatory_report_cli_rejects_malformed_report_stem() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/validate_fkmad_confirmatory_results.py",
            "--campaign-id",
            "confirm",
            "--source-result",
            "missing.json",
            "--report-stem",
            "bad/name",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 2
    assert "report_stem" in proc.stderr


def test_fixed_param_eval_dry_run_does_not_train(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    source_result(source_path)

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_fkmad_fixed_params_eval.py",
            "--source-result",
            str(source_path),
            "--campaign-id",
            "dry",
            "--output-dir",
            str(tmp_path / "hpo"),
            "--seeds",
            "42",
            "--dry-run",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        text=True,
        capture_output=True,
    )

    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["best_params"]["d_model"] == 256
    assert payload["planned_outputs"] == [
        str(tmp_path / "hpo" / "3w" / "dry" / "seed_42" / "fkmad.json")
    ]


def test_fixed_param_eval_dry_run_rejects_a1_source_missing_input_norm_mode(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.json"
    source = source_result(source_path)
    del source["hpo"]["best_params"]["input_norm_mode"]
    del source["hpo"]["trials"][0]["params"]["input_norm_mode"]
    source_path.write_text(json.dumps(source))

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_fkmad_fixed_params_eval.py",
            "--source-result",
            str(source_path),
            "--campaign-id",
            "dry",
            "--output-dir",
            str(tmp_path / "hpo"),
            "--seeds",
            "42",
            "--dry-run",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        text=True,
        capture_output=True,
    )

    assert proc.returncode != 0
    assert "missing_hpo.best_params.input_norm_mode" in proc.stderr


def test_submit_fkmad_fixed_params_seeds_dry_run(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    source_result(source_path)
    env = {
        **os.environ,
        "DRY_RUN": "1",
        "USE_CONTAINER": "0",
        "CAMPAIGN_ID": "dry-submit",
        "SOURCE_RESULT": str(source_path),
        "OUTPUT_DIR": str(tmp_path / "hpo"),
        "LOG_DIR": str(tmp_path / "logs"),
        "SEEDS": "1 2",
        "MAX_PARALLEL": "1",
    }

    proc = subprocess.run(
        ["bash", "scripts/submit_fkmad_fixed_params_seeds.sh"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )

    assert "FK-MAD fixed-param confirmatory seed submission" in proc.stdout
    assert "Command: sbatch" in proc.stdout
    assert "--array=0-1%1" in proc.stdout
