from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from offshore_dl.evaluation.scalar_metric import is_json_object
from tests.stage1_hpo_federation_fixtures import (
    build_federated_fixture,
    rewrite_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        (sys.executable, *arguments),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_validator_cli_publishes_valid_fixture_and_rejects_wrong_model_set(
    tmp_path: Path,
) -> None:
    # Given: one valid manifest and one later model-set drift.
    manifest_path, manifest = build_federated_fixture(tmp_path)

    # When: the real validator CLI processes the valid manifest.
    valid = _run(
        "scripts/validate_hpo_3w_campaign.py", "--manifest", str(manifest_path)
    )

    # Then: it reports the hashed derived receipt.
    assert valid.returncode == 0
    assert "stage1_hpo_validation_bundle.json sha256=" in valid.stdout
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list)
    _ = artifacts.pop()
    rewrite_manifest(manifest_path, manifest)
    invalid = _run(
        "scripts/validate_hpo_3w_campaign.py", "--manifest", str(manifest_path)
    )
    assert invalid.returncode != 0


def test_claim_cli_rejects_missing_sidecar_before_output(tmp_path: Path) -> None:
    # Given: a manifest whose federated sidecar is absent.
    manifest_path, manifest = build_federated_fixture(tmp_path)
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list)
    fkmad = next(
        row for row in artifacts if is_json_object(row) and row.get("model") == "fkmad"
    )
    prediction = fkmad["prediction"]
    assert is_json_object(prediction)
    sidecar = prediction["sidecar"]
    assert is_json_object(sidecar)
    Path(str(sidecar["path"])).unlink()
    output = tmp_path / "derived/ensemble.json"

    # When: the real claim CLI runs.
    completed = _run(
        "scripts/run_federated_3w_claim_pipeline.py",
        "--campaign-manifest",
        str(manifest_path),
        "--ensemble-manifest",
        "configs/ensembles/3w_stacking.yaml",
        "--output",
        str(output),
    )

    # Then: no publication occurs.
    assert completed.returncode != 0
    assert not output.exists()


def test_new_campaign_clis_expose_help() -> None:
    for script in (
        "scripts/validate_hpo_3w_campaign.py",
        "scripts/run_federated_3w_claim_pipeline.py",
    ):
        completed = _run(script, "--help")
        assert completed.returncode == 0
        assert "usage:" in completed.stdout
