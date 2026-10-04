"""Contract tests for the real eight-cell campaign and manifest generator CLI."""
from __future__ import annotations

import ast
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/forecasting_hpo_sd2_launch"
GENERATOR = LAUNCH / "generate_manifest.py"
CAMPAIGN = LAUNCH / "campaign.json"
MANIFEST = LAUNCH / "manifest.json"
MODELS = ("lstm", "deeponet", "tcn", "patchtst")


def load(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text()))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_generator(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(GENERATOR), *args],
                          cwd="/tmp", capture_output=True, text=True, timeout=20, check=False)


def test_campaign_contract_and_input_identities() -> None:
    campaign = load(CAMPAIGN)
    assert campaign["schema"] == "fhpo-campaign-v1"
    science = cast(dict[str, object], campaign["science"])
    assert science == {
        "n_trials": 30, "seed": 42, "trial_folds": 3,
        "claim_grade": True, "promotion_allowed": False, "screening_only": False,
        "attempted_field": "n_trials_total", "forbidden_flags": ["--force"],
    }
    budget = cast(dict[str, object], campaign["budget"])
    assert budget["gate_hours"] == 170
    assert budget["halt_on_exceed"] is False
    assert cast(int, budget["retry_reserve_hours"]) > 0
    source = cast(dict[str, str], campaign["compute_source"])
    assert source["commit"] == "e34dd06ff609bf883f0095c8f5964adeb356b8c3"
    assert digest(ROOT / source["bundle_local_path"]) == source["bundle_sha256"]
    tree = subprocess.check_output(
        ["git", "rev-parse", source["commit"] + "^{tree}"], cwd=ROOT, text=True
    ).strip()
    assert source["tree"] == tree
    configs = cast(dict[str, str], campaign["configs"])
    assert set(configs) == {"configs/base.yaml", "configs/data/ganymede.yaml",
                            "configs/data/volve.yaml"} | {
        f"configs/models/{model}.yaml" for model in MODELS
    }
    for name, expected in configs.items():
        assert digest(ROOT / name) == expected
        blob = subprocess.check_output(["git", "show", f"{source['commit']}:{name}"], cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest() == expected
    data = cast(dict[str, object], campaign["data"])
    files = cast(list[dict[str, str]], data["files"])
    assert len(files) == 13
    for entry in files:
        assert digest(ROOT / entry["path"]) == entry["sha256"]
    for dataset, count in (("ganymede", 7), ("volve", 6)):
        selected = [entry for entry in files if f"/{dataset}/" in entry["path"]]
        assert len(selected) == count
        canonical = json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(canonical).hexdigest() == cast(dict[str, str], data["fingerprints"])[dataset]
    manifest = cast(dict[str, str], campaign["manifest"])
    assert digest(ROOT / manifest["local_path"]) == manifest["sha256"]


def test_exact_matrix_argv_and_storage_topology() -> None:
    cells = cast(list[dict[str, object]], load(MANIFEST)["cells"])
    assert len(cells) == 8
    campaign_id = load(CAMPAIGN)["campaign"] or "<campaign-id>"
    for index, cell in enumerate(cells):
        dataset, scenario = ("volve", "S4") if index < 4 else ("ganymede", "S1")
        model = MODELS[index % 4]
        prefix = f"${{ROOT}}/results/cell-{index:02d}"
        assert cell["array_index"] == index
        assert cell["cell_id"] == f"fhpo-v1/A1_missing_robust/{scenario}/{model}"
        assert (cell["dataset"], cell["scenario"], cell["model"]) == (dataset, scenario, model)
        # Volve-only scope: cells 0-3 run science in s1; cells 4-7 stay on
        # the record with stage "excluded" (D8, campaign.json scope block).
        assert cell["stage"] == ("s1" if index <= 3 else "excluded")
        assert cell["well_mode"] == "multi_well"
        assert cell["well_mode_configurable"] is False
        study = f"{dataset}_{model}_h7_{campaign_id}_A1_missing_robust_all_period"
        assert cell["study_name"] == study
        assert cell["expected_study_db_path"] == f"${{ROOT}}/optuna/{study}.db"
        assert cell["preflight_study_db_path"] == f"${{ROOT}}/preflight/optuna/{study}.db"
        assert cell["chunk_output_template"] == prefix + "/chunk-CC/"
        assert cell["canonical_artifact_path"] == prefix + f"/final/{model}_h7.json"
        assert cell["receipt_template"] != cell["preflight_receipt_template"]
        assert cell["study_backup_template"] != cell["preflight_study_backup_template"]
        assert shlex.split(cast(str, cell["compute_command"])) == [
            "scripts/run_optuna_hpo.py", "--dataset", dataset, "--models", model,
            "--horizon", "h7", "--preprocessing-profile", "A1_missing_robust",
            "--evaluation-track", "all_period", "--device", "cuda",
            "--campaign-id", campaign_id, "--no-summary", "--no-convergence-stop",
            "--storage-dir", "${ROOT}/optuna", "--output-dir", "${RESULT_ROOT}",
            "--n-trials", "1", "--trial-folds", "3", "--no-final-eval",
        ]


def test_stages_match_volve_only_scope() -> None:
    stages = cast(list[dict[str, object]], load(CAMPAIGN)["stages"])
    # Volve-only scope (campaign.json scope block): s0 pre-flights the three
    # completable cells; s1 runs science on cells 0-3, keeping cell 0 in the
    # array for a documented NO_TRIAL_FITS refusal. Cells 4-7 are excluded
    # (D8). Limit 8 is authorized by the fresh inventory's zero sibling GPU
    # usage; the submitter re-verifies live capacity before every sbatch.
    assert [(s["label"], s["array"], s["limit"]) for s in stages] == [
        ("s0", "1-3", 8), ("s1", "0-3", 8),
    ]


def test_cli_is_byte_deterministic_and_read_only_by_default(tmp_path: Path) -> None:
    before = CAMPAIGN.read_bytes()
    outputs = [tmp_path / "a.json", tmp_path / "b.json"]
    for output in outputs:
        result = run_generator("--output", str(output))
        assert result.returncode == 0, result.stderr
    assert outputs[0].read_bytes() == outputs[1].read_bytes() == MANIFEST.read_bytes()
    assert CAMPAIGN.read_bytes() == before


def test_binding_regenerates_all_identities_and_only_updates_manifest_reference(tmp_path: Path) -> None:
    campaign = load(CAMPAIGN)
    identity = "fhpo-20260916T120000Z"
    campaign["campaign"] = identity
    path = tmp_path / "campaign.json"
    output = tmp_path / "manifest.json"
    _ = path.write_text(json.dumps(campaign))
    result = run_generator("--campaign", str(path), "--output", str(output), "--update-campaign")
    assert result.returncode == 0, result.stderr
    updated = load(path)
    assert updated.pop("manifest") == {"local_path": str(output), "sha256": digest(output)}
    _ = campaign.pop("manifest")
    assert updated == campaign
    assert load(output)["campaign"] == identity
    assert "<campaign-id>" not in output.read_text()
    cells = cast(list[dict[str, object]], load(output)["cells"])
    assert all(identity in cast(str, c["study_name"]) for c in cells)


@pytest.mark.parametrize("identity", ["", "fsd2-20260916T120000Z", "fhpo-bad", 42])
def test_invalid_campaign_identity_does_not_emit_manifest(tmp_path: Path, identity: object) -> None:
    campaign = load(CAMPAIGN)
    campaign["campaign"] = identity
    path, output = tmp_path / "campaign.json", tmp_path / "manifest.json"
    _ = path.write_text(json.dumps(campaign))
    result = run_generator("--campaign", str(path), "--output", str(output))
    assert result.returncode != 0
    assert not output.exists()


def test_generator_uses_python39_grammar() -> None:
    _ = ast.parse(GENERATOR.read_text(), feature_version=(3, 9))
