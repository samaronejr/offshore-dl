"""Local, deterministic regression coverage for the HPO pre-submission gate."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/forecasting_hpo_sd2_launch/campaign_check.py"
SPEC = importlib.util.spec_from_file_location("fhpo_campaign_check", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


def save_json(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def publish_manifest(campaign, manifest):
    path = Path(campaign["manifest"]["local_path"])
    save_json(path, manifest)
    campaign["manifest"]["sha256"] = checker.sha256_file(path)


def command(cell, *, trials=12, preflight=False, resume=False, final=False,
            campaign_id="<campaign-id>"):
    storage = "${ROOT}/preflight/optuna" if preflight else "${ROOT}/optuna"
    output = (f"${{ROOT}}/preflight/cell-{cell['array_index']:02d}"
              if preflight else "${RESULT_ROOT}")
    return (
        f"scripts/run_optuna_hpo.py --dataset {cell['dataset']} --models {cell['model']} "
        "--horizon h7 --preprocessing-profile A1_missing_robust --evaluation-track all_period "
        f"--device cuda --campaign-id {campaign_id} --no-summary --no-convergence-stop "
        f"--storage-dir {storage} --output-dir {output} --n-trials {trials} --trial-folds 3 "
        + ("--resume " if resume else "") + ("--final-eval" if final else "--no-final-eval")
    )


@pytest.fixture
def local_campaign(tmp_path):
    # Real local files and git objects, not hash-check mocks. Bundle validation
    # concerns bytes; bundle extraction belongs to the independent staging gate.
    bundle = tmp_path / "compute.bundle"
    bundle.write_bytes(b"independent fixture bundle bytes\n")
    pin = checker.git("rev-parse", "HEAD").decode().strip()
    data_root = tmp_path / "processed"
    fingerprints, files, dataset_files = {}, [], {}
    for dataset in ("ganymede", "volve"):
        path = data_root / dataset / "well.parquet"
        path.parent.mkdir(parents=True)
        path.write_bytes(dataset.encode())
        entries = [{"path": f"data/processed/{dataset}/well.parquet",
                    "sha256": checker.sha256_file(path)}]
        files.extend(entries)
        dataset_files[dataset] = entries
        fingerprints[dataset] = checker.canonical_sha256(entries)
    cells = []
    for index in range(8):
        dataset = "volve" if index < 4 else "ganymede"
        scenario = "S4" if index < 4 else "S1"
        model = ("lstm", "deeponet", "tcn", "patchtst")[index % 4]
        cell = {
            "array_index": index, "dataset": dataset,
            "scenario": scenario,
            "model": model,
            "cell_id": f"fhpo-v1/A1_missing_robust/{scenario}/{model}",
            "horizon": "h7", "preprocessing_profile": "A1_missing_robust",
            "evaluation_track": "all_period",
            "stage": "s1" if index < 4 else "excluded",
            "dataset_fingerprint": {"files": dataset_files[dataset],
                                    "sha256": fingerprints[dataset]},
            "dataset_fingerprint_sha256": fingerprints[dataset],
        }
        cell["compute_command"] = command(cell)
        cells.append(cell)
    manifest = {"cells": cells}
    campaign = {
        "schema": "fhpo-campaign-v1", "campaign": None,
        "remote": {"root": "/scratch/hubdigital_coppe/samarone.lima/<campaign-id>"},
        "compute_source": {
            "commit": pin, "tree": checker.git("rev-parse", pin + "^{tree}").decode().strip(),
            "bundle_local_path": str(bundle), "bundle_sha256": checker.sha256_file(bundle),
        },
        "configs": {path: hashlib.sha256(checker.git("show", f"{pin}:{path}")).hexdigest()
                    for path in checker.CONFIG_PATHS},
        "sif": {"sha256": checker.SIF_SHA256,
                "candidate_remote_paths": ["/remote/not-readable/image.sif"]},
        "budget": {"gate_hours": 170, "retry_reserve_hours": 20},
        "science": {"n_trials": 30, "seed": 42, "trial_folds": 3, "claim_grade": True,
                    "promotion_allowed": False, "screening_only": False,
                    "forbidden_flags": ["--force"]},
        "preflight": {"n_trials": 3},
        "slurm": {"time": "20:00:00"},
        "stages": [{"label": label, "array": array, "limit": limit}
                   for label, array, limit in (("s0", "1-3", 6), ("s1", "0-3", 6))],
        "scope": {
            "preflight_cells": [1, 2, 3],
            "science_stage_cells": [0, 1, 2, 3],
            "excluded_cells": {
                str(index): {"cell_id": cell_id, "reason": "fixture exclusion"}
                for index, cell_id in (
                    (4, "fhpo-v1/A1_missing_robust/S1/lstm"),
                    (5, "fhpo-v1/A1_missing_robust/S1/deeponet"),
                    (6, "fhpo-v1/A1_missing_robust/S1/tcn"),
                    (7, "fhpo-v1/A1_missing_robust/S1/patchtst"))
            },
            "expected_refusals": {
                "0": {"cell_id": "fhpo-v1/A1_missing_robust/S4/lstm",
                      "reason": "fixture expected refusal"}
            },
        },
        "data": {"local_root": str(data_root), "files": files, "fingerprints": fingerprints},
        "manifest": {"local_path": str(tmp_path / "manifest.json")},
    }
    publish_manifest(campaign, manifest)
    return campaign, manifest


def validate(campaign, tmp_path):
    checker.run(campaign, allow_unbound_campaign=True, launcher_dir=tmp_path)


def test_happy_local_artifacts_without_remote_sif_reads(local_campaign, tmp_path):
    campaign, _ = local_campaign
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    validate(campaign, tmp_path)
    assert before == {path: path.read_bytes() for path in before}


@pytest.mark.parametrize("case,field,code", [
    ("config_hash", "configs.configs/base.yaml", 4),
    ("missing_science_3", "stages.science.coverage", 5),
    ("science_literal", "stages.science.coverage", 5),
    ("missing_s0", "stages.s0.coverage", 5),
    ("extra_stage", "stages.labels", 5),
    ("limit", "stages.s1.limit", 5),
    ("submit_cap", "stages.element_count", 5),
    ("walltime", "slurm.time", 5),
    ("scope_missing", "scope", 5),
    ("scope_excluded", "scope.excluded_cells", 5),
    ("scope_reason", "scope.excluded_cells.4", 5),
    ("scope_cell_id", "scope.excluded_cells.4.cell_id", 6),
    ("manifest_stage", "manifest.cell-04.stage", 6),
    ("pin", "compute_source.commit", 4),
    ("sif", "sif.sha256", 4),
    ("gate", "budget.gate_hours", 6),
    ("reserve", "budget.retry_reserve_hours", 6),
    ("preflight_target", "preflight.n_trials", 6),
    ("fingerprint", "data.fingerprints.ganymede", 4),
    ("bundle_hash", "compute_source.bundle_sha256", 4),
    ("tree", "compute_source.tree", 4),
    ("manifest_hash", "manifest.sha256", 4),
])
def test_rejects_policy_and_identity_mutations(local_campaign, tmp_path, case, field, code):
    campaign, manifest = local_campaign
    if case == "config_hash":
        campaign["configs"]["configs/base.yaml"] = "0" * 64
    elif case == "missing_science_3":
        campaign["stages"][1]["array"] = "0-2"
    elif case == "science_literal":
        # Same index set, different literal: the pinned array is exact.
        campaign["stages"][1]["array"] = "0,1-3"
    elif case == "missing_s0":
        campaign["stages"][0]["array"] = "1-2"
    elif case == "extra_stage":
        campaign["stages"].append({"label": "s2", "array": "4", "limit": 1})
    elif case == "limit":
        campaign["stages"][1]["limit"] = 9
    elif case == "submit_cap":
        campaign["stages"][0]["array"] = "0-30"
    elif case == "scope_missing":
        campaign.pop("scope")
    elif case == "scope_excluded":
        campaign["scope"]["excluded_cells"].pop("7")
    elif case == "scope_reason":
        campaign["scope"]["excluded_cells"]["4"]["reason"] = ""
    elif case == "scope_cell_id":
        campaign["scope"]["excluded_cells"]["4"]["cell_id"] = "wrong"
    elif case == "manifest_stage":
        manifest["cells"][4]["stage"] = "s1"
        publish_manifest(campaign, manifest)
    elif case == "walltime":
        campaign["slurm"]["time"] = "25:00:00"
    elif case == "pin":
        campaign["compute_source"]["commit"] = checker.SUPERSEDED_PIN
    elif case == "sif":
        campaign["sif"]["sha256"] = "0" * 64
    elif case == "gate":
        campaign["budget"]["gate_hours"] = 171
    elif case == "reserve":
        campaign["budget"]["retry_reserve_hours"] = 0
    elif case == "preflight_target":
        campaign["preflight"]["n_trials"] = 2
    elif case == "fingerprint":
        campaign["data"]["fingerprints"]["ganymede"] = "0" * 64
    elif case == "bundle_hash":
        campaign["compute_source"]["bundle_sha256"] = "0" * 64
    elif case == "tree":
        campaign["compute_source"]["tree"] = "0" * 40
    elif case == "manifest_hash":
        campaign["manifest"]["sha256"] = "0" * 64
    with pytest.raises(checker.CheckError) as raised:
        validate(campaign, tmp_path)
    assert raised.value.code == code
    assert field in str(raised.value)


def test_rejects_changed_data_bytes(local_campaign, tmp_path):
    campaign, _ = local_campaign
    (Path(campaign["data"]["local_root"]) / "ganymede/well.parquet").write_bytes(b"mutated")
    with pytest.raises(checker.CheckError, match="data.files.data/processed/ganymede"):
        validate(campaign, tmp_path)


@pytest.mark.parametrize("mutation", ["extra", "missing", "destructive", "no_convergence", "namespace"])
def test_rejects_command_mutations_even_with_updated_manifest_hash(local_campaign, tmp_path, mutation):
    campaign, manifest = local_campaign
    cell = manifest["cells"][0]
    if mutation == "extra":
        cell["compute_command"] += " --seed 42"
    elif mutation == "missing":
        cell["compute_command"] = cell["compute_command"].replace(" --no-summary", "")
    elif mutation == "destructive":
        cell["compute_command"] += " --force"
    elif mutation == "no_convergence":
        cell["compute_command"] = cell["compute_command"].replace(" --no-convergence-stop", "")
    else:
        cell["compute_command"] = command(cell, trials=2, preflight=True, final=True).replace(
            "--storage-dir ${ROOT}/preflight/optuna", "--storage-dir ${ROOT}/optuna")
    publish_manifest(campaign, manifest)
    with pytest.raises(checker.CheckError) as raised:
        validate(campaign, tmp_path)
    assert raised.value.code == 7
    assert "compute_command" in str(raised.value)


@pytest.mark.parametrize("trials,preflight,resume,final", [
    (2, True, False, True), (12, False, False, False), (2, False, True, False),
    (1, True, True, False), (0, True, True, True), (0, False, True, True),
])
def test_all_six_argv_rows(local_campaign, tmp_path, trials, preflight, resume, final):
    campaign, manifest = local_campaign
    for cell in manifest["cells"]:
        cell["compute_command"] = command(cell, trials=trials, preflight=preflight,
                                          resume=resume, final=final)
    publish_manifest(campaign, manifest)
    validate(campaign, tmp_path)


def test_chunk_trials_are_bounded_not_equal_to_remaining(local_campaign):
    _, manifest = local_campaign
    cell = manifest["cells"][0]
    checker.check_command(command(cell, trials=12), cell, "<campaign-id>", remaining_trials=30)
    with pytest.raises(checker.CheckError):
        checker.check_command(command(cell, trials=3), cell, "<campaign-id>", remaining_trials=2)


@pytest.mark.parametrize("spec", ["0-7%6", "7-0", "0-6,6,7", "0-8", ""])
def test_bad_array_specs(local_campaign, tmp_path, spec):
    campaign, _ = local_campaign
    campaign["stages"][0]["array"] = spec
    with pytest.raises(checker.CheckError):
        validate(campaign, tmp_path)


def test_shell_invocation_scan_not_blanket_text_ban(local_campaign, tmp_path):
    campaign, _ = local_campaign
    script = tmp_path / "cell.sh"
    script.write_text('# --force is forbidden\npython scripts/run_optuna_hpo.py --no-summary\n')
    validate(campaign, tmp_path)
    script.write_text('python scripts/run_optuna_hpo.py \\\n  --force\n')
    with pytest.raises(checker.CheckError) as raised:
        validate(campaign, tmp_path)
    assert raised.value.code == 7


def cli(campaign, tmp_path, *flags):
    path = tmp_path / "campaign.json"
    save_json(path, campaign)
    return subprocess.run([sys.executable, str(SCRIPT), "--campaign", str(path), *flags],
                          text=True, capture_output=True, check=False, timeout=30)


def test_cli_unbound_opt_in_and_binding(local_campaign, tmp_path):
    campaign, manifest = local_campaign
    denied = cli(campaign, tmp_path)
    assert denied.returncode == 8
    assert "unbound campaign id" in denied.stderr
    allowed = cli(campaign, tmp_path, "--allow-unbound-campaign")
    assert allowed.returncode == 0, allowed.stderr
    campaign_id = "fhpo-20260916T120000Z"
    campaign["campaign"] = campaign_id
    campaign["remote"]["root"] = campaign["remote"]["root"].replace("<campaign-id>", campaign_id)
    for cell in manifest["cells"]:
        cell["compute_command"] = command(cell, campaign_id=campaign_id)
    publish_manifest(campaign, manifest)
    bound = cli(campaign, tmp_path)
    assert bound.returncode == 0, bound.stderr


def test_cli_gap_names_missing_science_cell(local_campaign, tmp_path):
    campaign, _ = local_campaign
    campaign["stages"][1]["array"] = "0-2"
    result = cli(campaign, tmp_path, "--allow-unbound-campaign")
    assert result.returncode == 5
    assert "stages.science.coverage" in result.stderr


def test_cli_missing_artifact_fails_without_traceback(local_campaign, tmp_path):
    campaign, _ = local_campaign
    Path(campaign["manifest"]["local_path"]).unlink()
    result = cli(campaign, tmp_path, "--allow-unbound-campaign")
    assert result.returncode == 3
    assert "manifest.json" in result.stderr
    assert "Traceback" not in result.stderr
