"""Postprocessing invokes one bundle publisher with preserved input mounts."""

import os
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pandas as pd
import pytest

from tests.test_forecasting_reporting_purpose import ROOT_CASES, _root_provenance_inputs


@pytest.mark.parametrize("case", ROOT_CASES)
@pytest.mark.parametrize("root_mode", ("explicit", "scoped", "relative", "default"))
def test_wrapper_preserves_root_provenance_through_real_cli(
    tmp_path: Path, case: str, root_mode: str,
) -> None:
    root = Path(__file__).resolve().parents[1]
    literal, physical, names = _root_provenance_inputs(tmp_path, case)
    results = literal / "results/post_fix"
    selected = results / "campaign-a"
    before = {name: (physical / "results/post_fix" / name).read_bytes() for name in names}
    manifest = tmp_path / "expected.json"
    manifest.write_text(json.dumps({
        "schema_version": 1, "artifact_paths": [name.removeprefix("campaign-a/") for name in names],
    }))
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    output = output_dir / "report.tar"
    image = physical / "image.sif"
    image.touch()
    calls = tmp_path / "calls.json"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "singularity"
    # Only the unavailable container boundary is replaced. Run the actual CLI
    # with the wrapper's arguments, translating its explicit container mounts.
    stub.write_text(f"#!{sys.executable}\n" + '''import json, os, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
Path(os.environ["LAUNCHER_CALLS"]).write_text(json.dumps(args))
mounts = [args[i + 1].split(":")[:2] for i, value in enumerate(args) if value == "--bind"]
command = args[args.index(os.environ["SIF"]) + 1:]
command[0] = sys.executable
for flag in ("--expected-artifacts", "--report-bundle"):
    index = command.index(flag) + 1
    for source, target in mounts:
        path = Path(command[index])
        if path.is_relative_to(target):
            command[index] = str(Path(source) / path.relative_to(target))
            break
completed = subprocess.run(command, cwd=os.environ["TEST_CODE_ROOT"], check=False, timeout=30)
sys.exit(completed.returncode)
''')
    stub.chmod(0o755)
    env = {
        **os.environ, "PATH": os.pathsep.join((str(bin_dir), os.environ["PATH"])),
        "PROJECT": str(literal if root_mode in {"relative", "default"} else physical),
        "SIF": str(image), "CAMPAIGN_ID": "campaign-a",
        "EXPECTED_ARTIFACTS": str(manifest), "REPORT_BUNDLE": str(output),
        "LAUNCHER_CALLS": str(calls), "TEST_CODE_ROOT": str(root),
    }
    env.pop("BASH_ENV", None)
    env.pop("RESULTS_ROOT", None)
    if root_mode != "default":
        env["RESULTS_ROOT"] = "results/post_fix" if root_mode == "relative" else str(
            selected if root_mode == "scoped" else results
        )
    result = subprocess.run(
        [str(root / "scripts/slurm_forecasting_mase_postprocess.sh")],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False, timeout=40,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with tarfile.open(output) as archive:
        members = {
            member.name: stream.read() for member in archive.getmembers()
            if member.isfile() and (stream := archive.extractfile(member)) is not None
        }
    rows = pd.read_csv(io.BytesIO(members["forecasting_summary.csv"]))
    inventory = pd.read_csv(io.BytesIO(members["artifact_inventory.csv"]))
    accepted = case == "benign_alias"
    assert len(rows) == (2 if accepted else 0)
    assert inventory["inventory_status"].tolist() == ["loaded" if accepted else "invalid"] * 2
    assert inventory["ranking_eligible"].tolist() == [accepted] * 2
    assert inventory["source_sha256"].tolist() == [hashlib.sha256(before[name]).hexdigest() for name in names]
    if not accepted:
        assert inventory["reason"].str.startswith("ArtifactPurposeError:").all()
    rankings = [json.loads(value) for name, value in members.items() if name.endswith("/forecasting_borda.json")]
    assert len(rankings) == (1 if accepted else 0)
    if accepted:
        assert rankings[0]["cross_dataset"]["mae"] == {"lstm": 1.0, "tcn": 2.0}
    metadata = json.loads(members["report_metadata.json"])
    assert metadata["input_root"] == str(selected.resolve())
    assert metadata["results_root_provenance"] == str(selected)
    arguments = json.loads(calls.read_text())
    assert "--no-home" in arguments
    mounts = [arguments[i + 1] for i, arg in enumerate(arguments) if arg == "--bind"]
    mount_root = selected.resolve() if root_mode == "scoped" else results.resolve()
    assert set(mounts) == {
        f"{mount_root}:{mount_root}:ro", f"{manifest}:/app/expected-artifacts.json:ro",
        f"{output_dir}:/app/report-output",
        *(f"{physical / name}:/app/{name}:ro" for name in ("src", "scripts", "configs", "requirements")),
    }
    assert {name: (physical / "results/post_fix" / name).read_bytes() for name in names} == before


@pytest.mark.parametrize(
    "case", ("valid", "missing_manifest", "missing_destination", "input_alias", "existing_symlink")
)
@pytest.mark.parametrize("scoped", (True, False))
def test_postprocess_requires_separate_explicit_bundle(
    tmp_path: Path, case: str, scoped: bool,
) -> None:
    root = Path(__file__).resolve().parents[1]
    project = tmp_path / "project"
    project.mkdir()
    inputs = project / "results" / "post_fix" / "campaign-a"
    inputs.mkdir(parents=True)
    results_root = inputs if scoped else inputs.parent
    (inputs / "preserved.json").write_bytes(b"preserved")
    manifest = project / "expected.json"
    manifest.write_text('{"schema_version":1,"artifact_paths":[]}')
    image = project / "image.sif"
    image.touch()
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    destination = output_dir / "report-v2.tar"
    if case == "input_alias":
        alias = tmp_path / "input-alias"
        alias.symlink_to(inputs, target_is_directory=True)
        destination = alias / destination.name
    elif case == "existing_symlink":
        destination.symlink_to(output_dir / "absent-target.tar")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.txt"
    stub = bin_dir / "singularity"
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$LAUNCHER_CALLS"\n')
    stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": os.pathsep.join((str(bin_dir), os.environ["PATH"])),
        "PROJECT": str(project),
        "SIF": str(image),
        "RESULTS_ROOT": str(results_root),
        "CAMPAIGN_ID": "campaign-a",
        "EXPECTED_ARTIFACTS": str(manifest),
        "REPORT_BUNDLE": str(destination),
        "LAUNCHER_CALLS": str(calls),
    }
    env.pop("BASH_ENV", None)
    if case == "missing_manifest":
        env.pop("EXPECTED_ARTIFACTS")
    elif case == "missing_destination":
        env.pop("REPORT_BUNDLE")
    result = subprocess.run(
        [str(root / "scripts/slurm_forecasting_mase_postprocess.sh")],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False, timeout=20,
    )

    assert (inputs / "preserved.json").read_bytes() == b"preserved"
    assert not destination.exists()
    if case != "valid":
        assert result.returncode != 0
        assert not calls.exists()
        return
    assert result.returncode == 0, result.stdout + result.stderr
    arguments = calls.read_text().splitlines()
    assert f"{results_root}:{results_root}:ro" in arguments
    assert f"{manifest}:/app/expected-artifacts.json:ro" in arguments
    for name in ("src", "scripts", "configs", "requirements"):
        assert f"{project / name}:/app/{name}:ro" in arguments
    assert arguments[arguments.index(str(image)) + 1:] == [
        "python", "scripts/aggregate_forecasting_results.py",
        "--results-dir", str(inputs),
        "--results-root-provenance", str(inputs),
        "--expected-artifacts", "/app/expected-artifacts.json",
        "--report-bundle", "/app/report-output/report-v2.tar", "--pareto",
    ]
