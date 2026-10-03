"""The report CLI publishes complete evidence outside preserved input roots."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from scripts import aggregate_forecasting_results as aggregate
from tests.test_aggregate_forecasting_results import _write_result
from tests.test_forecasting_reporting_purpose import ROOT_CASES, _root_provenance_inputs


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*") if path.is_file()
    }


@pytest.mark.parametrize("case", ROOT_CASES)
@pytest.mark.parametrize("handoff", ("direct", "canonical_mount", "benign_extra"))
def test_real_cli_preserves_root_provenance(tmp_path: Path, case: str, handoff: str) -> None:
    literal, physical, names = _root_provenance_inputs(tmp_path, case)
    results = literal / "results/post_fix"
    before = _snapshot(physical)
    manifest = tmp_path / "expected.json"
    manifest.write_text(json.dumps({"schema_version": 1, "artifact_paths": names}))
    output = tmp_path / "report.tar"
    actual_root = results.resolve() if handoff == "canonical_mount" else results
    arguments = ["--results-dir", str(actual_root)]
    provenance = None
    if handoff != "direct":
        provenance = results if handoff == "canonical_mount" else tmp_path / "benign/results/post_fix"
        arguments.extend(["--results-root-provenance", str(provenance)])
    result = subprocess.run(
        [sys.executable, str(Path(aggregate.__file__).resolve()), *arguments,
         "--expected-artifacts", str(manifest), "--report-bundle", str(output)],
        cwd=Path(aggregate.__file__).resolve().parents[1],
        capture_output=True, text=True, check=False, timeout=30,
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
    assert inventory["source_sha256"].tolist() == [
        hashlib.sha256(before[f"results/post_fix/{name}"]).hexdigest() for name in names
    ]
    if not accepted:
        assert inventory["reason"].str.startswith("ArtifactPurposeError:").all()
    rankings = [json.loads(value) for name, value in members.items() if name.endswith("/forecasting_borda.json")]
    assert len(rankings) == (1 if accepted else 0)
    if accepted:
        assert rankings[0]["cross_dataset"]["mae"] == {"lstm": 1.0, "tcn": 2.0}
    metadata = json.loads(members["report_metadata.json"])
    assert metadata["input_root"] == str(results.resolve())
    assert metadata["literal_input_root"] == str(actual_root)
    assert metadata["results_root_provenance"] == (None if provenance is None else str(provenance))
    assert _snapshot(physical) == before


def _inputs(root: Path) -> tuple[Path, Path]:
    results = root / "results" / "post_fix"
    names = [
        f"campaign-a/{profile}/all_period/lstm/ganymede_h7_multi_well.json"
        for profile in ("A0_current_baseline", "A1_missing_robust")
    ]
    for name, mae in zip(names, (1.0, 2.0), strict=True):
        _write_result(results / name, mae=mae)
    bad = "campaign-a/A0_current_baseline/all_period/tcn/ganymede_h7_multi_well.json"
    (results / bad).parent.mkdir()
    (results / bad).write_bytes(b"{invalid")
    names.extend([bad, "campaign-a/A0_current_baseline/all_period/tcn/ganymede_h14_multi_well.json"])
    manifest = root / "expected.json"
    manifest.write_text(json.dumps({"schema_version": 1, "artifact_paths": names}))
    return results, manifest


def test_cli_requires_explicit_report_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = tmp_path / "inputs"
    _write_result(results / "lstm/ganymede_h7_multi_well.json", mae=1.0)
    root = Path(aggregate.__file__).resolve().parents[1]
    (tmp_path / "configs").symlink_to(root / "configs", target_is_directory=True)
    before = _snapshot(results)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as raised:
        aggregate.main(["--results-dir", str(results)])

    assert raised.value.code == 2
    assert _snapshot(results) == before
    assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize("mode", ("full", "long_only", "pareto"))
def test_cli_publishes_mixed_cohorts_and_complete_inventory(tmp_path: Path, mode: str) -> None:
    results, manifest = _inputs(tmp_path)
    before = _snapshot(results)
    output = tmp_path / "report-v1.tar"

    arguments = [
        "--results-dir", str(results), "--expected-artifacts", str(manifest),
        "--report-bundle", str(output),
    ]
    if mode != "full":
        arguments.append("--long-only" if mode == "long_only" else "--pareto")
    aggregate.main(arguments)

    assert _snapshot(results) == before
    with tarfile.open(output) as archive:
        payloads = {
            member.name: stream.read()
            for member in archive.getmembers()
            if member.isfile() and (stream := archive.extractfile(member)) is not None
        }
    rows = pd.read_csv(io.BytesIO(payloads["forecasting_summary.csv"]))
    inventory = pd.read_csv(io.BytesIO(payloads["artifact_inventory.csv"]))
    metadata = json.loads(payloads["report_metadata.json"])
    assert len(rows) == 2
    assert set(rows["preprocessing_profile"]) == {"A0_current_baseline", "A1_missing_robust"}
    assert inventory["inventory_status"].value_counts().to_dict() == {
        "loaded": 2, "invalid": 1, "missing": 1,
    }
    assert metadata["expected_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert metadata["complete_membership"] is False
    assert metadata["cohort_count"] == 2
    assert len([name for name in payloads if name.endswith("/forecasting_borda.json")]) == (
        0 if mode == "long_only" else 2
    )
    assert ("forecasting_pareto_summary.csv" in payloads) == (mode == "pareto")
    if mode == "pareto":
        comparisons = pd.read_csv(io.BytesIO(payloads["forecasting_pareto_summary.csv"]))
        assert set(comparisons["status"]) == {"reject"}
        assert set(comparisons["campaign_id"]) == {"campaign-a"}


def test_cli_failure_does_not_publish_partial_or_replace_prior_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results, manifest = _inputs(tmp_path)
    before = _snapshot(results)
    prior = tmp_path / "report-v1.tar"
    prior.write_bytes(b"prior report bytes")
    output = tmp_path / "report-v2.tar"

    def interrupted_write(rows: pd.DataFrame, metric: str, path: Path) -> None:
        path.write_bytes(b"partial")
        raise OSError("injected report writer interruption")

    monkeypatch.setattr(aggregate, "write_wide", interrupted_write)
    with pytest.raises(OSError):
        aggregate.main([
            "--results-dir", str(results), "--expected-artifacts", str(manifest),
            "--report-bundle", str(output),
        ])

    assert not output.exists()
    assert prior.read_bytes() == b"prior report bytes"
    assert _snapshot(results) == before


def test_cli_rejects_output_under_input_alias(tmp_path: Path) -> None:
    results, manifest = _inputs(tmp_path)
    alias = tmp_path / "input-alias"
    alias.symlink_to(results, target_is_directory=True)
    before = _snapshot(results)

    with pytest.raises(ValueError):
        aggregate.main([
            "--results-dir", str(results), "--expected-artifacts", str(manifest),
            "--report-bundle", str(alias / "report-v1.tar"),
        ])

    assert _snapshot(results) == before
