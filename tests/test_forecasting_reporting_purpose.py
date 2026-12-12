"""Reporting purpose checks use the exact bytes and both provenance authorities."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from offshore_dl.analysis import forecasting_audit as audit
from offshore_dl.data.forecasting_artifact_consumer import (
    load_forecasting_artifact_for_consumer,
)
from offshore_dl.utils.config import load_merged_config
from scripts import aggregate_forecasting_results as aggregate
from tests.test_aggregate_forecasting_results import _write_result

CASES = (
    "smoke_purpose", "nested_smoke_marker", "false_claim", "payload_campaign",
    "nested_campaign", "path_campaign", "scoped_campaign", "smoke_path",
    "outside_legacy_root", "unknown_legacy_field", "invalid_campaign_type",
)

ROOT_CASES = ("dotdot", "smoke_symlink", "benign_alias", "resolved_smoke")


def _root_provenance_inputs(root: Path, case: str) -> tuple[Path, Path, list[str]]:
    physical = root / ("task-f-smoke" if case == "resolved_smoke" else "clean")
    physical.mkdir()
    if case == "dotdot":
        (root / "task-f-smoke").mkdir()
        literal = root / "task-f-smoke" / ".." / "clean"
    else:
        literal = root / ("task-f-smoke" if case == "smoke_symlink" else "alias")
        literal.symlink_to(physical, target_is_directory=True)
    names = [
        f"campaign-a/A0_current_baseline/all_period/{model}/ganymede_h7_multi_well.json"
        for model in ("lstm", "tcn")
    ]
    for name, mae in zip(names, (1.0, 2.0), strict=True):
        _write_result(physical / "results/post_fix" / name, mae=mae)
    return literal, physical, names


@pytest.mark.parametrize("case", ROOT_CASES)
@pytest.mark.parametrize("declared", (True, False))
def test_collector_preserves_root_provenance(
    tmp_path: Path, case: str, declared: bool,
) -> None:
    literal, physical, names = _root_provenance_inputs(tmp_path, case)
    results = literal / "results/post_fix"
    before = {name: (results / name).read_bytes() for name in names}
    rows, inventory = aggregate.collect_evidence(
        results, expected_paths=names if declared else None,
    )
    accepted = case == "benign_alias"
    assert len(rows) == (2 if accepted else 0)
    assert inventory["inventory_status"].tolist() == ["loaded" if accepted else "invalid"] * 2
    assert inventory["ranking_eligible"].tolist() == [accepted] * 2
    assert dict(zip(inventory["relative_path"], inventory["source_sha256"], strict=True)) == {
        name: hashlib.sha256(source).hexdigest() for name, source in before.items()
    }
    if accepted:
        assert aggregate.borda_rankings(rows)["cross_dataset"]["mae"] == {"lstm": 1.0, "tcn": 2.0}
    else:
        assert inventory["reason"].str.startswith("ArtifactPurposeError:").all()
    assert {name: (physical / "results/post_fix" / name).read_bytes() for name in names} == before


def test_collector_root_alias_keeps_resolved_artifact_containment(tmp_path: Path) -> None:
    literal, physical, names = _root_provenance_inputs(tmp_path, "benign_alias")
    path = physical / "results/post_fix" / names[0]
    outside = tmp_path / path.name
    path.rename(outside)
    path.symlink_to(outside)
    before = outside.read_bytes()
    rows, inventory = aggregate.collect_evidence(literal / "results/post_fix", expected_paths=names)
    assert rows["model"].tolist() == ["tcn"]
    entry = inventory.iloc[0]
    assert entry["inventory_status"] == "invalid"
    assert entry["source_sha256"] is None
    assert not entry["ranking_eligible"]
    assert entry["reason"]
    assert outside.read_bytes() == before


def _rejected_artifact(root: Path, case: str) -> tuple[Path, Path]:
    results = root / "results" / "post_fix"
    relative = Path("lstm/ganymede_h7_multi_well.json")
    changes: dict[str, object] = {}
    if case == "smoke_purpose":
        changes["artifact_purpose"] = "functional_smoke_test_only"
    elif case == "nested_smoke_marker":
        changes.update(artifact_purpose="benchmark_evaluation", runtime={"rows_consumed": 1})
    elif case == "false_claim":
        changes.update(artifact_purpose="benchmark_evaluation", claim_grade=False)
    elif case == "payload_campaign":
        changes["campaign_id"] = "rrv1-smoke_forecasting"
    elif case == "nested_campaign":
        changes.update(artifact_purpose="benchmark_evaluation", campaign_id="ordinary",
                       campaign={"campaign_id": "rrv1-smoke_forecasting"})
    elif case == "path_campaign":
        relative = Path("rrv1-smoke_forecasting/A0_current_baseline/all_period") / relative
        changes["campaign_id"] = "ordinary"
    elif case == "scoped_campaign":
        results /= "rrv1-smoke_forecasting"
        relative = Path("A0_current_baseline/all_period") / relative
        changes["campaign_id"] = "ordinary"
    elif case == "smoke_path":
        results /= "task-f-smoke"
        changes["artifact_purpose"] = "benchmark_evaluation"
    elif case == "outside_legacy_root":
        results = root / "unapproved"
    elif case == "unknown_legacy_field":
        changes["future_field"] = "not a closed legacy schema"
    elif case == "invalid_campaign_type":
        changes.update(artifact_purpose="benchmark_evaluation", campaign_id=123)
    else:
        raise AssertionError(case)
    path = results / relative
    _write_result(path, mae=0.01, campaign=changes)
    if case == "nested_campaign":
        payload = json.loads(path.read_bytes())
        payload["campaign"].update({
            key: payload[key]
            for key in ("well_mode", "selected_wells", "selection_fingerprint")
        })
        path.write_text(json.dumps(payload))
    return results, path


@pytest.mark.parametrize("case", CASES)
def test_purpose_rejection_is_hashed_inventory_not_ranking(tmp_path: Path, case: str) -> None:
    results, path = _rejected_artifact(tmp_path, case)
    before = path.read_bytes()
    rows, inventory = aggregate.collect_evidence(
        results, expected_paths=[path.relative_to(results).as_posix()],
    )

    assert rows.empty
    assert len(inventory) == 1
    entry = inventory.iloc[0]
    assert entry["inventory_status"] == "invalid"
    assert entry["source_sha256"] == hashlib.sha256(before).hexdigest()
    assert not entry["ranking_eligible"]
    assert entry["reason"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("case", CASES)
def test_audit_retains_rejected_sources_without_ranking(tmp_path: Path, case: str) -> None:
    results, path = _rejected_artifact(tmp_path, case)
    before = path.read_bytes()
    rows = audit.collect_result_rows(results)

    assert len(rows) == 1
    assert rows.iloc[0]["source_sha256"] == hashlib.sha256(before).hexdigest()
    assert rows.iloc[0]["purpose_validation_status"] == "invalid"
    assert rows.iloc[0]["purpose_rejection_reason"]
    assert audit.compute_weighted_mase_summary(rows, metric_col="mase").empty
    assert audit.scenario_level_mase(rows, metric_col="mase").empty
    assert aggregate.borda_rankings(rows)["cross_dataset"]["mae"] == {}
    assert path.read_bytes() == before


def test_explicit_benchmark_purpose_can_be_outside_legacy_roots(tmp_path: Path) -> None:
    results = tmp_path / "unapproved"
    path = results / "lstm/ganymede_h7_multi_well.json"
    _write_result(path, mae=1.0, campaign={"artifact_purpose": "benchmark_evaluation"})
    rows, inventory = aggregate.collect_evidence(results)
    assert len(rows) == 1
    assert inventory.iloc[0]["ranking_eligible"]
    assert len(audit.eligible_result_rows(audit.collect_result_rows(results))) == 1


def test_source_bytes_api_and_guard_use_one_immutable_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = tmp_path / "results" / "post_fix"
    path = results / "lstm/ganymede_h7_multi_well.json"
    _write_result(path, mae=1.0)
    cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
    source = path.read_bytes()
    assert load_forecasting_artifact_for_consumer(cfg, path) == (
        load_forecasting_artifact_for_consumer(cfg, path, source_bytes=source)
    )
    real_read_bytes = Path.read_bytes
    reads: list[Path] = []

    def replace_after_read(candidate: Path) -> bytes:
        content = real_read_bytes(candidate)
        if candidate == path:
            reads.append(candidate)
            replacement = json.loads(content)
            replacement["artifact_purpose"] = "functional_smoke_test_only"
            candidate.write_text(json.dumps(replacement))
        return content

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    rows, inventory = aggregate.collect_evidence(results)
    assert reads == [path]
    assert len(rows) == 1
    assert inventory.iloc[0]["source_sha256"] == hashlib.sha256(source).hexdigest()
    assert inventory.iloc[0]["ranking_eligible"]
    rows, inventory = aggregate.collect_evidence(results)
    assert rows.empty
    assert not inventory.iloc[0]["ranking_eligible"]


def test_bundle_excludes_smoke_and_keeps_unreported_legacy_validity(tmp_path: Path) -> None:
    results = tmp_path / "results" / "pre_fix"
    for model, mae in (("lstm", 1.0), ("tcn", 2.0), ("smoke", 0.01)):
        _write_result(
            results / model / "ganymede_h7_multi_well.json", mae=mae,
            campaign={"artifact_purpose": "functional_smoke_test_only"} if model == "smoke" else None,
        )
    before = {path: path.read_bytes() for path in results.rglob("*.json")}
    manifest = tmp_path / "expected.json"
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "artifact_paths": [path.relative_to(results).as_posix() for path in sorted(before)],
    }))
    destination = tmp_path / "report.tar"
    aggregate.main([
        "--results-dir", str(results), "--expected-artifacts", str(manifest),
        "--report-bundle", str(destination),
    ])
    with tarfile.open(destination) as archive:
        members = {}
        for member in archive.getmembers():
            stream = archive.extractfile(member)
            assert stream is not None
            members[member.name] = stream.read()
    rows = pd.read_csv(io.BytesIO(members["forecasting_summary.csv"]))
    assert set(rows["model"]) == {"lstm", "tcn"}
    assert set(rows["validation_status"]) == {"unreported"}
    claim_grade = rows["claim_grade"]
    assert isinstance(claim_grade, pd.Series)
    assert claim_grade.isna().all()
    inventory = pd.read_csv(io.BytesIO(members["artifact_inventory.csv"]))
    assert inventory["inventory_status"].value_counts().to_dict() == {"loaded": 2, "invalid": 1}
    rankings = [json.loads(value) for name, value in members.items() if name.endswith("/forecasting_borda.json")]
    assert len(rankings) == 1
    assert rankings[0]["cross_dataset"]["mae"] == {"lstm": 1.0, "tcn": 2.0}
    metadata = json.loads(members["report_metadata.json"])
    guard = "src/offshore_dl/evaluation/artifact_purpose_guard.py"
    root = Path(aggregate.__file__).resolve().parents[1]
    assert metadata["code_and_config_sha256"][guard] == hashlib.sha256((root / guard).read_bytes()).hexdigest()
    assert {path: path.read_bytes() for path in before} == before
