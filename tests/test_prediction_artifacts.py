from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest

import offshore_dl.evaluation.prediction_artifacts as contract


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
LEGACY_ENSEMBLE = REPOSITORY_ROOT / "scripts" / "ensemble_3w.py"
EXPECTED_MEMBERS = ["random_forest", "convtimenet", "fkmad", "mambasl"]
EXPECTED_PATHS = [f"3w/predictions/{member}.json" for member in EXPECTED_MEMBERS]
ArtifactCase = Literal[
    "boolean_count", "boolean_index", "duplicate", "inf", "legacy",
    "malformed_score", "mapping", "missing_oof", "nan", "overlap",
    "stale_alignment", "stale_count", "stale_coverage",
    "stale_dataset_fingerprint", "stale_split_fingerprint", "unsorted",
    "wrong_kind", "wrong_version", "wrong_width",
]
MemberCase = Literal["altered_target", "class_mapping", "split_mismatch", "valid"]


def _parent_manifest_path(result_root: Path) -> Path:
    dataset_split = contract.DatasetSplitContract(
        dataset_name="3w",
        dataset_version="todo3-v1",
        sample_identity="window-source",
        split_name="heldout",
        split_strategy="stratified_group",
        split_seed=42,
    )
    payload = {
        "manifest_schema_version": 1,
        "prediction_artifact_schema_version": 1,
        "dataset_contract": dataset_split.dataset_payload(),
        "split_contract": dataset_split.split_payload(),
        "dataset_fingerprint": contract.compute_dataset_fingerprint(dataset_split),
        "split_fingerprint": contract.compute_split_fingerprint(dataset_split),
        "class_labels": list(range(10)),
        "label_to_probability_column": [
            {"label": label, "column": label} for label in range(10)
        ],
        "members": [
            {
                "name": member,
                "artifact_path": path,
                "expected_artifact_kind": "prediction_model_result",
                "expected_schema_version": 1,
            }
            for member, path in zip(EXPECTED_MEMBERS, EXPECTED_PATHS, strict=True)
        ],
    }
    path = result_root / "todo3-v1-manifest.json"
    _ = path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    return path


def _manifest(result_root: Path) -> contract.EnsembleManifest:
    return contract.load_ensemble_manifest(
        _parent_manifest_path(result_root),
        result_root=result_root,
    )


def _rows(
    indices: tuple[int, ...],
    targets: tuple[int, ...],
    class_labels: tuple[int, ...],
) -> contract.PredictionRows:
    probabilities = tuple(
        tuple(1.0 if label == target else 0.0 for label in class_labels)
        for target in targets
    )
    return contract.PredictionRows(
        indices=indices,
        targets=targets,
        probabilities=probabilities,
    )


def _artifact(
    manifest: contract.EnsembleManifest,
    variant: MemberCase,
) -> contract.PredictionArtifact:
    dataset_split = manifest.dataset_split_contract
    columns = manifest.label_to_probability_column
    oof_targets = (0, 1, 2, 3)
    match variant:
        case "altered_target":
            oof_targets = (9, 1, 2, 3)
        case "class_mapping":
            columns = ((0, 1), (1, 0), *columns[2:])
        case "split_mismatch":
            dataset_split = replace(dataset_split, split_seed=43)
        case "valid":
            pass
    return contract.build_prediction_artifact(
        contract.PredictionArtifactInput(
            dataset_split_contract=dataset_split,
            class_labels=manifest.class_labels,
            label_to_probability_column=columns,
            train_pool_indices=(101, 102, 103, 104),
            oof=_rows((101, 102, 103, 104), oof_targets, manifest.class_labels),
            test=_rows((201, 202), (4, 5), manifest.class_labels),
        )
    )


def _write_valid_members(manifest: contract.EnsembleManifest) -> None:
    artifact = _artifact(manifest, "valid")
    for member in manifest.members:
        contract.write_prediction_artifact(member.resolved_path, artifact)


def _block(
    payload: contract.JsonObject,
    name: Literal["oof", "test"],
) -> contract.JsonObject:
    value = payload[name]
    assert isinstance(value, dict)
    return value


def _mutate_payload(payload: contract.JsonObject, case: ArtifactCase) -> None:
    oof = _block(payload, "oof")
    test = _block(payload, "test")
    match case:
        case "boolean_count":
            oof["observed_count"] = True
        case "boolean_index":
            oof["indices"] = [True, 102, 103, 104]
        case "duplicate":
            oof["indices"] = [101, 101, 103, 104]
        case "inf" | "malformed_score" | "nan":
            probabilities = oof["probabilities"]
            assert isinstance(probabilities, list)
            row = probabilities[0]
            assert isinstance(row, list)
            row[0] = {"inf": float("inf"), "malformed_score": "bad", "nan": float("nan")}[case]
        case "legacy":
            payload.clear()
            payload.update({"test_targets": [4, 5], "test_probabilities": [[1.0], [1.0]]})
        case "mapping":
            payload["label_to_probability_column"] = [
                {"label": label, "column": 0} for label in range(10)
            ]
        case "missing_oof":
            for key in ("indices", "targets", "probabilities"):
                values = oof[key]
                assert isinstance(values, list)
                _ = values.pop()
        case "overlap":
            test["indices"] = [104, 202]
        case "stale_alignment":
            oof["alignment_fingerprint"] = "0" * 64
        case "stale_count":
            oof["planned_count"] = 99
        case "stale_coverage":
            oof["coverage"] = 0.25
        case "stale_dataset_fingerprint":
            payload["dataset_fingerprint"] = "0" * 64
        case "stale_split_fingerprint":
            payload["split_fingerprint"] = "0" * 64
        case "unsorted":
            oof["indices"] = [102, 101, 103, 104]
        case "wrong_kind":
            payload["artifact_kind"] = "ensemble_result"
        case "wrong_version":
            payload["prediction_artifact_schema_version"] = 2
        case "wrong_width":
            probabilities = oof["probabilities"]
            assert isinstance(probabilities, list)
            row = probabilities[0]
            assert isinstance(row, list)
            _ = row.pop()


def _assert_member_validation_aborts(
    manifest: contract.EnsembleManifest,
    output_marker: Path,
) -> None:
    with pytest.raises(contract.PredictionContractError):
        validated = contract.validate_manifest_members(manifest)
        _ = output_marker.write_text(str(validated), encoding="utf-8")
    assert not output_marker.exists()


def test_implicit_output_is_superseded_by_explicit_cli(tmp_path: Path) -> None:
    # Given: unversioned model outputs at the obsolete implicit result paths.
    legacy_payload = {
        "test_predictions": [0, 1, 0, 1],
        "test_targets": [0, 1, 0, 1],
    }
    for member in EXPECTED_MEMBERS:
        artifact_path = tmp_path / "results" / member / "3w.json"
        artifact_path.parent.mkdir(parents=True)
        _ = artifact_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    # When: the exact route is invoked without its four explicit authorities.
    completed = subprocess.run(
        [sys.executable, str(LEGACY_ENSEMBLE)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    # Then: implicit artifacts cannot enter the claim route or create output.
    output_path = tmp_path / "results" / "ensemble" / "3w_ensemble.json"
    assert completed.returncode != 0
    assert "--manifest" in completed.stderr
    assert "--result-root" in completed.stderr
    assert "--witness" in completed.stderr
    assert "--output" in completed.stderr
    assert not output_path.exists()


def test_prediction_artifact_round_trip_uses_strict_json(tmp_path: Path) -> None:
    # Given: a producer-shaped typed artifact under an explicit result root.
    artifact = _artifact(_manifest(tmp_path), "valid")
    artifact_path = tmp_path / "round-trip.json"

    # When: the strict writer persists it and the untrusted loader reloads it.
    contract.write_prediction_artifact(artifact_path, artifact)
    reloaded = contract.load_prediction_artifact(artifact_path)

    # Then: the typed value is identical and remains standards-compliant JSON.
    assert reloaded == artifact
    _ = json.dumps(
        json.loads(artifact_path.read_text(encoding="utf-8")),
        allow_nan=False,
    )


def test_manifest_validates_exact_alignment_for_four_members(tmp_path: Path) -> None:
    # Given: exactly four artifacts at the checked-in manifest-relative paths.
    manifest = _manifest(tmp_path)
    _write_valid_members(manifest)

    # When: the strict multi-member validator reloads every listed artifact.
    validated = contract.validate_manifest_members(manifest)

    # Then: membership, paths, identities, targets, and alignments remain exact.
    assert [member.name for member in manifest.members] == EXPECTED_MEMBERS
    assert [member.artifact_path.as_posix() for member in manifest.members] == EXPECTED_PATHS
    assert [name for name, _artifact_value in validated] == EXPECTED_MEMBERS
    reference = validated[0][1]
    assert all(item.oof == reference.oof and item.test == reference.test for _, item in validated)


def test_fingerprints_are_deterministic_and_target_sensitive(tmp_path: Path) -> None:
    # Given: independently constructed equal contracts and prediction bundles.
    manifest = _manifest(tmp_path)
    first = _artifact(manifest, "valid")
    second = _artifact(manifest, "valid")
    altered = _artifact(manifest, "altered_target")

    # When: dataset, split, and alignment fingerprints are recomputed.
    fingerprints = (
        contract.compute_dataset_fingerprint(manifest.dataset_split_contract),
        contract.compute_split_fingerprint(manifest.dataset_split_contract),
        contract.compute_alignment_fingerprint(first, "oof"),
    )

    # Then: equal inputs are stable and a target mutation changes alignment only.
    assert fingerprints == (
        second.dataset_fingerprint,
        second.split_fingerprint,
        contract.compute_alignment_fingerprint(second, "oof"),
    )
    assert fingerprints[2] != contract.compute_alignment_fingerprint(altered, "oof")


@pytest.mark.parametrize(
    "case",
    [
        "boolean_count", "boolean_index", "duplicate", "inf", "legacy",
        "malformed_score", "mapping", "missing_oof", "nan", "overlap",
        "stale_alignment", "stale_count", "stale_coverage",
        "stale_dataset_fingerprint", "stale_split_fingerprint", "unsorted",
        "wrong_kind", "wrong_version", "wrong_width",
    ],
)
def test_untrusted_artifact_rejects_malformed_or_stale_payload(
    tmp_path: Path,
    case: ArtifactCase,
) -> None:
    # Given: a self-contained payload mutated after valid typed construction.
    payload = _artifact(_manifest(tmp_path), "valid").to_payload()
    _mutate_payload(payload, case)
    artifact_path = tmp_path / f"{case}.json"
    _ = artifact_path.write_text(json.dumps(payload), encoding="utf-8")
    output_marker = tmp_path / f"{case}.output"

    # When: the strict untrusted loader validates before caller output.
    with pytest.raises(contract.PredictionContractError):
        loaded = contract.load_prediction_artifact(artifact_path)
        _ = output_marker.write_text(str(loaded), encoding="utf-8")

    # Then: malformed, legacy, and stale self-reports never produce output.
    assert not output_marker.exists()


@pytest.mark.parametrize("variant", ["altered_target", "class_mapping", "split_mismatch"])
def test_manifest_rejects_cross_member_contract_drift(
    tmp_path: Path,
    variant: MemberCase,
) -> None:
    # Given: four listed members with one independently valid but drifting artifact.
    manifest = _manifest(tmp_path)
    _write_valid_members(manifest)
    contract.write_prediction_artifact(manifest.members[2].resolved_path, _artifact(manifest, variant))

    # When: exact multi-member validation runs before caller output.
    _assert_member_validation_aborts(manifest, tmp_path / f"{variant}.output")

    # Then: the helper's absent marker is the binary fail-closed observable.


def test_manifest_rejects_missing_member_before_output(tmp_path: Path) -> None:
    # Given: a manifest root missing one of its exact listed members.
    manifest = _manifest(tmp_path)
    _write_valid_members(manifest)
    manifest.members[-1].resolved_path.unlink()

    # When: the complete-member gate runs before caller output.
    _assert_member_validation_aborts(manifest, tmp_path / "missing-member.output")

    # Then: the helper's absent marker is the binary fail-closed observable.


@pytest.mark.parametrize("invalid_path", ["../escape.json", "/tmp/escape.json", "C:\\escape.json", "3w/predictions/renamed.json"])
def test_manifest_rejects_unapproved_artifact_paths(
    tmp_path: Path,
    invalid_path: str,
) -> None:
    # Given: an otherwise checked-in manifest with one unapproved artifact path.
    manifest_text = _parent_manifest_path(tmp_path).read_text(encoding="utf-8").replace(
        EXPECTED_PATHS[0],
        invalid_path,
    )
    unsafe_manifest = tmp_path / "unsafe.yaml"
    _ = unsafe_manifest.write_text(manifest_text, encoding="utf-8")
    output_marker = tmp_path / "unsafe.output"

    # When: the manifest boundary parses exact paths before member reads or output.
    with pytest.raises(contract.PredictionContractError):
        loaded = contract.load_ensemble_manifest(unsafe_manifest, result_root=tmp_path)
        _ = output_marker.write_text(str(loaded), encoding="utf-8")

    # Then: traversal, absolute, and unapproved paths cannot create output.
    assert not output_marker.exists()
