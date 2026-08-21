"""Authoritative OCI-to-SIF provenance from the reviewed technical validator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from offshore_dl.campaigns.execution_provenance import (
    REQUIRED_LOCK_CHECKS,
    REQUIRED_VALIDATOR_FIELDS,
    ProvenanceBindingError,
    ProvenanceMissingFieldError,
    load_verified_provenance,
    resolve_tracked_file,
    sha256_file,
)

CONTAINER_DIGEST = f"sha256:{'1' * 64}"
REVIEWED_BOOT_IMAGE = (
    "projects/ml-images/global/images/common-cu129-ubuntu-2204-nvidia-580-v20260818"
)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _validator(sif_bare: str, **over: Any) -> dict[str, Any]:
    payload = {
        "gate": "gcp-sif-gpu-validation", "schema_version": 1,
        "verdict": "GCP_SIF_GPU_PASS", "errors": [], "is_slurm_evidence": False,
        "promotion_allowed": False, "top_level_index_digest": CONTAINER_DIGEST,
        "platform_manifest_digest": f"sha256:{'2' * 64}",
        "config_digest": f"sha256:{'3' * 64}",
        "sif_sha256_before": sif_bare, "sif_sha256_after": sif_bare,
        "sif_hash_stable": True, "runtime_name": "apptainer",
        "runtime_version": "apptainer version 1.5.3",
        "runtime_package_sha256": "d" * 64, "runtime_source_commit": "e" * 40,
        "runtime_source_tree": "f" * 40,
        "boot_disk_source_image": REVIEWED_BOOT_IMAGE,
        "acceptance_checks": [
            {"id": "in_image_verifier_lock_match", "passed": True},
            {"id": "source_bound_verifier_lock_match", "passed": True},
        ],
    }
    payload.update(over)
    return payload


@pytest.fixture()
def tree(tmp_path: Path) -> dict[str, Any]:
    sif = tmp_path / "train.sif"
    sif.write_bytes(b"synthetic sif bytes")
    repo = tmp_path / "repo"
    (repo / "scripts" / "ci").mkdir(parents=True)
    return {"sif": sif, "repo": repo, "rel": "scripts/ci/validator.json",
            "bare": hashlib.sha256(sif.read_bytes()).hexdigest()}


def _write(tree: dict[str, Any], **over: Any) -> tuple[str, str]:
    payload = _validator(tree["bare"], **over)
    path = tree["repo"] / tree["rel"]
    path.write_text(_canonical(payload), encoding="utf-8")
    return tree["rel"], sha256_file(path)


def _load(tree: dict[str, Any], rel: str, sha: str):
    return load_verified_provenance(
        repository_root=tree["repo"], technical_validator_path=rel,
        technical_validator_sha256=sha,
        observed_sif_sha256=f"sha256:{tree['bare']}")


def test_container_digest_is_derived_from_the_reviewed_index_digest(tree) -> None:
    provenance = _load(tree, *_write(tree))
    assert provenance.container_digest == CONTAINER_DIGEST
    assert provenance.sif_sha256 == f"sha256:{tree['bare']}"
    assert provenance.boot_image == REVIEWED_BOOT_IMAGE


def test_validator_file_hash_must_match_the_execution_contract(tree) -> None:
    rel, _ = _write(tree)
    with pytest.raises(ProvenanceBindingError, match="sha256 does not match"):
        _load(tree, rel, f"sha256:{'0' * 64}")


@pytest.mark.parametrize("field", sorted(REQUIRED_VALIDATOR_FIELDS))
def test_every_required_binding_must_be_present(tree, field: str) -> None:
    payload = _validator(tree["bare"])
    del payload[field]
    path = tree["repo"] / tree["rel"]
    path.write_text(_canonical(payload), encoding="utf-8")
    with pytest.raises(ProvenanceMissingFieldError, match=field):
        _load(tree, tree["rel"], sha256_file(path))


@pytest.mark.parametrize(("field", "value"), [
    ("gate", "some-other-gate"),
    ("schema_version", 2),
    ("verdict", "GCP_SIF_GPU_FAIL"),
    ("errors", ["boom"]),
    ("is_slurm_evidence", True),
    ("promotion_allowed", True),
    ("sif_hash_stable", False),
])
def test_validator_semantics_are_enforced(tree, field: str, value: Any) -> None:
    with pytest.raises(ProvenanceBindingError):
        _load(tree, *_write(tree, **{field: value}))


def test_observed_sif_must_match_the_validator(tree) -> None:
    rel, sha = _write(tree)
    with pytest.raises(ProvenanceBindingError, match="does not match the reviewed"):
        load_verified_provenance(
            repository_root=tree["repo"], technical_validator_path=rel,
            technical_validator_sha256=sha,
            observed_sif_sha256=f"sha256:{'9' * 64}")


def test_unstable_validator_sif_hash_fails(tree) -> None:
    with pytest.raises(ProvenanceBindingError, match="not stable"):
        _load(tree, *_write(tree, sif_sha256_after="a" * 64))


@pytest.mark.parametrize("check", REQUIRED_LOCK_CHECKS)
def test_missing_gpu_lock_binding_fails_closed(tree, check: str) -> None:
    remaining = [{"id": c, "passed": True} for c in REQUIRED_LOCK_CHECKS if c != check]
    with pytest.raises(ProvenanceMissingFieldError, match=check):
        _load(tree, *_write(tree, acceptance_checks=remaining))


@pytest.mark.parametrize("check", REQUIRED_LOCK_CHECKS)
def test_failed_gpu_lock_binding_fails_closed(tree, check: str) -> None:
    checks = [{"id": c, "passed": c != check} for c in REQUIRED_LOCK_CHECKS]
    with pytest.raises(ProvenanceBindingError, match="lock binding failed"):
        _load(tree, *_write(tree, acceptance_checks=checks))


def test_any_failing_acceptance_check_fails_closed(tree) -> None:
    checks = [{"id": c, "passed": True} for c in REQUIRED_LOCK_CHECKS]
    checks.append({"id": "nvidia_l4_visible", "passed": False})
    with pytest.raises(ProvenanceBindingError, match="failing acceptance checks"):
        _load(tree, *_write(tree, acceptance_checks=checks))


def test_non_json_validator_fails(tree) -> None:
    path = tree["repo"] / tree["rel"]
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ProvenanceBindingError, match="strict JSON"):
        _load(tree, tree["rel"], sha256_file(path))


@pytest.mark.parametrize("rel", ["/abs.json", "../x.json", "./x.json", "a/../x.json"])
def test_unsafe_validator_paths_are_refused(tree, rel: str) -> None:
    with pytest.raises(ProvenanceBindingError, match="repository relative"):
        resolve_tracked_file(repository_root=tree["repo"], relative_path=rel)


def test_symlink_escape_is_refused(tree, tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    link = tree["repo"] / "scripts" / "ci" / "escape.json"
    link.symlink_to(outside)
    with pytest.raises(ProvenanceBindingError, match="escapes repository_root"):
        resolve_tracked_file(
            repository_root=tree["repo"], relative_path="scripts/ci/escape.json")


def test_missing_validator_file_fails(tree) -> None:
    with pytest.raises(ProvenanceBindingError, match="missing"):
        resolve_tracked_file(
            repository_root=tree["repo"], relative_path="scripts/ci/absent.json")


def test_the_real_reviewed_validator_satisfies_the_binding_rules() -> None:
    """The merged GCP validator must still parse under these semantics."""
    root = Path(__file__).resolve().parents[1]
    rel = "reports/rrv1/gcp-sif-gpu-receipt-20260818T191513Z.json"
    payload = json.loads((root / rel).read_text(encoding="utf-8"))
    for field in REQUIRED_VALIDATOR_FIELDS:
        assert field in payload, field
    assert payload["verdict"] == "GCP_SIF_GPU_PASS"
    assert payload["errors"] == []
    assert payload["is_slurm_evidence"] is False
    assert payload["promotion_allowed"] is False
    ids = {c["id"] for c in payload["acceptance_checks"]}
    for check in REQUIRED_LOCK_CHECKS:
        assert check in ids, check
    assert payload["boot_disk_source_image"] == REVIEWED_BOOT_IMAGE


# ------------------------------------------------- strict parsing (Finding 3)


def _contract(**over: Any) -> dict[str, Any]:
    contract = {
        "container_runtime_package_sha256": f"sha256:{'d' * 64}",
        "container_runtime": "apptainer",
        "container_runtime_version": "1.5.3",
        "boot_image": REVIEWED_BOOT_IMAGE,
    }
    contract.update(over)
    return contract


def _load_with_contract(tree, contract, **over: Any):
    rel, sha = _write(tree, **over)
    return load_verified_provenance(
        repository_root=tree["repo"], technical_validator_path=rel,
        technical_validator_sha256=sha,
        observed_sif_sha256=f"sha256:{tree['bare']}",
        execution_contract=contract)


def test_matching_contract_cross_binding_passes(tree) -> None:
    provenance = _load_with_contract(tree, _contract())
    assert provenance.container_digest == CONTAINER_DIGEST


@pytest.mark.parametrize(("field", "value"), [
    ("container_runtime_package_sha256", f"sha256:{'0' * 64}"),
    ("container_runtime", "singularity"),
    ("container_runtime_version", "9.9.9"),
    ("boot_image", "projects/other/global/images/wrong"),
])
def test_contract_cross_binding_mismatch_fails(tree, field: str, value: Any) -> None:
    with pytest.raises(ProvenanceBindingError, match="does not match"):
        _load_with_contract(tree, _contract(**{field: value}))


@pytest.mark.parametrize("value", ["false", "true", 1, 0, None, []])
def test_acceptance_passed_must_be_a_real_boolean(tree, value: Any) -> None:
    checks = [{"id": c, "passed": True} for c in REQUIRED_LOCK_CHECKS]
    checks[0]["passed"] = value
    with pytest.raises(ProvenanceBindingError, match="must be a boolean"):
        _load(tree, *_write(tree, acceptance_checks=checks))


def test_duplicate_acceptance_check_id_fails(tree) -> None:
    checks = [{"id": c, "passed": True} for c in REQUIRED_LOCK_CHECKS]
    checks.append({"id": REQUIRED_LOCK_CHECKS[0], "passed": True})
    with pytest.raises(ProvenanceBindingError, match="duplicate acceptance check id"):
        _load(tree, *_write(tree, acceptance_checks=checks))


@pytest.mark.parametrize("row", [["not", "an", "object"], "string", 7, None])
def test_acceptance_row_must_be_an_object(tree, row: Any) -> None:
    checks = [{"id": c, "passed": True} for c in REQUIRED_LOCK_CHECKS] + [row]
    with pytest.raises(ProvenanceBindingError, match="must be an object"):
        _load(tree, *_write(tree, acceptance_checks=checks))


@pytest.mark.parametrize("identifier", ["", None, 7])
def test_acceptance_id_must_be_a_non_empty_string(tree, identifier: Any) -> None:
    checks = [{"id": c, "passed": True} for c in REQUIRED_LOCK_CHECKS]
    checks.append({"id": identifier, "passed": True})
    with pytest.raises(ProvenanceBindingError, match="non-empty string"):
        _load(tree, *_write(tree, acceptance_checks=checks))


def test_strict_json_rejects_duplicate_keys(tree) -> None:
    path = tree["repo"] / tree["rel"]
    path.write_text('{"gate": "a", "gate": "b"}', encoding="utf-8")
    with pytest.raises(ProvenanceBindingError, match="duplicate JSON key"):
        _load(tree, tree["rel"], sha256_file(path))


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonfinite_constants(tree, literal: str) -> None:
    path = tree["repo"] / tree["rel"]
    path.write_text('{"gate": ' + literal + "}", encoding="utf-8")
    with pytest.raises(ProvenanceBindingError, match="non-finite JSON constant"):
        _load(tree, tree["rel"], sha256_file(path))


@pytest.mark.parametrize("body", ["[1,2,3]", '"a string"', "42", "null"])
def test_strict_json_rejects_non_object_roots(tree, body: str) -> None:
    path = tree["repo"] / tree["rel"]
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ProvenanceBindingError, match="must be a JSON object"):
        _load(tree, tree["rel"], sha256_file(path))


def test_strict_json_rejects_malformed_utf8(tree) -> None:
    path = tree["repo"] / tree["rel"]
    path.write_bytes(b'{"gate": "\xff\xfe"}')
    with pytest.raises(ProvenanceBindingError, match="strict UTF-8"):
        _load(tree, tree["rel"], sha256_file(path))
