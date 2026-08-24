"""Execution receipt schema v3 tests. All probes injected; no real runtime."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from offshore_dl.campaigns.execution_identity import (
    EXECUTION_IDENTITY_FIELDS,
    MEASUREMENT_SOURCES,
    CommandResult,
    execution_identity_sha256,
)
from offshore_dl.campaigns.execution_provenance import ProvenanceError
from offshore_dl.campaigns.receipt_v3 import (
    ENVIRONMENT_FIELDS,
    RECEIPT_KEYS_V3,
    RECEIPT_SCHEMA_VERSION_V2,
    RECEIPT_SCHEMA_VERSION_V3,
    SCHEMA_V3_EXECUTION_CORE_VERSION,
    SIGNED_IDENTITY_FIELDS,
    SUPPORTED_RECEIPT_SCHEMA_VERSIONS,
    V3_EXTRA_KEYS,
    EnvironmentDriftError,
    IdentityDriftError,
    ReceiptV3Error,
    apply_finish_identity,
    build_v3_identity_sections,
    compare_environment_contract,
    environment_contract_sha256,
    measure_environment_contract,
    promotion_acceptable,
    raw_token_absent,
    validate_v3_sections,
)

SYNTHETIC_TOKEN = "synthetic.not.a.real.credential"
AUDIENCE = "rrv1-campaign-execution:c:a:sha256:" + "a" * 64


class FakeRunner:
    def __init__(self, result: CommandResult) -> None:
        self.result = result
        self.calls: list[list[str]] = []

    def run(self, argv) -> CommandResult:
        self.calls.append(list(argv))
        return self.result


def _identity(**over: Any) -> dict[str, Any]:
    base = {
        "project_id": "synthetic-project",
        "zone": "synthetic-zone-a",
        "instance_id": "1234567890123456789",
        "instance_name": "synthetic-instance",
        "machine_type": "g2-standard-8",
        "boot_image": "projects/p/global/images/synthetic-boot-image",
        "accelerator_type": "nvidia-l4",
        "accelerator_count": 1,
        "compute_capability": "8.9",
        "driver_version": "580.173.02",
        "container_runtime": "apptainer",
        "container_runtime_version": "1.5.3",
        "container_runtime_binary_path": "/opt/synthetic/bin/apptainer",
        "container_runtime_binary_sha256": f"sha256:{'c' * 64}",
        "technical_validator_sha256": f"sha256:{'e' * 64}",
    }
    base.update(over)
    return base


def _environment(**over: Any) -> dict[str, Any]:
    env = {
        "container_digest": f"sha256:{'1' * 64}",
        "sif_sha256": f"sha256:{'2' * 64}",
        "pip_freeze_sha256": f"sha256:{'3' * 64}",
    }
    env.update(over)
    return env


def _signed(**over: Any) -> dict[str, Any]:
    signed = {
        "identity_token_sha256": f"sha256:{'9' * 64}",
        "identity_token_audience": AUDIENCE,
        "identity_token_verified_issuer": "https://accounts.google.com",
        "identity_token_verified_claims": {
            "project_id": "synthetic-project",
            "zone": "synthetic-zone-a",
            "instance_id": "1234567890123456789",
            "instance_name": "synthetic-instance",
        },
        "identity_token_verification_utc": "2026-08-19T00:00:00Z",
        "identity_token_verification_status": "verified",
    }
    signed.update(over)
    return signed


def _sections(**over: Any) -> dict[str, Any]:
    contract = _identity()
    env = _environment()
    sections = build_v3_identity_sections(
        execution_contract=contract,
        observed_identity=_identity(),
        signed_identity=_signed(),
        expected_environment=env,
        observed_environment=dict(env),
    )
    sections.update(over)
    return sections


def _finish_signed(**over: Any) -> dict[str, Any]:
    return _signed(identity_token_sha256=f"sha256:{'8' * 64}", **over)


def _payload(**over: Any) -> dict[str, Any]:
    sections = _sections()
    payload = {
        **_environment(),
        "worktree_status_clean": True,
        "venue": "gcp",
        "slurm_job_id": None,
        "slurm_partition": None,
        "slurm_array_task_id": None,
        "environment_contract_sha256": environment_contract_sha256(_environment()),
        "finished_utc": None,
        "exit_code": None,
        **sections,
    }
    payload.update(over)
    return payload


# ------------------------------------------------------------------ schema


def test_supported_versions_are_two_and_three() -> None:
    assert SUPPORTED_RECEIPT_SCHEMA_VERSIONS == frozenset({2, 3})
    assert RECEIPT_SCHEMA_VERSION_V2 == 2
    assert RECEIPT_SCHEMA_VERSION_V3 == 3


def test_v3_extra_keys_are_exactly_the_declared_sections() -> None:
    assert len(V3_EXTRA_KEYS) == 15
    assert "signed_instance_identity_at_finish" in V3_EXTRA_KEYS
    assert "signed_instance_identity" in V3_EXTRA_KEYS
    assert "execution_identity_stable" in V3_EXTRA_KEYS


def test_schema_v3_receipt_contract_is_complete_and_closed() -> None:
    from offshore_dl.evaluation import m4_smoke_validation
    from scripts.ci import emit_receipt

    assert emit_receipt.REQUIRED_KEYS_V3 == RECEIPT_KEYS_V3
    assert m4_smoke_validation._EXECUTION_KEYS == RECEIPT_KEYS_V3
    assert {
        "campaign_id", "artifact_path", "selected_well", "python_version",
        "gpu_model", "dataset_fingerprints", "env_vars", "seed", "started_utc",
    } <= RECEIPT_KEYS_V3


def test_valid_v3_sections_validate() -> None:
    validate_v3_sections(_payload())


# ------------------------------------------------------------------- venue


@pytest.mark.parametrize("venue", ["local", "hpc", "aws", None, ""])
def test_v3_supports_gcp_only(venue: Any) -> None:
    with pytest.raises(ReceiptV3Error, match="venue gcp only"):
        validate_v3_sections(_payload(venue=venue))


@pytest.mark.parametrize(
    "field", ["slurm_job_id", "slurm_partition", "slurm_array_task_id"]
)
def test_gcp_rejects_slurm_identity(field: str) -> None:
    with pytest.raises(ReceiptV3Error, match="SLURM"):
        validate_v3_sections(_payload(**{field: "12345"}))


def test_venue_is_not_inferred_from_slurm_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SLURM variables must not select the venue for schema v3."""
    monkeypatch.setenv("SLURM_JOB_ID", "999999")
    monkeypatch.setenv("SLURM_PARTITION", "gpu")
    validate_v3_sections(_payload())


# ------------------------------------------------------------- environment


def test_expected_and_observed_environment_are_separate_fields() -> None:
    payload = _payload()
    assert payload["expected_environment_contract"] is not payload[
        "observed_environment_contract"
    ]
    assert set(payload["expected_environment_contract"]) == set(ENVIRONMENT_FIELDS)


@pytest.mark.parametrize("field", ENVIRONMENT_FIELDS)
def test_environment_mismatch_fails_before_execution(field: str) -> None:
    with pytest.raises(EnvironmentDriftError, match=field):
        build_v3_identity_sections(
            execution_contract=_identity(),
            observed_identity=_identity(),
            signed_identity=_signed(),
            expected_environment=_environment(),
            observed_environment=_environment(**{field: f"sha256:{'f' * 64}"}),
        )


def test_environment_contract_hash_must_match_observed() -> None:
    with pytest.raises(ReceiptV3Error, match="does not match the observed"):
        validate_v3_sections(_payload(environment_contract_sha256=f"sha256:{'0' * 64}"))


def test_compare_environment_reports_all_differences() -> None:
    assert compare_environment_contract(
        _environment(), _environment(sif_sha256="x", container_digest="y")
    ) == ["container_digest", "sif_sha256"]


# --------------------------------------------------------- SIF measurement


CONTAINER_DIGEST = f"sha256:{'1' * 64}"


def _validator_receipt(sif_sha_bare: str) -> dict[str, Any]:
    return {
        "gate": "gcp-sif-gpu-validation",
        "schema_version": 1,
        "verdict": "GCP_SIF_GPU_PASS",
        "errors": [],
        "is_slurm_evidence": False,
        "promotion_allowed": False,
        "top_level_index_digest": CONTAINER_DIGEST,
        "platform_manifest_digest": f"sha256:{'2' * 64}",
        "config_digest": f"sha256:{'3' * 64}",
        "sif_sha256_before": sif_sha_bare,
        "sif_sha256_after": sif_sha_bare,
        "sif_hash_stable": True,
        "runtime_name": "apptainer",
        "runtime_version": "apptainer version 1.5.3",
        "runtime_package_sha256": "d" * 64,
        "runtime_source_commit": "e" * 40,
        "runtime_source_tree": "f" * 40,
        "boot_disk_source_image": "projects/p/global/images/synthetic-boot-image",
        "acceptance_checks": [
            {"id": "in_image_verifier_lock_match", "passed": True},
            {"id": "source_bound_verifier_lock_match", "passed": True},
        ],
    }


def _write_validator(tmp_path: Path, sif: Path, **over: Any) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    (repo / "scripts" / "ci").mkdir(parents=True, exist_ok=True)
    payload = _validator_receipt(hashlib.sha256(sif.read_bytes()).hexdigest())
    payload.update(over)
    rel = "scripts/ci/validator.json"
    (repo / rel).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    sha = "sha256:" + hashlib.sha256((repo / rel).read_bytes()).hexdigest()
    return repo, rel, sha


PIP_SHA = "sha256:" + hashlib.sha256(b"numpy==2.3.5\n").hexdigest()


def _measure_env(tmp_path: Path, sif: Path, runner: FakeRunner | None = None,
                 pip_freeze_sha256: str = PIP_SHA, **over: Any):
    repo, rel, sha = _write_validator(tmp_path, sif, **over)
    return measure_environment_contract(
        sif_path=sif,
        repository_root=repo,
        technical_validator_path=rel,
        technical_validator_sha256=sha,
        pip_freeze_sha256=pip_freeze_sha256,
    )


def _sif(tmp_path: Path, body: bytes = b"synthetic sif bytes") -> Path:
    sif = tmp_path / "image.sif"
    sif.write_bytes(body)
    return sif


def _sif_sha(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def test_actual_sif_hash_is_measured_from_the_file(tmp_path: Path) -> None:
    sif = _sif(tmp_path)
    observed = _measure_env(tmp_path, sif, FakeRunner(CommandResult(0, "numpy==2.3.5\n", "")))
    assert observed["sif_sha256"] == _sif_sha(sif)
    assert observed["container_digest"] == CONTAINER_DIGEST


def test_container_digest_is_derived_from_the_validator_not_a_caller(
    tmp_path: Path,
) -> None:
    sif = _sif(tmp_path)
    observed = _measure_env(tmp_path, sif)
    assert observed["container_digest"] == CONTAINER_DIGEST


def test_sif_hash_mismatch_against_the_validator_fails(tmp_path: Path) -> None:
    sif = _sif(tmp_path)
    with pytest.raises(ProvenanceError, match="does not match the reviewed"):
        _measure_env(tmp_path, sif, FakeRunner(CommandResult(0, "x\n", "")),
                     sif_sha256_before="0" * 64, sif_sha256_after="0" * 64)


def test_missing_sif_path_fails(tmp_path: Path) -> None:
    sif = _sif(tmp_path)
    repo, rel, sha = _write_validator(tmp_path, sif)
    with pytest.raises(ReceiptV3Error, match="SIF image is missing"):
        measure_environment_contract(
            sif_path=tmp_path / "absent.sif",
            repository_root=repo, technical_validator_path=rel,
            technical_validator_sha256=sha, pip_freeze_sha256=PIP_SHA)


def test_missing_container_to_sif_provenance_fails(tmp_path: Path) -> None:
    sif = _sif(tmp_path)
    repo, rel, sha = _write_validator(tmp_path, sif)
    payload = json.loads((repo / rel).read_text(encoding="utf-8"))
    del payload["top_level_index_digest"]
    (repo / rel).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    sha = "sha256:" + hashlib.sha256((repo / rel).read_bytes()).hexdigest()
    with pytest.raises(ProvenanceError, match="missing required bindings"):
        measure_environment_contract(
            sif_path=sif, repository_root=repo, technical_validator_path=rel,
            technical_validator_sha256=sha, pip_freeze_sha256=PIP_SHA)


def test_environment_contract_uses_the_supplied_hermetic_digest(
    tmp_path: Path,
) -> None:
    sif = _sif(tmp_path)
    observed = _measure_env(tmp_path, sif)
    assert observed["pip_freeze_sha256"] == PIP_SHA


@pytest.mark.parametrize("bad", ["", "not-a-hash", f"sha256:{'A' * 64}", None])
def test_environment_contract_rejects_a_malformed_pip_digest(
    tmp_path: Path, bad: Any
) -> None:
    sif = _sif(tmp_path)
    with pytest.raises(ReceiptV3Error, match="pip_freeze_sha256"):
        _measure_env(tmp_path, sif, pip_freeze_sha256=bad)


def test_legacy_nonhermetic_probe_is_gone() -> None:
    import offshore_dl.campaigns.receipt_v3 as module

    assert not hasattr(module, "RuntimeSifEnvironmentProbe")
    assert not hasattr(module, "SifEnvironmentProbe")


# ------------------------------------------------------------ signed identity


def test_core_version_is_exact() -> None:
    assert SCHEMA_V3_EXECUTION_CORE_VERSION == 1


def test_signed_instance_identity_is_mandatory() -> None:
    payload = _payload()
    payload["signed_instance_identity"] = None
    with pytest.raises(ReceiptV3Error, match="signed_instance_identity"):
        validate_v3_sections(payload)


def test_signed_identity_field_set_is_exact() -> None:
    with pytest.raises(ReceiptV3Error):
        build_v3_identity_sections(
            execution_contract=_identity(), observed_identity=_identity(),
            signed_identity={"identity_token_sha256": f"sha256:{'9' * 64}"},
            expected_environment=_environment(),
            observed_environment=_environment())


def test_unverified_signed_identity_is_rejected() -> None:
    payload = _payload(
        signed_instance_identity=_signed(identity_token_verification_status="skipped"))
    with pytest.raises(ReceiptV3Error, match="must be verified"):
        validate_v3_sections(payload)


def test_signed_identity_fields_match_the_proposal() -> None:
    assert SIGNED_IDENTITY_FIELDS == frozenset(_signed())


def test_raw_identity_token_is_never_persisted() -> None:
    payload = _payload()
    assert raw_token_absent(payload, SYNTHETIC_TOKEN)
    assert SYNTHETIC_TOKEN not in json.dumps(payload, sort_keys=True, default=str)


# ------------------------------------------------------------------ identity


@pytest.mark.parametrize("field", EXECUTION_IDENTITY_FIELDS)
def test_identity_mismatch_fails_closed(field: str) -> None:
    observed = _identity(**{field: "drifted-value"})
    with pytest.raises(IdentityDriftError, match=field):
        build_v3_identity_sections(
            execution_contract=_identity(), observed_identity=observed,
            signed_identity=_signed(), expected_environment=_environment(),
            observed_environment=_environment())


def test_measurement_sources_cover_every_identity_field() -> None:
    payload = _payload()
    assert payload["execution_identity_measurement_sources"] == dict(MEASUREMENT_SOURCES)
    validate_v3_sections(payload)


def test_start_hash_must_match_observed_identity() -> None:
    with pytest.raises(ReceiptV3Error, match="does not match observed identity"):
        validate_v3_sections(
            _payload(execution_identity_sha256_at_start=f"sha256:{'7' * 64}"))


# -------------------------------------------------------------- two phase


def test_unfinished_receipt_must_not_carry_finish_evidence() -> None:
    with pytest.raises(ReceiptV3Error, match="must not carry"):
        validate_v3_sections(
            _payload(execution_identity_sha256_at_finish=f"sha256:{'5' * 64}"))


def test_stable_finish_is_accepted() -> None:
    payload = _payload()
    apply_finish_identity(payload, observed_identity=_identity(),
                          observed_environment=_environment(),
                          signed_identity=_finish_signed())
    payload["finished_utc"] = "2026-08-19T01:00:00Z"
    payload["exit_code"] = 0
    validate_v3_sections(payload)
    assert payload["execution_identity_stable"] is True
    assert payload["environment_identity_stable"] is True


def test_execution_identity_drift_during_attempt_fails() -> None:
    payload = _payload()
    with pytest.raises(IdentityDriftError, match="drifted"):
        apply_finish_identity(payload, observed_identity=_identity(zone="moved-zone"),
                          observed_environment=_environment(),
                          signed_identity=_finish_signed())
    assert payload["execution_identity_stable"] is False


def test_environment_drift_during_attempt_fails() -> None:
    payload = _payload()
    with pytest.raises(EnvironmentDriftError, match="drifted"):
        apply_finish_identity(
            payload, observed_identity=_identity(),
            observed_environment=_environment(pip_freeze_sha256=f"sha256:{'8' * 64}"),
            signed_identity=_finish_signed())


def test_finished_receipt_requires_stability_flags() -> None:
    payload = _payload(finished_utc="2026-08-19T01:00:00Z", exit_code=0)
    payload["execution_identity_sha256_at_finish"] = payload[
        "execution_identity_sha256_at_start"]
    payload["environment_identity_sha256_at_finish"] = payload[
        "environment_identity_sha256_at_start"]
    payload["signed_instance_identity_at_finish"] = _finish_signed()
    payload["environment_identity_stable"] = True
    payload["execution_identity_stable"] = False
    with pytest.raises(ReceiptV3Error, match="requires execution_identity_stable"):
        validate_v3_sections(payload)


def test_identity_hash_is_recorded_at_both_phases() -> None:
    payload = _payload()
    assert payload["execution_identity_sha256_at_start"] == execution_identity_sha256(
        _identity())
    apply_finish_identity(payload, observed_identity=_identity(),
                          observed_environment=_environment(),
                          signed_identity=_finish_signed())
    assert payload["execution_identity_sha256_at_finish"] == payload[
        "execution_identity_sha256_at_start"]


# ------------------------------------------------------------- promotion


def test_nonzero_exit_is_structurally_complete_but_not_promotable() -> None:
    payload = _payload()
    apply_finish_identity(payload, observed_identity=_identity(),
                          observed_environment=_environment(),
                          signed_identity=_finish_signed())
    payload["finished_utc"] = "2026-08-19T01:00:00Z"
    payload["exit_code"] = 1
    validate_v3_sections(payload)
    assert promotion_acceptable(payload) is False
    payload["exit_code"] = 0
    assert promotion_acceptable(payload) is True


# ------------------------------------------------------------- v2 dispatch


def test_v2_receipt_cannot_emit_gcp() -> None:
    import scripts.ci.emit_receipt as emit

    payload = {"receipt_schema_version": 2, "venue": "gcp"}
    with pytest.raises(emit.ReceiptError):
        emit.validate_receipt_payload(payload)


def test_receipt_dispatch_routes_by_version() -> None:
    import scripts.ci.emit_receipt as emit

    assert emit.RECEIPT_SCHEMA_VERSION == 2
    assert emit.RECEIPT_SCHEMA_VERSION_V3 == 3
    with pytest.raises(emit.ReceiptError, match="receipt missing fields"):
        emit.validate_receipt_payload({"receipt_schema_version": 3})


def test_v3_requires_a_clean_worktree() -> None:
    with pytest.raises(ReceiptV3Error, match="clean orchestration worktree"):
        validate_v3_sections(_payload(worktree_status_clean=False))


def test_promotion_requires_a_clean_worktree() -> None:
    payload = _payload()
    apply_finish_identity(payload, observed_identity=_identity(),
                          observed_environment=_environment(),
                          signed_identity=_finish_signed())
    payload["finished_utc"] = "2026-08-19T01:00:00Z"
    payload["exit_code"] = 0
    assert promotion_acceptable(payload) is True
    assert promotion_acceptable(dict(payload, worktree_status_clean=False)) is False
