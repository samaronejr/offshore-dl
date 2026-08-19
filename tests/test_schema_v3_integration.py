"""End-to-end schema-v3 integration: manifest, identity, receipts, transitions.

Everything is mocked or injected. No GCP, metadata, token, GPU, container
runtime, SLURM, dataset or network access occurs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from offshore_dl.campaigns import (
    CampaignManifest,
    CampaignRevisionRequired,
    ValidationReceiptError,
)
from offshore_dl.campaigns.execution_identity import (
    CommandResult,
    StrictMetadataClient,
    canonical_audience,
    compare_execution_identity,
    expected_execution_identity,
    measure_execution_identity,
)
from offshore_dl.campaigns.receipt_v3 import (
    EnvironmentDriftError,
    ReceiptV3Error,
    RuntimeSifEnvironmentProbe,
    apply_finish_identity,
    build_v3_identity_sections,
    environment_contract_sha256,
    measure_environment_contract,
    promotion_acceptable,
    raw_token_absent,
    validate_v3_sections,
)
from tests.test_campaign_manifest_v2_golden import golden_v2_header, golden_v2_jobs
from offshore_dl.campaigns.execution_identity import MetadataResponse
from tests.test_execution_identity import (
    SYNTHETIC_TOKEN,
    FakeClock,
    FakeRunner,
    _claims,
)

METADATA_ROOT = "http://metadata.google.internal/computeMetadata/v1/"


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _sha_text(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def _sha_file(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


@pytest.fixture()
def host(tmp_path: Path) -> dict[str, Any]:
    """A synthetic, fully mocked GCP host with a real on-disk SIF and runtime."""
    binary = tmp_path / "opt" / "bin" / "apptainer"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"synthetic runtime binary")
    sif = tmp_path / "images" / "train.sif"
    sif.parent.mkdir(parents=True)
    sif.write_bytes(b"synthetic sif bytes")
    repo = tmp_path / "repo"
    (repo / "scripts" / "ci").mkdir(parents=True)
    validator = repo / "scripts" / "ci" / "validator.py"
    validator.write_text("print(0)\n", encoding="utf-8")

    pip_freeze_text = "numpy==2.3.5\ntorch==2.5.1\n"
    runner = FakeRunner({
        "--query-gpu=name,driver_version": CommandResult(0, "NVIDIA L4, 580.173.02", ""),
        "--query-gpu=compute_cap": CommandResult(0, "8.9", ""),
        "--version": CommandResult(0, "apptainer version 1.5.3", ""),
        "pip": CommandResult(0, pip_freeze_text, ""),
    })
    environment = {
        "container_digest": f"sha256:{'1' * 64}",
        "sif_sha256": _sha_file(sif),
        "pip_freeze_sha256": _sha_text(pip_freeze_text),
    }
    contract = {
        "execution_contract_schema_version": 1,
        "venue": "gcp",
        "provider": "google-cloud",
        "project_id": "synthetic-project",
        "zone": "synthetic-zone-a",
        "instance_name": "synthetic-instance",
        "instance_id": "1234567890123456789",
        "machine_type": "g2-standard-8",
        "accelerator_type": "nvidia-l4",
        "accelerator_count": 1,
        "compute_capability": "8.9",
        "boot_image": "synthetic-boot-image",
        "driver_version": "580.173.02",
        "container_runtime": "apptainer",
        "container_runtime_version": "1.5.3",
        "container_runtime_binary_path": str(binary),
        "container_runtime_binary_sha256": _sha_file(binary),
        "container_runtime_package_sha256": f"sha256:{'d' * 64}",
        "environment_contract_sha256": environment_contract_sha256(environment),
        "technical_validator_path": "scripts/ci/validator.py",
        "technical_validator_sha256": _sha_file(validator),
    }
    return {"binary": binary, "sif": sif, "repo": repo, "runner": runner,
            "environment": environment, "contract": contract,
            "provenance": {"sif_sha256": _sha_file(sif),
                           "container_digest": environment["container_digest"]}}


def _v3_header(host: dict[str, Any], tmp_path: Path, **over: Any) -> dict[str, Any]:
    header = golden_v2_header()
    header["manifest_schema_version"] = 3
    header["results_root"] = str(
        tmp_path / "rrv1" / "campaigns" / header["campaign_id"] / "artifacts")
    header["environment_contract"] = dict(host["environment"])
    header["environment_contract_sha256"] = environment_contract_sha256(
        host["environment"])
    contract = dict(host["contract"])
    contract["environment_contract_sha256"] = header["environment_contract_sha256"]
    header["execution_contract"] = contract
    header["execution_contract_sha256"] = _sha_text(_canonical(contract))
    header.update(over)
    return header


class EchoingMetadataTransport:
    """Fake metadata server that echoes the requested URL, so no redirect fires."""

    def __init__(self, machine: str, image: str) -> None:
        self.machine = machine
        self.image = image

    def fetch(self, path: str, *, headers, timeout: float) -> MetadataResponse:
        assert headers == {"Metadata-Flavor": "Google"}
        if "identity" in path:
            body = SYNTHETIC_TOKEN
        elif "machine-type" in path:
            body = f"projects/1/machineTypes/{self.machine}"
        elif "image" in path:
            body = f"projects/p/global/images/{self.image}"
        else:
            body = "unused"
        return MetadataResponse(200, {"Metadata-Flavor": "Google"}, body, path)


def _metadata(machine: str = "g2-standard-8", image: str = "synthetic-boot-image"):
    return EchoingMetadataTransport(machine, image)


def _audience(authority: CampaignManifest, attempt_id: str) -> str:
    header = authority.manifest()["header"]
    return canonical_audience(campaign_id=str(header["campaign_id"]),
                              attempt_id=attempt_id,
                              manifest_sha256=authority.content_hash)


def _measure(host: dict[str, Any], authority: CampaignManifest, attempt_id: str,
             transport=None):
    audience = _audience(authority, attempt_id)
    contract = authority.manifest()["header"]["execution_contract"]
    client = StrictMetadataClient(transport or _metadata())

    def verify(token: str, *, audience: str):
        return _claims(aud=audience)

    observed, signed = measure_execution_identity(
        contract=contract, metadata_client=client, runner=host["runner"],
        verifier=verify, clock=FakeClock(), repository_root=host["repo"],
        audience=audience)
    return observed, signed


def _observed_environment(host: dict[str, Any]) -> dict[str, Any]:
    return measure_environment_contract(
        sif_path=host["sif"], runtime_binary=host["binary"],
        probe=RuntimeSifEnvironmentProbe(host["runner"]),
        provenance=host["provenance"])


def _start_sections(host, authority, attempt_id, transport=None):
    observed_identity, signed = _measure(host, authority, attempt_id, transport)
    observed_environment = _observed_environment(host)
    header = authority.manifest()["header"]
    return build_v3_identity_sections(
        execution_contract=header["execution_contract"],
        observed_identity=observed_identity,
        signed_identity=signed,
        expected_environment=header["environment_contract"],
        observed_environment=observed_environment,
    ), observed_identity, observed_environment


# ------------------------------------------------------------- end to end


def test_full_v3_flow_manifest_identity_start_finish(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", _v3_header(host, tmp_path), golden_v2_jobs())
    attempt_id = str(authority.manifest()["cells"][0]["cell_id"]) + "/attempt-1"

    sections, identity, environment = _start_sections(host, authority, attempt_id)
    payload = {
        "venue": "gcp", "slurm_job_id": None, "slurm_partition": None,
        "slurm_array_task_id": None,
        "environment_contract_sha256": environment_contract_sha256(environment),
        "finished_utc": None, "exit_code": None, **sections,
    }
    validate_v3_sections(payload)
    assert payload["environment_contract_matches"] is True
    assert payload["execution_identity_matches"] is True

    apply_finish_identity(payload, observed_identity=identity,
                          observed_environment=environment)
    payload["finished_utc"] = "2026-08-19T01:00:00Z"
    payload["exit_code"] = 0
    validate_v3_sections(payload)
    assert promotion_acceptable(payload) is True
    assert raw_token_absent(payload, SYNTHETIC_TOKEN)


def test_expected_and_observed_identity_are_separate_and_equal_on_a_clean_host(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", _v3_header(host, tmp_path), golden_v2_jobs())
    attempt_id = str(authority.manifest()["cells"][0]["cell_id"]) + "/attempt-1"
    observed, _ = _measure(host, authority, attempt_id)
    contract = authority.manifest()["header"]["execution_contract"]
    assert compare_execution_identity(
        expected_execution_identity(contract), observed) == []


@pytest.mark.parametrize(("machine", "image"), [
    ("wrong-machine", "synthetic-boot-image"),
    ("g2-standard-8", "wrong-image"),
])
def test_metadata_drift_blocks_receipt_emission(
    tmp_path: Path, host: dict[str, Any], machine: str, image: str
) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", _v3_header(host, tmp_path), golden_v2_jobs())
    attempt_id = str(authority.manifest()["cells"][0]["cell_id"]) + "/attempt-1"
    with pytest.raises(Exception) as info:
        _start_sections(host, authority, attempt_id, _metadata(machine, image))
    assert "identity" in str(info.value).lower()


def test_environment_drift_blocks_receipt_emission(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", _v3_header(host, tmp_path), golden_v2_jobs())
    attempt_id = str(authority.manifest()["cells"][0]["cell_id"]) + "/attempt-1"
    host["sif"].write_bytes(b"a different sif entirely")
    with pytest.raises(EnvironmentDriftError):
        _start_sections(host, authority, attempt_id)


# ------------------------------------------------- contract change / revision


def test_any_contract_field_change_requires_a_new_campaign_revision(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", _v3_header(host, tmp_path), golden_v2_jobs())
    changed = dict(host["environment"], pip_freeze_sha256=f"sha256:{'7' * 64}")
    with pytest.raises(CampaignRevisionRequired):
        authority._assert_environment_contract(changed)


def test_contract_change_changes_the_execution_contract_hash(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    base = _v3_header(host, tmp_path)
    other = dict(base["execution_contract"], zone="a-different-zone")
    assert _sha_text(_canonical(other)) != base["execution_contract_sha256"]


# -------------------------------------------------- validator/SIF bindings


def test_technical_validator_hash_mismatch_fails(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    (host["repo"] / "scripts" / "ci" / "validator.py").write_text(
        "print(1)\n", encoding="utf-8")
    authority = CampaignManifest.create(
        tmp_path / "campaign", _v3_header(host, tmp_path), golden_v2_jobs())
    attempt_id = str(authority.manifest()["cells"][0]["cell_id"]) + "/attempt-1"
    with pytest.raises(Exception, match="identity"):
        _start_sections(host, authority, attempt_id)


def test_technical_validator_sif_binding_mismatch_fails(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    host["provenance"] = {"sif_sha256": f"sha256:{'0' * 64}",
                          "container_digest": host["environment"]["container_digest"]}
    with pytest.raises(EnvironmentDriftError, match="provenance"):
        _observed_environment(host)


def test_technical_validator_container_binding_mismatch_fails(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    host["provenance"] = {"sif_sha256": _sha_file(host["sif"]),
                          "container_digest": "not-a-digest"}
    with pytest.raises(ReceiptV3Error, match="container_digest"):
        _observed_environment(host)


def test_technical_validator_environment_binding_mismatch_fails(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", _v3_header(host, tmp_path), golden_v2_jobs())
    header = authority.manifest()["header"]
    assert header["execution_contract"]["environment_contract_sha256"] == header[
        "environment_contract_sha256"]
    bad = dict(header["execution_contract"],
               environment_contract_sha256=f"sha256:{'4' * 64}")
    from offshore_dl.campaigns import validate_manifest_header
    from offshore_dl.campaigns.manifest import SchemaValidationError

    broken = dict(header, execution_contract=bad,
                  execution_contract_sha256=_sha_text(_canonical(bad)))
    with pytest.raises(SchemaValidationError, match="environment_contract_sha256"):
        validate_manifest_header(broken)


# ---------------------------------------------------------- worker gating


def test_v3_worker_rejects_receipt_with_drifted_environment(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", _v3_header(host, tmp_path), golden_v2_jobs())
    attempt_id = str(authority.manifest()["cells"][0]["cell_id"]) + "/attempt-1"
    writer = authority.worker(attempt_id, results_root=str(authority.results_root))
    sections, _, environment = _start_sections(host, authority, attempt_id)
    attempt = authority.attempt(attempt_id)
    sections["observed_environment_contract"] = dict(
        environment, pip_freeze_sha256=f"sha256:{'6' * 64}")
    payload = {
        "receipt_schema_version": 3,
        "manifest_hash": authority.content_hash,
        "cell_id": attempt["cell_id"], "attempt_id": attempt["attempt_id"],
        "attempt_number": attempt["attempt_number"],
        "results_root": str(writer.results_root),
        "venue": "gcp", "slurm_job_id": None, "slurm_partition": None,
        "slurm_array_task_id": None,
        "environment_contract_sha256": environment_contract_sha256(
            sections["observed_environment_contract"]),
        "finished_utc": None, "exit_code": None, **sections,
    }
    writer.execution_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    writer.execution_receipt_path.write_text(
        _canonical(payload) + "\n", encoding="utf-8")
    with pytest.raises((CampaignRevisionRequired, ValidationReceiptError)):
        writer.write_artifact_text("payload")


def test_v2_campaign_artifacts_are_not_rewritten_by_v3_support(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", golden_v2_header(), golden_v2_jobs())
    before = {p.name: p.read_bytes() for p in authority.campaign_dir.iterdir()
              if p.is_file()}
    CampaignManifest.load(authority.campaign_dir).manifest()
    after = {p.name: p.read_bytes() for p in authority.campaign_dir.iterdir()
             if p.is_file()}
    assert before == after
