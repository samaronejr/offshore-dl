"""Real production schema-v3 path: emit_receipt start/finish with fake adapters.

These tests enter the public emitter in scripts/ci/emit_receipt.py. They never
assemble a receipt by hand. All adapters are replaced at the module factory
level, so no network, GPU, container runtime or cloud access occurs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import scripts.ci.emit_receipt as emit
from offshore_dl.campaigns import (
    CampaignManifest,
    CampaignRevisionRequired,
    ValidationReceiptError,
)
from offshore_dl.campaigns.execution_identity import (
    EXECUTION_IDENTITY_FIELDS,
    CommandResult,
    MetadataResponse,
)
from offshore_dl.campaigns.receipt_v3 import (
    ReceiptV3Error,
    environment_contract_sha256,
    promotion_acceptable,
    raw_token_absent,
    validate_v3_sections,
)
from offshore_dl.campaigns.sif_runtime_probe import (
    PROBE_FIELDS,
    SIF_INTERPRETER,
    canonical_pip_freeze_sha256,
    probe_command_is_hermetic,
)
from tests.test_campaign_manifest_v2_golden import golden_v2_header, golden_v2_jobs

TOKEN_START = "synthetic.start.not-a-real-credential"
TOKEN_FINISH = "synthetic.finish.not-a-real-credential"
BOOT_IMAGE = "projects/ml-images/global/images/common-cu129-ubuntu-2204-nvidia-580-v20260818"
PIP_FREEZE = "numpy==2.3.5\ntorch==2.5.1\n"


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _sha_text(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def _sha_file(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


class _Transport:
    def __init__(self, host: dict[str, Any]) -> None:
        self.host = host

    def fetch(self, path: str, *, headers, timeout: float) -> MetadataResponse:
        assert headers == {"Metadata-Flavor": "Google"}
        if "identity" in path:
            body = self.host["tokens"].pop(0)
        elif "machine-type" in path:
            body = f"projects/1/machineTypes/{self.host['machine_type']}"
        elif "image" in path:
            body = self.host["boot_image"]
        else:
            body = "unused"
        return MetadataResponse(200, {"Metadata-Flavor": "Google"}, body, path)


class _Runner:
    def __init__(self, host: dict[str, Any]) -> None:
        self.host = host
        self.calls: list[list[str]] = []

    def run(self, argv) -> CommandResult:
        self.calls.append([str(a) for a in argv])
        joined = " ".join(str(a) for a in argv)
        if SIF_INTERPRETER in joined:
            if str(self.host["binary"].resolve()) != str(argv[0]):
                return CommandResult(1, "", "wrong runtime for the SIF probe")
            if str(self.host["sif"]) not in joined:
                return CommandResult(1, "", "wrong SIF for the probe")
            return CommandResult(0, json.dumps(self.host["surface"], sort_keys=True), "")
        if "--query-gpu=name" in joined:
            return CommandResult(0, f"NVIDIA L4, {self.host['driver']}", "")
        if "--query-gpu=compute_cap" in joined:
            return CommandResult(0, "8.9", "")
        if joined.endswith("--version"):
            return CommandResult(0, "apptainer version 1.5.3", "")
        if "pip" in joined and "freeze" in joined:
            return CommandResult(0, self.host["pip_freeze"], "")
        return CommandResult(1, "", "unexpected")


class _Clock:
    def utc_now(self) -> str:
        return "2026-08-19T00:00:00Z"


def _verifier_for(host: dict[str, Any]):
    def verify(token: str, *, audience: str):
        return {
            "iss": "https://accounts.google.com",
            "aud": audience,
            "google": {"compute_engine": dict(host["claims"])},
        }
    return verify


@pytest.fixture()
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    binary = tmp_path / "opt" / "bin" / "apptainer"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"synthetic runtime binary")
    sif = tmp_path / "images" / "train.sif"
    sif.parent.mkdir(parents=True)
    sif.write_bytes(b"synthetic sif bytes")
    repo = tmp_path / "repo"
    (repo / "scripts" / "ci").mkdir(parents=True)

    container_digest = f"sha256:{'1' * 64}"
    validator = {
        "gate": "gcp-sif-gpu-validation", "schema_version": 1,
        "verdict": "GCP_SIF_GPU_PASS", "errors": [], "is_slurm_evidence": False,
        "promotion_allowed": False, "top_level_index_digest": container_digest,
        "platform_manifest_digest": f"sha256:{'2' * 64}",
        "config_digest": f"sha256:{'3' * 64}",
        "sif_sha256_before": hashlib.sha256(sif.read_bytes()).hexdigest(),
        "sif_sha256_after": hashlib.sha256(sif.read_bytes()).hexdigest(),
        "sif_hash_stable": True, "runtime_name": "apptainer",
        "runtime_version": "apptainer version 1.5.3",
        "runtime_package_sha256": "d" * 64, "runtime_source_commit": "e" * 40,
        "runtime_source_tree": "f" * 40, "boot_disk_source_image": BOOT_IMAGE,
        "acceptance_checks": [
            {"id": "in_image_verifier_lock_match", "passed": True},
            {"id": "source_bound_verifier_lock_match", "passed": True},
        ],
    }
    rel = "scripts/ci/validator.json"
    (repo / rel).write_text(_canonical(validator), encoding="utf-8")

    state: dict[str, Any] = {
        "binary": binary, "sif": sif, "repo": repo, "validator_rel": rel,
        "validator_payload": validator, "container_digest": container_digest,
        "machine_type": "g2-standard-8", "boot_image": BOOT_IMAGE,
        "driver": "580.173.02", "pip_freeze": PIP_FREEZE,
        "tokens": [TOKEN_START, TOKEN_FINISH],
        "surface": {
            "python_version": "3.11.9",
            "pip_freeze_sha256": canonical_pip_freeze_sha256(PIP_FREEZE),
            "torch_version": "2.5.1+cu121",
            "torch_cuda_version": "12.1",
            "cuda_available": True,
            "gpu_name": "NVIDIA L4",
            "gpu_count": 1,
            "compute_capability": "8.9",
        },
        "claims": {
            "project_id": "synthetic-project", "zone": "synthetic-zone-a",
            "instance_id": "1234567890123456789",
            "instance_name": "synthetic-instance",
        },
    }
    monkeypatch.setattr(emit, "metadata_transport_factory", lambda: _Transport(state))
    monkeypatch.setattr(emit, "token_verifier_factory", lambda: _verifier_for(state))
    runner = _Runner(state)
    state["runner"] = runner
    monkeypatch.setattr(emit, "command_runner_factory", lambda: runner)
    monkeypatch.setattr(emit, "clock_factory", lambda: _Clock())
    commit, tree, _ = emit._git_provenance()
    state["commit"], state["tree"] = commit, tree
    monkeypatch.setattr(emit, "_git_provenance", lambda: (commit, tree, True))
    return state


def _environment(host: dict[str, Any]) -> dict[str, Any]:
    return {
        "container_digest": host["container_digest"],
        "sif_sha256": _sha_file(host["sif"]),
        "pip_freeze_sha256": canonical_pip_freeze_sha256(host["pip_freeze"]),
    }


def _contract(host: dict[str, Any], env: dict[str, Any]) -> dict[str, Any]:
    return {
        "execution_contract_schema_version": 1, "venue": "gcp",
        "provider": "google-cloud", "project_id": "synthetic-project",
        "zone": "synthetic-zone-a", "instance_name": "synthetic-instance",
        "instance_id": "1234567890123456789", "machine_type": "g2-standard-8",
        "accelerator_type": "nvidia-l4", "accelerator_count": 1,
        "compute_capability": "8.9", "boot_image": BOOT_IMAGE,
        "driver_version": host["driver"], "container_runtime": "apptainer",
        "container_runtime_version": "1.5.3",
        "container_runtime_binary_path": str(host["binary"]),
        "container_runtime_binary_sha256": _sha_file(host["binary"]),
        "container_runtime_package_sha256": f"sha256:{'d' * 64}",
        "environment_contract_sha256": environment_contract_sha256(env),
        "technical_validator_path": host["validator_rel"],
        "technical_validator_sha256": _sha_file(host["repo"] / host["validator_rel"]),
    }


def _campaign(tmp_path: Path, host: dict[str, Any]) -> tuple[CampaignManifest, str]:
    env = _environment(host)
    header = golden_v2_header()
    commit, tree = host["commit"], host["tree"]
    header["source_commit"] = commit
    header["repository_tree_hash"] = tree
    header["manifest_schema_version"] = 3
    header["results_root"] = str(
        tmp_path / "rrv1" / "campaigns" / header["campaign_id"] / "artifacts")
    header["environment_contract"] = env
    header["environment_contract_sha256"] = environment_contract_sha256(env)
    contract = _contract(host, env)
    header["execution_contract"] = contract
    header["execution_contract_sha256"] = _sha_text(_canonical(contract))
    authority = CampaignManifest.create(tmp_path / "campaign", header, golden_v2_jobs())
    attempt_id = str(authority.manifest()["cells"][0]["cell_id"]) + "/attempt-1"
    return authority, attempt_id


def _start(authority: CampaignManifest, attempt_id: str, host: dict[str, Any]):
    return emit.start_receipt_v3(
        campaign_dir=authority.campaign_dir, attempt_id=attempt_id,
        results_root=str(authority.results_root), sif_path=host["sif"],
        repository_root=host["repo"],
        dataset_fingerprints={}, config_hashes={}, seed=42, strict_determinism=True)


def _finish(authority: CampaignManifest, attempt_id: str, host: dict[str, Any],
            exit_code: int = 0):
    return emit.finish_receipt_v3(
        campaign_dir=authority.campaign_dir, attempt_id=attempt_id,
        results_root=str(authority.results_root), exit_code=exit_code,
        sif_path=host["sif"], repository_root=host["repo"])


# ------------------------------------------------- production path (F1, F11)


def test_production_emitter_writes_a_canonical_v3_start_receipt(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    payload = _start(authority, attempt_id, host)
    assert payload["receipt_schema_version"] == 3
    assert payload["venue"] == "gcp"
    assert payload["environment_contract_matches"] is True
    assert payload["execution_identity_matches"] is True
    written = (authority.worker(attempt_id, results_root=str(authority.results_root))
               .execution_receipt_path)
    assert written.is_file()
    validate_v3_sections(json.loads(written.read_text(encoding="utf-8")))
    assert raw_token_absent(payload, TOKEN_START)


def test_in_sif_token_verifier_is_injected_without_moving_host_measurements(
    tmp_path: Path,
    host: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    constructed: list[tuple[Path, Path]] = []

    def build(runtime: Path, sif_path: Path):
        constructed.append((runtime, sif_path))
        return _verifier_for(host)

    monkeypatch.setattr(emit, "sif_token_verifier_factory", build)
    monkeypatch.setattr(
        emit,
        "token_verifier_factory",
        lambda: pytest.fail("host google-auth verifier was constructed"),
    )

    payload = emit.start_receipt_v3(
        campaign_dir=authority.campaign_dir,
        attempt_id=attempt_id,
        results_root=str(authority.results_root),
        sif_path=host["sif"],
        repository_root=host["repo"],
        dataset_fingerprints={},
        config_hashes={},
        seed=42,
        strict_determinism=True,
        verify_identity_token_in_sif=True,
    )

    assert constructed == [(host["binary"].resolve(), host["sif"])]
    assert payload["execution_identity_matches"] is True
    host_commands = [" ".join(argv) for argv in host["runner"].calls]
    assert any("--query-gpu=name,driver_version" in argv for argv in host_commands)
    assert any(argv.endswith("--version") for argv in host_commands)


def test_in_sif_token_verifier_is_not_constructed_before_sif_validation(
    tmp_path: Path,
    host: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    host["sif"].write_bytes(b"mutated unmeasured image")
    monkeypatch.setattr(
        emit,
        "sif_token_verifier_factory",
        lambda _runtime, _sif: pytest.fail(
            "verifier constructed before SIF validation"
        ),
    )

    with pytest.raises(emit.ReceiptError, match="SIF sha256"):
        emit.start_receipt_v3(
            campaign_dir=authority.campaign_dir,
            attempt_id=attempt_id,
            results_root=str(authority.results_root),
            sif_path=host["sif"],
            repository_root=host["repo"],
            dataset_fingerprints={},
            config_hashes={},
            seed=42,
            strict_determinism=True,
            verify_identity_token_in_sif=True,
        )

    assert host["tokens"] == [TOKEN_START, TOKEN_FINISH]


def test_production_finish_remeasures_with_a_fresh_token(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    start = _start(authority, attempt_id, host)
    finished = _finish(authority, attempt_id, host)
    assert finished["execution_identity_stable"] is True
    assert finished["environment_identity_stable"] is True
    start_sha = start["signed_instance_identity"]["identity_token_sha256"]
    finish_sha = finished["signed_instance_identity_at_finish"]["identity_token_sha256"]
    assert start_sha != finish_sha
    assert finish_sha == _sha_text(TOKEN_FINISH)
    assert promotion_acceptable(finished) is True
    assert raw_token_absent(finished, TOKEN_START)
    assert raw_token_absent(finished, TOKEN_FINISH)


def test_environment_start_and_finish_hashes_are_recorded_and_equal(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    finished = _finish(authority, attempt_id, host)
    assert finished["environment_identity_sha256_at_start"] == finished[
        "environment_identity_sha256_at_finish"]
    assert finished["execution_identity_sha256_at_start"] == finished[
        "execution_identity_sha256_at_finish"]


def test_worker_gate_accepts_the_production_receipt(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    _finish(authority, attempt_id, host)
    writer = authority.worker(attempt_id, results_root=str(authority.results_root))
    assert writer.write_artifact_text("payload").is_file()


def test_v3_state_records_schema_three_and_binds_the_execution_contract(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, _ = _campaign(tmp_path, host)
    state = authority.state()
    header = authority.manifest()["header"]
    assert state["manifest_schema_version"] == 3
    assert state["execution_contract_sha256"] == header["execution_contract_sha256"]


def test_cli_rejects_supplied_digests_for_schema_three(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    parser = emit.build_parser()
    args = parser.parse_args([
        "--start", "--campaign-dir", str(authority.campaign_dir),
        "--attempt-id", attempt_id, "--results-root", str(authority.results_root),
        "--container-digest", f"sha256:{'9' * 64}",
    ])
    with pytest.raises(SystemExit):
        emit._require_v3_inputs(parser, args)


def test_cli_requires_the_v3_measurement_paths(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    parser = emit.build_parser()
    args = parser.parse_args([
        "--start", "--campaign-dir", str(authority.campaign_dir),
        "--attempt-id", attempt_id, "--results-root", str(authority.results_root),
    ])
    with pytest.raises(SystemExit):
        emit._require_v3_inputs(parser, args)


# ------------------------------------------------- drift blocks emission


def test_metadata_drift_blocks_the_production_start(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    host["machine_type"] = "a-different-machine-type"
    with pytest.raises(emit.ReceiptError, match="identity|rejected"):
        _start(authority, attempt_id, host)


def test_environment_drift_blocks_the_production_start(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    host["sif"].write_bytes(b"a different sif entirely")
    with pytest.raises(emit.ReceiptError):
        _start(authority, attempt_id, host)


def test_identity_drift_between_start_and_finish_fails(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    host["driver"] = "999.99.99"
    with pytest.raises(emit.ReceiptError):
        _finish(authority, attempt_id, host)


def test_validator_content_mutation_is_rejected(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    """Mutating the validator's semantics must fail the contract binding."""
    authority, attempt_id = _campaign(tmp_path, host)
    payload = dict(host["validator_payload"], verdict="GCP_SIF_GPU_FAIL")
    (host["repo"] / host["validator_rel"]).write_text(
        _canonical(payload), encoding="utf-8")
    with pytest.raises(emit.ReceiptError):
        _start(authority, attempt_id, host)


# ------------------------------------------------- forged receipt matrix (F3)


def _written(authority: CampaignManifest, attempt_id: str) -> Path:
    return (authority.worker(attempt_id, results_root=str(authority.results_root))
            .execution_receipt_path)


def _forge(authority: CampaignManifest, attempt_id: str, mutate) -> dict[str, Any]:
    path = _written(authority, attempt_id)
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    return payload


@pytest.mark.parametrize(
    ("name", "mutate"),
    [
        ("observed identity differs",
         lambda p: p["observed_execution_identity"].__setitem__("zone", "elsewhere")),
        ("forged execution_identity_matches",
         lambda p: (p["observed_execution_identity"].__setitem__("zone", "elsewhere"),
                    p.__setitem__("execution_identity_matches", True))),
        ("signed claims differ from observed",
         lambda p: p["signed_instance_identity"]["identity_token_verified_claims"]
         .__setitem__("zone", "elsewhere")),
        ("forged environment_contract_matches",
         lambda p: (p["observed_environment_contract"].__setitem__(
             "pip_freeze_sha256", f"sha256:{'7' * 64}"),
             p.__setitem__("environment_contract_matches", True))),
        ("unfinished carries environment finish evidence",
         lambda p: p.__setitem__("environment_identity_sha256_at_finish",
                                 f"sha256:{'5' * 64}")),
        ("unfinished carries finish signed evidence",
         lambda p: p.__setitem__("signed_instance_identity_at_finish",
                                 p["signed_instance_identity"])),
        ("top-level sif differs from observed contract",
         lambda p: p.__setitem__("sif_sha256", f"sha256:{'4' * 64}")),
        ("top-level container digest differs",
         lambda p: p.__setitem__("container_digest", f"sha256:{'6' * 64}")),
        ("top-level pip freeze differs",
         lambda p: p.__setitem__("pip_freeze_sha256", f"sha256:{'3' * 64}")),
    ],
)
def test_forged_start_receipts_are_rejected(
    tmp_path: Path, host: dict[str, Any], name: str, mutate
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    forged = _forge(authority, attempt_id, mutate)
    with pytest.raises((ReceiptV3Error, emit.ReceiptError)):
        validate_v3_sections(forged)


@pytest.mark.parametrize(
    ("name", "mutate"),
    [
        ("environment finish hash null but stable true",
         lambda p: (p.__setitem__("environment_identity_sha256_at_finish", None),
                    p.__setitem__("environment_identity_stable", True))),
        ("environment finish hash differs but stable true",
         lambda p: p.__setitem__("environment_identity_sha256_at_finish",
                                 f"sha256:{'2' * 64}")),
        ("finish reuses the start signed evidence",
         lambda p: p.__setitem__("signed_instance_identity_at_finish",
                                 p["signed_instance_identity"])),
    ],
)
def test_forged_finish_receipts_are_rejected(
    tmp_path: Path, host: dict[str, Any], name: str, mutate
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    _finish(authority, attempt_id, host)
    forged = _forge(authority, attempt_id, mutate)
    with pytest.raises(ReceiptV3Error):
        validate_v3_sections(forged)


def test_forged_receipt_is_also_rejected_by_the_campaign_authority(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    _finish(authority, attempt_id, host)
    path = _written(authority, attempt_id)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["observed_environment_contract"]["pip_freeze_sha256"] = f"sha256:{'8' * 64}"
    path.write_text(_canonical(payload) + "\n", encoding="utf-8")
    writer = authority.worker(attempt_id, results_root=str(authority.results_root))
    with pytest.raises((ValidationReceiptError, CampaignRevisionRequired)):
        writer.write_artifact_text("payload")


def test_identity_field_set_covers_every_measured_contract_field(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    """Compare against the manifest's real contract, not another subset."""
    from offshore_dl.campaigns.execution_identity import (
        EXECUTION_CONTRACT_FIELDS,
        FIELD_GOVERNANCE,
    )

    authority, _ = _campaign(tmp_path, host)
    contract = authority.manifest()["header"]["execution_contract"]
    assert set(contract) == set(EXECUTION_CONTRACT_FIELDS)
    assert len(contract) == 21
    assert set(FIELD_GOVERNANCE) == set(contract)
    assert set(EXECUTION_IDENTITY_FIELDS) <= set(contract)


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


# ------------------------------------------------- single runtime (F2)


def test_runtime_is_derived_from_the_contract_not_the_cli(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    """Identity and in-SIF execution use the same resolved contract runtime."""
    authority, attempt_id = _campaign(tmp_path, host)
    payload = _start(authority, attempt_id, host)
    resolved = str(host["binary"].resolve())
    assert payload["observed_execution_identity"][
        "container_runtime_binary_path"] == resolved


def test_cli_no_longer_accepts_a_runtime_path_for_schema_three() -> None:
    parser = emit.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--start", "--container-runtime-path", "/x"])


def test_supplied_runtime_path_must_equal_the_contract_runtime(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    other = tmp_path / "other" / "apptainer"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"a different runtime binary")
    with pytest.raises(emit.ReceiptError, match="not the immutable contract runtime"):
        emit.start_receipt_v3(
            campaign_dir=authority.campaign_dir, attempt_id=attempt_id,
            results_root=str(authority.results_root), sif_path=host["sif"],
            repository_root=host["repo"], dataset_fingerprints={}, config_hashes={},
            seed=42, strict_determinism=True, container_runtime_path=other)


def test_runtime_change_between_start_and_finish_fails(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    host["binary"].write_bytes(b"tampered runtime binary")
    with pytest.raises(emit.ReceiptError):
        _finish(authority, attempt_id, host)


# ------------------------------------------------- finish claim binding (F4)


@pytest.mark.parametrize("field",
                        ["project_id", "zone", "instance_id", "instance_name"])
def test_finish_signed_claim_mismatch_is_rejected(
    tmp_path: Path, host: dict[str, Any], field: str
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    _finish(authority, attempt_id, host)
    path = _written(authority, attempt_id)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["signed_instance_identity_at_finish"][
        "identity_token_verified_claims"][field] = "drifted"
    with pytest.raises(ReceiptV3Error, match="does not bind"):
        validate_v3_sections(payload)


@pytest.mark.parametrize("field",
                        ["project_id", "zone", "instance_id", "instance_name"])
def test_finish_claim_mismatch_is_rejected_by_campaign_authority(
    tmp_path: Path, host: dict[str, Any], field: str
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    _finish(authority, attempt_id, host)
    path = _written(authority, attempt_id)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["signed_instance_identity_at_finish"][
        "identity_token_verified_claims"][field] = "drifted"
    path.write_text(_canonical(payload) + "\n", encoding="utf-8")
    writer = authority.worker(attempt_id, results_root=str(authority.results_root))
    with pytest.raises((ValidationReceiptError, CampaignRevisionRequired)):
        writer.write_artifact_text("payload")


# ------------------------------------------------- in-SIF runtime surface (F1)


def test_receipt_runtime_facts_come_from_the_sif_not_the_host(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    """Host sentinels must differ from SIF values, and the receipt uses the SIF."""
    import platform
    import sys

    host["surface"]["python_version"] = "9.9.9"
    host["surface"]["torch_version"] = "0.0.0+sif"
    host["surface"]["torch_cuda_version"] = "99.9"
    authority, attempt_id = _campaign(tmp_path, host)
    payload = _start(authority, attempt_id, host)
    assert payload["python_version"] == "9.9.9"
    assert payload["python_version"] != platform.python_version()
    assert payload["python_version"] != ".".join(map(str, sys.version_info[:3]))
    assert payload["torch_version"] == "0.0.0+sif"
    assert payload["torch_cuda_version"] == "99.9"
    assert payload["cuda_runtime"] == "99.9"
    assert payload["gpu_model"] == "nvidia-l4"


def test_probe_uses_the_exact_runtime_sif_and_interpreter(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    probe = [c for c in host["runner"].calls if SIF_INTERPRETER in " ".join(c)][-1]
    assert probe[0] == str(host["binary"].resolve())
    assert probe[1] == "exec"
    assert str(host["sif"]) in probe
    assert SIF_INTERPRETER in probe
    assert probe_command_is_hermetic(probe)
    for option in ("--nv", "--no-home", "--cleanenv", "--pwd"):
        assert option in probe, option
    assert probe[probe.index("--pwd") + 1] == "/app"
    assert "-s" in probe


def test_probe_schema_is_exactly_the_declared_fields(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    assert set(host["surface"]) == set(PROBE_FIELDS)


@pytest.mark.parametrize("mutate", [
    lambda s: s.__setitem__("cuda_available", False),
    lambda s: s.__setitem__("gpu_count", 2),
    lambda s: s.__setitem__("compute_capability", "7.5"),
    lambda s: s.__setitem__("gpu_name", "NVIDIA A100"),
    lambda s: s.__setitem__("python_version", ""),
    lambda s: s.__setitem__("torch_version", ""),
    lambda s: s.pop("gpu_name"),
    lambda s: s.__setitem__("unexpected_field", 1),
])
def test_probe_failures_fail_closed(
    tmp_path: Path, host: dict[str, Any], mutate
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    mutate(host["surface"])
    with pytest.raises(emit.ReceiptError):
        _start(authority, attempt_id, host)


def test_malformed_probe_json_fails(tmp_path: Path, host: dict[str, Any]) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    host["surface"] = "not-json"
    with pytest.raises(emit.ReceiptError):
        _start(authority, attempt_id, host)


def test_runtime_surface_drift_between_start_and_finish_fails(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    host["surface"]["torch_version"] = "9.9.9+drift"
    with pytest.raises(emit.ReceiptError, match="runtime surface drifted"):
        _finish(authority, attempt_id, host)


def test_pip_freeze_ordering_normalizes_to_one_hash() -> None:
    a = canonical_pip_freeze_sha256("numpy==2.3.5\ntorch==2.5.1\n")
    b = canonical_pip_freeze_sha256("torch==2.5.1\n\n  numpy==2.3.5  \n")
    assert a == b
    c = canonical_pip_freeze_sha256("numpy==2.3.6\ntorch==2.5.1\n")
    assert c != a


# ------------------------------------------------- git provenance (F2)


def _dirty(host: dict[str, Any]):
    return lambda: (host["commit"], host["tree"], False)


def test_dirty_start_fails_before_any_external_adapter_is_called(
    tmp_path: Path, host: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    calls: list[str] = []
    monkeypatch.setattr(emit, "metadata_transport_factory",
                        lambda: calls.append("metadata"))
    monkeypatch.setattr(emit, "command_runner_factory",
                        lambda: calls.append("runner"))
    monkeypatch.setattr(emit, "_git_provenance", _dirty(host))
    with pytest.raises(emit.ReceiptError, match="clean orchestration worktree"):
        _start(authority, attempt_id, host)
    assert calls == []
    assert not _written(authority, attempt_id).exists()


def test_dirty_finish_fails_and_preserves_the_start_receipt(
    tmp_path: Path, host: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    path = _written(authority, attempt_id)
    before = path.read_bytes()
    monkeypatch.setattr(emit, "_git_provenance", _dirty(host))
    with pytest.raises(emit.ReceiptError, match="clean orchestration worktree"):
        _finish(authority, attempt_id, host)
    assert path.read_bytes() == before


@pytest.mark.parametrize("index", [0, 1])
def test_finish_commit_or_tree_drift_fails_and_preserves_the_receipt(
    tmp_path: Path, host: dict[str, Any], monkeypatch: pytest.MonkeyPatch, index: int
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    path = _written(authority, attempt_id)
    before = path.read_bytes()
    drifted = [host["commit"], host["tree"]]
    drifted[index] = "0" * 40
    monkeypatch.setattr(emit, "_git_provenance",
                        lambda: (drifted[0], drifted[1], True))
    with pytest.raises(emit.ReceiptError):
        _finish(authority, attempt_id, host)
    assert path.read_bytes() == before


def test_v3_validation_rejects_a_dirty_worktree_flag(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    payload = json.loads(_written(authority, attempt_id).read_text(encoding="utf-8"))
    payload["worktree_status_clean"] = False
    with pytest.raises(ReceiptV3Error, match="clean orchestration worktree"):
        validate_v3_sections(payload)


def test_campaign_authority_rejects_a_dirty_worktree_receipt(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    _finish(authority, attempt_id, host)
    path = _written(authority, attempt_id)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["worktree_status_clean"] = False
    path.write_text(_canonical(payload) + "\n", encoding="utf-8")
    writer = authority.worker(attempt_id, results_root=str(authority.results_root))
    with pytest.raises((ValidationReceiptError, CampaignRevisionRequired)):
        writer.write_artifact_text("payload")


def test_promotion_requires_a_clean_worktree(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    finished = _finish(authority, attempt_id, host)
    assert promotion_acceptable(finished) is True
    assert promotion_acceptable(dict(finished, worktree_status_clean=False)) is False


def test_clean_and_stable_start_finish_succeeds(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    finished = _finish(authority, attempt_id, host)
    assert finished["worktree_status_clean"] is True
    assert promotion_acceptable(finished) is True


# ------------------------------- one hermetic SIF probe per phase (F1)


def _sif_commands(host: dict[str, Any]) -> list[list[str]]:
    return [c for c in host["runner"].calls if str(host["sif"]) in " ".join(c)]


LEGACY_PIP_FREEZE_TAIL = ["exec", "python", "-m", "pip", "freeze"]


def test_start_runs_exactly_one_command_touching_the_sif(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    commands = _sif_commands(host)
    assert len(commands) == 1
    assert probe_command_is_hermetic(commands[0])


def test_finish_runs_exactly_one_additional_sif_command(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    after_start = len(_sif_commands(host))
    _finish(authority, attempt_id, host)
    commands = _sif_commands(host)
    assert after_start == 1
    assert len(commands) == 2
    assert all(probe_command_is_hermetic(c) for c in commands)


def test_no_v3_command_matches_the_legacy_nonhermetic_pip_freeze(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    _finish(authority, attempt_id, host)
    for command in host["runner"].calls:
        assert command[1:] != [
            "exec", str(host["sif"]), "python", "-m", "pip", "freeze"
        ], command
        if str(host["sif"]) in " ".join(command):
            assert "/opt/venv/bin/python" in command, command
            assert not all(part in command for part in LEGACY_PIP_FREEZE_TAIL[1:])


def test_environment_and_envelope_share_the_hermetic_pip_digest(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    payload = _start(authority, attempt_id, host)
    digest = host["surface"]["pip_freeze_sha256"]
    assert payload["observed_environment_contract"]["pip_freeze_sha256"] == digest
    assert payload["pip_freeze_sha256"] == digest
    assert payload["expected_environment_contract"]["pip_freeze_sha256"] == digest


def test_failed_hermetic_probe_writes_no_receipt(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    host["surface"] = "not-json"
    with pytest.raises(emit.ReceiptError):
        _start(authority, attempt_id, host)
    assert not _written(authority, attempt_id).exists()


# ------------------------------- campaign authority git binding (F2)


def _finished(tmp_path: Path, host: dict[str, Any]):
    authority, attempt_id = _campaign(tmp_path, host)
    _start(authority, attempt_id, host)
    _finish(authority, attempt_id, host)
    return authority, attempt_id


@pytest.mark.parametrize("field", ["source_commit", "repository_tree_hash"])
def test_campaign_authority_rejects_drifted_source_identity(
    tmp_path: Path, host: dict[str, Any], field: str
) -> None:
    authority, attempt_id = _finished(tmp_path, host)
    path = _written(authority, attempt_id)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = "b" * 40
    path.write_text(_canonical(payload) + "\n", encoding="utf-8")
    writer = authority.worker(attempt_id, results_root=str(authority.results_root))
    with pytest.raises(ValidationReceiptError, match="source identity"):
        writer.write_artifact_text("payload")


@pytest.mark.parametrize("field", ["source_commit", "repository_tree_hash"])
def test_write_execution_receipt_rejects_drifted_source_identity(
    tmp_path: Path, host: dict[str, Any], field: str
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    payload = _start(authority, attempt_id, host)
    writer = authority.worker(attempt_id, results_root=str(authority.results_root))
    forged = dict(payload)
    forged[field] = "c" * 40
    with pytest.raises(ValidationReceiptError, match="source identity"):
        writer.write_execution_receipt(forged)


def test_write_execution_receipt_rejects_a_dirty_worktree_payload(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    payload = _start(authority, attempt_id, host)
    writer = authority.worker(attempt_id, results_root=str(authority.results_root))
    with pytest.raises(ValidationReceiptError, match="clean orchestration worktree"):
        writer.write_execution_receipt(dict(payload, worktree_status_clean=False))


def test_unmodified_finished_receipt_remains_accepted(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _finished(tmp_path, host)
    writer = authority.worker(attempt_id, results_root=str(authority.results_root))
    assert writer.write_artifact_text("payload").is_file()


# --------------- pip-freeze identity == publication semantics


def _publication_digest(text: str) -> str:
    """The exact GHCR publication procedure, reimplemented independently."""
    import hashlib as _h
    lines = sorted(line.strip() for line in text.splitlines() if line.strip())
    return "sha256:" + _h.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def test_probe_invokes_pip_freeze_with_all() -> None:
    from offshore_dl.campaigns.sif_runtime_probe import PROBE_SOURCE

    assert "'freeze','--all'" in PROBE_SOURCE.replace(" ", "")


def test_schema_v3_does_not_use_bare_pip_freeze() -> None:
    from offshore_dl.campaigns.sif_runtime_probe import PROBE_SOURCE

    compact = PROBE_SOURCE.replace(" ", "")
    assert "'pip','freeze']" not in compact
    assert "'pip','freeze','--all']" in compact


def test_probe_command_still_uses_the_isolated_interpreter(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    from offshore_dl.campaigns.sif_runtime_probe import build_probe_argv

    argv = build_probe_argv(runtime=host["binary"], sif_path=host["sif"])
    assert "/opt/venv/bin/python" in argv
    assert "-s" in argv
    assert probe_command_is_hermetic(argv)


def test_canonicalization_has_no_terminal_newline() -> None:
    import hashlib as _h

    text = "b==2\nA==1\n"
    body = "\n".join(sorted(["A==1", "b==2"])).encode("utf-8")
    assert canonical_pip_freeze_sha256(text) == (
        "sha256:" + _h.sha256(body).hexdigest()
    )
    with_newline = "sha256:" + _h.sha256(body + b"\n").hexdigest()
    assert canonical_pip_freeze_sha256(text) != with_newline


def test_canonicalization_matches_the_publication_procedure() -> None:
    listing = "wheel==0.45.1\npip==24.2\nnumpy==2.3.5\nsetuptools==75.1.0\n"
    assert canonical_pip_freeze_sha256(listing) == _publication_digest(listing)


def test_digest_is_order_and_blank_line_invariant() -> None:
    a = canonical_pip_freeze_sha256("A==1\nb==2\nc==3\n")
    b = canonical_pip_freeze_sha256("c==3\n\n  b==2  \n\nA==1")
    assert a == b


@pytest.mark.parametrize("pkg", ["pip==24.2", "setuptools==75.1.0", "wheel==0.45.1"])
def test_adding_or_removing_a_bootstrap_package_changes_the_digest(pkg: str) -> None:
    base = "numpy==2.3.5\ntorch==2.5.1\n"
    assert canonical_pip_freeze_sha256(base) != canonical_pip_freeze_sha256(
        base + pkg + "\n"
    )


def test_former_terminal_newline_algorithm_yields_a_different_digest() -> None:
    import hashlib as _h

    text = "numpy==2.3.5\ntorch==2.5.1\n"
    lines = sorted(line.strip() for line in text.splitlines() if line.strip())
    former = "sha256:" + _h.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
    assert canonical_pip_freeze_sha256(text) != former


def test_algorithm_identifier_is_explicit_and_single() -> None:
    from offshore_dl.campaigns import sif_runtime_probe as probe

    assert probe.PIP_FREEZE_IDENTITY_ALGORITHM == (
        "pip-freeze-all-sorted-nonempty-no-terminal-newline-v1"
    )
    source = Path(probe.__file__).read_text(encoding="utf-8")
    assert source.count("def canonical_pip_freeze_sha256") == 1


def test_start_and_finish_share_one_digest_and_algorithm(
    tmp_path: Path, host: dict[str, Any]
) -> None:
    authority, attempt_id = _campaign(tmp_path, host)
    start = _start(authority, attempt_id, host)
    finished = _finish(authority, attempt_id, host)
    digest = canonical_pip_freeze_sha256(host["pip_freeze"])
    for payload in (start, finished):
        assert payload["pip_freeze_sha256"] == digest
        assert payload["observed_environment_contract"]["pip_freeze_sha256"] == digest
        assert payload["expected_environment_contract"]["pip_freeze_sha256"] == digest
