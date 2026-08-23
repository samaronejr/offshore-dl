"""Fail-closed GCP execution identity tests.

Every transport, verifier, subprocess and clock is injected. No test reaches
metadata.google.internal, 169.254.169.254, a Google certificate endpoint, a
GPU, a container runtime or any network.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from offshore_dl.campaigns.execution_identity import (
    EXECUTION_IDENTITY_FIELDS,
    GOOGLE_ISSUERS,
    MEASUREMENT_SOURCES,
    METADATA_ROOT,
    CommandResult,
    ExecutionIdentityError,
    IdentityMismatchError,
    IdentityTokenError,
    IdentityVerifierProcessError,
    IdentityVerifierProtocolError,
    MetadataContractError,
    MetadataResponse,
    MetadataUnavailableError,
    RuntimeProbeError,
    SifGoogleTokenVerifier,
    StrictMetadataClient,
    canonical_audience,
    compare_execution_identity,
    execution_identity_sha256,
    expected_execution_identity,
    measure_execution_identity,
    normalize_accelerator_type,
    observe_metadata_identity,
    probe_compute_capability,
    probe_container_runtime,
    probe_gpu_inventory,
    sha256_text,
    verify_instance_identity,
)

SYNTHETIC_TOKEN = "synthetic.not.a.real.credential"
MANIFEST_SHA = f"sha256:{'a' * 64}"
AUDIENCE = canonical_audience(
    campaign_id="rrv1-canary_fc-20260813T120000Z",
    attempt_id="rrv1-canary_fc-20260813T120000Z/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-1",
    manifest_sha256=MANIFEST_SHA,
)


class FakeClock:
    def utc_now(self) -> str:
        return "2026-08-19T00:00:00Z"


class FakeTransport:
    def __init__(self, responses: dict[str, MetadataResponse] | None = None,
                 error: Exception | None = None) -> None:
        self.responses = responses or {}
        self.error = error
        self.calls: list[tuple[str, dict[str, str]]] = []

    def fetch(self, path: str, *, headers, timeout: float) -> MetadataResponse:
        self.calls.append((path, dict(headers)))
        if self.error is not None:
            raise self.error
        for key, response in self.responses.items():
            if key in path:
                if response.final_url == "ECHO":
                    return MetadataResponse(
                        response.status, response.headers, response.body, path
                    )
                return response
        return MetadataResponse(200, {"Metadata-Flavor": "Google"}, "ok", path)


def _ok(body: str, url: str) -> MetadataResponse:
    return MetadataResponse(200, {"Metadata-Flavor": "Google"}, body, url)


class FakeRunner:
    def __init__(self, table: dict[str, CommandResult]) -> None:
        self.table = table

    def run(self, argv) -> CommandResult:
        joined = " ".join(argv)
        for key, result in self.table.items():
            if key in joined:
                return result
        return CommandResult(1, "", "unexpected command")


def _gpu_runner(name: str = "NVIDIA L4", driver: str = "580.173.02",
                rows: int = 1, cap: str = "8.9",
                runtime_out: str = "apptainer version 1.5.3") -> FakeRunner:
    inventory = "\n".join(f"{name}, {driver}" for _ in range(rows))
    return FakeRunner({
        "--query-gpu=name,driver_version": CommandResult(0, inventory, ""),
        "--query-gpu=compute_cap": CommandResult(0, "\n".join([cap] * rows), ""),
        "--version": CommandResult(0, runtime_out, ""),
    })


def _claims(**over: Any) -> dict[str, Any]:
    engine = {
        "project_id": "synthetic-project",
        "zone": "synthetic-zone-a",
        "instance_id": "1234567890123456789",
        "instance_name": "synthetic-instance",
    }
    engine.update(over.pop("compute_engine", {}))
    claims = {
        "iss": "https://accounts.google.com",
        "aud": AUDIENCE,
        "google": {"compute_engine": engine},
    }
    claims.update(over)
    return claims


def _verifier(claims: dict[str, Any] | None = None, error: Exception | None = None):
    def verify(token: str, *, audience: str):
        if error is not None:
            raise error
        return claims if claims is not None else _claims()
    return verify


def _contract(binary: Path, validator_rel: str, **over: Any) -> dict[str, Any]:
    contract = {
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
        "container_runtime_binary_path": str(binary),
        "container_runtime_binary_sha256": _file_sha(binary),
        "technical_validator_path": validator_rel,
        "technical_validator_sha256": "",
    }
    contract.update(over)
    return contract


def _file_sha(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


@pytest.fixture()
def runtime_tree(tmp_path: Path) -> tuple[Path, Path, str]:
    binary = tmp_path / "opt" / "bin" / "apptainer"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"synthetic runtime binary")
    repo = tmp_path / "repo"
    (repo / "scripts" / "ci").mkdir(parents=True)
    (repo / "scripts" / "ci" / "validator.py").write_text("print(0)\n", encoding="utf-8")
    return binary, repo, "scripts/ci/validator.py"


# ---------------------------------------------------------------- audience


def test_audience_is_a_compact_urn_over_a_canonical_object() -> None:
    assert AUDIENCE.startswith("urn:offshore-dl:rrv1:")
    assert len(AUDIENCE.rsplit(":", 1)[1]) == 64


def test_audience_is_deterministic_and_bound_to_all_three_inputs() -> None:
    again = canonical_audience(
        campaign_id="rrv1-canary_fc-20260813T120000Z",
        attempt_id="rrv1-canary_fc-20260813T120000Z/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-1",
        manifest_sha256=MANIFEST_SHA,
    )
    assert again == AUDIENCE
    other = canonical_audience(
        campaign_id="rrv1-canary_fc-20260813T120000Z",
        attempt_id="rrv1-canary_fc-20260813T120000Z/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-2",
        manifest_sha256=MANIFEST_SHA,
    )
    assert other != AUDIENCE


@pytest.mark.parametrize("bad", ["", "not-a-hash", f"sha256:{'A' * 64}"])
def test_audience_rejects_malformed_manifest_hash(bad: str) -> None:
    with pytest.raises(ExecutionIdentityError):
        canonical_audience(campaign_id="c", attempt_id="a", manifest_sha256=bad)


# ------------------------------------------------------- metadata transport


def test_metadata_request_always_sends_the_google_flavor_header() -> None:
    transport = FakeTransport()
    StrictMetadataClient(transport).get("instance/machine-type")
    assert transport.calls[0][1] == {"Metadata-Flavor": "Google"}
    assert transport.calls[0][0].startswith(METADATA_ROOT)


def test_metadata_server_unavailable_fails() -> None:
    client = StrictMetadataClient(FakeTransport(error=OSError("no route")))
    with pytest.raises(MetadataUnavailableError):
        client.get("instance/machine-type")


def test_metadata_server_timeout_fails() -> None:
    client = StrictMetadataClient(FakeTransport(error=TimeoutError("timed out")))
    with pytest.raises(MetadataUnavailableError):
        client.get("instance/machine-type")


def test_metadata_server_redirect_fails() -> None:
    url = f"{METADATA_ROOT}instance/machine-type"
    transport = FakeTransport({"machine-type": MetadataResponse(
        200, {"Metadata-Flavor": "Google"}, "x", "http://evil.example/redirected")})
    with pytest.raises(MetadataContractError, match="redirect"):
        StrictMetadataClient(transport).get("instance/machine-type")
    assert url


def test_metadata_response_without_google_flavor_fails() -> None:
    transport = FakeTransport({"machine-type": MetadataResponse(
        200, {"Server": "emulated"}, "x",
        f"{METADATA_ROOT}instance/machine-type")})
    with pytest.raises(MetadataContractError, match="Metadata-Flavor"):
        StrictMetadataClient(transport).get("instance/machine-type")


def test_metadata_non_200_fails() -> None:
    transport = FakeTransport({"machine-type": MetadataResponse(
        404, {"Metadata-Flavor": "Google"}, "", f"{METADATA_ROOT}instance/machine-type")})
    with pytest.raises(MetadataUnavailableError):
        StrictMetadataClient(transport).get("instance/machine-type")


@pytest.mark.parametrize("path", ["/absolute", "../escape", "./here"])
def test_metadata_path_traversal_is_refused(path: str) -> None:
    with pytest.raises(MetadataContractError):
        StrictMetadataClient(FakeTransport()).get(path)


def test_machine_type_is_short_name_and_boot_image_keeps_full_resource_path() -> None:
    """Finding 7: boot_image must compare as the full reviewed resource path."""
    reviewed = (
        "projects/ml-images/global/images/"
        "common-cu129-ubuntu-2204-nvidia-580-v20260818"
    )
    transport = FakeTransport({
        "machine-type": _ok("projects/123/machineTypes/g2-standard-8",
                            f"{METADATA_ROOT}instance/machine-type"),
        "instance/image": _ok(reviewed, f"{METADATA_ROOT}instance/image"),
    })
    observed = observe_metadata_identity(StrictMetadataClient(transport))
    assert observed == {"machine_type": "g2-standard-8", "boot_image": reviewed}


# ----------------------------------------------------------- signed identity


def test_valid_signed_identity_returns_evidence_without_the_raw_token() -> None:
    evidence = verify_instance_identity(
        token=SYNTHETIC_TOKEN, audience=AUDIENCE, verifier=_verifier(),
        clock=FakeClock(), expected=_claims()["google"]["compute_engine"])
    serialized = json.dumps(evidence)
    assert SYNTHETIC_TOKEN not in serialized
    assert evidence["identity_token_sha256"] == sha256_text(SYNTHETIC_TOKEN)
    assert evidence["identity_token_verification_status"] == "verified"
    assert evidence["identity_token_audience"] == AUDIENCE


def test_identity_token_unavailable_fails() -> None:
    with pytest.raises(IdentityTokenError, match="unavailable"):
        verify_instance_identity(token="", audience=AUDIENCE, verifier=_verifier(),
                                 clock=FakeClock(), expected={})


@pytest.mark.parametrize("boom", [
    ValueError("Token signature is invalid"),
    ValueError("Token expired"),
    ValueError("Token used too early"),
])
def test_identity_token_verifier_failures_fail_closed(boom: Exception) -> None:
    with pytest.raises(IdentityTokenError, match="verification failed"):
        verify_instance_identity(token=SYNTHETIC_TOKEN, audience=AUDIENCE,
                                 verifier=_verifier(error=boom), clock=FakeClock(),
                                 expected={})


def test_identity_token_verification_failure_never_quotes_the_token() -> None:
    with pytest.raises(IdentityTokenError) as info:
        verify_instance_identity(
            token=SYNTHETIC_TOKEN, audience=AUDIENCE,
            verifier=_verifier(error=ValueError(f"bad token {SYNTHETIC_TOKEN}")),
            clock=FakeClock(), expected={})
    assert SYNTHETIC_TOKEN not in str(info.value)
    assert SYNTHETIC_TOKEN not in repr(info.value)


def _sif_verifier(
    result: CommandResult | Exception,
) -> tuple[SifGoogleTokenVerifier, list[tuple[list[str], str, float]]]:
    calls: list[tuple[list[str], str, float]] = []

    def run(argv, stdin: str, timeout: float) -> CommandResult:
        calls.append((list(argv), stdin, timeout))
        if isinstance(result, Exception):
            raise result
        return result

    return (
        SifGoogleTokenVerifier(
            runtime=Path("/usr/bin/apptainer"),
            sif_path=Path("/opt/rrv1/sif/offshore-dl_train.sif"),
            process_runner=run,
        ),
        calls,
    )


def test_sif_google_verifier_uses_stdin_and_returns_verified_claims() -> None:
    verifier, calls = _sif_verifier(CommandResult(0, json.dumps(_claims()), ""))

    claims = verifier(SYNTHETIC_TOKEN, audience=AUDIENCE)

    assert claims == _claims()
    assert len(calls) == 1
    argv, stdin, timeout = calls[0]
    assert json.loads(stdin) == {"audience": AUDIENCE, "token": SYNTHETIC_TOKEN}
    assert SYNTHETIC_TOKEN not in argv
    assert SYNTHETIC_TOKEN not in " ".join(argv)
    assert argv[:4] == ["/usr/bin/apptainer", "exec", "--no-home", "--cleanenv"]
    assert "/opt/rrv1/sif/offshore-dl_train.sif" in argv
    assert "/opt/venv/bin/python" in argv
    assert "clock_skew_in_seconds=30" in argv[-1]
    assert timeout == 60.0


def test_sif_google_verifier_unavailable_runtime_is_sanitized() -> None:
    verifier, _ = _sif_verifier(
        FileNotFoundError(f"runtime unavailable while handling {SYNTHETIC_TOKEN}")
    )

    with pytest.raises(IdentityVerifierProcessError, match="FileNotFoundError") as info:
        verifier(SYNTHETIC_TOKEN, audience=AUDIENCE)

    assert SYNTHETIC_TOKEN not in str(info.value)
    assert SYNTHETIC_TOKEN not in repr(info.value)


def test_sif_google_verifier_nonzero_status_discards_process_output() -> None:
    verifier, _ = _sif_verifier(
        CommandResult(23, SYNTHETIC_TOKEN, f"rejected {SYNTHETIC_TOKEN}")
    )

    with pytest.raises(IdentityVerifierProcessError, match="status 23") as info:
        verifier(SYNTHETIC_TOKEN, audience=AUDIENCE)

    assert SYNTHETIC_TOKEN not in str(info.value)
    assert SYNTHETIC_TOKEN not in repr(info.value)

    with pytest.raises(IdentityTokenError, match="status 23") as wrapped:
        verify_instance_identity(
            token=SYNTHETIC_TOKEN,
            audience=AUDIENCE,
            verifier=verifier,
            clock=FakeClock(),
            expected={},
        )
    assert SYNTHETIC_TOKEN not in str(wrapped.value)


def test_sif_google_verifier_malformed_output_is_sanitized() -> None:
    verifier, _ = _sif_verifier(
        CommandResult(0, f"not-json {SYNTHETIC_TOKEN}", "")
    )

    with pytest.raises(IdentityVerifierProtocolError, match="strict JSON") as info:
        verifier(SYNTHETIC_TOKEN, audience=AUDIENCE)

    assert SYNTHETIC_TOKEN not in str(info.value)
    assert SYNTHETIC_TOKEN not in repr(info.value)


def test_sif_google_verifier_claims_still_face_host_audience_check() -> None:
    verifier, _ = _sif_verifier(
        CommandResult(0, json.dumps(_claims(aud="wrong-audience")), "")
    )

    with pytest.raises(IdentityTokenError, match="audience"):
        verify_instance_identity(
            token=SYNTHETIC_TOKEN,
            audience=AUDIENCE,
            verifier=verifier,
            clock=FakeClock(),
            expected=_claims()["google"]["compute_engine"],
        )


@pytest.mark.parametrize("issuer", ["https://evil.example", "accounts.example.com", None])
def test_identity_token_issuer_invalid_fails(issuer: Any) -> None:
    with pytest.raises(IdentityTokenError, match="issuer"):
        verify_instance_identity(
            token=SYNTHETIC_TOKEN, audience=AUDIENCE,
            verifier=_verifier(_claims(iss=issuer)), clock=FakeClock(),
            expected=_claims()["google"]["compute_engine"])


def test_identity_token_audience_mismatch_fails() -> None:
    with pytest.raises(IdentityTokenError, match="audience"):
        verify_instance_identity(
            token=SYNTHETIC_TOKEN, audience=AUDIENCE,
            verifier=_verifier(_claims(aud="someone-else")), clock=FakeClock(),
            expected=_claims()["google"]["compute_engine"])


def test_non_full_format_token_fails() -> None:
    with pytest.raises(IdentityTokenError, match="full format"):
        verify_instance_identity(
            token=SYNTHETIC_TOKEN, audience=AUDIENCE,
            verifier=_verifier({"iss": "https://accounts.google.com", "aud": AUDIENCE}),
            clock=FakeClock(), expected={})


@pytest.mark.parametrize("field", ["project_id", "zone", "instance_id", "instance_name"])
def test_identity_token_claim_mismatch_fails(field: str) -> None:
    expected = dict(_claims()["google"]["compute_engine"])
    expected[field] = "different-value"
    with pytest.raises(IdentityMismatchError, match=field):
        verify_instance_identity(token=SYNTHETIC_TOKEN, audience=AUDIENCE,
                                 verifier=_verifier(), clock=FakeClock(),
                                 expected=expected)


@pytest.mark.parametrize("field", ["project_id", "zone", "instance_id", "instance_name"])
def test_identity_token_missing_core_claim_fails(field: str) -> None:
    engine = dict(_claims()["google"]["compute_engine"])
    del engine[field]
    with pytest.raises(IdentityTokenError, match=field):
        verify_instance_identity(
            token=SYNTHETIC_TOKEN, audience=AUDIENCE,
            verifier=_verifier(_claims(compute_engine={})
                               | {"google": {"compute_engine": engine}}),
            clock=FakeClock(), expected=_claims()["google"]["compute_engine"])


def test_google_issuers_are_the_only_accepted_issuers() -> None:
    assert GOOGLE_ISSUERS == frozenset(
        {"https://accounts.google.com", "accounts.google.com"})


# ------------------------------------------------------------- runtime probes


def test_gpu_inventory_counts_rows_and_normalizes_type() -> None:
    observed = probe_gpu_inventory(_gpu_runner(rows=2))
    assert observed == {"accelerator_type": "nvidia-l4", "accelerator_count": 2,
                        "driver_version": "580.173.02"}


def test_gpu_inventory_absent_fails() -> None:
    with pytest.raises(RuntimeProbeError):
        probe_gpu_inventory(FakeRunner({"--query-gpu=name": CommandResult(1, "", "no gpu")}))


def test_gpu_inventory_empty_rows_fail() -> None:
    with pytest.raises(RuntimeProbeError, match="no GPU rows"):
        probe_gpu_inventory(FakeRunner({"--query-gpu=name": CommandResult(0, "\n", "")}))


def test_heterogeneous_accelerators_fail() -> None:
    runner = FakeRunner({"--query-gpu=name": CommandResult(
        0, "NVIDIA L4, 580.173.02\nNVIDIA A100, 580.173.02", "")})
    with pytest.raises(RuntimeProbeError, match="heterogeneous"):
        probe_gpu_inventory(runner)


def test_inconsistent_driver_versions_fail() -> None:
    runner = FakeRunner({"--query-gpu=name": CommandResult(
        0, "NVIDIA L4, 580.173.02\nNVIDIA L4, 999.99.99", "")})
    with pytest.raises(RuntimeProbeError, match="driver"):
        probe_gpu_inventory(runner)


@pytest.mark.parametrize(("raw", "expected"), [
    ("NVIDIA L4", "nvidia-l4"),
    ("NVIDIA A100-SXM4-40GB", "nvidia-a100-sxm4-40gb"),
    ("Tesla T4", "nvidia-tesla-t4"),
])
def test_accelerator_normalization(raw: str, expected: str) -> None:
    assert normalize_accelerator_type(raw) == expected


def test_compute_capability_is_queried_live() -> None:
    assert probe_compute_capability(_gpu_runner()) == "8.9"


@pytest.mark.parametrize("out", ["", "not-a-number", "8.9\n7.5"])
def test_malformed_compute_capability_fails(out: str) -> None:
    with pytest.raises(RuntimeProbeError):
        probe_compute_capability(FakeRunner(
            {"--query-gpu=compute_cap": CommandResult(0, out, "")}))


def test_container_runtime_is_measured_from_the_actual_binary(
    runtime_tree: tuple[Path, Path, str]
) -> None:
    binary, _, _ = runtime_tree
    observed = probe_container_runtime(_gpu_runner(), executable_path=binary)
    assert observed["container_runtime"] == "apptainer"
    assert observed["container_runtime_version"] == "1.5.3"
    assert observed["container_runtime_binary_path"] == str(binary)
    assert observed["container_runtime_binary_sha256"] == _file_sha(binary)


def test_runtime_executable_missing_fails(tmp_path: Path) -> None:
    with pytest.raises(RuntimeProbeError, match="missing"):
        probe_container_runtime(_gpu_runner(), executable_path=tmp_path / "absent")


def test_runtime_executable_must_be_absolute() -> None:
    with pytest.raises(RuntimeProbeError, match="absolute"):
        probe_container_runtime(_gpu_runner(), executable_path=Path("relative/apptainer"))


def test_runtime_package_hash_does_not_substitute_for_binary_hash(
    runtime_tree: tuple[Path, Path, str]
) -> None:
    """The binary hash is measured from file bytes, never supplied by a caller."""
    binary, _, _ = runtime_tree
    observed = probe_container_runtime(_gpu_runner(), executable_path=binary)
    binary.write_bytes(b"tampered runtime binary")
    reobserved = probe_container_runtime(_gpu_runner(), executable_path=binary)
    assert observed["container_runtime_binary_sha256"] != reobserved[
        "container_runtime_binary_sha256"]


# --------------------------------------------------------- identity compare


def test_every_identity_field_has_exactly_one_measurement_rule() -> None:
    assert set(MEASUREMENT_SOURCES) == set(EXECUTION_IDENTITY_FIELDS)
    assert len(MEASUREMENT_SOURCES) == len(EXECUTION_IDENTITY_FIELDS)


def test_identity_hash_is_order_independent_but_value_sensitive() -> None:
    a = {f: str(i) for i, f in enumerate(EXECUTION_IDENTITY_FIELDS)}
    b = dict(reversed(list(a.items())))
    assert execution_identity_sha256(a) == execution_identity_sha256(b)
    c = dict(a, zone="elsewhere")
    assert execution_identity_sha256(c) != execution_identity_sha256(a)


def test_compare_reports_every_differing_field() -> None:
    a = {f: "x" for f in EXECUTION_IDENTITY_FIELDS}
    b = dict(a, zone="y", driver_version="z")
    assert compare_execution_identity(a, b) == ["driver_version", "zone"]


def test_expected_identity_requires_all_contract_fields() -> None:
    with pytest.raises(ExecutionIdentityError, match="missing identity fields"):
        expected_execution_identity({"project_id": "p"})


# -------------------------------------------------------- end-to-end measure


def _metadata_for(machine: str = "g2-standard-8",
                  image: str = "projects/p/global/images/synthetic-boot-image"):
    return FakeTransport({
        "identity": _ok(SYNTHETIC_TOKEN, "ECHO"),
        "machine-type": _ok(f"projects/1/machineTypes/{machine}",
                            f"{METADATA_ROOT}instance/machine-type"),
        "instance/image": _ok(image, f"{METADATA_ROOT}instance/image"),
    })


def test_measure_execution_identity_matches_a_consistent_host(
    runtime_tree: tuple[Path, Path, str]
) -> None:
    binary, repo, rel = runtime_tree
    contract = _contract(binary, rel)
    contract["technical_validator_sha256"] = _file_sha(repo / rel)
    observed, signed = measure_execution_identity(
        contract=contract,
        metadata_client=StrictMetadataClient(_metadata_for()),
        runner=_gpu_runner(), verifier=_verifier(), clock=FakeClock(),
        repository_root=repo, audience=AUDIENCE)
    assert compare_execution_identity(expected_execution_identity(contract), observed) == []
    assert signed["identity_token_verification_status"] == "verified"
    assert SYNTHETIC_TOKEN not in json.dumps({"observed": observed, "signed": signed})


@pytest.mark.parametrize(("machine", "image"), [
    ("wrong-machine-type", "projects/p/global/images/synthetic-boot-image"),
    ("g2-standard-8", "projects/p/global/images/wrong-boot-image"),
])
def test_metadata_mismatch_is_reported_as_identity_difference(
    runtime_tree: tuple[Path, Path, str], machine: str, image: str
) -> None:
    binary, repo, rel = runtime_tree
    contract = _contract(binary, rel)
    contract["technical_validator_sha256"] = _file_sha(repo / rel)
    observed, _ = measure_execution_identity(
        contract=contract,
        metadata_client=StrictMetadataClient(_metadata_for(machine, image)),
        runner=_gpu_runner(), verifier=_verifier(), clock=FakeClock(),
        repository_root=repo, audience=AUDIENCE)
    assert compare_execution_identity(expected_execution_identity(contract), observed)


def test_environment_variable_spoofing_cannot_satisfy_gcp_identity(
    runtime_tree: tuple[Path, Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No environment variable is consulted; identity comes from the signed token."""
    binary, repo, rel = runtime_tree
    for name in ("GCP_PROJECT_ID", "CLOUDSDK_CORE_PROJECT", "GCE_INSTANCE_ID",
                 "PROJECT_ID", "ZONE", "INSTANCE_ID", "INSTANCE_NAME"):
        monkeypatch.setenv(name, "attacker-controlled")
    contract = _contract(binary, rel)
    contract["technical_validator_sha256"] = _file_sha(repo / rel)
    observed, _ = measure_execution_identity(
        contract=contract,
        metadata_client=StrictMetadataClient(_metadata_for()),
        runner=_gpu_runner(), verifier=_verifier(), clock=FakeClock(),
        repository_root=repo, audience=AUDIENCE)
    assert observed["project_id"] == "synthetic-project"
    assert observed["instance_id"] == "1234567890123456789"


def test_non_gcp_metadata_emulation_cannot_satisfy_signed_identity(
    runtime_tree: tuple[Path, Path, str]
) -> None:
    """An emulated metadata endpoint still cannot forge a verifiable token."""
    binary, repo, rel = runtime_tree
    contract = _contract(binary, rel)
    with pytest.raises(IdentityTokenError):
        measure_execution_identity(
            contract=contract,
            metadata_client=StrictMetadataClient(_metadata_for()),
            runner=_gpu_runner(),
            verifier=_verifier(error=ValueError("Token signature is invalid")),
            clock=FakeClock(), repository_root=repo, audience=AUDIENCE)


def test_measurement_stops_before_probes_when_identity_fails(
    runtime_tree: tuple[Path, Path, str]
) -> None:
    binary, repo, rel = runtime_tree
    contract = _contract(binary, rel, project_id="a-different-project")
    runner = FakeRunner({})
    with pytest.raises(IdentityMismatchError):
        measure_execution_identity(
            contract=contract,
            metadata_client=StrictMetadataClient(_metadata_for()),
            runner=runner, verifier=_verifier(), clock=FakeClock(),
            repository_root=repo, audience=AUDIENCE)


# ------------------------------------------------------------- dependency


def test_google_auth_is_a_direct_dependency() -> None:
    root = Path(__file__).resolve().parents[1]
    assert 'google-auth>=2.56,<3' in (root / "pyproject.toml").read_text(encoding="utf-8")


def test_google_auth_verification_api_is_available_offline() -> None:
    import inspect

    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    signature = inspect.signature(id_token.verify_token)
    assert "audience" in signature.parameters
    assert "clock_skew_in_seconds" in signature.parameters
    assert hasattr(google_requests, "Request")


def test_module_does_not_use_the_forbidden_fetch_helper() -> None:
    from offshore_dl.campaigns import execution_identity

    source = Path(execution_identity.__file__).read_text(encoding="utf-8")
    assert "fetch_id_token" not in source
