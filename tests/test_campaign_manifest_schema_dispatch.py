"""Manifest schema-version dispatch and strict schema-v3 validation.

Schema v3 is validated structurally here but is deliberately NOT executable.
Every fixture is synthetic: no production campaign id, no real GCP identity, no
real dataset root, no real token, and no campaign directory outside pytest
temporary storage.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from offshore_dl.campaigns import (
    MANIFEST_SCHEMA_VERSION_V2,
    MANIFEST_SCHEMA_VERSION_V3,
    SUPPORTED_MANIFEST_SCHEMA_VERSIONS,
    CampaignManifest,
    CampaignManifestError,
    ManifestIntegrityError,
    ManifestSchemaNotActiveError,
    SchemaValidationError,
    UnsupportedManifestVenueError,
    validate_manifest_header,
)
from tests.test_campaign_manifest_v2_golden import (
    golden_v2_header,
    golden_v2_jobs,
)

SYNTHETIC_BINARY_SHA = f"sha256:{'c' * 64}"
SYNTHETIC_PACKAGE_SHA = f"sha256:{'d' * 64}"
SYNTHETIC_VALIDATOR_SHA = f"sha256:{'e' * 64}"


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256_text(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def synthetic_execution_contract(
    environment_contract_sha256: str, /, **overrides: object
) -> dict[str, object]:
    contract: dict[str, object] = {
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
        "driver_version": "000.000.00",
        "container_runtime": "apptainer",
        "container_runtime_version": "0.0.0",
        "container_runtime_binary_path": "/opt/synthetic/bin/apptainer",
        "container_runtime_binary_sha256": SYNTHETIC_BINARY_SHA,
        "container_runtime_package_sha256": SYNTHETIC_PACKAGE_SHA,
        "environment_contract_sha256": environment_contract_sha256,
        "technical_validator_path": "scripts/ci/synthetic_validator.py",
        "technical_validator_sha256": SYNTHETIC_VALIDATOR_SHA,
    }
    contract.update(overrides)
    return contract


def synthetic_v3_header(
    *, contract_overrides: dict[str, object] | None = None, **overrides: object
) -> dict[str, object]:
    header = golden_v2_header()
    header["manifest_schema_version"] = MANIFEST_SCHEMA_VERSION_V3
    contract = synthetic_execution_contract(
        str(header["environment_contract_sha256"]),
        **(contract_overrides or {}),
    )
    header["execution_contract"] = contract
    header["execution_contract_sha256"] = _sha256_text(_canonical(contract))
    header.update(overrides)
    return header


def _v3_header_with_contract(**contract_overrides: object) -> dict[str, object]:
    return synthetic_v3_header(contract_overrides=contract_overrides)


# --------------------------------------------------------------------------
# schema dispatch
# --------------------------------------------------------------------------


def test_supported_versions_are_exactly_two_and_three() -> None:
    assert SUPPORTED_MANIFEST_SCHEMA_VERSIONS == frozenset({2, 3})
    assert MANIFEST_SCHEMA_VERSION_V2 == 2
    assert MANIFEST_SCHEMA_VERSION_V3 == 3


def test_missing_schema_version_fails() -> None:
    header = golden_v2_header()
    del header["manifest_schema_version"]
    with pytest.raises(SchemaValidationError, match="manifest_schema_version"):
        validate_manifest_header(header)


@pytest.mark.parametrize("version", [True, False])
def test_bool_schema_version_fails(version: bool) -> None:
    header = golden_v2_header()
    header["manifest_schema_version"] = version
    with pytest.raises(SchemaValidationError, match="must be an integer"):
        validate_manifest_header(header)


@pytest.mark.parametrize("version", ["2", 2.0, None, [2], {"v": 2}])
def test_non_integer_schema_version_fails(version: object) -> None:
    header = golden_v2_header()
    header["manifest_schema_version"] = version
    with pytest.raises(SchemaValidationError, match="must be an integer"):
        validate_manifest_header(header)


@pytest.mark.parametrize("version", [0, 1, 4, 99, -3])
def test_unsupported_integer_schema_version_fails(version: int) -> None:
    header = golden_v2_header()
    header["manifest_schema_version"] = version
    with pytest.raises(SchemaValidationError, match="must be one of"):
        validate_manifest_header(header)


def test_version_two_dispatches_to_v2_validation() -> None:
    validated = validate_manifest_header(golden_v2_header())
    assert validated["manifest_schema_version"] == 2
    assert "execution_contract" not in validated


def test_version_three_dispatches_to_v3_validation() -> None:
    validated = validate_manifest_header(synthetic_v3_header())
    assert validated["manifest_schema_version"] == 3
    assert isinstance(validated["execution_contract"], dict)


# --------------------------------------------------------------------------
# v2 compatibility
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field", ["execution_contract", "execution_contract_sha256"]
)
def test_v2_rejects_v3_only_header_fields(field: str) -> None:
    header = golden_v2_header()
    header[field] = {} if field == "execution_contract" else f"sha256:{'0' * 64}"
    with pytest.raises(SchemaValidationError, match="additional fields"):
        validate_manifest_header(header)


def test_v2_environment_contract_field_set_is_unchanged() -> None:
    validated = validate_manifest_header(golden_v2_header())
    contract = validated["environment_contract"]
    assert isinstance(contract, dict)
    assert set(contract) == {"container_digest", "sif_sha256", "pip_freeze_sha256"}


def test_v2_create_and_load_remain_operational(tmp_path: Path) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", golden_v2_header(), golden_v2_jobs()
    )
    reloaded = CampaignManifest.load(authority.campaign_dir)
    assert reloaded.manifest()["header"]["manifest_schema_version"] == 2


# --------------------------------------------------------------------------
# v3 valid structure
# --------------------------------------------------------------------------


def test_valid_v3_header_passes_pure_validation() -> None:
    validated = validate_manifest_header(synthetic_v3_header())
    contract = validated["execution_contract"]
    assert isinstance(contract, dict)
    assert len(contract) == 21


def test_v3_environment_contract_remains_the_three_field_software_contract() -> None:
    validated = validate_manifest_header(synthetic_v3_header())
    contract = validated["environment_contract"]
    assert isinstance(contract, dict)
    assert set(contract) == {"container_digest", "sif_sha256", "pip_freeze_sha256"}


def test_execution_contract_does_not_duplicate_software_identity() -> None:
    validated = validate_manifest_header(synthetic_v3_header())
    contract = validated["execution_contract"]
    assert isinstance(contract, dict)
    for field in ("container_digest", "sif_sha256", "pip_freeze_sha256"):
        assert field not in contract


def test_key_order_only_change_preserves_contract_hash() -> None:
    header = synthetic_v3_header()
    contract = header["execution_contract"]
    assert isinstance(contract, dict)
    reordered = dict(reversed(list(contract.items())))
    assert list(reordered) != list(contract)
    header["execution_contract"] = reordered
    validated = validate_manifest_header(header)
    assert validated["execution_contract_sha256"] == _sha256_text(
        _canonical(contract)
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("zone", "another-zone-b"),
        ("instance_id", "9999999999999999999"),
        ("accelerator_count", 2),
        ("driver_version", "111.111.11"),
        ("container_runtime_binary_sha256", f"sha256:{'f' * 64}"),
    ],
)
def test_semantic_contract_change_changes_hash(field: str, value: object) -> None:
    baseline = synthetic_v3_header()
    changed = _v3_header_with_contract(**{field: value})
    assert changed["execution_contract_sha256"] != baseline["execution_contract_sha256"]
    validate_manifest_header(changed)


# --------------------------------------------------------------------------
# v3 required failures
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field", ["execution_contract", "execution_contract_sha256"]
)
def test_v3_missing_required_header_field_fails(field: str) -> None:
    header = synthetic_v3_header()
    del header[field]
    with pytest.raises(SchemaValidationError, match="missing fields"):
        validate_manifest_header(header)


def test_v3_additional_header_field_fails() -> None:
    header = synthetic_v3_header()
    header["unexpected_header_field"] = "x"
    with pytest.raises(SchemaValidationError, match="additional fields"):
        validate_manifest_header(header)


@pytest.mark.parametrize(
    "field",
    [
        "execution_contract_schema_version",
        "venue",
        "provider",
        "project_id",
        "zone",
        "instance_name",
        "instance_id",
        "machine_type",
        "accelerator_type",
        "accelerator_count",
        "compute_capability",
        "boot_image",
        "driver_version",
        "container_runtime",
        "container_runtime_version",
        "container_runtime_binary_path",
        "container_runtime_binary_sha256",
        "container_runtime_package_sha256",
        "environment_contract_sha256",
        "technical_validator_path",
        "technical_validator_sha256",
    ],
)
def test_v3_execution_contract_missing_each_field_fails(field: str) -> None:
    header = synthetic_v3_header()
    contract = header["execution_contract"]
    assert isinstance(contract, dict)
    del contract[field]
    header["execution_contract_sha256"] = _sha256_text(_canonical(contract))
    with pytest.raises(SchemaValidationError, match="missing fields"):
        validate_manifest_header(header)


@pytest.mark.parametrize(
    "field",
    ["container_digest", "sif_sha256", "pip_freeze_sha256", "boot_image_id", "extra"],
)
def test_v3_execution_contract_additional_field_fails(field: str) -> None:
    header = synthetic_v3_header()
    contract = header["execution_contract"]
    assert isinstance(contract, dict)
    contract[field] = "x"
    header["execution_contract_sha256"] = _sha256_text(_canonical(contract))
    with pytest.raises(SchemaValidationError, match="additional fields"):
        validate_manifest_header(header)


@pytest.mark.parametrize("version", [0, 2, True, "1", None, 1.0])
def test_v3_execution_contract_schema_version_must_be_one(version: object) -> None:
    with pytest.raises(SchemaValidationError, match="schema_version must be 1"):
        validate_manifest_header(
            _v3_header_with_contract(execution_contract_schema_version=version)
        )


@pytest.mark.parametrize("venue", ["local", "hpc", "aws", "", None])
def test_v3_non_gcp_venue_raises_typed_error(venue: object) -> None:
    with pytest.raises(UnsupportedManifestVenueError, match="venue must be gcp"):
        validate_manifest_header(_v3_header_with_contract(venue=venue))


def test_unsupported_venue_error_is_a_schema_validation_error() -> None:
    assert issubclass(UnsupportedManifestVenueError, SchemaValidationError)


@pytest.mark.parametrize("provider", ["aws", "google", "", None, "Google-Cloud"])
def test_v3_provider_mismatch_fails(provider: object) -> None:
    with pytest.raises(SchemaValidationError, match="provider must be google-cloud"):
        validate_manifest_header(_v3_header_with_contract(provider=provider))


@pytest.mark.parametrize("count", [True, False, 0, -1, "1", 1.0, None])
def test_v3_accelerator_count_must_be_a_positive_integer(count: object) -> None:
    with pytest.raises(SchemaValidationError, match="accelerator_count"):
        validate_manifest_header(_v3_header_with_contract(accelerator_count=count))


@pytest.mark.parametrize(
    "field",
    [
        "project_id",
        "zone",
        "instance_name",
        "instance_id",
        "machine_type",
        "accelerator_type",
        "compute_capability",
        "boot_image",
        "driver_version",
        "container_runtime",
        "container_runtime_version",
    ],
)
@pytest.mark.parametrize("value", [None, "", 7])
def test_v3_required_strings_reject_null_empty_and_non_string(
    field: str, value: object
) -> None:
    with pytest.raises(SchemaValidationError, match=field):
        validate_manifest_header(_v3_header_with_contract(**{field: value}))


@pytest.mark.parametrize(
    "path",
    [
        None,
        "",
        "relative/apptainer",
        "/opt/./bin/apptainer",
        "/opt/../bin/apptainer",
        "/opt//bin/apptainer",
        "/opt/bin/apptainer/",
        "~/bin/apptainer",
        "C:\\bin\\apptainer",
        "/opt/bin/app\x00tainer",
    ],
)
def test_v3_container_runtime_binary_path_rejects_unsafe_values(path: object) -> None:
    with pytest.raises(SchemaValidationError, match="container_runtime_binary_path"):
        validate_manifest_header(
            _v3_header_with_contract(container_runtime_binary_path=path)
        )


@pytest.mark.parametrize(
    "field",
    [
        "container_runtime_binary_sha256",
        "container_runtime_package_sha256",
        "technical_validator_sha256",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        f"sha256:{'C' * 64}",
        f"sha256:{'c' * 63}",
        f"SHA256:{'c' * 64}",
        "c" * 64,
        f"sha256:{'g' * 64}",
    ],
)
def test_v3_sha256_fields_reject_malformed_values(field: str, value: object) -> None:
    with pytest.raises(SchemaValidationError, match=field):
        validate_manifest_header(_v3_header_with_contract(**{field: value}))


@pytest.mark.parametrize(
    "path",
    [
        None,
        "",
        "/absolute/validator.py",
        "../validator.py",
        "scripts/../validator.py",
        "./validator.py",
        "scripts\\validator.py",
        "~/validator.py",
    ],
)
def test_v3_technical_validator_path_rejects_unsafe_values(path: object) -> None:
    with pytest.raises(SchemaValidationError, match="technical_validator_path"):
        validate_manifest_header(
            _v3_header_with_contract(technical_validator_path=path)
        )


def test_v3_environment_contract_reference_mismatch_fails() -> None:
    with pytest.raises(
        SchemaValidationError, match="environment_contract_sha256 does not match"
    ):
        validate_manifest_header(
            _v3_header_with_contract(environment_contract_sha256=f"sha256:{'0' * 64}")
        )


def test_v3_environment_contract_canonical_hash_mismatch_fails() -> None:
    """Header hash and contract-reference agree with each other but not the data."""
    header = synthetic_v3_header()
    contract = header["environment_contract"]
    assert isinstance(contract, dict)
    contract["pip_freeze_sha256"] = f"sha256:{'9' * 64}"
    with pytest.raises(SchemaValidationError, match="environment_contract_sha256"):
        validate_manifest_header(header)


def test_v3_execution_contract_hash_mismatch_fails() -> None:
    header = synthetic_v3_header()
    header["execution_contract_sha256"] = f"sha256:{'1' * 64}"
    with pytest.raises(
        SchemaValidationError,
        match="execution_contract_sha256 does not match execution_contract",
    ):
        validate_manifest_header(header)


# --------------------------------------------------------------------------
# activation safety
# --------------------------------------------------------------------------


def test_pure_v3_validation_succeeds_without_creating_anything(tmp_path: Path) -> None:
    validate_manifest_header(synthetic_v3_header())
    assert list(tmp_path.iterdir()) == []


def _write_canonical_v3_manifest(
    tmp_path: Path, header: dict[str, object] | None = None
) -> Path:
    """Build a canonical schema-v3 manifest document from the v2 golden plan."""
    campaign = tmp_path / "v2source"
    authority = CampaignManifest.create(
        campaign, golden_v2_header(), golden_v2_jobs()
    )
    payload = json.loads(authority.manifest_path.read_text(encoding="utf-8"))
    payload["header"] = synthetic_v3_header() if header is None else header
    plan = {"header": payload["header"], "cells": payload["cells"]}
    payload["content_hash"] = _sha256_text(_canonical(plan))

    target = tmp_path / "v3campaign"
    target.mkdir()
    (target / "manifest.json").write_text(
        f"{_canonical(payload)}\n", encoding="utf-8"
    )
    return target


def test_create_with_v3_header_is_available_once_integration_is_present(
    tmp_path: Path,
) -> None:
    """PR D2 activates schema 3; PR B deliberately blocked it."""
    authority = CampaignManifest.create(
        tmp_path / "campaign", synthetic_v3_header(), golden_v2_jobs()
    )
    header = authority.manifest()["header"]
    assert header["manifest_schema_version"] == 3
    assert isinstance(header["execution_contract"], dict)


def test_load_of_canonical_v3_document_is_available(tmp_path: Path) -> None:
    target = _write_canonical_v3_manifest(tmp_path)
    authority = CampaignManifest.load(target)
    assert authority.manifest()["header"]["manifest_schema_version"] == 3


def test_activation_block_still_fires_when_integration_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fail-closed gate remains, keyed on real receipt-v3 integration."""
    from offshore_dl.campaigns import manifest as manifest_module

    monkeypatch.setattr(
        manifest_module, "_schema_v3_integration_available", lambda: False
    )
    campaign = tmp_path / "campaign"
    with pytest.raises(ManifestSchemaNotActiveError, match="not active"):
        CampaignManifest.create(campaign, synthetic_v3_header(), golden_v2_jobs())
    assert not (campaign / "manifest.json").exists()


def test_v3_authority_rejects_a_schema_two_execution_receipt(tmp_path: Path) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", synthetic_v3_header(), golden_v2_jobs()
    )
    attempt_id = str(authority.manifest()["cells"][0]["cell_id"]) + "/attempt-1"
    writer = authority.worker(
        attempt_id, results_root=str(authority.results_root)
    )
    writer.execution_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    attempt = authority.attempt(attempt_id)
    writer.execution_receipt_path.write_text(
        _canonical(
            {
                "receipt_schema_version": 2,
                "manifest_hash": authority.content_hash,
                "cell_id": attempt["cell_id"],
                "attempt_id": attempt["attempt_id"],
                "attempt_number": attempt["attempt_number"],
                "results_root": str(writer.results_root),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    from offshore_dl.campaigns import ValidationReceiptError

    with pytest.raises(ValidationReceiptError, match="schema-3 execution receipt"):
        writer.write_artifact_text("payload")


def test_not_active_error_is_not_a_schema_validation_error() -> None:
    """The activation block must not be swallowed by schema error handling."""
    assert not issubclass(ManifestSchemaNotActiveError, SchemaValidationError)
    assert not issubclass(ManifestSchemaNotActiveError, ManifestIntegrityError)


# --------------------------------------------------------------------------
# error hierarchy
#
# typing.final is not enforced at runtime, so a @final base with a subclass
# still passes every behavioural test. These declaration-level assertions are
# the only thing that catches it.
# --------------------------------------------------------------------------


def test_schema_validation_error_base_is_extensible() -> None:
    assert getattr(SchemaValidationError, "__final__", False) is False


def test_unsupported_venue_error_remains_a_schema_validation_subtype() -> None:
    assert issubclass(
        UnsupportedManifestVenueError,
        SchemaValidationError,
    )


def test_unsupported_venue_error_remains_a_final_leaf() -> None:
    assert (
        getattr(
            UnsupportedManifestVenueError,
            "__final__",
            False,
        )
        is True
    )


def test_not_active_error_remains_outside_schema_validation_hierarchy() -> None:
    assert not issubclass(ManifestSchemaNotActiveError, SchemaValidationError)
    assert ManifestSchemaNotActiveError.__mro__[1] is CampaignManifestError


@pytest.mark.parametrize("venue", ["local", "hpc"])
def test_pure_validation_of_non_gcp_venue_raises_exactly_the_venue_error(
    venue: str,
) -> None:
    with pytest.raises(UnsupportedManifestVenueError) as info:
        validate_manifest_header(_v3_header_with_contract(venue=venue))
    assert type(info.value) is UnsupportedManifestVenueError


def test_load_of_non_gcp_v3_manifest_wraps_the_venue_error_as_cause(
    tmp_path: Path,
) -> None:
    """Wrapping only works because the venue error is a SchemaValidationError."""
    header = _v3_header_with_contract(venue="hpc")
    target = _write_canonical_v3_manifest(tmp_path, header)

    with pytest.raises(ManifestIntegrityError) as info:
        CampaignManifest.load(target)

    assert type(info.value) is ManifestIntegrityError
    assert type(info.value.__cause__) is UnsupportedManifestVenueError
    assert "venue must be gcp" in str(info.value.__cause__)


# --------------------------------------------------------------------------
# error / API surface
# --------------------------------------------------------------------------


def test_new_typed_errors_are_importable_from_the_package() -> None:
    from offshore_dl import campaigns

    for name in (
        "ManifestSchemaNotActiveError",
        "UnsupportedManifestVenueError",
        "validate_manifest_header",
        "MANIFEST_SCHEMA_VERSION_V2",
        "MANIFEST_SCHEMA_VERSION_V3",
        "SUPPORTED_MANIFEST_SCHEMA_VERSIONS",
    ):
        assert hasattr(campaigns, name), name
        assert name in campaigns.__all__, name


def test_no_existing_public_export_disappeared() -> None:
    from offshore_dl import campaigns

    previously_public = {
        "AttemptWriter",
        "CampaignManifest",
        "CampaignManifestError",
        "CampaignRevisionRequired",
        "CommittedTransitionError",
        "ControllerLease",
        "ControllerLeaseError",
        "FreezeError",
        "IllegalTransitionError",
        "LedgerIntegrityError",
        "ManifestImmutableError",
        "ManifestIntegrityError",
        "SchemaValidationError",
        "UnknownJobError",
        "ValidationReceiptError",
        "WorkerPathError",
        "load_validator_receipt",
    }
    assert previously_public <= set(campaigns.__all__)
    for name in previously_public:
        assert hasattr(campaigns, name), name
