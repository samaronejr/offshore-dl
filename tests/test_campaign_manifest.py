from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path, PurePosixPath

import pytest

from offshore_dl.campaigns.manifest import (
    CampaignRevisionRequired,
    CampaignManifest,
    ControllerLeaseError,
    FreezeError,
    IllegalTransitionError,
    LedgerIntegrityError,
    ManifestImmutableError,
    ManifestIntegrityError,
    SchemaValidationError,
    UnknownJobError,
    ValidationReceiptError,
    WorkerPathError,
    load_validator_receipt,
)


CAMPAIGN_ID = "rrv1-canary_fc-20260813T120000Z"
CREATED_UTC = "2026-08-13T12:00:00Z"
RECEIPT_HASH = f"sha256:{'a' * 64}"
ARTIFACT_HASH = f"sha256:{'b' * 64}"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _header() -> dict[str, object]:
    contract = _environment_contract()
    return {
        "manifest_schema_version": 2,
        "campaign_id": CAMPAIGN_ID,
        "family": "canary_fc",
        "source_commit": "c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86",
        "repository_tree_hash": "dd4d9f2126f208e00113ae953ad74ffa3b232123",
        "created_utc": CREATED_UTC,
        "created_by": "pytest",
        "results_root": f"/tmp/offshore-dl-tests/{CAMPAIGN_ID}/artifacts",
        "dataset_fingerprints": {"ganymede": "sha256:dataset"},
        "notes": "deterministic fixture",
        "controller_id": "controller-a",
        "campaign_revision": 1,
        "supersedes_campaign_id": None,
        "revision_reason": None,
        "environment_contract": contract,
        "environment_contract_sha256": "sha256:"
        + hashlib.sha256(_canonical(contract).encode("utf-8")).hexdigest(),
    }


def _job(**overrides: object) -> dict[str, object]:
    job: dict[str, object] = {
        "dataset": "ganymede",
        "dataset_fingerprint": "sha256:dataset",
        "model": "lstm",
        "task": "forecasting",
        "horizon": 7,
        "well_mode": "multi_well",
        "selected_well": None,
        "selected_well_token": None,
        "seed": 42,
        "param_identity": "sha256:params",
        "preprocessing_profile": "A0_current_baseline",
        "config_hash": "sha256:config",
        "artifact_relpath": "result.json",
        "validator": "forecasting_v1",
    }
    job.update(overrides)
    return job


def _environment_contract(**overrides: object) -> dict[str, object]:
    contract: dict[str, object] = {
        "container_digest": None,
        "sif_sha256": None,
        "pip_freeze_sha256": RECEIPT_HASH,
    }
    contract.update(overrides)
    return contract


def _v2_header(tmp_path: Path, **overrides: object) -> dict[str, object]:
    header = _header()
    header.update(
        {
            "results_root": str(
                tmp_path / "rrv1" / "campaigns" / CAMPAIGN_ID / "artifacts"
            ),
        }
    )
    header.update(overrides)
    return header


def _v2_job(**overrides: object) -> dict[str, object]:
    job = _job()
    job.update(overrides)
    return job


def _v2_authority(tmp_path: Path, **job_overrides: object) -> CampaignManifest:
    return CampaignManifest.create(
        tmp_path / "campaign", _v2_header(tmp_path), [_v2_job(**job_overrides)]
    )


def _write_valid_execution_receipt(
    authority: CampaignManifest,
    attempt_id: str,
) -> None:
    attempt = authority.attempt(attempt_id)
    contract = _environment_contract()
    authority.worker(attempt_id, results_root=authority.results_root).write_execution_receipt(
        {
            "manifest_hash": authority.content_hash,
            "cell_id": attempt["cell_id"],
            "attempt_id": attempt["attempt_id"],
            "attempt_number": attempt["attempt_number"],
            "results_root": str(authority.results_root),
            "environment_contract_sha256": "sha256:"
            + hashlib.sha256(_canonical(contract).encode("utf-8")).hexdigest(),
            **contract,
        }
    )


JOB_ID = (
    f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-1"
)
STATES = (
    "planned",
    "submitted",
    "running",
    "completed_unvalidated",
    "failed_environment",
    "failed_execution",
    "excluded_by_contract",
    "cancelled",
)
PREFIXES = {
    "planned": (),
    "submitted": ("submitted",),
    "running": ("submitted", "running"),
    "completed_unvalidated": ("submitted", "running", "completed_unvalidated"),
    "failed_environment": ("submitted", "failed_environment"),
    "failed_execution": ("submitted", "running", "failed_execution"),
    "excluded_by_contract": ("excluded_by_contract",),
    "cancelled": ("cancelled",),
}
SAME_ATTEMPT_LEGAL = {
    ("planned", "submitted"),
    ("planned", "excluded_by_contract"),
    ("planned", "cancelled"),
    ("submitted", "running"),
    ("submitted", "cancelled"),
    ("submitted", "failed_environment"),
    ("running", "completed_unvalidated"),
    ("running", "failed_environment"),
    ("running", "failed_execution"),
    ("running", "cancelled"),
}
ILLEGAL_SAME_ATTEMPT = tuple(
    (source, target)
    for source, target in product(STATES, repeat=2)
    if (source, target) not in SAME_ATTEMPT_LEGAL
)


def _reason(target: str) -> dict[str, str]:
    codes = {
        "submitted": "submitted",
        "running": "started",
        "completed_unvalidated": "artifact_written",
        "failed_environment": "environment(cuda_probe)",
        "failed_execution": "execution_error(RuntimeError)",
        "excluded_by_contract": "model_unavailable",
        "cancelled": "cancelled",
    }
    return {"code": codes[target], "text": f"move to {target}"}


def _advance(authority: CampaignManifest, target: str) -> None:
    if target == "submitted":
        _write_valid_execution_receipt(authority, JOB_ID)
    with authority.acquire_controller("controller-a") as lease:
        if target in {"complete", "invalid"}:
            authority.validator_verdict(
                JOB_ID,
                verdict=target,
                receipt_hash=RECEIPT_HASH,
                lease=lease,
                reason={
                    "code": (
                        "validator_accept"
                        if target == "complete"
                        else "validator_reject(schema_rule)"
                    ),
                    "text": f"validator verdict {target}",
                },
                ts="2026-08-13T12:04:00Z",
            )
            return
        authority.transition(
            JOB_ID,
            target,
            lease=lease,
            reason=_reason(target),
            environment_contract=(
                _environment_contract() if target in {"submitted", "running"} else None
            ),
            evidence_hash=(
                ARTIFACT_HASH if target == "completed_unvalidated" else None
            ),
            ts="2026-08-13T12:03:00Z",
        )


def test_plan_is_canonical_and_hash_deterministic_across_directories(
    tmp_path: Path,
) -> None:
    first = CampaignManifest.create(tmp_path / "first", _v2_header(tmp_path), [_job()])
    second = CampaignManifest.create(tmp_path / "second", _v2_header(tmp_path), [_job()])

    first_payload = json.loads(first.manifest_path.read_text(encoding="utf-8"))
    second_payload = json.loads(second.manifest_path.read_text(encoding="utf-8"))

    assert first_payload == second_payload
    assert first_payload["content_hash"] == second_payload["content_hash"]
    assert set(first.campaign_dir.iterdir()) == {
        first.manifest_path,
        first.events_path,
        first.state_path,
        first.controller_state_path,
        first.controller_lock_path,
    }
    assert first.validated_jobs() == []


@pytest.mark.parametrize(
    ("prefix", "target"),
    [
        ((), "submitted"),
        ((), "excluded_by_contract"),
        ((), "cancelled"),
        (("submitted",), "running"),
        (("submitted",), "cancelled"),
        (("submitted",), "failed_environment"),
        (("submitted", "running"), "completed_unvalidated"),
        (("submitted", "running"), "failed_environment"),
        (("submitted", "running"), "failed_execution"),
        (("submitted", "running"), "cancelled"),
    ],
    ids=[
        "plan-submit",
        "plan-exclude",
        "plan-cancel",
        "submit-run",
        "submit-cancel",
        "submit-environment-failure",
        "run-complete",
        "run-environment-failure",
        "run-execution-failure",
        "run-cancel",
    ],
)
def test_every_legal_same_attempt_transition(
    tmp_path: Path,
    prefix: tuple[str, ...],
    target: str,
) -> None:
    authority = CampaignManifest.create(tmp_path / target, _v2_header(tmp_path), [_job()])
    for step in prefix:
        _advance(authority, step)

    _advance(authority, target)

    assert authority.job(JOB_ID)["execution_state"] == target


@pytest.mark.parametrize(
    ("source", "target"),
    ILLEGAL_SAME_ATTEMPT,
    ids=[f"{source}-to-{target}" for source, target in ILLEGAL_SAME_ATTEMPT],
)
def test_every_illegal_same_attempt_transition_raises_typed_error(
    tmp_path: Path,
    source: str,
    target: str,
) -> None:
    authority = CampaignManifest.create(
        tmp_path / f"{source}-to-{target}", _v2_header(tmp_path), [_job()]
    )
    for step in PREFIXES[source]:
        _advance(authority, step)

    with authority.acquire_controller("controller-a") as lease:
        with pytest.raises(IllegalTransitionError):
            authority.transition(
                JOB_ID,
                target,
                lease=lease,
                reason={"code": "illegal_test", "text": "must be rejected"},
                environment_contract=_environment_contract(),
                ts="2026-08-13T12:05:00Z",
            )


@pytest.mark.parametrize(
    "source",
    [state for state in STATES if state != "completed_unvalidated"],
)
def test_validator_cannot_enter_validated_from_any_other_state(
    tmp_path: Path,
    source: str,
) -> None:
    authority = CampaignManifest.create(tmp_path / source, _v2_header(tmp_path), [_job()])
    for step in PREFIXES[source]:
        _advance(authority, step)

    with authority.acquire_controller("controller-a") as lease:
        with pytest.raises(IllegalTransitionError):
            authority.validator_verdict(
                JOB_ID,
                verdict="complete",
                receipt_hash=RECEIPT_HASH,
                lease=lease,
                reason={"code": "validator_accept", "text": "wrong source"},
                ts="2026-08-13T12:05:00Z",
            )


def test_validator_verdict_appends_exactly_one_receipt_event_and_unlocks_access(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])
    for step in ("submitted", "running", "completed_unvalidated"):
        _advance(authority, step)
    assert authority.validated_jobs() == []

    _advance(authority, "complete")

    events = [
        json.loads(line)
        for line in authority.events_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(events) == 6
    assert set(events[-1]) == {
        "event_type",
        "ts",
        "cell_id",
        "attempt_id",
        "attempt_number",
        "controller_id",
        "controller_epoch",
        "from_state",
        "to_state",
        "reason",
        "evidence_hash",
    }
    assert events[-1]["evidence_hash"] == RECEIPT_HASH
    assert [row["attempt_id"] for row in authority.validated_jobs()] == [JOB_ID]


@pytest.mark.parametrize(
    ("terminal_state", "prefix"),
    [
        ("failed_environment", ("submitted", "failed_environment")),
        ("failed_execution", ("submitted", "running", "failed_execution")),
        ("invalid", ("submitted", "running", "completed_unvalidated", "invalid")),
    ],
)
def test_retry_creates_a_new_planned_attempt_and_preserves_history(
    tmp_path: Path,
    terminal_state: str,
    prefix: tuple[str, ...],
) -> None:
    authority = CampaignManifest.create(
        tmp_path / terminal_state, _v2_header(tmp_path), [_job()]
    )
    for step in prefix:
        _advance(authority, step)

    with authority.acquire_controller("controller-a") as lease:
        retried = authority.retry(
            JOB_ID,
            lease=lease,
            reason={"code": "retry_authorized", "text": "new attempt"},
            environment_contract=_environment_contract(),
            ts="2026-08-13T12:06:00Z",
        )

    prior = authority.job(JOB_ID)
    if terminal_state == "invalid":
        assert prior["execution_state"] == "completed_unvalidated"
        assert prior["validation_state"] == "invalid"
    else:
        assert prior["execution_state"] == terminal_state
    assert retried["attempt_id"] == JOB_ID.removesuffix("attempt-1") + "attempt-2"
    assert retried["execution_state"] == "planned"
    assert retried["timestamps"]["planned"] == "2026-08-13T12:06:00Z"


def test_state_rebuild_resumes_after_derived_view_is_lost(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])
    for step in ("submitted", "running"):
        _advance(authority, step)
    authority.state_path.unlink()

    resumed = CampaignManifest.load(authority.campaign_dir)

    assert resumed.job(JOB_ID)["execution_state"] == "running"
    assert resumed.state()["event_count"] == 3


def test_ledger_deletion_is_detected_from_last_derived_prefix(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])
    _advance(authority, "submitted")
    authority.events_path.write_text("", encoding="utf-8")

    with pytest.raises(LedgerIntegrityError, match="deletion"):
        authority.state()


def test_reconcile_uses_artifacts_but_never_auto_validates_receipts(
    tmp_path: Path,
) -> None:
    header = _v2_header(tmp_path)
    results_root = tmp_path / "rrv1" / "campaigns" / CAMPAIGN_ID / "artifacts"
    header["results_root"] = str(results_root)
    second_job_id = (
        f"{CAMPAIGN_ID}/ganymede/tcn/forecasting/7/multi_well/na/42/attempt-1"
    )
    authority = CampaignManifest.create(
        tmp_path / "campaign",
        header,
        [
            _job(),
            _job(
                model="tcn",
                artifact_relpath="result.json",
            ),
        ],
    )
    for job_id in (JOB_ID, second_job_id):
        _write_valid_execution_receipt(authority, job_id)
    with authority.acquire_controller("controller-a") as lease:
        for job_id in (JOB_ID, second_job_id):
            authority.transition(
                job_id,
                "submitted",
                lease=lease,
                reason=_reason("submitted"),
                environment_contract=_environment_contract(),
                ts="2026-08-13T12:01:00Z",
            )
            authority.transition(
                job_id,
                "running",
                lease=lease,
                reason=_reason("running"),
                environment_contract=_environment_contract(),
                ts="2026-08-13T12:02:00Z",
            )
        writer = authority.worker(JOB_ID, results_root=results_root)
        _write_valid_execution_receipt(authority, JOB_ID)
        writer.write_artifact_payload(
            {
                "results_root": str(results_root),
                "cell_id": JOB_ID.removesuffix("/attempt-1"),
                "attempt_id": JOB_ID,
                "selected_well": None,
                "selected_well_token": None,
                "metric": 1,
            }
        )
        receipt = writer.write_validator_receipt(
            {
                "attempt_id": JOB_ID,
                "cell_id": JOB_ID.removesuffix("/attempt-1"),
                "verdict": "complete",
                "results_root": str(results_root),
            }
        )
        report = authority.reconcile(
            live_attempt_ids=set(),
            lease=lease,
            ts="2026-08-13T12:07:00Z",
        )

    assert authority.job(JOB_ID)["execution_state"] == "completed_unvalidated"
    orphan = authority.job(second_job_id)
    assert orphan["execution_state"] == "failed_execution"
    assert orphan["failure_reason"]["code"] == "orphaned"
    assert authority.validated_jobs() == []
    assert report["pending_validator_receipts"] == [str(receipt)]


def test_freeze_fails_closed_with_offending_cells_then_marks_complete(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])

    with pytest.raises(FreezeError) as error:
        authority.freeze()
    assert error.value.offending_cells == (JOB_ID.removesuffix("/attempt-1"),)

    _advance(authority, "excluded_by_contract")
    frozen = authority.freeze()

    assert frozen["frozen"] is True
    assert frozen["campaign_status"] == "complete"


def test_manifest_is_immutable_and_content_hash_detects_tampering(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])
    with pytest.raises(ManifestImmutableError):
        CampaignManifest.create(authority.campaign_dir, _v2_header(tmp_path), [_job()])
    payload = json.loads(authority.manifest_path.read_text(encoding="utf-8"))
    payload["header"]["notes"] = "tampered"
    authority.manifest_path.write_text(_canonical(payload), encoding="utf-8")

    with pytest.raises(ManifestIntegrityError, match="hash mismatch"):
        authority.state()


def test_nonfinite_values_are_rejected_before_any_json_is_published(
    tmp_path: Path,
) -> None:
    header = _v2_header(tmp_path)
    header["notes"] = float("nan")

    with pytest.raises(SchemaValidationError):
        CampaignManifest.create(tmp_path / "campaign", header, [_job()])
    assert not (tmp_path / "campaign/manifest.json").exists()


def test_rehashed_manifest_with_invalid_schema_is_rejected_on_load(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])
    payload = json.loads(authority.manifest_path.read_text(encoding="utf-8"))
    payload["header"]["manifest_schema_version"] = 1
    plan = {"header": payload["header"], "cells": payload["cells"]}
    payload["content_hash"] = (
        "sha256:" + hashlib.sha256(_canonical(plan).encode("utf-8")).hexdigest()
    )
    authority.manifest_path.write_text(f"{_canonical(payload)}\n", encoding="utf-8")

    with pytest.raises(ManifestIntegrityError, match="schema"):
        CampaignManifest.load(authority.campaign_dir)


def test_noncanonical_ledger_line_is_rejected(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])
    event = {
        "event_type": "execution_transition",
        "ts": "2026-08-13T12:01:00Z",
        "cell_id": JOB_ID.removesuffix("/attempt-1"),
        "attempt_id": JOB_ID,
        "attempt_number": 1,
        "controller_id": "controller-a",
        "controller_epoch": 2,
        "from_state": "planned",
        "to_state": "submitted",
        "reason": _reason("submitted"),
        "evidence_hash": None,
    }
    authority.events_path.write_text(f"{json.dumps(event)}\n", encoding="utf-8")

    with pytest.raises(LedgerIntegrityError, match="canonical"):
        authority.state()


def test_replay_rejects_invalid_failure_reason_even_when_event_is_canonical(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])
    _advance(authority, "submitted")
    event = {
        "event_type": "execution_transition",
        "ts": "2026-08-13T12:02:00Z",
        "cell_id": JOB_ID.removesuffix("/attempt-1"),
        "attempt_id": JOB_ID,
        "attempt_number": 1,
        "controller_id": "controller-a",
        "controller_epoch": 3,
        "from_state": "submitted",
        "to_state": "failed_environment",
        "reason": {"code": "execution_error(RuntimeError)", "text": "wrong class"},
        "evidence_hash": None,
    }
    with authority.events_path.open("a", encoding="utf-8") as stream:
        _ = stream.write(f"{_canonical(event)}\n")

    with pytest.raises(LedgerIntegrityError, match="reason"):
        authority.state()


def test_validator_rejects_non_sha256_receipt_hash(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])
    for step in ("submitted", "running", "completed_unvalidated"):
        _advance(authority, step)

    with authority.acquire_controller("controller-a") as lease:
        with pytest.raises(ValidationReceiptError, match="SHA-256"):
            authority.validator_verdict(
                JOB_ID,
                verdict="complete",
                receipt_hash="not-a-sha256",
                lease=lease,
                reason={"code": "validator_accept", "text": "bad receipt hash"},
                ts="2026-08-13T12:04:00Z",
            )


def test_validator_accept_requires_validator_accept_reason(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])
    for step in ("submitted", "running", "completed_unvalidated"):
        _advance(authority, step)

    with authority.acquire_controller("controller-a") as lease:
        with pytest.raises(SchemaValidationError, match="complete"):
            authority.validator_verdict(
                JOB_ID,
                verdict="complete",
                receipt_hash=RECEIPT_HASH,
                lease=lease,
                reason={"code": "arbitrary_accept", "text": "wrong code"},
                ts="2026-08-13T12:04:00Z",
            )


def test_reconcile_rejects_receipts_with_additional_fields(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _v2_header(tmp_path), [_job()])
    for step in ("submitted", "running", "completed_unvalidated"):
        _advance(authority, step)
    writer = authority.worker(JOB_ID, results_root=authority.results_root)
    receipt = writer.validator_receipt_path
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(
        _canonical(
            {
                "attempt_id": JOB_ID,
                "cell_id": JOB_ID.removesuffix("/attempt-1"),
                "verdict": "complete",
                "results_root": str(authority.results_root),
                "untrusted": "extra",
            }
        ),
        encoding="utf-8",
    )

    with authority.acquire_controller("controller-a") as lease:
        with pytest.raises(ValidationReceiptError, match="shape"):
            authority.reconcile(
                live_attempt_ids=set(),
                lease=lease,
                ts="2026-08-13T12:07:00Z",
            )


def test_retry_preserves_cell_id_and_allocates_new_attempt_identity(
    tmp_path: Path,
) -> None:
    environment_contract = {
        "container_digest": None,
        "sif_sha256": None,
        "pip_freeze_sha256": RECEIPT_HASH,
    }
    header = _v2_header(tmp_path)
    job = _v2_job(
        well_mode="per_well",
        selected_well="49/22-Z01Z",
        selected_well_token="49%2F22-Z01Z",
    )
    authority = CampaignManifest.create(tmp_path / "campaign", header, [job])
    cell_id = (
        f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/per_well/"
        "49%2F22-Z01Z/42"
    )
    attempt_1_id = f"{cell_id}/attempt-1"
    attempt_1 = authority.attempt(attempt_1_id)
    _write_valid_execution_receipt(authority, attempt_1_id)

    with authority.acquire_controller("controller-a") as lease:
        for target in ("submitted", "running", "failed_execution"):
            authority.transition(
                attempt_1_id,
                target,
                lease=lease,
                reason=_reason(target),
                environment_contract=(
                    environment_contract if target in {"submitted", "running"} else None
                ),
                ts="2026-08-13T12:05:00Z",
            )
        attempt_2 = authority.retry(
            attempt_1_id,
            lease=lease,
            reason={"code": "retry_authorized", "text": "same logical cell"},
            environment_contract=environment_contract,
            ts="2026-08-13T12:06:00Z",
        )

    assert attempt_1["cell_id"] == attempt_2["cell_id"] == cell_id
    assert attempt_1["attempt_id"] == attempt_1_id
    assert attempt_2["attempt_id"] == f"{cell_id}/attempt-2"
    assert (attempt_1["attempt_number"], attempt_2["attempt_number"]) == (1, 2)
    assert attempt_1["attempt_root"] != attempt_2["attempt_root"]
    for attempt in (attempt_1, attempt_2):
        attempt_root = PurePosixPath(str(attempt["attempt_root"]))
        assert PurePosixPath(str(attempt["artifact_path"])).is_relative_to(attempt_root)
        assert PurePosixPath(str(attempt["execution_receipt_path"])).is_relative_to(
            attempt_root
        )
        assert PurePosixPath(str(attempt["validator_receipt_path"])).is_relative_to(
            attempt_root
        )


def test_execution_transition_requires_the_frozen_environment_contract(
    tmp_path: Path,
) -> None:
    environment_contract = {
        "container_digest": None,
        "sif_sha256": None,
        "pip_freeze_sha256": RECEIPT_HASH,
    }
    header = _v2_header(tmp_path)
    job = _v2_job()
    authority = CampaignManifest.create(tmp_path / "campaign", header, [job])
    cell_id = f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42"
    attempt_id = f"{cell_id}/attempt-1"
    drifted = {**environment_contract, "container_digest": "sha256:changed"}

    before = authority.state()["event_count"]
    with authority.acquire_controller("controller-a") as lease:
        with pytest.raises(CampaignRevisionRequired):
            authority.transition(
                attempt_id,
                "submitted",
                lease=lease,
                reason=_reason("submitted"),
                environment_contract=drifted,
                ts="2026-08-13T12:05:00Z",
            )

    assert authority.state()["event_count"] == before


def test_environment_drift_refuses_artifact_acceptance(tmp_path: Path) -> None:
    authority = _v2_authority(tmp_path)
    attempt = authority.state()["attempts"][0]
    writer = authority.worker(str(attempt["attempt_id"]), results_root=authority.results_root)
    drifted = _environment_contract(container_digest="sha256:changed-container")
    writer.write_execution_receipt(
        {
            "manifest_hash": authority.content_hash,
            "cell_id": attempt["cell_id"],
            "attempt_id": attempt["attempt_id"],
            "attempt_number": attempt["attempt_number"],
            "results_root": str(authority.results_root),
            "environment_contract_sha256": "sha256:"
            + hashlib.sha256(_canonical(drifted).encode("utf-8")).hexdigest(),
            **drifted,
        }
    )
    producer = {
        "results_root": str(authority.results_root),
        "cell_id": attempt["cell_id"],
        "attempt_id": attempt["attempt_id"],
        "selected_well": None,
        "selected_well_token": None,
    }

    with pytest.raises(CampaignRevisionRequired):
        writer.write_artifact_payload(producer)

    assert not writer.artifact_path.exists()


def test_second_controller_cannot_acquire_live_campaign_lease(
    tmp_path: Path,
) -> None:
    authority = _v2_authority(tmp_path)
    before = authority.events_path.read_bytes()

    with authority.acquire_controller("controller-a"):
        with pytest.raises(ControllerLeaseError, match="already held"):
            authority.acquire_controller("controller-b")

    assert authority.events_path.read_bytes() == before


def test_stale_controller_epoch_cannot_append_after_takeover(tmp_path: Path) -> None:
    authority = _v2_authority(tmp_path)
    attempt_id = (
        f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-1"
    )
    stale = authority.acquire_controller("controller-a")
    stale.release()
    before = authority.events_path.read_bytes()

    with authority.acquire_controller("controller-b"):
        stale.active = True
        with pytest.raises(ControllerLeaseError, match="stale controller fencing epoch"):
            authority.transition(
                attempt_id,
                "submitted",
                lease=stale,
                reason=_reason("submitted"),
                environment_contract=_environment_contract(),
                ts="2026-08-13T12:05:00Z",
            )
        stale.active = False

    assert authority.events_path.read_bytes() == before


def test_manifest_plan_rows_contain_no_runtime_fields(tmp_path: Path) -> None:
    authority = _v2_authority(tmp_path)
    cell = authority.manifest()["cells"][0]

    assert set(cell) == {
        "cell_id",
        "source_commit",
        "repository_tree_hash",
        "dataset",
        "dataset_fingerprint",
        "model",
        "task",
        "horizon",
        "well_mode",
        "selected_well",
        "selected_well_token",
        "seed",
        "param_identity",
        "preprocessing_profile",
        "config_hash",
        "artifact_relpath",
        "validator",
    }
    assert not {
        "attempt_id",
        "attempt_number",
        "slurm_job_id",
        "execution_state",
        "validation_state",
        "failure_reason",
        "timestamps",
    } & set(cell)


def test_validation_transition_does_not_change_execution_state(tmp_path: Path) -> None:
    authority = _v2_authority(tmp_path)
    attempt_id = (
        f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-1"
    )
    contract = _environment_contract()
    _write_valid_execution_receipt(authority, attempt_id)

    with authority.acquire_controller("controller-a") as lease:
        for target in ("submitted", "running", "completed_unvalidated"):
            authority.transition(
                attempt_id,
                target,
                lease=lease,
                reason=_reason(target),
                environment_contract=(
                    contract if target in {"submitted", "running"} else None
                ),
                evidence_hash=(
                    ARTIFACT_HASH if target == "completed_unvalidated" else None
                ),
                ts="2026-08-13T12:05:00Z",
            )
        completed = authority.attempt(attempt_id)
        authority.validator_verdict(
            attempt_id,
            verdict="complete",
            receipt_hash=RECEIPT_HASH,
            lease=lease,
            reason={"code": "validator_accept", "text": "accepted"},
            ts="2026-08-13T12:06:00Z",
        )

    validated = authority.attempt(attempt_id)
    assert completed["execution_state"] == validated["execution_state"] == (
        "completed_unvalidated"
    )
    assert completed["validation_state"] == "incomplete"
    assert validated["validation_state"] == "complete"


def test_execution_transition_cannot_write_validation_vocabulary(
    tmp_path: Path,
) -> None:
    authority = _v2_authority(tmp_path)
    attempt_id = (
        f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-1"
    )
    _write_valid_execution_receipt(authority, attempt_id)

    with authority.acquire_controller("controller-a") as lease:
        for validation_state in ("complete", "invalid"):
            with pytest.raises(IllegalTransitionError):
                authority.transition(
                    attempt_id,
                    validation_state,
                    lease=lease,
                    reason={"code": "illegal", "text": "wrong axis"},
                    ts="2026-08-13T12:05:00Z",
                )
        with pytest.raises(IllegalTransitionError):
            authority.validator_verdict(
                attempt_id,
                verdict="running",
                receipt_hash=RECEIPT_HASH,
                lease=lease,
                reason={"code": "illegal", "text": "wrong axis"},
                ts="2026-08-13T12:05:00Z",
            )


def test_worker_writer_rejects_shared_or_out_of_attempt_paths(
    tmp_path: Path,
) -> None:
    authority = _v2_authority(tmp_path)
    attempt_id = (
        f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-1"
    )
    writer = authority.worker(attempt_id, results_root=authority.results_root)
    other_attempt = authority.results_root / str(
        authority.attempt(attempt_id)["attempt_root"]
    ).replace("attempt-1", "attempt-2")
    forbidden = (
        "events.jsonl",
        "state.json",
        "../escape.json",
        str(other_attempt / "artifacts" / "result.json"),
    )

    for target in forbidden:
        with pytest.raises(WorkerPathError):
            writer.write_attempt_text(target, "{}\n")

    assert not (authority.results_root / "escape.json").exists()
    assert not other_attempt.exists()


def test_plan_rejects_missing_results_root(tmp_path: Path) -> None:
    header = _v2_header(tmp_path)
    del header["results_root"]

    with pytest.raises(SchemaValidationError, match="results_root"):
        CampaignManifest.create(tmp_path / "campaign", header, [_v2_job()])


@pytest.mark.parametrize(
    "forbidden_root",
    [
        "campaign-results",
        "results/rrv1_canary",
        "results",
        "results/pre_fix",
        "results/post_fix",
        str(PROJECT_ROOT / "results"),
        str(PROJECT_ROOT / "results" / "pre_fix"),
        str(PROJECT_ROOT / "results" / "post_fix"),
        str(PROJECT_ROOT / "results" / "hpo"),
        str(PROJECT_ROOT / "results" / "pre_fix" / "nested" / "campaign"),
        str(PROJECT_ROOT / "results" / "post_fix" / "nested" / "campaign"),
    ],
    ids=[
        "relative-generic",
        "relative-canary",
        "relative-results",
        "relative-pre-fix",
        "relative-post-fix",
        "absolute-results",
        "absolute-pre-fix",
        "absolute-post-fix",
        "absolute-hpo",
        "inside-pre-fix",
        "inside-post-fix",
    ],
)
def test_plan_rejects_non_authoritative_or_quarantined_results_root(
    tmp_path: Path,
    forbidden_root: str,
) -> None:
    header = _v2_header(tmp_path, results_root=forbidden_root)

    with pytest.raises(SchemaValidationError, match="results_root"):
        CampaignManifest.create(tmp_path / "campaign", header, [_v2_job()])


def test_worker_rejects_results_root_mismatch_before_creating_files(
    tmp_path: Path,
) -> None:
    authority = _v2_authority(tmp_path)
    attempt_id = (
        f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-1"
    )
    mismatched = tmp_path / "rrv1" / "campaigns" / "other" / "artifacts"

    with pytest.raises(WorkerPathError, match="does not match"):
        authority.worker(attempt_id, results_root=mismatched)

    assert not mismatched.exists()


def test_absolute_manifest_root_is_identical_in_plan_attempt_and_status(
    tmp_path: Path,
) -> None:
    authority = _v2_authority(tmp_path)
    root = str(authority.results_root)
    state = authority.state()

    assert authority.manifest()["header"]["results_root"] == root
    assert state["results_root"] == root
    assert state["attempts"][0]["results_root"] == root


def test_results_root_is_identical_in_producer_validator_summary_and_status(
    tmp_path: Path,
) -> None:
    authority = _v2_authority(tmp_path)
    attempt_id = (
        f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-1"
    )
    cell_id = attempt_id.removesuffix("/attempt-1")
    root = str(authority.results_root)
    writer = authority.worker(attempt_id, results_root=root)
    _write_valid_execution_receipt(authority, attempt_id)
    producer = {
        "results_root": root,
        "cell_id": cell_id,
        "attempt_id": attempt_id,
        "selected_well": None,
        "selected_well_token": None,
        "metric": 1.0,
    }
    validator = {
        "results_root": root,
        "cell_id": cell_id,
        "attempt_id": attempt_id,
        "verdict": "complete",
    }

    writer.write_artifact_payload(producer)
    writer.write_validator_receipt(validator)

    assert json.loads(writer.artifact_path.read_text())["results_root"] == root
    assert load_validator_receipt(writer.validator_receipt_path)["results_root"] == root
    assert authority.summary()["results_root"] == root
    assert authority.state()["results_root"] == root


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("container_digest", "sha256:changed-container"),
        ("sif_sha256", "sha256:changed-sif"),
        ("pip_freeze_sha256", f"sha256:{'d' * 64}"),
    ],
)
def test_environment_drift_refuses_same_campaign_retry(
    tmp_path: Path,
    field: str,
    changed: str,
) -> None:
    authority = _v2_authority(tmp_path)
    contract = _environment_contract()
    attempt_id = (
        f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42/attempt-1"
    )
    _write_valid_execution_receipt(authority, attempt_id)
    with authority.acquire_controller("controller-a") as lease:
        for target in ("submitted", "running", "failed_execution"):
            authority.transition(
                attempt_id,
                target,
                lease=lease,
                reason=_reason(target),
                environment_contract=(
                    contract if target in {"submitted", "running"} else None
                ),
                ts="2026-08-13T12:05:00Z",
            )
        before = authority.state()["event_count"]
        with pytest.raises(CampaignRevisionRequired):
            authority.retry(
                attempt_id,
                lease=lease,
                reason={"code": "retry_authorized", "text": "drifted"},
                environment_contract={**contract, field: changed},
                ts="2026-08-13T12:06:00Z",
            )

    assert authority.state()["event_count"] == before
    with pytest.raises(UnknownJobError):
        authority.attempt(attempt_id.removesuffix("attempt-1") + "attempt-2")


def test_revision_creates_new_campaign_lineage(tmp_path: Path) -> None:
    authority = _v2_authority(tmp_path / "old")
    old_events = authority.events_path.read_bytes()
    new_campaign_id = "rrv1-canary_fc-20260813T130000Z"
    new_dir = tmp_path / "new" / "campaign"
    new_root = tmp_path / "rrv1" / "campaigns" / new_campaign_id / "artifacts"
    new_contract = {
        "container_digest": "sha256:new-container",
        "sif_sha256": None,
        "pip_freeze_sha256": f"sha256:{'e' * 64}",
    }

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "campaign_ctl.py"),
            "revise",
            str(authority.campaign_dir),
            str(new_dir),
            "--campaign-id",
            new_campaign_id,
            "--results-root",
            str(new_root),
            "--environment-contract",
            _canonical(new_contract),
            "--reason",
            "environment contract changed",
            "--created-utc",
            "2026-08-13T13:00:00Z",
            "--controller-id",
            "controller-b",
        ],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": "src"},
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    revised = CampaignManifest.load(new_dir)
    header = revised.manifest()["header"]
    assert header["campaign_revision"] == 2
    assert header["supersedes_campaign_id"] == CAMPAIGN_ID
    assert header["revision_reason"] == "environment contract changed"
    assert header["environment_contract"] == new_contract
    assert header["results_root"] == str(new_root)
    assert authority.events_path.read_bytes() == old_events


def test_freeze_accounts_once_per_logical_cell(tmp_path: Path) -> None:
    authority = _v2_authority(tmp_path)
    contract = _environment_contract()
    cell_id = f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42"
    first_id = f"{cell_id}/attempt-1"
    _write_valid_execution_receipt(authority, first_id)
    with authority.acquire_controller("controller-a") as lease:
        for target in ("submitted", "running", "failed_execution"):
            authority.transition(
                first_id,
                target,
                lease=lease,
                reason=_reason(target),
                environment_contract=(
                    contract if target in {"submitted", "running"} else None
                ),
                ts="2026-08-13T12:05:00Z",
            )
        second = authority.retry(
            first_id,
            lease=lease,
            reason={"code": "retry_authorized", "text": "second attempt"},
            environment_contract=contract,
            ts="2026-08-13T12:06:00Z",
        )
        _write_valid_execution_receipt(authority, str(second["attempt_id"]))
        with pytest.raises(FreezeError) as error:
            authority.freeze()
        assert error.value.offending_cells == (cell_id,)
        for target in ("submitted", "running", "completed_unvalidated"):
            authority.transition(
                str(second["attempt_id"]),
                target,
                lease=lease,
                reason=_reason(target),
                environment_contract=(
                    contract if target in {"submitted", "running"} else None
                ),
                evidence_hash=(
                    ARTIFACT_HASH if target == "completed_unvalidated" else None
                ),
                ts="2026-08-13T12:07:00Z",
            )
        authority.validator_verdict(
            str(second["attempt_id"]),
            verdict="complete",
            receipt_hash=RECEIPT_HASH,
            lease=lease,
            reason={"code": "validator_accept", "text": "accepted"},
            ts="2026-08-13T12:08:00Z",
        )

    frozen = authority.freeze()
    assert frozen["frozen"] is True
    assert len([row for row in frozen["attempts"] if row["cell_id"] == cell_id]) == 2
    assert len(authority.validated_jobs()) == 1


def test_ganymede_raw_well_and_token_are_both_exact(tmp_path: Path) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign",
        _v2_header(tmp_path),
        [
            _v2_job(
                well_mode="per_well",
                selected_well="49/22-Z01Z",
                selected_well_token="49%2F22-Z01Z",
            )
        ],
    )
    cell = authority.manifest()["cells"][0]
    attempt = authority.state()["attempts"][0]
    writer = authority.worker(str(attempt["attempt_id"]), results_root=authority.results_root)
    _write_valid_execution_receipt(authority, str(attempt["attempt_id"]))
    producer = {
        "results_root": str(authority.results_root),
        "cell_id": cell["cell_id"],
        "attempt_id": attempt["attempt_id"],
        "selected_well": "49/22-Z01Z",
        "selected_well_token": "49%2F22-Z01Z",
    }

    writer.write_artifact_payload(producer)

    assert cell["selected_well"] == "49/22-Z01Z"
    assert cell["selected_well_token"] == "49%2F22-Z01Z"
    assert "/49%2F22-Z01Z/" in str(attempt["artifact_path"])
    assert json.loads(writer.artifact_path.read_text())["selected_well"] == "49/22-Z01Z"


@pytest.mark.parametrize(
    "selected_well_token",
    [None, "49%252F22-Z01Z", "49%2f22-Z01Z", "49/22-Z01Z", "other"],
    ids=["missing", "double-encoded", "lowercase-escape", "raw", "mismatch"],
)
def test_selected_well_token_must_be_canonical_and_match_raw_well(
    tmp_path: Path,
    selected_well_token: str | None,
) -> None:
    with pytest.raises(SchemaValidationError, match="selected_well_token"):
        CampaignManifest.create(
            tmp_path / "campaign",
            _v2_header(tmp_path),
            [
                _v2_job(
                    well_mode="per_well",
                    selected_well="49/22-Z01Z",
                    selected_well_token=selected_well_token,
                )
            ],
        )


@pytest.mark.parametrize("source", STATES)
@pytest.mark.parametrize("validation_target", ("complete", "invalid"))
def test_execution_axis_rejects_validation_vocabulary_from_every_state(
    tmp_path: Path,
    source: str,
    validation_target: str,
) -> None:
    authority = CampaignManifest.create(
        tmp_path / f"{source}-{validation_target}", _v2_header(tmp_path), [_job()]
    )
    for step in PREFIXES[source]:
        _advance(authority, step)

    with authority.acquire_controller("controller-a") as lease:
        with pytest.raises(IllegalTransitionError):
            authority.transition(
                JOB_ID,
                validation_target,
                lease=lease,
                reason={"code": "illegal", "text": "wrong state axis"},
                ts="2026-08-13T12:09:00Z",
            )


@pytest.mark.parametrize("execution_target", STATES)
def test_validation_axis_rejects_execution_vocabulary(
    tmp_path: Path,
    execution_target: str,
) -> None:
    authority = CampaignManifest.create(
        tmp_path / f"validation-{execution_target}", _v2_header(tmp_path), [_job()]
    )
    for step in ("submitted", "running", "completed_unvalidated"):
        _advance(authority, step)

    with authority.acquire_controller("controller-a") as lease:
        with pytest.raises(IllegalTransitionError):
            authority.validator_verdict(
                JOB_ID,
                verdict=execution_target,
                receipt_hash=RECEIPT_HASH,
                lease=lease,
                reason={"code": "illegal", "text": "wrong state axis"},
                ts="2026-08-13T12:09:00Z",
            )
