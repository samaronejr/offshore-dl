from __future__ import annotations

import hashlib
import json
from itertools import product
from pathlib import Path

import pytest

from offshore_dl.campaigns.manifest import (
    CampaignManifest,
    FreezeError,
    IllegalTransitionError,
    LedgerIntegrityError,
    ManifestImmutableError,
    ManifestIntegrityError,
    SchemaValidationError,
    ValidationReceiptError,
)


CAMPAIGN_ID = "rrv1-canary_fc-20260813T120000Z"
CREATED_UTC = "2026-08-13T12:00:00Z"
RECEIPT_HASH = f"sha256:{'a' * 64}"
ARTIFACT_HASH = f"sha256:{'b' * 64}"


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _header() -> dict[str, object]:
    return {
        "manifest_schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "family": "canary_fc",
        "source_commit": "c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86",
        "repository_tree_hash": "dd4d9f2126f208e00113ae953ad74ffa3b232123",
        "container_digest": None,
        "sif_sha256": None,
        "created_utc": CREATED_UTC,
        "created_by": "pytest",
        "results_root": "campaign-results",
        "dataset_fingerprints": {"ganymede": "sha256:dataset"},
        "notes": "deterministic fixture",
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
        "seed": 42,
        "param_identity": "sha256:params",
        "preprocessing_profile": "A0_current_baseline",
        "config_hash": "sha256:config",
        "expected_artifact_path": "ganymede/lstm/h7/result.json",
        "validator": "forecasting_v1",
    }
    job.update(overrides)
    return job


JOB_ID = f"{CAMPAIGN_ID}/ganymede/lstm/forecasting/7/multi_well/na/42/1"
STATES = (
    "planned",
    "submitted",
    "running",
    "completed_unvalidated",
    "validated",
    "invalid",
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
    "validated": (
        "submitted",
        "running",
        "completed_unvalidated",
        "validated",
    ),
    "invalid": ("submitted", "running", "completed_unvalidated", "invalid"),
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
    ("completed_unvalidated", "validated"),
    ("completed_unvalidated", "invalid"),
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
    if target in {"validated", "invalid"}:
        authority.validator_verdict(
            JOB_ID,
            verdict=target,
            receipt_hash=RECEIPT_HASH,
            actor="pytest-validator",
            reason={
                "code": (
                    "validator_accept"
                    if target == "validated"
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
        actor="pytest",
        reason=_reason(target),
        evidence_hash=(
            ARTIFACT_HASH if target == "completed_unvalidated" else None
        ),
        ts="2026-08-13T12:03:00Z",
    )


def test_plan_is_canonical_and_hash_deterministic_across_directories(
    tmp_path: Path,
) -> None:
    first = CampaignManifest.create(tmp_path / "first", _header(), [_job()])
    second = CampaignManifest.create(tmp_path / "second", _header(), [_job()])

    first_payload = json.loads(first.manifest_path.read_text(encoding="utf-8"))
    second_payload = json.loads(second.manifest_path.read_text(encoding="utf-8"))

    assert first_payload == second_payload
    assert first_payload["content_hash"] == second_payload["content_hash"]
    assert set(first.campaign_dir.iterdir()) == {
        first.manifest_path,
        first.events_path,
        first.state_path,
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
        (("submitted", "running", "completed_unvalidated"), "validated"),
        (("submitted", "running", "completed_unvalidated"), "invalid"),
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
        "validator-accept",
        "validator-reject",
    ],
)
def test_every_legal_same_attempt_transition(
    tmp_path: Path,
    prefix: tuple[str, ...],
    target: str,
) -> None:
    authority = CampaignManifest.create(tmp_path / target, _header(), [_job()])
    for step in prefix:
        _advance(authority, step)

    _advance(authority, target)

    assert authority.job(JOB_ID)["execution_status"] == target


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
        tmp_path / f"{source}-to-{target}", _header(), [_job()]
    )
    for step in PREFIXES[source]:
        _advance(authority, step)

    with pytest.raises(IllegalTransitionError):
        authority.transition(
            JOB_ID,
            target,
            actor="pytest",
            reason={"code": "illegal_test", "text": "must be rejected"},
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
    authority = CampaignManifest.create(tmp_path / source, _header(), [_job()])
    for step in PREFIXES[source]:
        _advance(authority, step)

    with pytest.raises(IllegalTransitionError):
        authority.validator_verdict(
            JOB_ID,
            verdict="validated",
            receipt_hash="sha256:receipt",
            actor="pytest-validator",
            reason={"code": "validator_accept", "text": "wrong source"},
            ts="2026-08-13T12:05:00Z",
        )


def test_validator_verdict_appends_exactly_one_receipt_event_and_unlocks_access(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])
    for step in ("submitted", "running", "completed_unvalidated"):
        _advance(authority, step)
    assert authority.validated_jobs() == []

    _advance(authority, "validated")

    events = [
        json.loads(line)
        for line in authority.events_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(events) == 4
    assert set(events[-1]) == {
        "ts",
        "job_id",
        "attempt",
        "from",
        "to",
        "reason",
        "actor",
        "evidence_hash",
    }
    assert events[-1]["evidence_hash"] == RECEIPT_HASH
    assert [row["job_id"] for row in authority.validated_jobs()] == [JOB_ID]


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
    authority = CampaignManifest.create(tmp_path / terminal_state, _header(), [_job()])
    for step in prefix:
        _advance(authority, step)

    retried = authority.retry(
        JOB_ID,
        actor="pytest",
        reason={"code": "retry_authorized", "text": "new attempt"},
        ts="2026-08-13T12:06:00Z",
    )

    assert authority.job(JOB_ID)["execution_status"] == terminal_state
    assert retried["job_id"] == JOB_ID.removesuffix("/1") + "/2"
    assert retried["execution_status"] == "planned"
    assert retried["timestamps"]["planned"] == "2026-08-13T12:06:00Z"


def test_state_rebuild_resumes_after_derived_view_is_lost(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])
    for step in ("submitted", "running"):
        _advance(authority, step)
    authority.state_path.unlink()

    resumed = CampaignManifest.load(authority.campaign_dir)

    assert resumed.job(JOB_ID)["execution_status"] == "running"
    assert resumed.state()["event_count"] == 2


def test_ledger_deletion_is_detected_from_last_derived_prefix(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])
    _advance(authority, "submitted")
    authority.events_path.write_text("", encoding="utf-8")

    with pytest.raises(LedgerIntegrityError, match="deletion"):
        authority.state()


def test_reconcile_uses_artifacts_but_never_auto_validates_receipts(
    tmp_path: Path,
) -> None:
    header = _header()
    results_root = tmp_path / "artifacts"
    header["results_root"] = str(results_root)
    second_job_id = (
        f"{CAMPAIGN_ID}/ganymede/tcn/forecasting/7/multi_well/na/42/1"
    )
    authority = CampaignManifest.create(
        tmp_path / "campaign",
        header,
        [
            _job(),
            _job(
                model="tcn",
                expected_artifact_path="ganymede/tcn/h7/result.json",
            ),
        ],
    )
    for job_id in (JOB_ID, second_job_id):
        authority.transition(
            job_id,
            "submitted",
            actor="pytest",
            reason=_reason("submitted"),
            ts="2026-08-13T12:01:00Z",
        )
        authority.transition(
            job_id,
            "running",
            actor="pytest",
            reason=_reason("running"),
            ts="2026-08-13T12:02:00Z",
        )
    artifact = results_root / "ganymede/lstm/h7/result.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text('{"metric":1}\n', encoding="utf-8")
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    receipt = receipts / "lstm.json"
    receipt.write_text(
        _canonical({"job_id": JOB_ID, "verdict": "validated"}),
        encoding="utf-8",
    )

    report = authority.reconcile(
        live_job_ids=set(),
        receipts_dir=receipts,
        actor="pytest-reconciler",
        ts="2026-08-13T12:07:00Z",
    )

    assert authority.job(JOB_ID)["execution_status"] == "completed_unvalidated"
    orphan = authority.job(second_job_id)
    assert orphan["execution_status"] == "failed_execution"
    assert orphan["failure_reason"]["code"] == "orphaned"
    assert authority.validated_jobs() == []
    assert report["pending_validator_receipts"] == [str(receipt)]


def test_freeze_fails_closed_with_offending_cells_then_marks_complete(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])

    with pytest.raises(FreezeError) as error:
        authority.freeze()
    assert error.value.offending_cells == (JOB_ID,)

    _advance(authority, "excluded_by_contract")
    frozen = authority.freeze()

    assert frozen["frozen"] is True
    assert frozen["campaign_status"] == "complete"


def test_manifest_is_immutable_and_content_hash_detects_tampering(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])
    with pytest.raises(ManifestImmutableError):
        CampaignManifest.create(authority.campaign_dir, _header(), [_job()])
    payload = json.loads(authority.manifest_path.read_text(encoding="utf-8"))
    payload["header"]["notes"] = "tampered"
    authority.manifest_path.write_text(_canonical(payload), encoding="utf-8")

    with pytest.raises(ManifestIntegrityError, match="hash mismatch"):
        authority.state()


def test_nonfinite_values_are_rejected_before_any_json_is_published(
    tmp_path: Path,
) -> None:
    header = _header()
    header["notes"] = float("nan")

    with pytest.raises(SchemaValidationError):
        CampaignManifest.create(tmp_path / "campaign", header, [_job()])
    assert not (tmp_path / "campaign/manifest.json").exists()


def test_rehashed_manifest_with_invalid_schema_is_rejected_on_load(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])
    payload = json.loads(authority.manifest_path.read_text(encoding="utf-8"))
    payload["header"]["manifest_schema_version"] = 2
    plan = {"header": payload["header"], "jobs": payload["jobs"]}
    payload["content_hash"] = (
        "sha256:" + hashlib.sha256(_canonical(plan).encode("utf-8")).hexdigest()
    )
    authority.manifest_path.write_text(f"{_canonical(payload)}\n", encoding="utf-8")

    with pytest.raises(ManifestIntegrityError, match="schema"):
        CampaignManifest.load(authority.campaign_dir)


def test_noncanonical_ledger_line_is_rejected(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])
    event = {
        "ts": "2026-08-13T12:01:00Z",
        "job_id": JOB_ID,
        "attempt": 1,
        "from": "planned",
        "to": "submitted",
        "reason": _reason("submitted"),
        "actor": "pytest",
        "evidence_hash": None,
    }
    authority.events_path.write_text(f"{json.dumps(event)}\n", encoding="utf-8")

    with pytest.raises(LedgerIntegrityError, match="canonical"):
        authority.state()


def test_replay_rejects_invalid_failure_reason_even_when_event_is_canonical(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])
    _advance(authority, "submitted")
    event = {
        "ts": "2026-08-13T12:02:00Z",
        "job_id": JOB_ID,
        "attempt": 1,
        "from": "submitted",
        "to": "failed_environment",
        "reason": {"code": "execution_error(RuntimeError)", "text": "wrong class"},
        "actor": "pytest",
        "evidence_hash": None,
    }
    with authority.events_path.open("a", encoding="utf-8") as stream:
        _ = stream.write(f"{_canonical(event)}\n")

    with pytest.raises(LedgerIntegrityError, match="reason"):
        authority.state()


def test_validator_rejects_non_sha256_receipt_hash(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])
    for step in ("submitted", "running", "completed_unvalidated"):
        _advance(authority, step)

    with pytest.raises(ValidationReceiptError, match="SHA-256"):
        authority.validator_verdict(
            JOB_ID,
            verdict="validated",
            receipt_hash="not-a-sha256",
            actor="pytest-validator",
            reason={"code": "validator_accept", "text": "bad receipt hash"},
            ts="2026-08-13T12:04:00Z",
        )


def test_validator_accept_requires_validator_accept_reason(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])
    for step in ("submitted", "running", "completed_unvalidated"):
        _advance(authority, step)

    with pytest.raises(SchemaValidationError, match="validated"):
        authority.validator_verdict(
            JOB_ID,
            verdict="validated",
            receipt_hash=RECEIPT_HASH,
            actor="pytest-validator",
            reason={"code": "arbitrary_accept", "text": "wrong code"},
            ts="2026-08-13T12:04:00Z",
        )


def test_reconcile_rejects_receipts_with_additional_fields(tmp_path: Path) -> None:
    authority = CampaignManifest.create(tmp_path / "campaign", _header(), [_job()])
    for step in ("submitted", "running", "completed_unvalidated"):
        _advance(authority, step)
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    receipt = receipts / "job.json"
    receipt.write_text(
        _canonical(
            {"job_id": JOB_ID, "verdict": "validated", "untrusted": "extra"}
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationReceiptError, match="shape"):
        authority.reconcile(
            live_job_ids=set(),
            receipts_dir=receipts,
            actor="pytest-reconciler",
            ts="2026-08-13T12:07:00Z",
        )
