"""Byte-bound grants and one-shot activation, with no scientific dependencies."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest

# The host gate loads this standalone: campaigns.__init__ has unrelated imports.
MODULE = Path(__file__).resolve().parents[1] / "src/offshore_dl/finalization_repair.py"
spec = importlib.util.spec_from_file_location("standalone_finalization_repair", MODULE)
assert spec is not None and spec.loader is not None
repair = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = repair
spec.loader.exec_module(repair)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else encode(data))
    return path


class Campaign:
    def __init__(self, directory):
        self.root = directory / "campaign"
        self.checkpoint = self.root / "checkpoints/000123"
        self.checkpoint.mkdir(parents=True)
        self.old = {
            "source_commit": "a" * 40, "source_tree": "b" * 40,
            "config_sha256": sha(b"config"), "search_space_sha256": sha(b"search"),
            "study_name": "study", "optuna_version": "4.5.0", "torch_version": "2.8.0",
            "python_version": "3.11.14", "cuda_device_count": 1,
        }
        self.new = {**self.old, "source_commit": "c" * 40, "source_tree": "d" * 40}
        self.cursor = {
            "kind": "FINAL_FIT_DONE", "sequence": 123, "trial_number": 29, "trial_id": None,
            "next_fold": 0, "completed_fold_results": [], "best_epochs": [2] * 5,
            "final_next_fold": 5, "final_fold_results": [
                {"fold_idx": i, "history": {"best_epoch": 2}} for i in range(5)],
            "final_fit_done": True, "prediction_ref": None, "publication_ref": None,
            "segment_id": "original", "scheduler_job_id": "100", "spent_seconds": 500,
            "terminal_trial_numbers": list(range(30)), "best_trial_number": 3,
            "best_params": {"hidden_size": 64}, "best_value": 0.8,
        }
        self.latch = {
            "phase": "FINAL_FIT_DONE", "sequence": 123, "trial_number": 3,
            "exception_type": "ValueError",
            "message": "Object arrays cannot be saved when allow_pickle=False",
            "failed_utc": "2026-09-09T00:01:00+00:00",
        }
        self.receipt = {
            "segment_id": "original", "scheduler_job_id": "100", "invocation_id": "invocation",
            "invocation_token_sha256": hashlib.sha256(b"secret").hexdigest(),
            "segment_sequence": 2, "physical_sequence": 2, "disposition": "FAILED",
            "checkpoint_before": 100, "checkpoint_after": 123, "terminal_trials_after": 30,
            "execution_admitted": True, "exit_code": 3,
            "started_utc": "2026-09-09T00:00:00+00:00",
            "ended_utc": "2026-09-09T00:01:01+00:00", "error": "",
        }
        self.receipt_path = self.root / "receipts/segment-000002-original.json"
        self.grant_path = directory / "operator-grant.json"
        self.record = {
            "schema": "offshore_dl.finalization_repair", "schema_version": 1,
            "owner_approval": {"owner": "campaign-owner", "approved": True,
                               "statement": "Authorize finalization-only serializer repair"},
            "campaign_id": "campaign-id", "campaign_roots": [str(self.root), "/workspace/campaign"],
            "action": "finalization-only", "old_identity": self.old, "new_identity": self.new,
            "old_checkpoint": {"sequence": 123, "manifest_sha256": ""},
            "failed_latch": {"sha256": "", "archive_path": "history/repair-original/FAILED.json"},
            "failed_receipt": {"path": str(self.receipt_path.relative_to(self.root)),
                               "sha256": "", "segment_id": "original"},
        }
        self.env = {repair.FINALIZATION_REPAIR_PATH: str(self.grant_path)}
        with closing(sqlite3.connect(self.checkpoint / "study.db")) as db:
            db.executescript("CREATE TABLE studies (study_id INTEGER, study_name TEXT);"
                             "INSERT INTO studies VALUES (1, 'study');"
                             "CREATE TABLE trials (number INTEGER, study_id INTEGER, state TEXT);")
            db.executemany("INSERT INTO trials VALUES (?, 1, ?)",
                           [(n, "PRUNED" if n == 7 else "COMPLETE") for n in range(30)])
            db.commit()
        for name in ("sampler.pkl", "rng.pkl", "final_folds.pkl", "final_model.pt", "final_fit_state.pkl"):
            put(self.checkpoint / name, b"opaque-bound-state")
        self.refresh_checkpoint()
        self.refresh_failure()
        self.pin()

    def refresh_checkpoint(self):
        put(self.checkpoint / "cursor.json", self.cursor)
        components = [{"name": path.name, "size": path.stat().st_size, "sha256": sha(path.read_bytes())}
                      for path in sorted(self.checkpoint.iterdir()) if path.name != "manifest.json"]
        manifest = {"schema": "offshore_dl.stage1_checkpoint", "schema_version": 1, "sequence": 123,
                    "kind": "FINAL_FIT_DONE", "identity": self.old, "components": components}
        put(self.checkpoint / "manifest.json", manifest)
        binding = cast(dict[str, object], self.record["old_checkpoint"])
        binding["manifest_sha256"] = sha(encode(manifest))
        put(self.root / "LATEST", {**binding, "kind": "FINAL_FIT_DONE"})

    def refresh_failure(self):
        # Whitespace is deliberate: archival must preserve bytes, not JSON equality.
        put(self.root / "FAILED.json", json.dumps(self.latch, indent=3).encode() + b"\n")
        put(self.receipt_path, json.dumps(self.receipt, indent=2).encode() + b"\n")
        cast(dict[str, object], self.record["failed_latch"])["sha256"] = sha((self.root / "FAILED.json").read_bytes())
        cast(dict[str, object], self.record["failed_receipt"])["sha256"] = sha(self.receipt_path.read_bytes())

    def pin(self):
        put(self.grant_path, self.record)
        self.env[repair.FINALIZATION_REPAIR_SHA256] = sha(self.grant_path.read_bytes())

    def load(self, active=False):
        return repair.load_finalization_repair(self.root, "campaign-id", environ=self.env,
                                               require_active=active)

    def activate(self):
        return repair.activate_finalization_repair(self.root, "campaign-id", environ=self.env)


@pytest.fixture
def campaign(tmp_path):
    return Campaign(tmp_path)


def test_activation_transition_history_and_publication(campaign):
    original = {p: p.read_bytes() for p in campaign.root.rglob("*") if p.is_file()}
    inactive = campaign.load()
    assert inactive.record == campaign.record
    with pytest.raises(repair.FinalizationRepairError):
        inactive.allows_historical_identity_pair(campaign.old, campaign.new)
    authorized = campaign.activate()
    assert not (campaign.root / "FAILED.json").exists()
    assert (campaign.root / campaign.record["failed_latch"]["archive_path"]).read_bytes() == original[campaign.root / "FAILED.json"]
    for path, content in original.items():
        if path.name != "FAILED.json":
            assert path.read_bytes() == content
    pointer = json.loads((campaign.root / "LATEST").read_bytes())
    assert authorized.allows_identity_transition(campaign.old, campaign.new, pointer)
    assert authorized.allows_historical_identity_pair(campaign.old, campaign.new)
    assert authorized.allows_historical_identity_pair(campaign.new, campaign.old)
    assert not authorized.allows_historical_identity_pair(campaign.old, campaign.old)
    assert authorized.acknowledges_failed_receipt(campaign.receipt_path, campaign.receipt_path.read_bytes())
    assert not authorized.acknowledges_failed_receipt(campaign.receipt_path, encode(campaign.receipt))
    copied = put(campaign.root / "receipts/other.json", campaign.receipt_path.read_bytes())
    assert not authorized.acknowledges_failed_receipt(copied, copied.read_bytes())
    provenance = authorized.provenance()
    checked = repair.validate_repair_provenance(provenance, campaign.root, "campaign-id", environ=campaign.env)
    assert checked.authorization_sha256 == campaign.env[repair.FINALIZATION_REPAIR_SHA256]
    before = {p: p.read_bytes() for p in campaign.root.rglob("*") if p.is_file()}
    assert campaign.load(active=True).record == campaign.record
    assert before == {p: p.read_bytes() for p in campaign.root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("environment", [{}, {"FINALIZATION_REPAIR_PATH": ""},
    {"FINALIZATION_REPAIR_SHA256": ""}, {"FINALIZATION_REPAIR_PATH": "", "FINALIZATION_REPAIR_SHA256": ""}])
def test_external_configuration_is_all_or_nothing(campaign, environment):
    if not environment:
        assert repair.load_finalization_repair(campaign.root, environ=environment) is None
    else:
        with pytest.raises(repair.FinalizationRepairError):
            repair.load_finalization_repair(campaign.root, environ=environment)


@pytest.mark.parametrize("field,value", [
    ("schema", "other"), ("schema_version", True), ("campaign_id", "other"),
    ("campaign_roots", ["/not-authorized"]), ("campaign_roots", ["relative/root"]),
    ("action", "resume-hpo"), ("owner_approval", {"approved": False, "owner": "owner", "statement": "ok"}),
    ("owner_approval", {"approved": True, "owner": "", "statement": "ok"}),
    ("new_identity", {}), ("old_checkpoint", {"sequence": True, "manifest_sha256": "bad"}),
    ("failed_latch", {"sha256": "sha256:" + "0" * 64, "archive_path": "../FAILED.json"}),
    ("failed_receipt", {"sha256": "sha256:" + "0" * 64, "path": "history/fake.json", "segment_id": "original"}),
])
def test_invalid_signed_records(campaign, field, value):
    campaign.record[field] = value
    campaign.pin()
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load()


@pytest.mark.parametrize("field,value", [
    ("cuda_device_count", 2), ("cuda_device_count", True), ("config_sha256", sha(b"drift")),
    ("search_space_sha256", sha(b"drift")), ("study_name", "other"), ("python_version", "3.9"),
    ("torch_version", "other"), ("optuna_version", "other"), ("source_commit", "dirty"),
])
def test_no_device_config_or_runtime_drift(campaign, field, value):
    campaign.new[field] = value
    campaign.pin()
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load()


def test_no_source_spoofing_or_record_mutation(campaign):
    campaign.record["new_identity"] = deepcopy(campaign.old)
    campaign.pin()
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load()
    campaign.record["new_identity"] = campaign.new
    campaign.pin()
    grant = campaign.load()
    grant.record["new_identity"]["config_sha256"] = sha(b"drift")
    assert grant.record["new_identity"] == campaign.new


@pytest.mark.parametrize("field,value", [
    ("phase", "HPO_DONE"), ("phase", "PREDICTED"), ("exception_type", "TypeError"),
    ("message", "different"), ("sequence", 122), ("sequence", True), ("trial_number", 4),
    ("failed_utc", "2026-09-09T00:02:00+00:00"), ("segment_id", "later"),
])
def test_only_exact_failure_is_repairable(campaign, field, value):
    campaign.latch[field] = value
    campaign.refresh_failure()
    campaign.pin()
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load()


@pytest.mark.parametrize("field,value", [
    ("disposition", "PAUSED"), ("execution_admitted", False), ("exit_code", 0),
    ("segment_id", "later"), ("checkpoint_after", 122), ("terminal_trials_after", 29),
    ("invocation_id", ""), ("invocation_token_sha256", "bad"), ("segment_sequence", 0),
    ("scheduler_job_id", "later"), ("checkpoint_before", 124),
])
def test_original_execution_evidence_required(campaign, field, value):
    campaign.receipt[field] = value
    campaign.refresh_failure()
    campaign.pin()
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load()


@pytest.mark.parametrize("field,value", [
    ("kind", "HPO_DONE"), ("final_fit_done", False), ("final_fit_done", 1),
    ("terminal_trial_numbers", list(range(29))), ("terminal_trial_numbers", [0] * 30),
    ("final_next_fold", 4), ("final_fold_results", []), ("best_epochs", [2] * 4),
    ("best_trial_number", None), ("best_params", None), ("best_value", None),
    ("trial_id", 10), ("prediction_ref", "predictions.npz"), ("publication_ref", "result.json"),
])
def test_incomplete_or_post_finalization_cursor_refused(campaign, field, value):
    campaign.cursor[field] = value
    campaign.refresh_checkpoint()
    campaign.pin()
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load()


@pytest.mark.parametrize("sql", ["DELETE FROM trials WHERE number=29",
    "UPDATE trials SET state='RUNNING' WHERE number=29", "UPDATE trials SET state='FAIL' WHERE number=29",
    "UPDATE trials SET state='PRUNED' WHERE number=3", "UPDATE studies SET study_name='other'"])
def test_cursor_cannot_hide_incomplete_or_wrong_study(campaign, sql):
    with closing(sqlite3.connect(campaign.checkpoint / "study.db")) as db:
        db.execute(sql)
        db.commit()
    campaign.refresh_checkpoint()
    campaign.pin()
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load()


@pytest.mark.parametrize("name", ["study.db", "cursor.json", "manifest.json", "final_folds.pkl",
                                  "final_model.pt", "final_fit_state.pkl", "sampler.pkl", "rng.pkl"])
def test_all_original_checkpoint_bytes_are_authenticated(campaign, name):
    path = campaign.checkpoint / name
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(repair.FinalizationRepairError):
        campaign.activate()
    assert (campaign.root / "FAILED.json").is_file()
    assert not (campaign.root / repair.ACTIVATION_PATH).exists()


@pytest.mark.parametrize("target", ["FAILED.json", "receipts/segment-000002-original.json",
                                     "checkpoints/000123/final_fit_state.pkl"])
def test_missing_original_evidence_refused(campaign, target):
    (campaign.root / target).unlink()
    # Re-pin the incomplete inventory: required final-fit files remain mandatory.
    if target.endswith("final_fit_state.pkl"):
        campaign.refresh_checkpoint()
        campaign.pin()
    with pytest.raises(repair.FinalizationRepairError):
        campaign.activate()


def test_symlink_evidence_is_not_authority(campaign, tmp_path):
    path = campaign.checkpoint / "final_model.pt"
    outside = put(tmp_path / "outside.pt", path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(repair.FinalizationRepairError):
        campaign.activate()


def test_bad_external_digest_and_duplicate_json_refused(campaign):
    campaign.env[repair.FINALIZATION_REPAIR_SHA256] = "0" * 64
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load()
    data = campaign.grant_path.read_bytes().replace(b'{"action":', b'{"schema_version":1,"action":', 1)
    campaign.grant_path.write_bytes(data)
    campaign.env[repair.FINALIZATION_REPAIR_SHA256] = sha(data)
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load()


def test_raw_external_digest_supported(campaign):
    campaign.env[repair.FINALIZATION_REPAIR_SHA256] = campaign.env[repair.FINALIZATION_REPAIR_SHA256][7:]
    assert campaign.load().record == campaign.record


@pytest.mark.parametrize("mutation", [{"sequence": 124}, {"kind": "PREDICTED"},
                                     {"manifest_sha256": sha(b"other")}])
def test_transition_is_only_exact_original_pointer(campaign, mutation):
    grant = campaign.activate()
    pointer = json.loads((campaign.root / "LATEST").read_bytes())
    assert not grant.allows_identity_transition(campaign.new, campaign.old, pointer)
    assert not grant.allows_identity_transition(campaign.old, campaign.old, pointer)
    assert not grant.allows_identity_transition(campaign.old, campaign.new, {**pointer, **mutation})
    assert not grant.allows_historical_identity_pair(campaign.old, {**campaign.new, "cuda_device_count": 2})


def test_activation_refuses_nonoriginal_latest(campaign):
    put(campaign.root / "LATEST", {**campaign.record["old_checkpoint"], "kind": "PREDICTED"})
    with pytest.raises(repair.FinalizationRepairError):
        campaign.activate()


def test_active_grant_remains_valid_after_truthful_progress(campaign):
    grant = campaign.activate()
    put(campaign.root / "LATEST", {"sequence": 124, "kind": "PREDICTED", "manifest_sha256": sha(b"new")})
    # Validation authenticates retained original evidence, not a substitute for read_latest.
    grant.validate()
    assert campaign.load(active=True).record == campaign.record


@pytest.mark.parametrize("identical", [False, True])
def test_new_failure_always_blocks_including_same_bytes(campaign, identical):
    original = (campaign.root / "FAILED.json").read_bytes()
    grant = campaign.activate()
    put(campaign.root / "FAILED.json", original if identical else {"phase": "later"})
    pointer = json.loads((campaign.root / "LATEST").read_bytes())
    for action in (lambda: campaign.load(active=True), campaign.activate, grant.validate, grant.provenance,
                   lambda: grant.allows_identity_transition(campaign.old, campaign.new, pointer),
                   lambda: grant.allows_historical_identity_pair(campaign.old, campaign.new),
                   lambda: grant.acknowledges_failed_receipt(campaign.receipt_path, campaign.receipt_path.read_bytes())):
        with pytest.raises(repair.FinalizationRepairError):
            action()


@pytest.mark.parametrize("target", ["history/repair-original/FAILED.json",
                                     "receipts/segment-000002-original.json", "FINALIZATION_REPAIR_ACTIVE.json"])
def test_active_evidence_tampering_refused(campaign, target):
    grant = campaign.activate()
    path = campaign.root / target
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(repair.FinalizationRepairError):
        grant.validate()


@pytest.mark.parametrize("target", ["archive", "activation"])
def test_interrupted_activation_preserves_original_latch(campaign, monkeypatch, target):
    original = (campaign.root / "FAILED.json").read_bytes()
    create = repair._create_durable
    def interrupt(path, data):
        if (path.name == repair.ACTIVATION_PATH) == (target == "activation"):
            raise OSError(28, "injected full disk")
        create(path, data)
    monkeypatch.setattr(repair, "_create_durable", interrupt)
    with pytest.raises(OSError):
        campaign.activate()
    assert (campaign.root / "FAILED.json").read_bytes() == original
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load(active=True)


def test_activation_never_overwrites_archive_or_reactivates(campaign):
    archive = put(campaign.root / campaign.record["failed_latch"]["archive_path"], b"prior history")
    with pytest.raises(repair.FinalizationRepairError):
        campaign.activate()
    assert archive.read_bytes() == b"prior history"
    archive.unlink()
    campaign.activate()
    with pytest.raises(repair.FinalizationRepairError):
        campaign.activate()


def test_publication_metadata_needs_external_authority(campaign):
    provenance = campaign.activate().provenance()
    with pytest.raises(repair.FinalizationRepairError):
        repair.validate_repair_provenance(provenance, campaign.root, environ={})
    provenance["authorization"]["new_identity"]["source_tree"] = "e" * 40
    with pytest.raises(repair.FinalizationRepairError):
        repair.validate_repair_provenance(provenance, campaign.root, environ=campaign.env)


def failed_reserve(campaign):
    fields = ("invocation_id", "invocation_token_sha256", "segment_id",
              "scheduler_job_id", "physical_sequence", "started_utc")
    return {**{key: campaign.receipt[key] for key in fields}, "selected_outcome": "F",
            "phase": "cli", "exception_type": "FailureDetailsUnavailable"}


def test_exact_failed_reserve_is_retained_and_acknowledged(campaign):
    reserve = failed_reserve(campaign)
    path = put(campaign.root / ".failure-reserve-100.json", json.dumps(reserve, indent=2).encode())
    original = path.read_bytes()
    grant = campaign.activate()
    assert grant.acknowledges_failed_reserve(reserve)
    assert path.read_bytes() == original
    campaign.receipt_path.unlink()
    with pytest.raises(repair.FinalizationRepairError):
        grant.acknowledges_failed_reserve(reserve)


@pytest.mark.parametrize("field", ["invocation_id", "invocation_token_sha256", "segment_id",
                                   "scheduler_job_id", "physical_sequence", "started_utc"])
@pytest.mark.parametrize("missing", [False, True])
def test_failed_reserve_requires_entire_exact_binding(campaign, field, missing):
    reserve = failed_reserve(campaign)
    if missing:
        del reserve[field]
    else:
        # Equal numeric value must not substitute a float for the bound integer.
        reserve[field] = 2.0 if field == "physical_sequence" else "different"
    assert not campaign.activate().acknowledges_failed_reserve(reserve)


@pytest.mark.parametrize("outcome", ["U", "P", "R", None, True])
def test_only_failed_reserve_selection_is_acknowledged(campaign, outcome):
    reserve = {**failed_reserve(campaign), "selected_outcome": outcome}
    assert not campaign.activate().acknowledges_failed_reserve(reserve)


def test_failed_reserve_cannot_authorize_activation_or_later_failure(campaign):
    reserve = failed_reserve(campaign)
    with pytest.raises(repair.FinalizationRepairError):
        campaign.load().acknowledges_failed_reserve(reserve)
    original = (campaign.root / "FAILED.json").read_bytes()
    grant = campaign.activate()
    put(campaign.root / "FAILED.json", original)
    with pytest.raises(repair.FinalizationRepairError):
        grant.acknowledges_failed_reserve(reserve)


def test_rootless_provenance_authentication_does_not_touch_campaign(campaign):
    provenance = campaign.activate().provenance()
    campaign.root.rename(campaign.root.with_name("unmounted-campaign"))
    record = repair.authenticate_repair_provenance(provenance, "campaign-id", environ=campaign.env)
    assert record == campaign.record
    record["new_identity"]["source_tree"] = "e" * 40
    assert repair.authenticate_repair_provenance(provenance, environ=campaign.env) == campaign.record
    with pytest.raises(repair.FinalizationRepairError):
        repair.validate_repair_provenance(provenance, campaign.root, environ=campaign.env)


def test_rootless_authentication_is_not_execution_authorization(campaign):
    provenance = {"schema": "offshore_dl.finalization_repair.provenance", "schema_version": 1,
                  "authorization_sha256": campaign.env[repair.FINALIZATION_REPAIR_SHA256],
                  "authorization": deepcopy(campaign.record)}
    assert repair.authenticate_repair_provenance(provenance, environ=campaign.env) == campaign.record
    with pytest.raises(repair.FinalizationRepairError):
        repair.validate_repair_provenance(provenance, campaign.root, environ=campaign.env)


@pytest.mark.parametrize("mutation", ["none", "partial", "digest", "grant", "campaign", "extra", "version", "source"])
def test_rootless_provenance_still_requires_explicit_exact_external_authority(campaign, mutation):
    provenance = campaign.activate().provenance()
    environment = dict(campaign.env)
    campaign_id = "campaign-id"
    if mutation == "none":
        environment = {}
    elif mutation == "partial":
        del environment[repair.FINALIZATION_REPAIR_SHA256]
    elif mutation == "digest":
        environment[repair.FINALIZATION_REPAIR_SHA256] = "0" * 64
    elif mutation == "grant":
        campaign.grant_path.write_bytes(campaign.grant_path.read_bytes() + b" ")
    elif mutation == "campaign":
        campaign_id = "other-campaign"
    elif mutation == "extra":
        provenance["extra"] = True
    elif mutation == "version":
        provenance["schema_version"] = True
    else:
        provenance["authorization"]["new_identity"]["source_commit"] = "e" * 40
    with pytest.raises(repair.FinalizationRepairError):
        repair.authenticate_repair_provenance(provenance, campaign_id, environ=environment)


@pytest.mark.parametrize("mutation", ["schema", "owner", "identity", "roots", "action", "receipt"])
def test_rootless_authentication_validates_signed_record_structure(campaign, mutation):
    if mutation == "schema":
        campaign.record["schema_version"] = True
    elif mutation == "owner":
        campaign.record["owner_approval"]["approved"] = False
    elif mutation == "identity":
        campaign.new["cuda_device_count"] = 2
    elif mutation == "roots":
        campaign.record["campaign_roots"] = ["../campaign"]
    elif mutation == "action":
        campaign.record["action"] = "resume-hpo"
    else:
        campaign.record["failed_receipt"]["path"] = "../receipt.json"
    campaign.pin()
    provenance = {"schema": "offshore_dl.finalization_repair.provenance", "schema_version": 1,
                  "authorization_sha256": campaign.env[repair.FINALIZATION_REPAIR_SHA256],
                  "authorization": campaign.record}
    with pytest.raises(repair.FinalizationRepairError):
        repair.authenticate_repair_provenance(provenance, environ=campaign.env)


def _chained_record() -> Any:
    def identity(commit, tree):
        return {"source_commit": commit, "source_tree": tree, "config_sha256": sha(b"config"),
                "search_space_sha256": sha(b"search"), "study_name": "study",
                "optuna_version": "4.5.0", "torch_version": "2.8.0",
                "python_version": "3.11.14", "cuda_device_count": 1}
    return {"schema": "offshore_dl.finalization_repair", "schema_version": 1,
            "owner_approval": {"owner": "owner", "statement": "repair publication", "approved": True},
            "campaign_id": "campaign-id", "campaign_roots": ["/root", "/run/x"],
            "action": "finalization-only",
            "old_checkpoint": {"sequence": 5, "manifest_sha256": sha(b"manifest")},
            "old_identity": identity("a" * 40, "b" * 40), "new_identity": identity("c" * 40, "d" * 40),
            "failed_latch": {"sha256": sha(b"latch"), "archive_path": "history/second/FAILED.json"},
            "failed_receipt": {"path": "receipts/segment-000006-second.json", "sha256": sha(b"receipt"),
                                 "segment_id": "second"},
            "prior_failures": [{"archive_path": "history/first/FAILED.json", "sha256": sha(b"prior"),
                                  "receipt": {"path": "receipts/segment-000002-original.json",
                                              "sha256": sha(b"prior-receipt"), "segment_id": "original"},
                                  "old_identity": identity("0" * 40, "1" * 40),
                                  "new_identity": identity("a" * 40, "b" * 40)}]}


def _chained_provenance(tmp_path: Path, record: Any) -> Any:
    grant = put(tmp_path / "chained-grant.json", record)
    digest = sha(grant.read_bytes())
    environment = {repair.FINALIZATION_REPAIR_PATH: str(grant),
                   repair.FINALIZATION_REPAIR_SHA256: digest}
    provenance = {"schema": "offshore_dl.finalization_repair.provenance", "schema_version": 1,
                  "authorization_sha256": digest, "authorization": record}
    return provenance, environment


def _chained_lineage() -> Any:
    stamp, end = "2026-09-09T00:00:00+00:00", "2026-09-09T01:00:00+00:00"
    def segment(index, segment_id, disposition, before, after, last=False):
        return {"sequence": index, "segment_id": segment_id, "scheduler_job_id": segment_id,
                "disposition": disposition, "checkpoint_before": before, "checkpoint_after": after,
                "start_utc": stamp, "end_utc": None if last else end,
                "elapsed_seconds": None if last else 3600}
    return {"execution_kind": "segmented", "campaign_id": "campaign-id",
            "segments": [segment(0, "original", "FAILED", None, 5),
                         segment(1, "second", "FAILED", 5, 5),
                         segment(2, "third", "COMPLETE", 5, 5, last=True)],
            "checkpoints": [{"sequence": 5, "kind": "PREDICTED", "manifest_sha256": "a" * 64}],
            "final_checkpoint_sequence": 5, "terminal_trial_count": 30}


def test_chained_provenance_excuses_two_historical_failures(tmp_path, monkeypatch):
    from offshore_dl.training.hpo_result_schema import parse_segmentation
    record = _chained_record()
    provenance, environment = _chained_provenance(tmp_path, record)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    assert repair.authenticate_repair_provenance(provenance, "campaign-id",
                                                 environ=environment) == record
    block = parse_segmentation(_chained_lineage(), finalization_repair=provenance)
    assert [row["segment_id"] for row in cast(Any, block)["segments"]] == ["original", "second", "third"]


def test_single_provenance_still_refuses_the_second_failure(tmp_path, monkeypatch):
    from offshore_dl.training.hpo_result_schema import (
        ResultContractError,
        parse_segmentation,
    )
    record = _chained_record()
    del record["prior_failures"]
    provenance, environment = _chained_provenance(tmp_path, record)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ResultContractError) as refused:
        parse_segmentation(_chained_lineage(), finalization_repair=provenance)
    assert refused.value.code == "segmentation_disposition"


@pytest.mark.parametrize("mutation", ["duplicate-prior", "repeat-own", "absolute-archive", "bad-sha",
                               "prior-identity"])
def test_chained_record_structure_is_strict(tmp_path, mutation):
    record = _chained_record()
    if mutation == "duplicate-prior":
        record["prior_failures"].append(deepcopy(record["prior_failures"][0]))
    elif mutation == "repeat-own":
        record["prior_failures"][0]["receipt"]["segment_id"] = "second"
    elif mutation == "absolute-archive":
        record["prior_failures"][0]["archive_path"] = "/history/FAILED.json"
    elif mutation == "bad-sha":
        record["prior_failures"][0]["sha256"] = "not-a-digest"
    else:
        record["prior_failures"][0]["new_identity"]["cuda_device_count"] = 2
    provenance, environment = _chained_provenance(tmp_path, record)
    with pytest.raises(repair.FinalizationRepairError):
        repair.authenticate_repair_provenance(provenance, "campaign-id", environ=environment)


def test_activation_path_is_per_grant_for_chained_repairs(tmp_path):
    single = repair.FinalizationRepair(tmp_path, tmp_path / "grant.json", "sha256:" + "0" * 64,
                                       encode({k: v for k, v in _chained_record().items()
                                               if k != "prior_failures"}))
    assert single._activation_relative() == repair.ACTIVATION_PATH
    record = _chained_record()
    first = repair.FinalizationRepair(tmp_path, tmp_path / "first.json", "sha256:" + "1" * 64,
                                      encode(record))
    second = repair.FinalizationRepair(tmp_path, tmp_path / "second.json", "sha256:" + "2" * 64,
                                       encode(record))
    assert first._activation_relative() != repair.ACTIVATION_PATH
    assert first._activation_relative().startswith("FINALIZATION_REPAIR_ACTIVE_")
    assert first._activation_relative() != second._activation_relative()


def test_chained_predicted_publication_repair_activates_and_transitions(tmp_path):
    FinalizationRepairError = repair.FinalizationRepairError
    campaign = Campaign(tmp_path)
    checkpoint, root = campaign.checkpoint, campaign.root
    for name in ("predicted.pkl", "predictions.npz", "test_metrics.json"):
        put(checkpoint / name, b"prediction-state")
    cursor = {**campaign.cursor, "kind": "PREDICTED", "prediction_ref": "predictions.npz",
              "segment_id": "second", "scheduler_job_id": "200"}
    put(checkpoint / "cursor.json", cursor)
    components = [{"name": path.name, "size": path.stat().st_size, "sha256": sha(path.read_bytes())}
                  for path in sorted(checkpoint.iterdir()) if path.name != "manifest.json"]
    manifest = {"schema": "offshore_dl.stage1_checkpoint", "schema_version": 1, "sequence": 123,
                "kind": "PREDICTED", "identity": campaign.old, "components": components}
    put(checkpoint / "manifest.json", manifest)
    manifest_sha = sha(encode(manifest))
    put(root / "LATEST", {"sequence": 123, "manifest_sha256": manifest_sha, "kind": "PREDICTED"})
    original_latch, original_receipt = (root / "FAILED.json").read_bytes(), campaign.receipt_path.read_bytes()
    prior_latch_path = "history/first/FAILED.json"
    (root / "history" / "first").mkdir(parents=True)
    (root / prior_latch_path).write_bytes(original_latch)
    latch = {"trial_number": 3, "phase": "PREDICTED", "exception_type": "ResultContractError",
             "message": "segmentation_disposition: segments: invalid disposition",
             "sequence": 123, "failed_utc": "2026-09-09T00:02:00+00:00"}
    put(root / "FAILED.json", latch)
    receipt = {**campaign.receipt, "segment_id": "second", "scheduler_job_id": "200",
               "segment_sequence": 3, "physical_sequence": 3, "invocation_id": "second-run",
               "checkpoint_before": 100, "checkpoint_after": 123,
               "started_utc": "2026-09-09T00:00:00+00:00", "ended_utc": "2026-09-09T00:03:00+00:00"}
    receipt_path = root / "receipts" / "segment-000003-second.json"
    put(receipt_path, receipt)
    new_identity = {**campaign.old, "source_commit": "e" * 40, "source_tree": "f" * 40}
    record = {"schema": "offshore_dl.finalization_repair", "schema_version": 1,
              "owner_approval": {"owner": "owner", "statement": "repair publication", "approved": True},
              "campaign_id": "campaign-id", "campaign_roots": [str(root)], "action": "finalization-only",
              "old_checkpoint": {"sequence": 123, "manifest_sha256": manifest_sha},
              "old_identity": campaign.old, "new_identity": new_identity,
              "failed_latch": {"sha256": sha((root / "FAILED.json").read_bytes()),
                                 "archive_path": "history/second/FAILED.json"},
              "failed_receipt": {"path": "receipts/segment-000003-second.json",
                                   "sha256": sha(receipt_path.read_bytes()), "segment_id": "second"},
              "prior_failures": [{"archive_path": prior_latch_path, "sha256": sha(original_latch),
                                    "receipt": {"path": str(campaign.receipt_path.relative_to(root)),
                                                "sha256": sha(original_receipt), "segment_id": "original"},
                                    "old_identity": campaign.old,
                                    "new_identity": {**campaign.old, "source_commit": "1" * 40,
                                                       "source_tree": "2" * 40}}]}
    grant_path = put(tmp_path / "chained-operator-grant.json", record)
    environment = {repair.FINALIZATION_REPAIR_PATH: str(grant_path),
                   repair.FINALIZATION_REPAIR_SHA256: sha(grant_path.read_bytes())}
    inactive = repair.load_finalization_repair(root, "campaign-id", environ=environment,
                                               require_active=False)
    assert inactive is not None
    grant = repair.activate_finalization_repair(root, "campaign-id", environ=environment)
    assert not (root / "FAILED.json").exists()
    assert (root / "history/second/FAILED.json").read_bytes() == encode(latch)
    assert (root / prior_latch_path).read_bytes() == original_latch
    assert (root / grant._activation_relative()).is_file()
    pointer = json.loads((root / "LATEST").read_bytes())
    assert grant.allows_identity_transition(campaign.old, new_identity, pointer)
    assert grant.allows_historical_identity_pair(campaign.old, new_identity)
    prior_new = {**campaign.old, "source_commit": "1" * 40, "source_tree": "2" * 40}
    assert grant.allows_historical_identity_pair(campaign.old, prior_new)
    assert grant.allows_historical_identity_pair(prior_new, campaign.old)
    assert not grant.allows_historical_identity_pair(campaign.old, {**campaign.old, "cuda_device_count": 2})
    assert grant.acknowledges_failed_receipt(receipt_path, receipt_path.read_bytes())
    assert grant.acknowledges_failed_receipt(campaign.receipt_path, original_receipt)
    assert not grant.acknowledges_failed_receipt(campaign.receipt_path, original_receipt + b" ")
    checked = repair.validate_repair_provenance(grant.provenance(), root, "campaign-id",
                                                environ=environment)
    assert checked.authorization_sha256 == environment[repair.FINALIZATION_REPAIR_SHA256]
    tampered = put(root / prior_latch_path, original_latch + b" ")
    assert tampered.read_bytes() != original_latch
    with pytest.raises(FinalizationRepairError):
        repair.load_finalization_repair(root, "campaign-id", environ=environment)


def test_standalone_runtime_and_python39_syntax():
    ast.parse(MODULE.read_text(), feature_version=(3, 9))
    code = '''import importlib.util, sys
spec = importlib.util.spec_from_file_location("repair", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert not any(n.split(".")[0] in {"offshore_dl", "numpy", "torch"} for n in sys.modules)
assert module.load_finalization_repair(module.Path("/absent"), environ={}) is None
assert module._utc("2026-09-09T00:00:00Z").utcoffset().total_seconds() == 0
'''
    result = subprocess.run([sys.executable, "-I", "-S", "-c", code, str(MODULE)],
                            capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stderr
