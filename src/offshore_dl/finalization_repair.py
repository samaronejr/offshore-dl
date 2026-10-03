"""Explicit, externally pinned authorization for one Stage-1 serializer repair.

The operator supplies FINALIZATION_REPAIR_PATH and FINALIZATION_REPAIR_SHA256
(raw hex or ``sha256:`` hex). The JSON grant has exactly these fields::

    schema = "offshore_dl.finalization_repair", schema_version = 1
    owner_approval = {owner: nonempty string, statement: nonempty string,
                      approved: true}
    campaign_id = nonempty string
    campaign_roots = [absolute normalized host/container root aliases]
    action = "finalization-only"
    old_checkpoint = {sequence: integer, manifest_sha256: "sha256:..."}
    old_identity, new_identity = complete CheckpointIdentity JSON objects
    failed_latch = {sha256: "sha256:...", archive_path: "history/..."}
    failed_receipt = {path: "receipts/...json", sha256: "sha256:...",
                      segment_id: nonempty string}
    prior_failures = [{archive_path, sha256, receipt = {...},
                       old_identity, new_identity}]  (optional, chained repairs:
                       each prior failure's own source-only identity transition)

Only source_commit/source_tree may change, and at least one must change. The
external digest authenticates the owner's statement; an embedded digest or
approval boolean alone is NOT authority. No project/scientific imports or
pickle deserialization occur here. Cursor/SQLite state and every component's
bytes are checked, but the caller must retain its normal model/study parsers.

Readers never mutate disk. Activation requires the caller-held campaign writer
lock: create/fsync an exact archive, create/fsync FINALIZATION_REPAIR_ACTIVE.json,
then unlink/fsync FAILED.json. Existing archive/activation paths are never
reused. Interrupted activation fails closed and needs explicit operator
reconciliation, not an automatic retry. Every later FAILED.json blocks, even
if its bytes happen to equal the acknowledged original. Callers must also
retain failure-reserve, history, and execution-admission gates.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

FINALIZATION_REPAIR_PATH = "FINALIZATION_REPAIR_PATH"
FINALIZATION_REPAIR_SHA256 = "FINALIZATION_REPAIR_SHA256"
ACTIVATION_PATH = "FINALIZATION_REPAIR_ACTIVE.json"
_PUBLICATION_REFUSAL_MESSAGE = "segmentation_disposition: segments: invalid disposition"
_PREDICTION_COMPONENTS = {"predicted.pkl", "predictions.npz", "test_metrics.json"}
_SCHEMA = "offshore_dl.finalization_repair"
_MESSAGE = "Object arrays cannot be saved when allow_pickle=False"
_IDENTITY_FIELDS = {
    "source_commit", "source_tree", "config_sha256", "search_space_sha256",
    "study_name", "optuna_version", "torch_version", "python_version", "cuda_device_count",
}
_CURSOR_FIELDS = {
    "kind", "sequence", "trial_number", "trial_id", "next_fold", "completed_fold_results",
    "best_epochs", "final_next_fold", "final_fold_results", "final_fit_done", "prediction_ref",
    "publication_ref", "segment_id", "scheduler_job_id", "spent_seconds",
    "terminal_trial_numbers", "best_trial_number", "best_params", "best_value",
}
_REQUIRED_COMPONENTS = {
    "study.db", "sampler.pkl", "rng.pkl", "cursor.json", "final_folds.pkl",
    "final_model.pt", "final_fit_state.pkl",
}


class FinalizationRepairError(ValueError):
    """A configured repair grant or its bound evidence is invalid."""


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise FinalizationRepairError(detail)


def _keys(value: Any, keys: set[str]) -> None:
    _require(isinstance(value, dict) and set(value) == keys, "Invalid object fields")


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _integer(value: Any, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value <= 2**31 - 1


def _sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _digest(value: Any, *, external: bool = False) -> str:
    _require(isinstance(value, str), "Missing digest")
    if external and re.fullmatch(r"[0-9a-f]{64}", value):
        value = "sha256:" + value
    _require(re.fullmatch(r"sha256:[0-9a-f]{64}", value) is not None, "Invalid SHA256")
    return value


def _encode(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _decode(data: bytes) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            _require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result

    def constant(value: str) -> None:
        raise FinalizationRepairError("Nonfinite JSON constant: " + value)

    try:
        value = json.loads(data, object_pairs_hook=unique, parse_constant=constant)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise FinalizationRepairError("Invalid JSON") from error
    _require(isinstance(value, dict), "Expected JSON object")
    return value


def _relative(value: Any, prefix: str | None = None) -> str:
    _require(_text(value), "Missing relative path")
    path = Path(value)
    _require(not path.is_absolute() and path.as_posix() == value
             and ".." not in path.parts and value != ".", "Unsafe relative path")
    if prefix is not None:
        _require(len(path.parts) >= 2 and path.parts[0] == prefix, "Wrong history path")
    return value


def _path(root: Path, relative: str) -> Path:
    path = root / _relative(relative)
    for part in (path, *path.parents):
        _require(not part.is_symlink(), "Evidence must not traverse symlinks")
        if part == root:
            break
    return path


def _read(path: Path) -> bytes:
    try:
        _require(path.is_file() and not path.is_symlink(), "Missing regular evidence file")
        return path.read_bytes()
    except OSError as error:
        raise FinalizationRepairError("Cannot read evidence: " + str(path)) from error


def _identity(value: Any) -> None:
    _keys(value, _IDENTITY_FIELDS)
    for field in _IDENTITY_FIELDS - {"cuda_device_count"}:
        _require(_text(value[field]), "Incomplete checkpoint identity")
    for field in ("source_commit", "source_tree"):
        _require(re.fullmatch(r"[0-9a-f]{40}", value[field]) is not None, "Invalid source identity")
    for field in ("config_sha256", "search_space_sha256"):
        _digest(value[field])
    _require(_integer(value["cuda_device_count"]), "Invalid device identity")


def _parse_record(data: bytes, root: Path | None, campaign_id: str | None) -> dict[str, Any]:
    record = _decode(data)
    base_keys = {"schema", "schema_version", "owner_approval", "campaign_id", "campaign_roots",
                   "action", "old_checkpoint", "old_identity", "new_identity",
                   "failed_latch", "failed_receipt"}
    if "prior_failures" in record:
        _keys(record, base_keys | {"prior_failures"})
        priors = record["prior_failures"]
        _require(isinstance(priors, list) and bool(priors), "Invalid prior failures")
        seen: set[str] = set()
        for prior in priors:
            _keys(prior, {"archive_path", "sha256", "receipt", "old_identity", "new_identity"})
            _digest(prior["sha256"])
            _relative(prior["archive_path"], "history")
            _keys(prior["receipt"], {"path", "sha256", "segment_id"})
            _digest(prior["receipt"]["sha256"])
            _relative(prior["receipt"]["path"], "receipts")
            _require(_text(prior["receipt"]["segment_id"]), "Missing prior failed segment")
            _require(prior["receipt"]["segment_id"] not in seen, "Duplicate prior failed segment")
            seen.add(prior["receipt"]["segment_id"])
            prior_old, prior_new = prior["old_identity"], prior["new_identity"]
            _identity(prior_old)
            _identity(prior_new)
            _require(prior_old != prior_new and all(prior_old[key] == prior_new[key] for key in
                     _IDENTITY_FIELDS - {"source_commit", "source_tree"}),
                     "Prior identity transition is not source-only")
        _require(record["failed_receipt"]["segment_id"] not in seen, "Repaired segment repeated")
    else:
        _keys(record, base_keys)
    _require(record["schema"] == _SCHEMA and type(record["schema_version"]) is int
             and record["schema_version"] == 1, "Unsupported repair schema")
    _keys(record["owner_approval"], {"owner", "statement", "approved"})
    approval = record["owner_approval"]
    _require(approval["approved"] is True and _text(approval["owner"])
             and _text(approval["statement"]), "Owner approval required")
    _require(record["action"] == "finalization-only", "Action is not finalization-only")
    _require(_text(record["campaign_id"]) and
             (campaign_id is None or record["campaign_id"] == campaign_id), "Campaign differs")
    roots = record["campaign_roots"]
    _require(isinstance(roots, list) and bool(roots), "Root aliases required")
    for alias in roots:
        _require(_text(alias) and Path(alias).is_absolute()
                 and Path(alias).as_posix() == alias and ".." not in Path(alias).parts,
                 "Invalid root alias")
    _require(len(set(roots)) == len(roots), "Duplicate campaign root alias")
    if root is not None:
        _require(root.as_posix() in roots, "Campaign root not authorized")
        _require(root.is_dir() and root.resolve() == root, "Campaign root must be a real directory")
    old, new = record["old_identity"], record["new_identity"]
    _identity(old)
    _identity(new)
    _require(old != new and all(old[key] == new[key] for key in
             _IDENTITY_FIELDS - {"source_commit", "source_tree"}), "Identity transition is not source-only")
    checkpoint = record["old_checkpoint"]
    _keys(checkpoint, {"sequence", "manifest_sha256"})
    _require(_integer(checkpoint["sequence"]), "Invalid checkpoint sequence")
    _digest(checkpoint["manifest_sha256"])
    _keys(record["failed_latch"], {"sha256", "archive_path"})
    _digest(record["failed_latch"]["sha256"])
    _relative(record["failed_latch"]["archive_path"], "history")
    _keys(record["failed_receipt"], {"path", "sha256", "segment_id"})
    _digest(record["failed_receipt"]["sha256"])
    _relative(record["failed_receipt"]["path"], "receipts")
    _require(_text(record["failed_receipt"]["segment_id"]), "Missing failed segment")
    return record


def _utc(value: Any) -> datetime:
    _require(_text(value), "Missing evidence timestamp")
    try:
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        stamp = datetime.fromisoformat(normalized)
        offset = stamp.utcoffset()
        _require(offset is not None and offset.total_seconds() == 0, "Evidence timestamp must be UTC")
        return stamp
    except ValueError as error:
        raise FinalizationRepairError("Invalid evidence timestamp") from error


def _checkpoint(root: Path, record: dict[str, Any]) -> dict[str, Any]:
    binding = record["old_checkpoint"]
    prefix = "checkpoints/{:06d}/".format(binding["sequence"])
    manifest_bytes = _read(_path(root, prefix + "manifest.json"))
    _require(_sha(manifest_bytes) == binding["manifest_sha256"], "Original manifest digest differs")
    manifest = _decode(manifest_bytes)
    _keys(manifest, {"schema", "schema_version", "sequence", "kind", "identity", "components"})
    _require(manifest["schema"] == "offshore_dl.stage1_checkpoint"
             and type(manifest["schema_version"]) is int and manifest["schema_version"] == 1
             and type(manifest["sequence"]) is int and manifest["sequence"] == binding["sequence"]
             and manifest["kind"] in ("FINAL_FIT_DONE", "PREDICTED")
             and _encode(manifest["identity"]) == _encode(record["old_identity"]), "Original checkpoint differs")
    _require(isinstance(manifest["components"], list), "Invalid component inventory")
    names: set[str] = set()
    for component in manifest["components"]:
        _keys(component, {"name", "sha256", "size"})
        name = _relative(component["name"])
        _require(name not in names and name != "manifest.json", "Duplicate/reserved component")
        names.add(name)
        path = _path(root, prefix + name)
        _require(type(component["size"]) is int and component["size"] > 0 and path.is_file(),
                 "Missing/empty checkpoint component")
        _digest(component["sha256"])
        try:
            digest, size = hashlib.sha256(), 0
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
        except OSError as error:
            raise FinalizationRepairError("Cannot hash checkpoint component") from error
        _require(size == component["size"] and "sha256:" + digest.hexdigest() == component["sha256"],
                 "Checkpoint component digest/size differs")
    _require(_REQUIRED_COMPONENTS <= names, "Missing final-fit state")
    cursor = _decode(_read(_path(root, prefix + "cursor.json")))
    _keys(cursor, _CURSOR_FIELDS)
    numbers, folds, epochs = (cursor["terminal_trial_numbers"], cursor["final_fold_results"], cursor["best_epochs"])
    _require(type(cursor["sequence"]) is int and cursor["sequence"] == binding["sequence"]
             and cursor["kind"] in ("FINAL_FIT_DONE", "PREDICTED") and cursor["final_fit_done"] is True
             and cursor["trial_id"] is None and type(cursor["next_fold"]) is int and cursor["next_fold"] == 0
             and cursor["completed_fold_results"] == []
             and cursor["publication_ref"] is None,
             "Cursor is not finalization-only")
    _require(isinstance(numbers, list) and all(type(n) is int for n in numbers)
             and numbers == list(range(30)), "Exactly 30 terminal trials required")
    _require(type(cursor["final_next_fold"]) is int and cursor["final_next_fold"] == 5
             and isinstance(folds, list) and len(folds) == 5
             and all(isinstance(fold, dict) and type(fold.get("fold_idx")) is int
                     and fold["fold_idx"] == index for index, fold in enumerate(folds)),
             "Five contiguous final folds required")
    _require(isinstance(epochs, list) and len(epochs) == 5 and all(_integer(e) for e in epochs)
             and all(isinstance(fold.get("history"), dict)
                     and type(fold["history"].get("best_epoch")) is int
                     and fold["history"]["best_epoch"] == epoch for fold, epoch in zip(folds, epochs)),
             "Final fold epochs differ")
    _require(_integer(cursor["best_trial_number"]) and cursor["best_trial_number"] in numbers
             and isinstance(cursor["best_params"], dict) and bool(cursor["best_params"])
             and type(cursor["best_value"]) in (int, float) and math.isfinite(cursor["best_value"])
             and _integer(cursor["trial_number"]) and cursor["trial_number"] in numbers
             and _integer(cursor["spent_seconds"])
             and _text(cursor["segment_id"]) and _text(cursor["scheduler_job_id"]), "Durable winner missing")
    if cursor["kind"] == "PREDICTED":
        _require(manifest["kind"] == "PREDICTED"
                 and _PREDICTION_COMPONENTS <= names
                 and cursor["prediction_ref"] == "predictions.npz"
                 and cursor["publication_ref"] is None, "Prediction state incomplete")
    else:
        _require(manifest["kind"] == "FINAL_FIT_DONE"
                 and cursor["prediction_ref"] is None
                 and cursor["publication_ref"] is None, "Cursor is not finalization-only")
    database = _path(root, prefix + "study.db")
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            _require(db.execute("PRAGMA quick_check").fetchall() == [("ok",)], "Invalid study snapshot")
            studies = db.execute("SELECT study_id, study_name FROM studies").fetchall()
            _require(len(studies) == 1 and studies[0][1] == record["old_identity"]["study_name"],
                     "Study identity differs")
            trials = db.execute("SELECT number, state FROM trials WHERE study_id=? ORDER BY number",
                                (studies[0][0],)).fetchall()
            _require([row[0] for row in trials] == numbers
                     and all(row[1] in ("COMPLETE", "PRUNED") for row in trials)
                     and trials[cursor["best_trial_number"]][1] == "COMPLETE", "Study is not complete")
    except sqlite3.Error as error:
        raise FinalizationRepairError("Cannot validate study snapshot") from error
    return cursor


@dataclass(frozen=True)
class FinalizationRepair:
    """Validated grant handle. Obtain via load/activate, never construct directly.

    The immutable bytes prevent accidental mutation of a cached identity grant.
    Predicates are narrow exceptions to existing gates, not replacements for
    those gates. They recheck activation, archive, receipt, and the live latch.
    Full validation additionally hashes every original checkpoint component.
    """

    root: Path
    authorization_path: Path
    authorization_sha256: str
    _record_bytes: bytes

    @property
    def record(self) -> dict[str, Any]:
        """Return an independent JSON copy of the authenticated record."""
        return _decode(self._record_bytes)

    def _activation_relative(self) -> str:
        # Chained repairs (records carrying prior_failures) use a per-grant
        # activation file so the original activation is never replaced. Single
        # repairs keep the legacy path byte-for-byte.
        if "prior_failures" in self.record:
            return f"FINALIZATION_REPAIR_ACTIVE_{self.authorization_sha256[:16]}.json"
        return ACTIVATION_PATH

    def _activation(self) -> dict[str, Any]:
        record = self.record
        return {"schema": _SCHEMA + ".activation", "schema_version": 1,
                "authorization_sha256": self.authorization_sha256,
                "campaign_id": record["campaign_id"], "action": record["action"],
                "failed_latch": record["failed_latch"], "failed_receipt": record["failed_receipt"],
                "old_checkpoint": record["old_checkpoint"]}

    def _evidence(self, *, require_active: bool) -> dict[str, Any]:
        record = self.record
        latch_path = _path(self.root, "FAILED.json")
        active_path = _path(self.root, self._activation_relative())
        if require_active:
            _require(not os.path.lexists(latch_path), "A live FAILED.json blocks repair")
            _require(_read(active_path) == _encode(self._activation()), "Activation differs or is incomplete")
            latch_path = _path(self.root, record["failed_latch"]["archive_path"])
        else:
            _require(not os.path.lexists(active_path), "Repair activation already exists")
        latch_bytes = _read(latch_path)
        _require(_sha(latch_bytes) == record["failed_latch"]["sha256"], "Original failure bytes differ")
        latch = _decode(latch_bytes)
        serializer = (latch.get("phase") == "FINAL_FIT_DONE" and latch.get("exception_type") == "ValueError"
                      and latch.get("message") == _MESSAGE)
        publication = (latch.get("phase") == "PREDICTED" and latch.get("exception_type") == "ResultContractError"
                       and latch.get("message") == _PUBLICATION_REFUSAL_MESSAGE)
        _require((serializer or publication) and type(latch.get("sequence")) is int
                 and latch["sequence"] == record["old_checkpoint"]["sequence"], "Failure is not repairable")
        for prior in record.get("prior_failures", []):
            prior_latch_bytes = _read(_path(self.root, prior["archive_path"]))
            _require(_sha(prior_latch_bytes) == prior["sha256"], "Prior failure bytes differ")
            prior_receipt_bytes = _read(_path(self.root, prior["receipt"]["path"]))
            _require(_sha(prior_receipt_bytes) == prior["receipt"]["sha256"], "Prior failed receipt bytes differ")
            prior_receipt = _decode(prior_receipt_bytes)
            _require(prior_receipt.get("disposition") == "FAILED"
                     and prior_receipt.get("segment_id") == prior["receipt"]["segment_id"],
                     "Prior failed execution evidence missing")
        bound = record["failed_receipt"]
        content = _read(_path(self.root, bound["path"]))
        _require(_sha(content) == bound["sha256"], "Original failed receipt bytes differ")
        receipt = _decode(content)
        _require(receipt.get("disposition") == "FAILED" and type(receipt.get("exit_code")) is int
                 and receipt["exit_code"] == 3 and receipt.get("segment_id") == bound["segment_id"]
                 and receipt.get("execution_admitted") is True
                 and _integer(receipt.get("segment_sequence"), 1)
                 and _integer(receipt.get("physical_sequence"), 1)
                 and receipt["segment_sequence"] <= receipt["physical_sequence"]
                 and _text(receipt.get("invocation_id")) and _text(receipt.get("scheduler_job_id"))
                 and isinstance(receipt.get("invocation_token_sha256"), str)
                 and re.fullmatch(r"[0-9a-f]{64}", receipt["invocation_token_sha256"]) is not None,
                 "Original failed execution evidence missing")
        _require(type(receipt.get("checkpoint_after")) is int
                 and receipt["checkpoint_after"] == latch["sequence"]
                 and "checkpoint_before" in receipt
                 and (receipt["checkpoint_before"] is None or
                      _integer(receipt["checkpoint_before"]) and receipt["checkpoint_before"] <= latch["sequence"])
                 and type(receipt.get("terminal_trials_after")) is int
                 and receipt["terminal_trials_after"] == 30, "Failure checkpoint binding differs")
        _require(_utc(receipt.get("started_utc")) <= _utc(latch.get("failed_utc"))
                 <= _utc(receipt.get("ended_utc")), "Failure is outside original execution")
        if "segment_id" in latch:
            _require(latch["segment_id"] == bound["segment_id"], "Failure segment differs")
        return receipt

    def validate(self, *, require_active: bool = True) -> None:
        """Revalidate external grant bytes, complete original snapshot, and failure.

        Inactive validation also requires LATEST to be exactly the original
        FINAL_FIT_DONE pointer. Active validation permits truthful later pointers;
        the normal checkpoint reader must still validate the selected pointer.
        """
        _require(_sha(_read(self.authorization_path)) == self.authorization_sha256
                 == _sha(self._record_bytes), "External authorization changed")
        record = _parse_record(self._record_bytes, self.root, None)
        receipt = self._evidence(require_active=require_active)
        cursor = _checkpoint(self.root, record)
        latch_path = record["failed_latch"]["archive_path"] if require_active else "FAILED.json"
        latch = _decode(_read(_path(self.root, latch_path)))
        _require(type(latch.get("trial_number")) is int
                 and latch["trial_number"] == cursor["best_trial_number"], "Failure winner differs")
        if receipt["checkpoint_before"] != receipt["checkpoint_after"]:
            _require(all(receipt[key] == cursor[key] for key in ("segment_id", "scheduler_job_id")),
                     "Failed receipt is not checkpoint writer")
        if not require_active:
            pointer = _decode(_read(_path(self.root, "LATEST")))
            manifest_kind = _decode(_read(_path(
                self.root, "checkpoints/{:06d}/manifest.json".format(record["old_checkpoint"]["sequence"]))))["kind"]
            _require(_encode(pointer) == _encode({**record["old_checkpoint"], "kind": manifest_kind}),
                     "Only original finalization pointer can activate")

    def allows_identity_transition(self, stored_identity: Mapping[str, Any],
                                   expected_identity: Mapping[str, Any],
                                   pointer: Mapping[str, Any]) -> bool:
        """Allow only old -> new at the exact originally authorized LATEST target."""
        self._evidence(require_active=True)
        record = self.record
        manifest_kind = _decode(_read(_path(
            self.root, "checkpoints/{:06d}/manifest.json".format(record["old_checkpoint"]["sequence"]))))["kind"]
        return (_encode(dict(stored_identity)) == _encode(record["old_identity"])
                and _encode(dict(expected_identity)) == _encode(record["new_identity"])
                and _encode(dict(pointer)) == _encode({**record["old_checkpoint"], "kind": manifest_kind}))

    def allows_historical_identity_pair(self, left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
        """Permit the exact old/new pair, in either iteration order, in history only.

        Chained repairs additionally permit each pinned prior transition, so a
        history spanning several owner-authorized source changes reconciles.
        This never authorizes resuming an old retained generation or adopting an
        orphan. Ordinary equal-identity reconciliation remains the caller's job.
        """
        self._evidence(require_active=True)
        record = self.record
        pair = {_encode(dict(left)), _encode(dict(right))}
        if pair == {_encode(record["old_identity"]), _encode(record["new_identity"])}:
            return True
        return any(pair == {_encode(prior["old_identity"]), _encode(prior["new_identity"])}
                   for prior in record.get("prior_failures", []))

    def acknowledges_failed_receipt(self, path: Path, content: bytes) -> bool:
        """Recognize only the bound path AND byte-exact original FAILED execution.

        Chained repairs additionally recognize their byte-pinned prior failures,
        so retained history with several authorized FAILED receipts stays
        reconcilable. Every candidate is still rechecked against disk here."""
        self._evidence(require_active=True)
        record = self.record
        candidates = [record["failed_receipt"]] + [
            prior["receipt"] for prior in record.get("prior_failures", [])]
        candidate = path if path.is_absolute() else self.root / path
        return any(candidate == _path(self.root, bound["path"]) and _sha(content) == bound["sha256"]
                   and content == _read(candidate) for bound in candidates)

    def acknowledges_failed_reserve(self, reserve: Mapping[str, Any]) -> bool:
        """Recognize an F reserve bound to the exact acknowledged failed execution.

        The receipt is authenticated by its original bytes, not by caller-supplied
        receipt fields. Match the complete six-field invocation binding, including
        types. This does not authorize relabeling, deleting, or editing the reserve;
        all unrelated reserve/completeness checks remain mandatory.
        """
        receipt = self._evidence(require_active=True)
        fields = ("invocation_id", "invocation_token_sha256", "segment_id",
                  "scheduler_job_id", "physical_sequence", "started_utc")
        return reserve.get("selected_outcome") == "F" and all(
            key in reserve and type(reserve[key]) is type(receipt[key])
            and reserve[key] == receipt[key] for key in fields)

    def provenance(self) -> dict[str, Any]:
        """JSON metadata for effective_execution.finalization_repair (not segmentation)."""
        self.validate()
        return {"schema": _SCHEMA + ".provenance", "schema_version": 1,
                "authorization_sha256": self.authorization_sha256, "authorization": self.record}


def _external_authorization(environ: Mapping[str, str] | None) -> tuple[Path, str, bytes] | None:
    environment = os.environ if environ is None else environ
    configured = [key in environment for key in (FINALIZATION_REPAIR_PATH, FINALIZATION_REPAIR_SHA256)]
    if not any(configured):
        return None
    _require(all(configured), "Both external repair variables are required")
    external_path = environment[FINALIZATION_REPAIR_PATH]
    _require(_text(external_path) and Path(external_path).is_absolute(), "Absolute external grant path required")
    path = Path(external_path)
    digest = _digest(environment[FINALIZATION_REPAIR_SHA256], external=True)
    content = _read(path)
    _require(_sha(content) == digest, "External authorization digest differs")
    return path, digest, content


def load_finalization_repair(root: Path, campaign_id: str | None = None, *,
                             environ: Mapping[str, str] | None = None,
                             require_active: bool = True) -> FinalizationRepair | None:
    """Return None only when BOTH external variables are absent; otherwise validate.

    ``require_active=False`` is operator inspection only: its handle cannot
    authorize any exception before activation. Explicit environ represents the
    caller's trusted job grant, never metadata extracted from an artifact.
    """
    external = _external_authorization(environ)
    if external is None:
        return None
    path, digest, content = external
    root = Path(os.path.abspath(root))
    _parse_record(content, root, campaign_id)
    repair = FinalizationRepair(root, path, digest, content)
    repair.validate(require_active=require_active)
    return repair


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _create_durable(path: Path, content: bytes) -> None:
    missing: list[Path] = []
    parent = path.parent
    while not parent.exists():
        missing.append(parent)
        parent = parent.parent
    for directory in reversed(missing):
        directory.mkdir()
        _fsync_directory(directory.parent)
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    _fsync_directory(path.parent)


def activate_finalization_repair(root: Path, campaign_id: str | None = None, *,
                                 environ: Mapping[str, str] | None = None) -> FinalizationRepair:
    """One-shot operator action UNDER CALLER-HELD WRITER LOCK; preserve all old bytes.

    No state/receipt/checkpoint edits. An existing archive or activation is a hard
    error, including interrupted activation. OSError is propagated on write or
    durability failure; the original latch is removed only after durable proof.
    """
    repair = load_finalization_repair(root, campaign_id, environ=environ, require_active=False)
    _require(repair is not None, "Explicit external authorization required")
    assert repair is not None
    archive = _path(repair.root, repair.record["failed_latch"]["archive_path"])
    _require(not os.path.lexists(archive), "Archive already exists; operator reconciliation required")
    latch = _path(repair.root, "FAILED.json")
    content = _read(latch)
    _require(_sha(content) == repair.record["failed_latch"]["sha256"], "Failure changed before activation")
    _create_durable(archive, content)
    _create_durable(_path(repair.root, repair._activation_relative()), _encode(repair._activation()))
    _require(_read(latch) == content, "Failure changed during activation")
    latch.unlink()
    _fsync_directory(repair.root)
    repair.validate()
    return repair


def authenticate_repair_provenance(value: Mapping[str, Any], campaign_id: str | None = None, *,
                                   environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Authenticate structure against an EXTERNAL grant without accessing a root.

    Return an independent authorization-record dictionary, not an execution
    authorization handle. Intended for schema parsers without a root parameter:
    roots may be unavailable host/container aliases. This checks the external
    grant's bytes/digest, full record schema, source-only transition, campaign,
    and exact provenance structure. It does NOT prove activation, original
    failure evidence, snapshot completeness, or absence of a new failure.
    ``validate_repair_provenance(..., root, ...)`` must perform those disk checks
    before admission/publication acceptance. Embedded metadata is never a grant.
    """
    external = _external_authorization(environ)
    _require(external is not None, "Provenance is not external authorization")
    assert external is not None
    _, digest, content = external
    record = _parse_record(content, None, campaign_id)
    expected = {"schema": _SCHEMA + ".provenance", "schema_version": 1,
                "authorization_sha256": digest, "authorization": record}
    _require(_encode(dict(value)) == _encode(expected), "Repair provenance differs")
    return record


def validate_repair_provenance(value: Mapping[str, Any], root: Path,
                               campaign_id: str | None = None, *,
                               environ: Mapping[str, str] | None = None) -> FinalizationRepair:
    """Validate publication metadata against explicit EXTERNAL authorization/evidence."""
    repair = load_finalization_repair(root, campaign_id, environ=environ)
    _require(repair is not None, "Provenance is not external authorization")
    assert repair is not None
    _require(_encode(dict(value)) == _encode(repair.provenance()), "Repair provenance differs")
    return repair
