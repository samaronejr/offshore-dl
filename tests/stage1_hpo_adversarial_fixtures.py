from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
)
from offshore_dl.evaluation.three_w_identity import canonical_json_bytes
from tests.stage1_hpo_federation_fixtures import ArtifactMutation, ReceiptMutation


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_ref(path: Path) -> JsonObject:
    return {"path": str(path), "sha256": _digest(path)}


def _reference(manifest: JsonObject, model: str) -> JsonObject:
    references = manifest.get("artifacts")
    assert isinstance(references, list), "fixture references are missing"
    return next(
        row for row in references if is_json_object(row) and row.get("model") == model
    )


def mutate_artifact(
    manifest: JsonObject,
    model: str,
    mutation: ArtifactMutation,
) -> None:
    reference = _reference(manifest, model)
    artifact_ref = reference.get("artifact")
    if not is_json_object(artifact_ref):
        raise AssertionError("fixture artifact reference is missing")
    path = Path(str(artifact_ref["path"]))
    payload = parse_json_value(path.read_text(encoding="utf-8"))
    if not is_json_object(payload):
        raise AssertionError("fixture artifact is malformed")
    hpo = payload.get("hpo")
    split = payload.get("split_metadata")
    if not is_json_object(hpo) or not is_json_object(split):
        raise AssertionError("fixture claim fields are missing")
    trials = hpo.get("trials")
    assert isinstance(trials, list), "fixture trials are missing"
    trial_count = {"29_trials": 29, "31_trials": 31}.get(mutation)
    if trial_count == 29:
        _ = trials.pop()
        hpo["n_trials"] = trial_count
    if trial_count == 31:
        trial = copy.deepcopy(trials[-1])
        if not is_json_object(trial):
            raise AssertionError("fixture trial is malformed")
        trial["number"] = 30
        trials.append(trial)
        hpo["n_trials"] = trial_count
    trial_fold_count = {"four_trial_folds": 4, "six_trial_folds": 6}.get(mutation)
    if trial_fold_count is not None:
        for trial in trials:
            if is_json_object(trial):
                trial["planned_fold_count"] = trial_fold_count
                trial["observed_fold_count"] = trial_fold_count
    final_fold_count = {"four_final_folds": 4, "six_final_folds": 6}.get(mutation)
    if final_fold_count is not None:
        split["n_cv_folds"] = final_fold_count
    state = {"running": "RUNNING", "waiting": "WAITING"}.get(mutation)
    if state is not None and is_json_object(trials[-1]):
        trials[-1]["state"] = state
    foreign_number = {"foreign": 300}.get(mutation)
    if foreign_number is not None and is_json_object(trials[-1]):
        trials[-1]["number"] = foreign_number
    purpose = {"diagnostic": "diagnostic"}.get(mutation)
    if purpose is not None:
        payload["artifact_purpose"] = purpose
    seed = {"seed_7": 7}.get(mutation)
    if seed is not None:
        payload["seed"] = seed
    final_evaluation = {"final_evaluation_false": False}.get(mutation)
    if final_evaluation is not None:
        payload["final_evaluation"] = final_evaluation
    _ = path.write_bytes(canonical_json_bytes(payload))
    artifact_ref["sha256"] = _digest(path)
    _rebind_receipt_artifacts(reference, artifact_ref)


def _rebind_receipt_artifacts(
    reference: JsonObject,
    artifact_ref: JsonObject,
) -> None:
    receipts = reference.get("receipts")
    if not is_json_object(receipts):
        raise AssertionError("fixture receipts are missing")
    for kind in ("authority", "validator", "start", "finish"):
        receipt_ref = receipts.get(kind)
        if not is_json_object(receipt_ref):
            raise AssertionError("fixture receipt ref is malformed")
        path = Path(str(receipt_ref["path"]))
        receipt = parse_json_value(path.read_text(encoding="utf-8"))
        if not is_json_object(receipt):
            raise AssertionError("fixture receipt body is malformed")
        receipt["artifact"] = copy.deepcopy(artifact_ref)
        _ = path.write_bytes(canonical_json_bytes(receipt))
        receipt_ref["sha256"] = _digest(path)


def mutate_receipt(manifest: JsonObject, mutation: ReceiptMutation) -> None:
    reference = _reference(manifest, mutation.model)
    receipts = reference.get("receipts")
    if not is_json_object(receipts):
        raise AssertionError("fixture receipts are missing")
    receipt_ref = receipts.get(mutation.kind)
    if not is_json_object(receipt_ref):
        raise AssertionError("fixture receipt ref is missing")
    path = Path(str(receipt_ref["path"]))
    body = parse_json_value(path.read_text(encoding="utf-8"))
    if not is_json_object(body):
        raise AssertionError("fixture receipt is malformed")
    body[mutation.field] = mutation.value
    _ = path.write_bytes(canonical_json_bytes(body))
    receipt_ref["sha256"] = _digest(path)


def substitute_authenticated_identity(
    manifest: JsonObject,
    field: str,
    value: str,
) -> None:
    identities = manifest.get("identities")
    references = manifest.get("artifacts")
    if not is_json_object(identities) or not isinstance(references, list):
        raise AssertionError("fixture identity authority is missing")
    identities[field] = value
    for raw_reference in references:
        if not is_json_object(raw_reference):
            raise AssertionError("fixture artifact ref is malformed")
        row_identities = raw_reference.get("identities")
        receipts = raw_reference.get("receipts")
        if not is_json_object(row_identities) or not is_json_object(receipts):
            raise AssertionError("fixture identity binding is missing")
        row_identities[field] = value
        for kind in ("authority", "validator", "start", "finish"):
            receipt_ref = receipts.get(kind)
            if not is_json_object(receipt_ref):
                raise AssertionError("fixture receipt ref is malformed")
            path = Path(str(receipt_ref["path"]))
            body = parse_json_value(path.read_text(encoding="utf-8"))
            if not is_json_object(body):
                raise AssertionError("fixture receipt body is malformed")
            receipt_identities = body.get("identities")
            if not is_json_object(receipt_identities):
                raise AssertionError("fixture receipt identities are missing")
            receipt_identities[field] = value
            _ = path.write_bytes(canonical_json_bytes(body))
            receipt_ref["sha256"] = _digest(path)


def add_arbitrary_source_equivalence(manifest: JsonObject, model: str) -> None:
    reference = _reference(manifest, model)
    root = Path(str(reference["source_root"]))
    path = root / "source-equivalence.json"
    _ = path.write_bytes(canonical_json_bytes({"arbitrary": "accepted-before-fix"}))
    reference["source_equivalence"] = _file_ref(path)
