"""Publication-time lineage and read-only reconciliation with campaign receipts."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import NoReturn, cast

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.hpo_result_schema import (
    ResultContractError,
    parse_segmentation,
)


def _fail(code: str, detail: str) -> NoReturn:
    raise ResultContractError(code, "segmentation", detail)


def _read(path: Path) -> JsonObject:
    value = parse_json_value(path.read_text())
    if not is_json_object(value):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def build_segment_lineage(root: Path, campaign_id: str) -> JsonObject:
    """Called after PREDICTED is committed, before publishing any artifact."""
    latest = _read(root / "LATEST")
    final = cast(int, latest["sequence"])
    receipts = sorted((_read(path) for path in (root / "receipts").glob("segment-*.json")
                       if not path.name.startswith("segment-rejected-")),
                      key=lambda row: cast(int, row["segment_sequence"]))
    checkpoints: list[JsonValue] = []
    # Only generations within a segment's committed interval belong to lineage.
    # A renamed orphan can have a valid manifest: directory existence alone is
    # not proof it was committed. Bind each interval to its cursor's writer too.
    for path in sorted((root / "checkpoints").glob("*/manifest.json")):
        if not path.parent.name.isdecimal():
            continue
        sequence = int(path.parent.name)
        for index, receipt in enumerate(receipts):
            before = receipt["checkpoint_before"]
            after = final if index == len(receipts) - 1 else receipt["checkpoint_after"]
            if after is None or not (cast(int, before) if before is not None else -1) < sequence <= cast(int, after):
                continue
            cursor = _read(path.parent / "cursor.json")
            if cursor["segment_id"] != receipt["segment_id"]:
                continue
            manifest = _read(path)
            checkpoints.append({"sequence": sequence, "kind": manifest["kind"],
                                "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            break
    segments: list[JsonValue] = []
    for index, receipt in enumerate(receipts):
        current = index == len(receipts) - 1
        if current and receipt["disposition"] != "RUNNING":
            _fail("segmentation_current_receipt", "publication requires a RUNNING receipt")
        segments.append({
            "sequence": cast(int, receipt["segment_sequence"]) - 1,
            "segment_id": receipt["segment_id"], "scheduler_job_id": receipt["scheduler_job_id"],
            "disposition": "COMPLETE" if current else receipt["disposition"],
            "checkpoint_before": receipt["checkpoint_before"],
            "checkpoint_after": final if current else receipt["checkpoint_after"],
            "start_utc": receipt["started_utc"],
            "end_utc": None if current else receipt.get("ended_utc"),
            "elapsed_seconds": None if current else receipt.get("elapsed_seconds"),
        })
    from offshore_dl.finalization_repair import load_finalization_repair

    repair = load_finalization_repair(root, campaign_id)
    return parse_segmentation({
        "execution_kind": "segmented", "campaign_id": campaign_id,
        "segments": segments, "checkpoints": checkpoints,
        "final_checkpoint_sequence": final,
        "terminal_trial_count": len(cast(list[JsonValue], _read(
            root / "checkpoints" / f"{final:06d}" / "cursor.json")["terminal_trial_numbers"])),
    }, finalization_repair=None if repair is None else repair.provenance())


def validate_segment_lineage(payload: JsonObject, root: Path, campaign_id: str) -> None:
    execution = payload.get("effective_execution")
    if not is_json_object(execution) or "segmentation" not in execution:
        _fail("segmentation_missing", "missing segmentation block")
    assert is_json_object(execution)
    repair_metadata = execution.get("finalization_repair")
    block = parse_segmentation(execution["segmentation"], finalization_repair=repair_metadata)
    if repair_metadata is not None:
        from offshore_dl.finalization_repair import validate_repair_provenance

        if not is_json_object(repair_metadata):
            _fail("segmentation_repair", "repair metadata must be an object")
        validate_repair_provenance(repair_metadata, root, campaign_id)
    if block["campaign_id"] != campaign_id:
        _fail("segmentation_campaign", "campaign id differs")
    hpo = payload.get("hpo")
    if not is_json_object(hpo) or hpo.get("n_trials") != 30:
        _fail("segmentation_terminal_trials", "expected 30 trials")
    try:
        checkpoints = cast(list[JsonObject], block["checkpoints"])
        for checkpoint in checkpoints:
            sequence = cast(int, checkpoint["sequence"])
            path = root / "checkpoints" / f"{sequence:06d}" / "manifest.json"
            if not path.is_file():
                _fail("segmentation_manifest_missing", f"missing manifest {sequence}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != checkpoint["manifest_sha256"]:
                _fail("segmentation_manifest_sha", f"altered manifest SHA-256 {sequence}")
            manifest = _read(path)
            if manifest.get("sequence") != sequence or manifest.get("kind") != checkpoint["kind"]:
                _fail("segmentation_manifest_binding", f"manifest identity differs {sequence}")
        receipts = [_read(path) for path in (root / "receipts").glob("*.json")]
        segments = cast(list[JsonObject], block["segments"])
        final_receipt: JsonObject = {}
        for index, segment in enumerate(segments):
            matches = [row for row in receipts if row.get("segment_id") == segment["segment_id"]
                       and row.get("segment_sequence") == index + 1]
            if len(matches) != 1:
                _fail("segmentation_receipt_missing", f"missing or ambiguous receipt for segment {index}")
            receipt = matches[0]
            if receipt.get("disposition") != segment["disposition"]:
                _fail("segmentation_receipt_disposition", f"receipt disposition {receipt.get('disposition')} differs for segment {index}")
            for key, receipt_key in (("scheduler_job_id", "scheduler_job_id"),
                                     ("checkpoint_before", "checkpoint_before"), ("start_utc", "started_utc")):
                if segment[key] != receipt.get(receipt_key):
                    _fail("segmentation_receipt_binding", f"receipt {key} differs for segment {index}")
            if index < len(segments) - 1:
                for key, receipt_key in (("end_utc", "ended_utc"), ("elapsed_seconds", "elapsed_seconds"),
                                         ("checkpoint_after", "checkpoint_after")):
                    if segment[key] != receipt.get(receipt_key):
                        _fail("segmentation_receipt_binding", f"receipt {key} differs for segment {index}")
            else:
                final_receipt = receipt
        if _read(root / "STATE.json").get("status") != "COMPLETE":
            _fail("segmentation_state", "STATE status is not COMPLETE")
        # PUBLISHED cannot be hashed in its own result. Authenticate it through
        # LATEST, then bind its publication reference to the result's exact bytes.
        from offshore_dl.training.stage1_checkpoints import (
            CheckpointIdentity,
            read_latest,
        )
        latest = _read(root / "LATEST")
        sequence = cast(int, latest["sequence"])
        manifest = _read(root / "checkpoints" / f"{sequence:06d}" / "manifest.json")
        identity = CheckpointIdentity.from_json(cast(JsonObject, manifest["identity"]))
        loaded = read_latest(root, identity)
        if loaded is None or loaded.cursor.kind.value != "PUBLISHED":
            _fail("segmentation_published", "COMPLETE receipt requires PUBLISHED checkpoint")
        assert loaded is not None
        if (sequence <= cast(int, block["final_checkpoint_sequence"])
                or final_receipt.get("checkpoint_after") != sequence
                or final_receipt.get("terminal_trials_after") != 30
                or loaded.cursor.segment_id != segments[-1]["segment_id"]):
            _fail("segmentation_published", "PUBLISHED checkpoint differs from final receipt")
        # Re-use timestamp/duration validation with the final receipt as a prior
        # completed segment, rather than replacing the immutable result fields.
        import math
        from datetime import datetime
        elapsed = final_receipt.get("elapsed_seconds")
        end = final_receipt.get("ended_utc")
        start = final_receipt.get("started_utc")
        if (not isinstance(end, str) or not isinstance(start, str)
                or not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool)
                or not math.isfinite(elapsed) or elapsed < 0
                or datetime.fromisoformat(end) < datetime.fromisoformat(start)):
            _fail("segmentation_receipt_time", "final receipt end fields are invalid")
        reference = _read(loaded.path / "publication.json")
        artifacts = reference.get("artifacts")
        if not is_json_object(artifacts):
            _fail("segmentation_publication_binding", "missing publication artifacts")
        import json
        result_hash = hashlib.sha256(json.dumps(payload, indent=2, allow_nan=False).encode()).hexdigest()
        assert is_json_object(artifacts)
        if result_hash not in artifacts.values():
            _fail("segmentation_publication_binding", "result differs from PUBLISHED artifact digest")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ResultContractError("segmentation_disk", "segmentation", str(error)) from error
