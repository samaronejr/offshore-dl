from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath
import unicodedata

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue
from offshore_dl.evaluation.three_w_prediction_contract import (
    PredictionContractError,
    SourceTreeKind,
    fail_contract,
)

_IDENTITY_DOMAIN = b"offshore_dl.three_w.sample_identity.v1\x00"
_DATASET_DOMAIN = b"offshore_dl.three_w.dataset_fingerprint.v1\x00"
_SPLIT_DOMAIN = b"offshore_dl.three_w.split_fingerprint.v1\x00"
_ALIGNMENT_DOMAIN = b"offshore_dl.three_w.partition_alignment.v1\x00"


@dataclass(frozen=True, slots=True)
class ThreeWPrivateLocator:
    source_tree_kind: SourceTreeKind
    source_relative_path: str
    source_type: str
    instance_id: str
    window_start: int
    window_end: int


@dataclass(frozen=True, slots=True)
class SampleIdentityRecord:
    sample_id: int
    locator_sha256: str
    locator: ThreeWPrivateLocator


def canonical_json_bytes(value: JsonValue) -> bytes:
    try:
        document = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise PredictionContractError("canonical_json", "payload", str(error)) from error
    return document.encode("utf-8")


def normalize_source_relative_path(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value.replace("\\", "/"))
    path = PurePosixPath(normalized)
    unsafe = (
        not normalized
        or path.is_absolute()
        or ":" in path.parts[0]
        or any(part in {"", ".", ".."} for part in normalized.split("/"))
        or path.as_posix() != normalized
    )
    if unsafe:
        fail_contract("identity_path", "source_relative_path", value)
    return normalized


def _normalized_text(value: str, field: str) -> str:
    normalized = unicodedata.normalize("NFC", value)
    if not normalized or normalized.strip() != normalized:
        fail_contract("identity_text", field, value)
    return normalized


def locator_payload(locator: ThreeWPrivateLocator) -> JsonObject:
    if locator.source_tree_kind not in {"processed", "raw_fallback"}:
        fail_contract("source_tree", "source_tree_kind", locator.source_tree_kind)
    if (
        isinstance(locator.window_start, bool)
        or isinstance(locator.window_end, bool)
        or locator.window_start < 0
        or locator.window_end <= locator.window_start
    ):
        fail_contract("identity_window", "window", "expected 0 <= start < end")
    return {
        "schema_version": 1,
        "source_tree_kind": locator.source_tree_kind,
        "source_relative_path": normalize_source_relative_path(
            locator.source_relative_path
        ),
        "source_type": _normalized_text(locator.source_type, "source_type"),
        "instance_id": _normalized_text(locator.instance_id, "instance_id"),
        "window_start": locator.window_start,
        "window_end": locator.window_end,
    }


def canonical_locator_bytes(locator: ThreeWPrivateLocator) -> bytes:
    return canonical_json_bytes(locator_payload(locator))


def locator_sha256(locator: ThreeWPrivateLocator) -> str:
    return hashlib.sha256(_IDENTITY_DOMAIN + canonical_locator_bytes(locator)).hexdigest()


def sample_id(locator: ThreeWPrivateLocator) -> int:
    digest = bytes.fromhex(locator_sha256(locator))
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & 0x7FFF_FFFF_FFFF_FFFF


def build_sample_identity_records(
    locators: Iterable[ThreeWPrivateLocator],
    digest_for_locator: Callable[[ThreeWPrivateLocator], str] = locator_sha256,
) -> tuple[SampleIdentityRecord, ...]:
    canonical_seen: set[bytes] = set()
    by_sample_id: dict[int, bytes] = {}
    records: list[SampleIdentityRecord] = []
    for locator in locators:
        canonical = canonical_locator_bytes(locator)
        if canonical in canonical_seen:
            fail_contract("duplicate_identity", "locator", canonical.decode("utf-8"))
        canonical_seen.add(canonical)
        digest = digest_for_locator(locator)
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            fail_contract("identity_digest", "locator_sha256", digest)
        identifier = (
            int.from_bytes(bytes.fromhex(digest)[:8], byteorder="big", signed=False)
            & 0x7FFF_FFFF_FFFF_FFFF
        )
        previous = by_sample_id.get(identifier)
        if previous is not None and previous != canonical:
            fail_contract("identity_collision", "sample_id", str(identifier))
        by_sample_id[identifier] = canonical
        records.append(SampleIdentityRecord(identifier, digest, locator))
    return tuple(sorted(records, key=lambda record: record.sample_id))


def _domain_digest(domain: bytes, payload: JsonObject) -> str:
    return hashlib.sha256(domain + canonical_json_bytes(payload)).hexdigest()


def dataset_fingerprint_from_payload(payload: JsonObject) -> str:
    return _domain_digest(_DATASET_DOMAIN, payload)


def split_fingerprint_from_payload(payload: JsonObject) -> str:
    return _domain_digest(_SPLIT_DOMAIN, payload)


def partition_alignment_from_payload(payload: JsonObject) -> str:
    return _domain_digest(_ALIGNMENT_DOMAIN, payload)


def dataset_fingerprint(
    source_tree_kind: SourceTreeKind,
    dataset_config_sha256: str,
    records: tuple[SampleIdentityRecord, ...],
) -> str:
    samples: list[JsonValue] = [
        {
            "sample_id": record.sample_id,
            "locator_sha256": record.locator_sha256,
        }
        for record in records
    ]
    return dataset_fingerprint_from_payload(
        {
            "schema_version": 1,
            "source_tree_kind": source_tree_kind,
            "dataset_config_sha256": dataset_config_sha256,
            "samples": samples,
        }
    )


def partition_alignment(
    partition: str,
    dataset_digest: str,
    split_digest: str,
    class_labels: tuple[int, ...],
    identities: tuple[int, ...],
    targets: tuple[int, ...],
) -> str:
    if partition not in {"oof", "test"}:
        fail_contract("partition", "partition", partition)
    if len(identities) != len(targets):
        fail_contract("alignment", partition, "identity/target length mismatch")
    rows: list[JsonValue] = [
        {"sample_id": identifier, "target": target}
        for identifier, target in zip(identities, targets, strict=True)
    ]
    mapping: list[JsonValue] = [
        {"label": label, "column": column}
        for column, label in enumerate(class_labels)
    ]
    return partition_alignment_from_payload(
        {
            "schema_version": 1,
            "partition": partition,
            "dataset_fingerprint": dataset_digest,
            "split_fingerprint": split_digest,
            "class_labels": list(class_labels),
            "label_to_column": mapping,
            "rows": rows,
        }
    )
