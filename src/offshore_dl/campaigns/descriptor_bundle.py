"""Supported writer and verifier for the 3W descriptor bundle.

The bundle lets the expensive descriptor precompute be paid once on a
large-memory node and then consumed by many training jobs that only memory-map
it. The array semantics are exactly those of the probe writer this replaces:
same members, same dtypes, same row order. Only the surrounding guarantees are
new: atomic publication, a manifest carrying every member's digest and byte
count, and verification that fails closed.

This module makes no promotion decision. It reports whether a bundle is
complete and internally consistent; whether that is sufficient for any claim is
decided elsewhere.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from numpy.lib.format import open_memmap

DESCRIPTOR_BUNDLE_SCHEMA: Final = "offshore_dl.rrv1.descriptor_bundle"
DESCRIPTOR_BUNDLE_SCHEMA_VERSION: Final = 1
BUNDLE_MANIFEST_NAME: Final = "bundle-manifest.json"

FEATURES_MEMBER: Final = "features.npy"
LABELS_MEMBER: Final = "labels.npy"
TRAIN_INDICES_MEMBER: Final = "train_indices.npy"
VAL_INDICES_MEMBER: Final = "val_indices.npy"

DECLARED_MEMBERS: Final = (
    FEATURES_MEMBER,
    LABELS_MEMBER,
    TRAIN_INDICES_MEMBER,
    VAL_INDICES_MEMBER,
)

_CHUNK: Final = 1 << 20


class DescriptorBundleError(Exception):
    """Fail-closed descriptor-bundle violation."""


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _digest_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}", size


def _reopen_evidence(path: Path, member: str) -> dict[str, Any]:
    try:
        array = np.load(path, mmap_mode="r")
    except (OSError, ValueError) as error:
        raise DescriptorBundleError(
            f"member {member} could not be reopened: {error}"
        ) from error
    return {
        "reopened": True,
        "shape": [int(dimension) for dimension in array.shape],
        "dtype": str(array.dtype),
    }


def write_descriptor_bundle(
    root: Path,
    *,
    descriptors: Sequence[npt.NDArray[np.float32]],
    labels: Sequence[int],
    train_indices: npt.NDArray[np.int64],
    val_indices: npt.NDArray[np.int64],
    provenance: Mapping[str, Any],
) -> Path:
    """Publish a descriptor bundle atomically and return the manifest path."""
    if root.exists():
        raise DescriptorBundleError(f"bundle root already exists: {root}")
    if len(descriptors) != len(labels):
        raise DescriptorBundleError("descriptor and label counts differ")
    if not descriptors:
        raise DescriptorBundleError("refusing to write an empty descriptor bundle")

    root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".descriptor-bundle-", dir=root.parent))
    try:
        first = np.asarray(descriptors[0])
        features = open_memmap(
            staging / FEATURES_MEMBER,
            mode="w+",
            dtype=first.dtype,
            shape=(len(descriptors), *first.shape),
        )
        label_array = open_memmap(
            staging / LABELS_MEMBER,
            mode="w+",
            dtype=np.int64,
            shape=(len(labels),),
        )
        for index, descriptor in enumerate(descriptors):
            current = np.asarray(descriptor)
            if current.shape != first.shape or current.dtype != first.dtype:
                raise DescriptorBundleError(
                    f"descriptor {index} shape/dtype differs from the first"
                )
            features[index] = current
            label_array[index] = int(labels[index])
        features.flush()
        label_array.flush()
        del features, label_array

        np.save(staging / TRAIN_INDICES_MEMBER, np.asarray(train_indices, dtype=np.int64))
        np.save(staging / VAL_INDICES_MEMBER, np.asarray(val_indices, dtype=np.int64))

        members: dict[str, Any] = {}
        for member in DECLARED_MEMBERS:
            path = staging / member
            if not path.is_file():
                raise DescriptorBundleError(f"declared member missing: {member}")
            sha256, size = _digest_file(path)
            members[member] = {
                "sha256": sha256,
                "bytes": size,
                **_reopen_evidence(path, member),
            }

        written = {entry.name for entry in staging.iterdir()}
        undeclared = sorted(written - set(DECLARED_MEMBERS))
        if undeclared:
            raise DescriptorBundleError(
                "undeclared bundle members: " + ", ".join(undeclared)
            )

        manifest = {
            "schema": DESCRIPTOR_BUNDLE_SCHEMA,
            "schema_version": DESCRIPTOR_BUNDLE_SCHEMA_VERSION,
            "claim_grade": False,
            "declared_members": list(DECLARED_MEMBERS),
            "members": members,
            "sample_count": len(descriptors),
            "descriptor_shape": [int(dimension) for dimension in first.shape],
            "provenance": dict(provenance),
        }
        (staging / BUNDLE_MANIFEST_NAME).write_bytes(_canonical_json_bytes(manifest))
        os.rename(staging, root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return root / BUNDLE_MANIFEST_NAME


def verify_descriptor_bundle(root: Path) -> dict[str, Any]:
    """Re-verify every declared member; raise on any incompleteness or drift."""
    manifest_path = root / BUNDLE_MANIFEST_NAME
    if not manifest_path.is_file():
        raise DescriptorBundleError(f"missing bundle manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DescriptorBundleError(f"unreadable bundle manifest: {error}") from error
    if not isinstance(manifest, dict):
        raise DescriptorBundleError("bundle manifest must be a JSON object")
    if manifest.get("schema") != DESCRIPTOR_BUNDLE_SCHEMA:
        raise DescriptorBundleError("unexpected bundle manifest schema")
    if manifest.get("schema_version") != DESCRIPTOR_BUNDLE_SCHEMA_VERSION:
        raise DescriptorBundleError("unexpected bundle manifest schema version")

    declared = manifest.get("declared_members")
    if not isinstance(declared, list) or declared != list(DECLARED_MEMBERS):
        raise DescriptorBundleError("declared member set does not match this schema")
    if len(set(declared)) != len(declared):
        raise DescriptorBundleError("duplicate logical member path")

    members = manifest.get("members")
    if not isinstance(members, dict) or set(members) != set(DECLARED_MEMBERS):
        raise DescriptorBundleError("manifest members do not cover the declared set")

    present = {entry.name for entry in root.iterdir()}
    undeclared = sorted(present - set(DECLARED_MEMBERS) - {BUNDLE_MANIFEST_NAME})
    if undeclared:
        raise DescriptorBundleError(
            "undeclared bundle members present: " + ", ".join(undeclared)
        )

    for member in DECLARED_MEMBERS:
        path = root / member
        if not path.is_file():
            raise DescriptorBundleError(f"incomplete bundle, missing {member}")
        recorded = members[member]
        sha256, size = _digest_file(path)
        if recorded.get("sha256") != sha256:
            raise DescriptorBundleError(f"member {member} digest does not match")
        if recorded.get("bytes") != size:
            raise DescriptorBundleError(f"member {member} byte count does not match")
        evidence = _reopen_evidence(path, member)
        if recorded.get("shape") != evidence["shape"]:
            raise DescriptorBundleError(f"member {member} shape does not match")
        if recorded.get("dtype") != evidence["dtype"]:
            raise DescriptorBundleError(f"member {member} dtype does not match")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Verify a 3W descriptor bundle. Exits nonzero on any invalid or "
            "incomplete bundle. Makes no promotion decision."
        )
    )
    parser.add_argument("--verify", type=Path, required=True, help="bundle root")
    args = parser.parse_args(argv)
    try:
        manifest = verify_descriptor_bundle(args.verify)
    except DescriptorBundleError as error:
        print(json.dumps({"verified": False, "error": str(error)}, sort_keys=True))
        return 1
    print(
        json.dumps(
            {
                "verified": True,
                "claim_grade": False,
                "sample_count": manifest["sample_count"],
                "descriptor_shape": manifest["descriptor_shape"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
