from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from offshore_dl.campaigns.descriptor_bundle import (
    BUNDLE_MANIFEST_NAME,
    DECLARED_MEMBERS,
    DESCRIPTOR_BUNDLE_SCHEMA,
    DescriptorBundleError,
    main,
    verify_descriptor_bundle,
    write_descriptor_bundle,
)


def _write(root: Path, count: int = 5) -> Path:
    descriptors = [np.full((14, 81), index, dtype=np.float32) for index in range(count)]
    return write_descriptor_bundle(
        root,
        descriptors=descriptors,
        labels=list(range(count)),
        train_indices=np.arange(count - 1, dtype=np.int64),
        val_indices=np.asarray([count - 1], dtype=np.int64),
        provenance={"source_commit": "1f8b0c2"},
    )


def test_written_bundle_verifies_and_records_every_declared_member(tmp_path: Path) -> None:
    # Given: a bundle written through the supported writer.
    root = tmp_path / "bundle"
    manifest_path = _write(root)

    # When: the bundle is verified.
    manifest = verify_descriptor_bundle(root)

    # Then: schema, members, digests, byte counts and reopen evidence are all present.
    assert manifest_path.name == BUNDLE_MANIFEST_NAME
    assert manifest["schema"] == DESCRIPTOR_BUNDLE_SCHEMA
    assert manifest["claim_grade"] is False
    assert manifest["sample_count"] == 5
    assert manifest["descriptor_shape"] == [14, 81]
    for member in DECLARED_MEMBERS:
        recorded = manifest["members"][member]
        assert recorded["sha256"].startswith("sha256:")
        assert recorded["bytes"] > 0
        assert recorded["reopened"] is True
    assert main(["--verify", str(root)]) == 0


def test_bundle_arrays_keep_the_probe_writer_semantics(tmp_path: Path) -> None:
    # Given: a bundle written from known descriptors and labels.
    root = tmp_path / "bundle"
    _write(root, count=4)

    # When: the members are reopened exactly as a consumer would.
    features = np.load(root / "features.npy", mmap_mode="r")
    labels = np.load(root / "labels.npy", mmap_mode="r")

    # Then: dtype, shape, row order and label pairing are unchanged.
    assert features.dtype == np.float32
    assert features.shape == (4, 14, 81)
    assert labels.dtype == np.int64
    for index in range(4):
        assert float(np.asarray(features[index]).min()) == float(index)
        assert int(labels[index]) == index


def test_verify_rejects_a_corrupted_member(tmp_path: Path) -> None:
    # Given: a valid bundle whose member bytes are then altered.
    root = tmp_path / "bundle"
    _write(root)
    (root / "labels.npy").write_bytes(b"corrupt")

    # When/Then: verification fails closed and the CLI exits nonzero.
    with pytest.raises(DescriptorBundleError, match="digest does not match"):
        verify_descriptor_bundle(root)
    assert main(["--verify", str(root)]) == 1


def test_verify_rejects_an_incomplete_bundle(tmp_path: Path) -> None:
    # Given: a bundle missing one declared member.
    root = tmp_path / "bundle"
    _write(root)
    (root / "features.npy").unlink()

    # When/Then: incompleteness is named, not tolerated.
    with pytest.raises(DescriptorBundleError, match="incomplete bundle"):
        verify_descriptor_bundle(root)
    assert main(["--verify", str(root)]) == 1


def test_verify_rejects_an_undeclared_member(tmp_path: Path) -> None:
    # Given: a bundle carrying a file nobody declared.
    root = tmp_path / "bundle"
    _write(root)
    (root / "stray.npy").write_bytes(b"x")

    # When/Then: the undeclared member is refused.
    with pytest.raises(DescriptorBundleError, match="undeclared bundle members"):
        verify_descriptor_bundle(root)
    assert main(["--verify", str(root)]) == 1


def test_verify_rejects_a_missing_or_foreign_manifest(tmp_path: Path) -> None:
    # Given: one bundle with no manifest and one with a foreign schema.
    absent = tmp_path / "absent"
    _write(absent)
    (absent / BUNDLE_MANIFEST_NAME).unlink()
    with pytest.raises(DescriptorBundleError, match="missing bundle manifest"):
        verify_descriptor_bundle(absent)

    foreign = tmp_path / "foreign"
    _write(foreign)
    payload = json.loads((foreign / BUNDLE_MANIFEST_NAME).read_text())
    payload["schema"] = "offshore_dl.something_else"
    (foreign / BUNDLE_MANIFEST_NAME).write_text(json.dumps(payload))

    # When/Then: neither is accepted.
    with pytest.raises(DescriptorBundleError, match="unexpected bundle manifest schema"):
        verify_descriptor_bundle(foreign)


def test_verify_rejects_a_declared_member_list_that_is_not_this_schema(
    tmp_path: Path,
) -> None:
    # Given: a manifest whose declared_members is malformed or duplicated.
    for mutation in ("not-a-list", [*DECLARED_MEMBERS, DECLARED_MEMBERS[0]]):
        root = tmp_path / f"b{abs(hash(str(mutation)))}"
        _write(root)
        payload = json.loads((root / BUNDLE_MANIFEST_NAME).read_text())
        payload["declared_members"] = mutation
        (root / BUNDLE_MANIFEST_NAME).write_text(json.dumps(payload))

        # When/Then: the declared set must match this schema exactly.
        with pytest.raises(DescriptorBundleError, match="declared member set"):
            verify_descriptor_bundle(root)


def test_writer_is_atomic_and_refuses_to_overwrite(tmp_path: Path) -> None:
    # Given: a writer invocation that fails partway.
    root = tmp_path / "bundle"
    with pytest.raises(DescriptorBundleError, match="empty descriptor bundle"):
        write_descriptor_bundle(
            root,
            descriptors=[],
            labels=[],
            train_indices=np.asarray([0], dtype=np.int64),
            val_indices=np.asarray([1], dtype=np.int64),
            provenance={},
        )

    # Then: no partial bundle is left behind for a consumer to trust.
    assert not root.exists()
    assert not any(p.name.startswith(".descriptor-bundle-") for p in tmp_path.iterdir())

    # And: an existing root is never silently overwritten.
    _write(root)
    with pytest.raises(DescriptorBundleError, match="already exists"):
        _write(root)


def test_writer_refuses_ragged_descriptors(tmp_path: Path) -> None:
    # Given: descriptors whose shapes disagree.
    root = tmp_path / "bundle"

    # When/Then: the mismatch is refused rather than written as garbage.
    with pytest.raises(DescriptorBundleError, match="shape/dtype differs"):
        write_descriptor_bundle(
            root,
            descriptors=[
                np.zeros((14, 81), dtype=np.float32),
                np.zeros((14, 27), dtype=np.float32),
            ],
            labels=[0, 1],
            train_indices=np.asarray([0], dtype=np.int64),
            val_indices=np.asarray([1], dtype=np.int64),
            provenance={},
        )
    assert not root.exists()
