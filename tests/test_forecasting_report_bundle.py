from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from offshore_dl.analysis import forecasting_report_bundle as bundle


CONTENTS = {
    "summary.csv": b"model,mae\nsynthetic,1\n",
    "nested/borda.json": b"{}\n",
}


def _write_members(stage: Path) -> None:
    for name, content in CONTENTS.items():
        path = stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_bytes(content)
        path.chmod(0o640)


def _snapshot(inputs: Path, old: Path) -> tuple[dict[str, bytes], bytes]:
    return (
        {
            str(path.relative_to(inputs)): path.read_bytes()
            for path in inputs.rglob("*")
            if path.is_file()
        },
        old.read_bytes(),
    )


def _assert_complete(path: Path) -> None:
    with tarfile.open(path, "r:") as archive:
        assert set(archive.getnames()) == {*CONTENTS, "bundle_manifest.json"}
        assert len(archive.getmembers()) == len(CONTENTS) + 1
        manifest_stream = archive.extractfile("bundle_manifest.json")
        assert manifest_stream is not None
        manifest = json.load(manifest_stream)
        expected = []
        for name, content in sorted(CONTENTS.items()):
            stream = archive.extractfile(name)
            assert stream is not None
            assert stream.read() == content
            assert archive.getmember(name).isfile()
            assert archive.getmember(name).mode == 0o640
            expected.append(
                {
                    "path": name,
                    "size": len(content),
                    "mode": 0o640,
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
        assert manifest == {"schema_version": 1, "members": expected}


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path, Path]:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    _ = (inputs / "evidence.json").write_bytes(b'{"preserved":true}\n')
    old = tmp_path / "bundle-v1.tar"
    with tarfile.open(old, "w") as archive:
        member = tarfile.TarInfo("prior.txt")
        member.size = 5
        archive.addfile(member, io.BytesIO(b"prior"))
    return inputs, old, tmp_path / "bundle-v2.tar"


def test_complete_archive_is_synced_before_atomic_publication(
    roots: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, old, target = roots
    before = _snapshot(inputs, old)
    events: list[str] = []
    real_fsync = os.fsync
    real_link = os.link

    def recording_fsync(fd: int) -> None:
        events.append("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real_fsync(fd)

    def recording_link(source: Path, destination: Path) -> None:
        assert not target.exists()
        _assert_complete(source)
        events.append("link")
        real_link(source, destination)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    monkeypatch.setattr(os, "link", recording_link)
    assert bundle.publish_report_bundle(target, _write_members) == target
    assert events == ["file", "link", "directory"]
    _assert_complete(target)
    assert _snapshot(inputs, old) == before
    assert not list(target.parent.glob(f".{target.name}.*.staging"))


@pytest.mark.parametrize("failure", ["writer", "packing", "file_fsync", "link"])
@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_failure_before_link_preserves_existing_evidence(
    roots: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    error_type: type[BaseException],
) -> None:
    inputs, old, target = roots
    before = _snapshot(inputs, old)

    def writer(stage: Path) -> None:
        _write_members(stage)
        assert not target.exists()
        if failure == "writer":
            raise error_type("injected")

    def failing_pack(members: Path, archive: Path) -> None:
        _ = archive.write_bytes(b"partial archive")
        raise error_type("injected")

    def failing_fsync(fd: int) -> None:
        raise error_type("injected")

    def failing_link(source: Path, destination: Path) -> None:
        raise error_type("injected")

    if failure == "packing":
        monkeypatch.setattr(bundle, "_pack_archive", failing_pack)
    elif failure == "file_fsync":
        monkeypatch.setattr(os, "fsync", failing_fsync)
    elif failure == "link":
        monkeypatch.setattr(os, "link", failing_link)
    with pytest.raises(error_type):
        bundle.publish_report_bundle(target, writer)
    assert not os.path.lexists(target)
    assert _snapshot(inputs, old) == before
    assert not list(target.parent.glob(f".{target.name}.*.staging"))


@pytest.mark.parametrize("kind", ["file", "directory", "symlink", "dangling"])
def test_existing_destination_is_rejected_before_writer(
    roots: tuple[Path, Path, Path], kind: str
) -> None:
    inputs, old, target = roots
    before = _snapshot(inputs, old)
    if kind == "file":
        _ = target.write_bytes(b"conflict")
    elif kind == "directory":
        target.mkdir()
    else:
        target.symlink_to(old if kind == "symlink" else target.parent / "missing")
    identity = target.lstat()

    def unexpected_writer(stage: Path) -> None:
        pytest.fail("writer must not run")

    with pytest.raises(FileExistsError):
        bundle.publish_report_bundle(target, unexpected_writer)
    assert target.lstat() == identity
    assert _snapshot(inputs, old) == before


@pytest.mark.parametrize("kind", ["manifest", "symlink", "fifo"])
def test_invalid_payload_is_not_published(
    roots: tuple[Path, Path, Path], kind: str
) -> None:
    inputs, old, target = roots
    before = _snapshot(inputs, old)

    def writer(stage: Path) -> None:
        _write_members(stage)
        if kind == "manifest":
            _ = (stage / "bundle_manifest.json").write_bytes(b"{}")
        elif kind == "symlink":
            (stage / "external").symlink_to(inputs / "evidence.json")
        else:
            os.mkfifo(stage / "pipe")

    with pytest.raises(ValueError):
        bundle.publish_report_bundle(target, writer)
    assert not os.path.lexists(target)
    assert _snapshot(inputs, old) == before


@pytest.mark.parametrize("failure", ["parent_fsync", "after_link"])
def test_failure_after_commit_keeps_complete_published_archive(
    roots: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    inputs, old, target = roots
    before = _snapshot(inputs, old)
    real_fsync = os.fsync
    real_link = os.link

    def failing_parent_fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("injected")
        real_fsync(fd)

    def link_then_fail(source: Path, destination: Path) -> None:
        real_link(source, destination)
        raise OSError("injected")

    if failure == "parent_fsync":
        monkeypatch.setattr(os, "fsync", failing_parent_fsync)
    else:
        monkeypatch.setattr(os, "link", link_then_fail)
    with pytest.raises(OSError):
        bundle.publish_report_bundle(target, _write_members)
    _assert_complete(target)
    assert _snapshot(inputs, old) == before
    assert not list(target.parent.glob(f".{target.name}.*.staging"))


def test_raced_empty_directory_is_not_replaced(
    roots: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, old, target = roots
    before = _snapshot(inputs, old)
    real_link = os.link
    identities: list[os.stat_result] = []

    def conflicting_link(source: Path, destination: Path) -> None:
        target.mkdir()
        identities.append(target.stat())
        real_link(source, destination)

    monkeypatch.setattr(os, "link", conflicting_link)
    with pytest.raises(FileExistsError):
        bundle.publish_report_bundle(target, _write_members)
    assert target.stat() == identities[0]
    assert list(target.iterdir()) == []
    assert _snapshot(inputs, old) == before
    assert not list(target.parent.glob(f".{target.name}.*.staging"))


def test_concurrent_publishers_have_exactly_one_winner(
    roots: tuple[Path, Path, Path],
) -> None:
    inputs, old, target = roots
    before = _snapshot(inputs, old)
    ready = Barrier(2, timeout=10)

    def publish() -> bool:
        def writer(stage: Path) -> None:
            _write_members(stage)
            assert not target.exists()
            ready.wait()

        try:
            bundle.publish_report_bundle(target, writer)
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish) for _ in range(2)]
        outcomes = [future.result(timeout=15) for future in futures]
    assert sorted(outcomes) == [False, True]
    _assert_complete(target)
    assert _snapshot(inputs, old) == before
    assert not list(target.parent.glob(f".{target.name}.*.staging"))


def test_parent_must_exist(
    roots: tuple[Path, Path, Path],
) -> None:
    _, _, target = roots
    target = target.parent / "missing" / target.name

    def unexpected_writer(stage: Path) -> None:
        pytest.fail("writer must not run")

    with pytest.raises(FileNotFoundError):
        bundle.publish_report_bundle(target, unexpected_writer)
    assert not target.parent.exists()
