from __future__ import annotations

import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypeAlias

import pytest

from offshore_dl.utils.atomic_output import atomic_write_text


PathArgument: TypeAlias = (
    str | bytes | os.PathLike[str] | os.PathLike[bytes]
)


def _temp_files(target: Path) -> tuple[Path, ...]:
    return tuple(target.parent.glob(f".{target.name}.*.tmp"))


@pytest.mark.parametrize("failure", ("temp_fsync", "replace"))
@pytest.mark.parametrize("preexisting", (False, True))
def test_atomic_failure_preserves_target_and_cleans_owned_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: str,
    preexisting: bool,
) -> None:
    target = tmp_path / "new" / "nested" / "artifact.json"
    original = b"old"
    if preexisting:
        target.parent.mkdir(parents=True)
        _ = target.write_bytes(original)

    def fail_temp_fsync(_descriptor: int) -> None:
        raise OSError("temp fsync")

    def fail_replace(
        _source: PathArgument,
        _target: PathArgument,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        _ = (src_dir_fd, dst_dir_fd)
        raise OSError("replace")

    if failure == "temp_fsync":
        monkeypatch.setattr(os, "fsync", fail_temp_fsync)
    else:
        monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(OSError, match="fsync|replace"):
        atomic_write_text(target, "new")

    assert _temp_files(target) == ()
    if preexisting:
        assert target.read_bytes() == original
    else:
        assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("preexisting", (False, True))
def test_temporary_permission_failure_preserves_target_and_owned_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    preexisting: bool,
) -> None:
    target = tmp_path / "permission-root" / "nested" / "artifact.json"
    if preexisting:
        target.parent.mkdir(parents=True)
        _ = target.write_text("safe-prior")
    real_open = os.open

    def deny_temporary_open(
        path: PathArgument,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        is_temporary = (
            bool(flags & os.O_CREAT)
            and bool(flags & os.O_EXCL)
            and f".{target.name}." in os.fsdecode(path)
        )
        if is_temporary:
            raise PermissionError("permission denied")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", deny_temporary_open)

    with pytest.raises(PermissionError, match="permission denied"):
        atomic_write_text(target, "replacement")

    assert _temp_files(target) == ()
    if preexisting:
        assert target.read_text() == "safe-prior"
    else:
        assert not target.parent.parent.exists()


def test_atomic_write_orders_temp_sync_replace_and_parent_sync(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "artifact.json"
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def recording_fsync(descriptor: int) -> None:
        mode = os.fstat(descriptor).st_mode
        events.append("parent_fsync" if stat.S_ISDIR(mode) else "temp_fsync")
        real_fsync(descriptor)

    def recording_replace(
        source: PathArgument,
        destination: PathArgument,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        events.append("replace")
        real_replace(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
        )

    monkeypatch.setattr(os, "fsync", recording_fsync)
    monkeypatch.setattr(os, "replace", recording_replace)

    atomic_write_text(target, "durable")

    assert events == ["temp_fsync", "replace", "parent_fsync"]
    assert target.read_text() == "durable"


def test_parent_fsync_failure_reports_after_committed_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "artifact.json"
    calls = 0
    real_fsync = os.fsync

    def fail_parent_fsync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("parent fsync")
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fail_parent_fsync)

    with pytest.raises(OSError, match="parent fsync"):
        atomic_write_text(target, "committed")

    assert target.read_text() == "committed"
    assert _temp_files(target) == ()


def test_raced_preexisting_directory_is_never_rolled_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    raced = tmp_path / "raced"
    target = raced / "owned-child" / "artifact.json"
    real_mkdir = Path.mkdir

    def raced_mkdir(path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False) -> None:
        if path == raced and not path.exists():
            real_mkdir(path, mode=mode, parents=parents, exist_ok=exist_ok)
            raise FileExistsError(path)
        real_mkdir(path, mode=mode, parents=parents, exist_ok=exist_ok)

    def fail_replace(
        _source: PathArgument,
        _target: PathArgument,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        _ = (src_dir_fd, dst_dir_fd)
        raise OSError("replace")

    monkeypatch.setattr(Path, "mkdir", raced_mkdir)
    monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(OSError, match="replace"):
        atomic_write_text(target, "new")

    assert raced.is_dir()
    assert not (raced / "owned-child").exists()


def test_temporary_path_swap_is_rejected_without_touching_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "artifact.json"
    _ = target.write_text("old")
    real_fsync = os.fsync
    swapped = False

    def swap_after_flush(descriptor: int) -> None:
        nonlocal swapped
        real_fsync(descriptor)
        if not swapped:
            temporary = _temp_files(target)[0]
            temporary.unlink()
            temporary.symlink_to(target)
            swapped = True

    monkeypatch.setattr(os, "fsync", swap_after_flush)

    with pytest.raises(OSError, match="identity changed"):
        atomic_write_text(target, "new")

    assert target.read_text() == "old"
    assert _temp_files(target) == ()


def test_original_temporary_descriptor_is_used_and_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    target = tmp_path / "nested" / "artifact.json"
    descriptors: list[int] = []
    real_open = os.open

    def recording_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        name = os.fsdecode(path)
        if bool(flags & os.O_EXCL) and f".{target.name}." in name:
            descriptors.append(descriptor)
        return descriptor

    monkeypatch.setattr(os, "open", recording_open)

    atomic_write_text(target, "descriptor")

    assert target.read_text() == "descriptor"
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        _ = os.fstat(descriptors[0])


@pytest.mark.parametrize("replacement_kind", ("symlink", "regular"))
@pytest.mark.parametrize("preexisting", (False, True))
def test_post_check_temporary_path_swap_never_publishes_attacker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    replacement_kind: str,
    preexisting: bool,
) -> None:
    target = tmp_path / "artifact.json"
    attacker = tmp_path / "attacker.json"
    _ = attacker.write_text("attacker-controlled")
    if preexisting:
        _ = target.write_text("safe-prior")
    real_replace = os.replace
    swapped = False

    def swap_at_publication(
        source: PathArgument,
        destination: PathArgument,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        nonlocal swapped
        source_name = os.fsdecode(source)
        if not swapped:
            os.unlink(source_name, dir_fd=src_dir_fd)
            if replacement_kind == "symlink":
                os.symlink(attacker, source_name, dir_fd=src_dir_fd)
            else:
                replacement = os.open(
                    source_name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                    dir_fd=src_dir_fd,
                )
                try:
                    _ = os.write(replacement, b"attacker-controlled")
                finally:
                    os.close(replacement)
            swapped = True
        real_replace(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
        )

    monkeypatch.setattr(os, "replace", swap_at_publication)

    with pytest.raises(OSError, match="identity changed"):
        atomic_write_text(target, "intended")

    assert swapped
    assert not target.is_symlink()
    assert _temp_files(target) == ()
    if preexisting:
        assert target.read_text() == "safe-prior"
    else:
        assert not target.exists()


@pytest.mark.parametrize("replacement_kind", ("symlink", "regular"))
@pytest.mark.parametrize("preexisting", (False, True))
def test_leaf_rebind_during_parent_fsync_is_rejected_before_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    replacement_kind: str,
    preexisting: bool,
) -> None:
    target = tmp_path / "artifact.json"
    attacker = tmp_path / "attacker.json"
    _ = attacker.write_text("attacker-controlled")
    if preexisting:
        _ = target.write_text("safe-prior")
    real_fsync = os.fsync
    swapped = False

    def swap_during_parent_fsync(descriptor: int) -> None:
        nonlocal swapped
        if stat.S_ISDIR(os.fstat(descriptor).st_mode) and not swapped:
            target.unlink()
            if replacement_kind == "symlink":
                target.symlink_to(attacker)
            else:
                _ = target.write_text("attacker-controlled")
            swapped = True
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", swap_during_parent_fsync)

    with pytest.raises(OSError, match="published path identity changed"):
        atomic_write_text(target, "intended")

    assert swapped
    assert not target.is_symlink()
    assert _temp_files(target) == ()
    if preexisting:
        assert target.read_text() == "safe-prior"
    else:
        assert not target.exists()


def test_concurrent_writers_publish_only_complete_descriptor_payload(
    tmp_path: Path,
) -> None:
    target = tmp_path / "artifact.json"
    payloads = ("alpha" * 20_000, "beta" * 20_000)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = tuple(
            executor.submit(atomic_write_text, target, payload) for payload in payloads
        )
        for future in futures:
            future.result()

    assert target.read_text() in payloads
    assert _temp_files(target) == ()


@pytest.mark.parametrize("replacement_kind", ("symlink", "regular"))
@pytest.mark.parametrize("preexisting", (False, True))
def test_parent_rebind_is_rejected_without_wrong_directory_publication(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    replacement_kind: str,
    preexisting: bool,
) -> None:
    parent = tmp_path / "validated-parent"
    parent.mkdir()
    target = parent / "artifact.json"
    if preexisting:
        _ = target.write_text("safe-prior")
    original_parent = tmp_path / "original-parent"
    attacker_parent = tmp_path / "attacker-parent"
    attacker_parent.mkdir()
    real_open = os.open
    rebound = False

    def rebind_at_temporary_creation(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal rebound
        name = os.fsdecode(path)
        creating_temporary = (
            bool(flags & os.O_CREAT)
            and bool(flags & os.O_EXCL)
            and f".{target.name}." in name
        )
        if creating_temporary and not rebound:
            _ = parent.rename(original_parent)
            if replacement_kind == "symlink":
                parent.symlink_to(attacker_parent, target_is_directory=True)
            else:
                parent.mkdir()
            rebound = True
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", rebind_at_temporary_creation)

    with pytest.raises(OSError, match="parent.*identity|rebound"):
        atomic_write_text(target, "intended")

    assert rebound
    safe_target = original_parent / target.name
    if preexisting:
        assert safe_target.read_text() == "safe-prior"
    else:
        assert not safe_target.exists()
    assert not (parent / target.name).exists()
    assert tuple(original_parent.glob(f".{target.name}.*.tmp")) == ()
    assert tuple(attacker_parent.glob(f".{target.name}.*.tmp")) == ()
