from __future__ import annotations

import fcntl
import os
import secrets
import stat
from pathlib import Path
from typing import TypeAlias


OwnedDirectory: TypeAlias = tuple[Path, os.stat_result]


def _create_owned_directories(parent: Path) -> tuple[OwnedDirectory, ...]:
    pending: list[Path] = []
    current = parent
    while not current.exists():
        pending.append(current)
        current = current.parent
    owned: list[OwnedDirectory] = []
    try:
        for directory in reversed(pending):
            try:
                directory.mkdir(exist_ok=False)
            except FileExistsError:
                if not directory.is_dir():
                    raise
            else:
                owned.append((directory, os.stat(directory, follow_symlinks=False)))
    except OSError:
        _rollback_owned_directories(tuple(reversed(owned)))
        raise
    return tuple(reversed(owned))


def _remove_owned_file(
    parent_descriptor: int | None,
    name: str | None,
) -> None:
    if parent_descriptor is None or name is None:
        return
    try:
        os.unlink(name, dir_fd=parent_descriptor)
    except FileNotFoundError:
        pass


def _rollback_owned_directories(
    directories: tuple[OwnedDirectory, ...],
) -> None:
    for directory, owned_stat in directories:
        try:
            current_stat = os.stat(directory, follow_symlinks=False)
            if not _same_identity(owned_stat, current_stat):
                continue
            directory.rmdir()
        except OSError:
            continue


def _same_identity(first: os.stat_result, second: os.stat_result) -> bool:
    return (first.st_dev, first.st_ino) == (second.st_dev, second.st_ino)


def _descriptor_names_path(
    parent_descriptor: int,
    target_name: str,
    target_descriptor: int,
) -> bool:
    try:
        path_stat = os.stat(
            target_name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
    except OSError:
        return False
    return _same_identity(os.fstat(target_descriptor), path_stat)


def _require_parent_path_identity(
    parent: Path,
    parent_descriptor: int,
) -> None:
    try:
        path_stat = os.stat(parent)
    except OSError as exc:
        raise OSError("atomic parent path identity changed") from exc
    descriptor_stat = os.fstat(parent_descriptor)
    if not stat.S_ISDIR(path_stat.st_mode) or not _same_identity(
        descriptor_stat,
        path_stat,
    ):
        raise OSError("atomic parent path identity changed")


def _open_temporary(
    parent_descriptor: int,
    target_name: str,
) -> tuple[int, str]:
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
    )
    for _ in range(128):
        name = f".{target_name}.{secrets.token_hex(16)}.tmp"
        try:
            return os.open(name, flags, 0o600, dir_fd=parent_descriptor), name
        except FileExistsError:
            continue
    raise FileExistsError("could not allocate an atomic temporary file")


def _snapshot_existing_target(
    parent_descriptor: int,
    target_name: str,
) -> tuple[bytes, int] | None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        target_descriptor = os.open(
            target_name,
            flags,
            dir_fd=parent_descriptor,
        )
    except FileNotFoundError:
        return None
    try:
        descriptor_stat = os.fstat(target_descriptor)
        if not stat.S_ISREG(descriptor_stat.st_mode):
            raise OSError("atomic target must be a regular file")
        if not _descriptor_names_path(
            parent_descriptor,
            target_name,
            target_descriptor,
        ):
            raise OSError("atomic target path identity changed")
        chunks: list[bytes] = []
        while chunk := os.read(target_descriptor, 1024 * 1024):
            chunks.append(chunk)
        return b"".join(chunks), stat.S_IMODE(descriptor_stat.st_mode)
    finally:
        os.close(target_descriptor)


def _write_all(descriptor: int, content: bytes) -> None:
    remaining = memoryview(content)
    while remaining:
        written = os.write(descriptor, remaining)
        if written < 1:
            raise OSError("atomic recovery write made no progress")
        remaining = remaining[written:]


def _restore_target(
    parent_descriptor: int,
    target_name: str,
    snapshot: tuple[bytes, int] | None,
) -> None:
    try:
        os.unlink(target_name, dir_fd=parent_descriptor)
    except FileNotFoundError:
        pass
    if snapshot is None:
        return

    content, mode = snapshot
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    target_descriptor = os.open(
        target_name,
        flags,
        mode,
        dir_fd=parent_descriptor,
    )
    content_complete = False
    try:
        os.fchmod(target_descriptor, mode)
        _write_all(target_descriptor, content)
        content_complete = True
        os.fsync(target_descriptor)
        if not _descriptor_names_path(
            parent_descriptor,
            target_name,
            target_descriptor,
        ):
            raise OSError("atomic restored target path identity changed")
    except OSError:
        if not content_complete or not _descriptor_names_path(
            parent_descriptor,
            target_name,
            target_descriptor,
        ):
            try:
                os.unlink(target_name, dir_fd=parent_descriptor)
            except FileNotFoundError:
                pass
        raise
    finally:
        os.close(target_descriptor)


def atomic_write_text(
    path: Path,
    text: str,
    *,
    encoding: str = "utf-8",
) -> None:
    """Publish text through an owned descriptor and durable same-directory replace."""
    encoded = text.encode(encoding)
    path = path.absolute()
    owned_directories: tuple[OwnedDirectory, ...] = ()
    temporary_name: str | None = None
    descriptor: int | None = None
    parent_descriptor: int | None = None
    committed = False
    try:
        owned_directories = _create_owned_directories(path.parent)
        parent_descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        fcntl.flock(parent_descriptor, fcntl.LOCK_EX)
        _require_parent_path_identity(path.parent, parent_descriptor)
        previous_target = _snapshot_existing_target(parent_descriptor, path.name)
        descriptor, temporary_name = _open_temporary(
            parent_descriptor,
            path.name,
        )
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            descriptor = None
            _ = stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
            if not _descriptor_names_path(
                parent_descriptor,
                temporary_name,
                stream.fileno(),
            ):
                raise OSError("atomic temporary path identity changed")
            _require_parent_path_identity(path.parent, parent_descriptor)
            os.replace(
                temporary_name,
                path.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
            )
            if not _descriptor_names_path(
                parent_descriptor,
                path.name,
                stream.fileno(),
            ):
                _restore_target(parent_descriptor, path.name, previous_target)
                os.fsync(parent_descriptor)
                raise OSError("atomic published path identity changed")
            try:
                _require_parent_path_identity(path.parent, parent_descriptor)
            except OSError:
                _restore_target(parent_descriptor, path.name, previous_target)
                os.fsync(parent_descriptor)
                raise
            try:
                os.fsync(parent_descriptor)
            except OSError:
                committed = True
                raise
            if not _descriptor_names_path(
                parent_descriptor,
                path.name,
                stream.fileno(),
            ):
                _restore_target(parent_descriptor, path.name, previous_target)
                os.fsync(parent_descriptor)
                raise OSError("atomic published path identity changed")
            try:
                _require_parent_path_identity(path.parent, parent_descriptor)
            except OSError:
                _restore_target(parent_descriptor, path.name, previous_target)
                os.fsync(parent_descriptor)
                raise
            committed = True
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if not committed:
            _remove_owned_file(parent_descriptor, temporary_name)
            _rollback_owned_directories(owned_directories)
        if parent_descriptor is not None:
            os.close(parent_descriptor)
