from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import TypeAlias, final

from offshore_dl.evaluation.scalar_metric import JsonObject

logger = logging.getLogger(__name__)

_FileIdentity: TypeAlias = tuple[int, int]


def _identity(path: Path) -> _FileIdentity:
    metadata = path.stat()
    return metadata.st_dev, metadata.st_ino


def _has_identity(path: Path, expected: _FileIdentity) -> bool:
    try:
        return _identity(path) == expected
    except FileNotFoundError:
        return False


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _cleanup_owned_path(
    path: Path | None,
    pending_error: BaseException | None,
) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError as cleanup_error:
        if pending_error is None:
            raise
        logger.warning("Could not clean interrupted atomic path %s: %s", path, cleanup_error)


def _restore_interrupted_destination(
    path: Path,
    backup: Path | None,
    replacement_identity: _FileIdentity,
    pending_error: BaseException | None,
) -> None:
    if not _has_identity(path, replacement_identity):
        return
    try:
        if backup is None:
            path.unlink()
        else:
            _ = backup.replace(path)
        _fsync_directory(path.parent)
    except OSError as rollback_error:
        if pending_error is None:
            raise
        logger.error("Could not restore interrupted publication %s: %s", path, rollback_error)


@final
class PendingJsonPublication:
    __slots__ = ("_completed", "_identity", "_path")

    _completed: bool
    _identity: _FileIdentity | None
    _path: Path

    def __init__(self, path: Path) -> None:
        self._path = path
        self._identity = None
        self._completed = False

    def own_temporary(self, temporary: Path) -> None:
        self._identity = _identity(temporary)

    def complete(self) -> None:
        self._completed = True

    def rollback(self) -> None:
        if self._completed or self._identity is None:
            return
        if not _has_identity(self._path, self._identity):
            return
        pending_error = sys.exception()
        try:
            self._path.unlink()
            _fsync_directory(self._path.parent)
            self._identity = None
        except OSError as rollback_error:
            if pending_error is None:
                raise
            logger.error(
                "Could not roll back publication %s: %s",
                self._path,
                rollback_error,
            )


def atomic_write_json(
    path: Path,
    payload: JsonObject,
    *,
    publication: PendingJsonPublication | None = None,
) -> None:
    encoded = json.dumps(payload, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    backup: Path | None = None
    replacement_identity: _FileIdentity | None = None
    durable = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            _ = stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        replacement_identity = _identity(temporary)
        if publication is None:
            if path.exists():
                backup = temporary.with_name(f"{temporary.name}.backup")
                os.link(path, backup)
            _ = temporary.replace(path)
        else:
            publication.own_temporary(temporary)
            os.link(temporary, path)
        _fsync_directory(path.parent)
        durable = True
        _cleanup_owned_path(backup, None)
        backup = None
    finally:
        pending_error = sys.exception()
        if not durable and replacement_identity is not None:
            _restore_interrupted_destination(
                path,
                backup,
                replacement_identity,
                pending_error,
            )
        _cleanup_owned_path(temporary, pending_error)
        _cleanup_owned_path(backup, pending_error)
