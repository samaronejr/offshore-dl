"""Complete TAR report bundles published atomically without replacement."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import stat
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path


MANIFEST_NAME = "bundle_manifest.json"


def _pack_archive(members: Path, destination: Path) -> None:
    """Pack regular files and their hash/mode manifest, then sync the archive."""
    if os.path.lexists(members / MANIFEST_NAME):
        raise ValueError(f"{MANIFEST_NAME} is reserved for the bundle manifest")
    records: list[dict[str, str | int]] = []
    with destination.open("wb") as output:
        with tarfile.open(fileobj=output, mode="w") as archive:
            for path in sorted(members.rglob("*")):
                metadata = path.lstat()
                if stat.S_ISDIR(metadata.st_mode):
                    continue
                if not stat.S_ISREG(metadata.st_mode):
                    raise ValueError(f"report member must be a regular file: {path}")
                name = path.relative_to(members).as_posix()
                mode = stat.S_IMODE(metadata.st_mode)
                member = tarfile.TarInfo(name)
                member.size = metadata.st_size
                member.mode = mode
                with path.open("rb") as content:
                    digest = hashlib.file_digest(content, "sha256").hexdigest()
                    _ = content.seek(0)
                    archive.addfile(member, content)
                records.append(
                    {
                        "path": name,
                        "size": metadata.st_size,
                        "mode": mode,
                        "sha256": digest,
                    }
                )
            manifest = json.dumps(
                {"schema_version": 1, "members": records},
                sort_keys=True,
                indent=2,
                allow_nan=False,
            ).encode("utf-8")
            member = tarfile.TarInfo(MANIFEST_NAME)
            member.size = len(manifest)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(manifest))
        output.flush()
        os.fsync(output.fileno())


def publish_report_bundle(
    destination: Path,
    writer: Callable[[Path], None],
) -> Path:
    """Publish a complete TAR at an explicit, previously nonexistent path.

    The caller validates separation from preserved input roots using resolved
    paths. The destination parent must already exist and remain stable during
    this call. The trusted synchronous callback writes only inside its supplied
    directory and closes all writers before returning.

    Regular report files are archived with their modes. Directories are
    implicit: empty directories and directory metadata are not archived.
    bundle_manifest.json inventories every payload file, excluding itself.
    Symlinks and special files are rejected.

    A same-filesystem hard link publishes the already-closed, synced archive
    atomically without replacing any existing destination, including one
    created concurrently. No mutable pointer or per-report publication occurs.

    The successful link is the commit point. Subsequent errors, including a
    parent-directory fsync failure, propagate WITHOUT deleting the complete
    published archive; its durability is then unconfirmed. Successful return
    confirms archive and parent-directory fsync completion.

    Cleanup removes only this call's temporary directory. An uncatchable
    interruption can leave unpublished staging, never a partial final TAR.
    Unsupported hard links or fsync operations fail rather than fall back.
    """
    destination = Path(destination)
    if destination.is_symlink():
        raise FileExistsError(errno.EEXIST, "report destination exists", destination)
    target = destination.resolve()
    if os.path.lexists(target):
        raise FileExistsError(errno.EEXIST, "report destination exists", target)

    parent_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with tempfile.TemporaryDirectory(
            prefix=f".{target.name}.",
            suffix=".staging",
            dir=target.parent,
        ) as temporary:
            staging = Path(temporary)
            members = staging / "members"
            members.mkdir()
            writer(members)
            archive = staging / "bundle.tar"
            _pack_archive(members, archive)
            os.link(archive, target)
            os.fsync(parent_fd)
    finally:
        os.close(parent_fd)
    return target
