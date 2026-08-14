#!/usr/bin/env python3
"""Regenerate and compare the Phase 3 source/destination SHA-256 manifests.

IMPORTANT METHOD CORRECTION
===========================
The original comparison attempted ``join -j 2`` directly on ``sha256sum``
output.  GNU ``sha256sum`` writes ``HASH<space><space>PATH``; GNU ``join``
treats the doubled space as an empty field 2, so that command joined on an
empty key and produced a near-cartesian result.  Never reintroduce that
comparison.  This generator writes canonical manifests, normalises them to
``PATH<TAB>HASH``, byte-sorts those records, and compares them with
``LC_ALL=C comm``.  It then classifies the two comm differences by path.

The protected source tree is only opened for reading.  Generated evidence is
written beside this script, never under either data root.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path


EXPECTED_MANIFEST_SHA256 = (
    "b0be8f123e9c11a20a71daa576783e58a79a9a200734fe743bd72839b48d84c7"
)
EXPECTED_FILE_COUNT = 4_693
EXPECTED_BYTE_COUNT = 4_961_599_328
MANIFEST_COLLATION = "en_US.UTF-8"
DEFAULT_SOURCE_ROOT = Path("/home/samarone/Documents/final_msc_prh/data")
DEFAULT_DEST_ROOT = Path("/home/samarone/Documents/final_msc_prh-rrv1-main/data")
SCOPES = (
    Path("processed/3w"),
    Path("processed/ganymede"),
    Path("processed/volve"),
    Path("processed/cdf"),
    Path("raw"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_files(root: Path) -> list[tuple[bytes, str, Path]]:
    selected: dict[bytes, tuple[str, Path]] = {}
    for scope in SCOPES:
        scope_root = root / scope
        if not scope_root.is_dir():
            raise FileNotFoundError(f"required scope is not a directory: {scope_root}")
        for directory, _, filenames in os.walk(scope_root, followlinks=False):
            directory_path = Path(directory)
            for filename in filenames:
                path = directory_path / filename
                if path.is_symlink() or not path.is_file():
                    continue
                relative = path.relative_to(root).as_posix()
                if "\n" in relative or "\t" in relative:
                    raise ValueError(f"manifest path contains a forbidden tab/newline: {relative!r}")
                selected[os.fsencode(relative)] = (relative, path)
    environment = os.environ.copy()
    environment["LC_ALL"] = MANIFEST_COLLATION
    sorted_paths = subprocess.run(
        ["sort", "-z"],
        check=True,
        input=b"\0".join(selected) + b"\0",
        capture_output=True,
        env=environment,
    ).stdout.split(b"\0")
    return [(path, *selected[path]) for path in sorted_paths if path]


def atomic_write(path: Path, content: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def generate_manifest(root: Path, output: Path) -> tuple[str, int, int, list[tuple[str, str]]]:
    records: list[tuple[str, str]] = []
    byte_count = 0
    manifest = bytearray()
    for _, relative, path in selected_files(root):
        file_hash = sha256_file(path)
        byte_count += path.stat().st_size
        records.append((relative, file_hash))
        manifest.extend(f"{file_hash}  {relative}\n".encode("utf-8"))
    atomic_write(output, bytes(manifest))
    return hashlib.sha256(manifest).hexdigest(), len(records), byte_count, records


def write_normalised(path: Path, records: list[tuple[str, str]]) -> None:
    c_sorted = sorted(records, key=lambda record: os.fsencode(record[0]))
    content = "".join(f"{relative}\t{digest}\n" for relative, digest in c_sorted)
    atomic_write(path, content.encode("utf-8"))


def comm_difference(left: Path, right: Path, column: str) -> list[str]:
    command = ["comm", column, os.fspath(left), os.fspath(right)]
    environment = os.environ.copy()
    environment["LC_ALL"] = "C"
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    return completed.stdout.splitlines()


def parse_path_hash(lines: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in lines:
        path, digest = line.split("\t", 1)
        parsed[path] = digest
    return parsed


def first_version_line(command: list[str]) -> str:
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return (completed.stdout or completed.stderr).splitlines()[0]


def check(label: str, actual: object, expected: object) -> bool:
    passed = actual == expected
    print(f"CHECK {label}: {'PASS' if passed else 'FAIL'} (actual={actual!r}, expected={expected!r})")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--dest-root", type=Path, default=DEFAULT_DEST_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    arguments = parser.parse_args()

    source_root = arguments.source_root.resolve()
    dest_root = arguments.dest_root.resolve()
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Phase 3 manifest regeneration")
    print(f"script={Path(__file__).resolve()}")
    print(f"script_sha256={sha256_file(Path(__file__).resolve())}")
    print(f"python={sys.version.split()[0]}")
    print(f"platform={platform.platform()}")
    print(f"hashlib_openssl={getattr(hashlib, 'openssl_version', 'not-exposed')}")
    print(f"comm={first_version_line(['comm', '--version'])}")
    print(f"sort={first_version_line(['sort', '--version'])}")
    print(f"manifest_collation={MANIFEST_COLLATION}")
    print(f"source_root={source_root}")
    print(f"dest_root={dest_root}")
    print("scopes=" + ",".join(scope.as_posix() for scope in SCOPES))

    source_manifest = output_dir / "source.manifest"
    dest_manifest = output_dir / "dest.postchmod.manifest"
    source_tsv = output_dir / "source.path-hash.tsv"
    dest_tsv = output_dir / "dest.path-hash.tsv"

    source_hash, source_count, source_bytes, source_records = generate_manifest(
        source_root, source_manifest
    )
    dest_hash, dest_count, dest_bytes, dest_records = generate_manifest(dest_root, dest_manifest)
    write_normalised(source_tsv, source_records)
    write_normalised(dest_tsv, dest_records)

    source_only = parse_path_hash(comm_difference(source_tsv, dest_tsv, "-23"))
    dest_only = parse_path_hash(comm_difference(source_tsv, dest_tsv, "-13"))
    shared_differences = sorted(set(source_only) & set(dest_only), key=os.fsencode)
    missing = sorted(set(source_only) - set(dest_only), key=os.fsencode)
    extra = sorted(set(dest_only) - set(source_only), key=os.fsencode)

    atomic_write(
        output_dir / "missing.txt",
        "".join(f"{path}\n" for path in missing).encode("utf-8"),
    )
    atomic_write(
        output_dir / "extra.txt",
        "".join(f"{path}\n" for path in extra).encode("utf-8"),
    )
    atomic_write(
        output_dir / "changed.txt",
        "".join(
            f"{path}\t{source_only[path]}\t{dest_only[path]}\n"
            for path in shared_differences
        ).encode("utf-8"),
    )

    print(f"source_manifest_sha256={source_hash}")
    print(f"dest_manifest_sha256={dest_hash}")
    print(f"source_files={source_count}")
    print(f"dest_files={dest_count}")
    print(f"source_bytes={source_bytes}")
    print(f"dest_bytes={dest_bytes}")
    print(f"missing={len(missing)}")
    print(f"extra={len(extra)}")
    print(f"changed={len(shared_differences)}")

    checks = (
        check("source manifest SHA256", source_hash, EXPECTED_MANIFEST_SHA256),
        check("destination manifest SHA256", dest_hash, EXPECTED_MANIFEST_SHA256),
        check("source file count", source_count, EXPECTED_FILE_COUNT),
        check("destination file count", dest_count, EXPECTED_FILE_COUNT),
        check("source byte count", source_bytes, EXPECTED_BYTE_COUNT),
        check("destination byte count", dest_bytes, EXPECTED_BYTE_COUNT),
        check("missing paths", len(missing), 0),
        check("extra paths", len(extra), 0),
        check("changed paths", len(shared_differences), 0),
    )
    passed = all(checks)
    print(f"RESULT phase3-manifests: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
