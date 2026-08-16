#!/usr/bin/env python3
"""Fail the GPU image build when the realized environment drifts from the lock.

A successful `pip install` does not prove the resulting environment equals the
measured one: a broad range elsewhere, a transitive bump, or a resolver
substitution can all still install. This normalizes the realized freeze and the
committed lock to comparable name/version pairs and refuses any difference that
is not an explicitly documented bootstrap or local-project line.

The parser is fail-closed. Anything it cannot classify with certainty is an
error, because a silently skipped line is exactly how an unlocked package would
enter the image unnoticed.
"""

from __future__ import annotations

import argparse
import platform
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Final

from packaging.utils import InvalidWheelFilename, parse_wheel_filename

# Installed by the image bootstrap before the lock is applied, or supplied by
# the local editable project. Everything else must match the lock exactly.
BOOTSTRAP_EXEMPT: Final = frozenset({"pip", "setuptools", "wheel"})
LOCAL_PROJECT_EXEMPT: Final = frozenset({"offshore-dl", "offshore_dl"})

# Options a lock may legitimately carry. Anything else is rejected rather than
# skipped, so an unrecognized directive cannot hide a requirement.
SUPPORTED_OPTIONS: Final = (
    "--extra-index-url",
    "--index-url",
    "--find-links",
    "--no-binary",
    "--only-binary",
    "--prefer-binary",
    "--require-hashes",
)

NAME_RE: Final = r"[A-Za-z0-9][A-Za-z0-9._-]*"
EGG_RE: Final = re.compile(r"[#&]egg=(?P<name>[A-Za-z0-9._-]+)")
PIN_RE: Final = re.compile(rf"^(?P<name>{NAME_RE})==(?P<version>[^\s;]+)\s*$")
VCS_RE: Final = re.compile(rf"^(?P<name>{NAME_RE})\s*@\s*(?P<url>\S+)\s*$")
GIT_COMMIT_RE: Final = re.compile(r"@(?P<commit>[0-9a-fA-F]{40})$")
ALLOWED_SCHEMES: Final = ("git+https://", "git+ssh://", "https://", "file://")


def _is_local_project_editable(line: str) -> bool:
    """True only for an editable install of this repository.

    An egg fragment is matched by name. A bare path (how pip renders it inside
    the image) is accepted only if its pyproject declares the local project, so
    an arbitrary editable path is still rejected.
    """

    local = {normalize(n) for n in LOCAL_PROJECT_EXEMPT}
    egg = EGG_RE.search(line)
    if egg:
        return normalize(egg.group("name")) in local
    target = line.split(maxsplit=1)[1].strip() if " " in line else ""
    if not target or "://" in target:
        return False
    manifest = Path(target) / "pyproject.toml"
    try:
        declared = tomllib.loads(manifest.read_text(encoding="utf-8"))["project"]["name"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return False
    return normalize(str(declared)) in local


class LockParseError(ValueError):
    """Raised when a requirement line cannot be classified with certainty."""


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _join_continuations(text: str) -> list[str]:
    lines: list[str] = []
    buffer = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped.endswith("\\"):
            buffer += stripped[:-1].strip() + " "
            continue
        lines.append((buffer + stripped).strip())
        buffer = ""
    if buffer:
        lines.append(buffer.strip())
    return lines


def _classify_url(name: str, url: str, origin: str) -> str:
    if not url.startswith(ALLOWED_SCHEMES):
        raise LockParseError(f"{origin}: unsupported URL scheme for {name!r}: {url}")
    if url.startswith(("git+https://", "git+ssh://")):
        commit = GIT_COMMIT_RE.search(url)
        if not commit:
            raise LockParseError(
                f"{origin}: VCS requirement {name!r} is not pinned to a 40-character commit: {url}"
            )
        return url
    wheel = url.rsplit("/", 1)[-1].split("#", 1)[0]
    if wheel.endswith(".whl"):
        try:
            _, version, _, _ = parse_wheel_filename(wheel)
        except InvalidWheelFilename as error:
            raise LockParseError(f"{origin}: unparsable wheel filename {wheel!r}: {error}") from error
        return str(version)
    return url


def parse_requirements(text: str, origin: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for number, line in enumerate(_join_continuations(text), start=1):
        if not line or line.startswith("#"):
            continue
        where = f"{origin}:{number}"
        if line.startswith(("-e ", "--editable ")):
            # pip freeze renders the editable local project this way. Only the
            # documented local project may appear as an editable install.
            if _is_local_project_editable(line):
                continue
            raise LockParseError(f"{where}: unexpected editable requirement: {line}")
        if line.startswith("-"):
            if not line.startswith(SUPPORTED_OPTIONS):
                raise LockParseError(f"{where}: unsupported option line: {line}")
            continue

        pin = PIN_RE.match(line)
        vcs = VCS_RE.match(line)
        if pin:
            name, value = pin.group("name"), pin.group("version").strip()
        elif vcs:
            name = vcs.group("name")
            value = _classify_url(name, vcs.group("url").strip(), where)
        else:
            raise LockParseError(f"{where}: not an exact pin or VCS requirement: {line}")

        key = normalize(name)
        if key in entries:
            if entries[key] == value:
                raise LockParseError(f"{where}: duplicate requirement for {key!r}")
            raise LockParseError(
                f"{where}: conflicting duplicate for {key!r}: {entries[key]!r} then {value!r}"
            )
        entries[key] = value
    return entries


def realized_freeze() -> str:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze", "--all"],
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise LockParseError(f"pip freeze could not be executed: {error}") from error
    if result.returncode != 0:
        raise LockParseError(f"pip freeze failed: {result.stderr.strip()[:400]}")
    return result.stdout


def compare(lock: dict[str, str], realized: dict[str, str]) -> list[str]:
    exempt = {normalize(n) for n in BOOTSTRAP_EXEMPT | LOCAL_PROJECT_EXEMPT}
    problems: list[str] = []
    for name, want in sorted(lock.items()):
        if name in exempt:
            continue
        got = realized.get(name)
        if got is None:
            problems.append(f"missing from image: {name}=={want}")
        elif got != want:
            problems.append(f"version drift: {name} lock={want} image={got}")
    for name, got in sorted(realized.items()):
        if name in exempt or name in lock:
            continue
        problems.append(f"unlocked package present in image: {name}=={got}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--expected-python", required=True)
    args = parser.parse_args()

    actual_python = platform.python_version()
    if actual_python != args.expected_python:
        print(
            f"::error::python version mismatch: expected {args.expected_python}, "
            f"image has {actual_python}"
        )
        return 1

    try:
        lock = parse_requirements(args.lock.read_text(encoding="utf-8"), str(args.lock))
        if not lock:
            print(f"::error::no pinned entries parsed from {args.lock}")
            return 1
        realized = parse_requirements(realized_freeze(), "pip-freeze")
    except (LockParseError, OSError) as error:
        print(f"::error::{error}")
        return 1

    problems = compare(lock, realized)
    print(f"python: {actual_python} (expected {args.expected_python})")
    print(f"locked entries: {len(lock)}  realized entries: {len(realized)}")
    if problems:
        for problem in problems:
            print(f"::error::{problem}")
        print(f"environment does not match the committed lock: {len(problems)} problem(s)")
        return 1
    print("environment matches the committed GPU lock")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
