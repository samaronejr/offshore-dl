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
import shlex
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

# Options a lock may legitimately carry, matched as exact tokens. Prefix
# matching would accept near-miss names such as --extra-index-url-evil.
ZERO_ARG_OPTIONS: Final = frozenset({"--require-hashes", "--prefer-binary"})
ONE_VALUE_OPTIONS: Final = frozenset(
    {"--index-url", "--extra-index-url", "--find-links", "--no-binary", "--only-binary"}
)
SUPPORTED_OPTIONS: Final = tuple(sorted(ZERO_ARG_OPTIONS | ONE_VALUE_OPTIONS))

NAME_RE: Final = r"[A-Za-z0-9][A-Za-z0-9._-]*"
EGG_RE: Final = re.compile(r"[#&]egg=(?P<name>[A-Za-z0-9._-]+)")
PIN_RE: Final = re.compile(rf"^(?P<name>{NAME_RE})==(?P<version>[^\s;]+)\s*$")
VCS_RE: Final = re.compile(rf"^(?P<name>{NAME_RE})\s*@\s*(?P<url>\S+)\s*$")
GIT_COMMIT_RE: Final = re.compile(r"@(?P<commit>[0-9a-fA-F]{40})$")
ALLOWED_SCHEMES: Final = ("git+https://", "git+ssh://", "https://", "file://")


def _tokenize(line: str, where: str) -> list[str]:
    try:
        return shlex.split(line)
    except ValueError as error:
        raise LockParseError(f"{where}: malformed quoting: {error}") from error


def _validate_option_line(line: str, where: str) -> None:
    """Accept only the exact supported option tokens and their exact arity."""

    tokens = _tokenize(line, where)
    if not tokens:
        raise LockParseError(f"{where}: empty option line")
    head, rest = tokens[0], tokens[1:]

    if "=" in head:
        name, _, value = head.partition("=")
        if name in ZERO_ARG_OPTIONS:
            raise LockParseError(f"{where}: {name} takes no value: {line}")
        if name not in ONE_VALUE_OPTIONS:
            raise LockParseError(f"{where}: unsupported option {name!r}: {line}")
        if not value:
            raise LockParseError(f"{where}: {name} requires a value: {line}")
        if rest:
            raise LockParseError(f"{where}: unexpected extra tokens after {name}: {line}")
        return

    if head in ZERO_ARG_OPTIONS:
        if rest:
            raise LockParseError(f"{where}: {head} takes no value: {line}")
        return
    if head in ONE_VALUE_OPTIONS:
        if len(rest) != 1:
            raise LockParseError(
                f"{where}: {head} requires exactly one value, got {len(rest)}: {line}"
            )
        return
    raise LockParseError(f"{where}: unsupported option {head!r}: {line}")


def _validate_local_project_editable(
    line: str, expected_root: Path | None, where: str
) -> None:
    """Accept an editable only when it is exactly the expected local project.

    A VCS editable is always rejected: the image never needs one, and an egg
    fragment is attacker-controlled text rather than proof of identity.
    """

    if expected_root is None:
        raise LockParseError(f"{where}: editable requirement seen but no expected root given")
    tokens = _tokenize(line, where)
    targets = tokens[1:]
    if len(targets) != 1:
        raise LockParseError(f"{where}: editable requires exactly one target: {line}")
    target = targets[0]
    if "://" in target or target.startswith("git+"):
        raise LockParseError(f"{where}: VCS editable requirements are not permitted: {line}")

    try:
        resolved = Path(target).resolve(strict=True)
        expected = expected_root.resolve(strict=True)
    except OSError as error:
        raise LockParseError(f"{where}: editable target does not resolve: {error}") from error
    if resolved != expected:
        raise LockParseError(
            f"{where}: editable target {resolved} is not the expected local project root {expected}"
        )

    manifest = resolved / "pyproject.toml"
    try:
        declared = tomllib.loads(manifest.read_text(encoding="utf-8"))["project"]["name"]
    except (OSError, KeyError, tomllib.TOMLDecodeError) as error:
        raise LockParseError(
            f"{where}: expected local project root has no readable project.name: {error}"
        ) from error
    if normalize(str(declared)) not in {normalize(n) for n in LOCAL_PROJECT_EXEMPT}:
        raise LockParseError(
            f"{where}: expected local project root declares {declared!r}, not the local project"
        )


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


def parse_requirements(
    text: str, origin: str, expected_local_project_root: Path | None = None
) -> dict[str, str]:
    entries: dict[str, str] = {}
    for number, line in enumerate(_join_continuations(text), start=1):
        if not line or line.startswith("#"):
            continue
        where = f"{origin}:{number}"
        if line.startswith(("-e ", "--editable ")):
            _validate_local_project_editable(line, expected_local_project_root, where)
            continue
        if line.startswith("-"):
            _validate_option_line(line, where)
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
    parser.add_argument("--expected-local-project-root", type=Path, required=True)
    args = parser.parse_args()

    actual_python = platform.python_version()
    if actual_python != args.expected_python:
        print(
            f"::error::python version mismatch: expected {args.expected_python}, "
            f"image has {actual_python}"
        )
        return 1

    try:
        root = args.expected_local_project_root
        lock = parse_requirements(args.lock.read_text(encoding="utf-8"), str(args.lock), root)
        if not lock:
            print(f"::error::no pinned entries parsed from {args.lock}")
            return 1
        realized = parse_requirements(realized_freeze(), "pip-freeze", root)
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
