#!/usr/bin/env python3
"""Fail the GPU image build when the realized environment drifts from the lock.

A successful `pip install` does not prove the resulting environment equals the
measured one: a broad range elsewhere, a transitive bump, or a resolver
substitution can all still install. This normalizes the realized freeze and the
committed lock to comparable name/version pairs and refuses any difference that
is not an explicitly documented bootstrap or local-project line.
"""

from __future__ import annotations

import argparse
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Final

# Installed by the image bootstrap before the lock is applied, or supplied by
# the local editable project. Everything else must match the lock exactly.
BOOTSTRAP_EXEMPT: Final = frozenset({"pip", "setuptools", "wheel"})
LOCAL_PROJECT_EXEMPT: Final = frozenset({"offshore-dl", "offshore_dl"})
# The compiled extensions are deliberately NOT exempt: they are installed from
# local wheels, so their versions must still equal the measured snapshot.
BUILT_WHEEL_EXEMPT: Final = frozenset()

VCS_RE: Final = re.compile(r"^(?P<name>[A-Za-z0-9_.-]+)\s*@\s*(?P<url>.+)$")
PIN_RE: Final = re.compile(r"^(?P<name>[A-Za-z0-9_.-]+)==(?P<version>.+)$")
# A local wheel freezes as "name @ file:///...whl#sha256=...": the version is
# recovered from the filename and still enforced, not skipped.
LOCAL_WHEEL_RE: Final = re.compile(r"^file://.*/(?P<stem>[^/]+)\.whl(?:#sha256=(?P<sha>[0-9a-f]+))?$")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirements(text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "-")):
            continue
        vcs = VCS_RE.match(line)
        if vcs and "://" in vcs.group("url"):
            url = vcs.group("url").strip()
            wheel = LOCAL_WHEEL_RE.match(url)
            if wheel:
                parts = wheel.group("stem").split("-")
                if len(parts) >= 2:
                    entries[normalize(vcs.group("name"))] = parts[1]
                    continue
            entries[normalize(vcs.group("name"))] = url
            continue
        pin = PIN_RE.match(line)
        if pin:
            entries[normalize(pin.group("name"))] = pin.group("version").strip()
    return entries


def realized_freeze() -> str:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise SystemExit(f"pip freeze failed: {result.stderr.strip()[:400]}")
    return result.stdout


def compare(lock: dict[str, str], realized: dict[str, str]) -> list[str]:
    exempt = {normalize(n) for n in BOOTSTRAP_EXEMPT | LOCAL_PROJECT_EXEMPT | BUILT_WHEEL_EXEMPT}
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

    lock = parse_requirements(args.lock.read_text(encoding="utf-8"))
    if not lock:
        print(f"::error::no pinned entries parsed from {args.lock}")
        return 1
    realized = parse_requirements(realized_freeze())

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
