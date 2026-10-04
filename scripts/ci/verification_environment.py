from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[2]
CPU_LOCK: Final = ROOT / "requirements/cpu.lock.txt"
VERIFICATION_LOCK: Final = ROOT / "requirements/verification-jsonschema.lock.txt"
CPU_SHA256: Final = "31b1896af3fc9ca82629f4aa88936f23829313608fae6cee1abbbaaefd7bd2ea"
VERIFICATION_SHA256: Final = "54d7d966a65ae19a72babc0765d6dfcfc6dd646d0402d73d7c1ef7b9d7301c6c"
VERSIONS: Final = {
    "jsonschema": "4.26.0",
    "jsonschema-specifications": "2025.9.1",
    "referencing": "0.37.0",
    "rpds-py": "0.30.0",
}


class VerificationEnvironmentError(RuntimeError):
    pass


@dataclass(frozen=True)
class Wheel:
    name: str
    version: str
    filename: str
    url: str
    sha256: str


def verify_locks() -> dict[str, str]:
    identities = {}
    for label, path, expected in (
        ("cpu_lock_sha256", CPU_LOCK, CPU_SHA256),
        ("verification_lock_sha256", VERIFICATION_LOCK, VERIFICATION_SHA256),
    ):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise VerificationEnvironmentError(f"{path}: expected {expected}, found {actual}")
        identities[label] = actual
    return identities


def wheel_sources() -> list[Wheel]:
    document = json.loads((ROOT / "docs/consolidation-source-map.json").read_text())
    wheels = [Wheel(**item) for item in document["verification_environment"]["additional_wheels"]]
    if {wheel.name: wheel.version for wheel in wheels} != VERSIONS or len(wheels) != 4:
        raise VerificationEnvironmentError("source map does not contain the four approved versions")
    rendered = "".join(
        f"{wheel.name}=={wheel.version} --hash=sha256:{wheel.sha256}\n" for wheel in wheels
    )
    if rendered.encode() != VERIFICATION_LOCK.read_bytes():
        raise VerificationEnvironmentError("wheel source identities differ from the verification lock")
    for wheel in wheels:
        if (
            not wheel.url.startswith("https://files.pythonhosted.org/packages/")
            or wheel.url.rsplit("/", 1)[-1] != wheel.filename
            or Path(wheel.filename).name != wheel.filename
            or not wheel.filename.endswith(".whl")
        ):
            raise VerificationEnvironmentError(f"unapproved wheel source: {wheel.name}")
    return wheels


def snapshot() -> dict[str, list[tuple[str, str | None]]]:
    from packaging.utils import canonicalize_name

    packages: dict[str, list[tuple[str, str | None]]] = {}
    for distribution in importlib.metadata.distributions():
        name = canonicalize_name(distribution.metadata["Name"])
        packages.setdefault(name, []).append(
            (distribution.version, distribution.read_text("direct_url.json"))
        )
    return {name: sorted(values, key=repr) for name, values in packages.items()}


def verify_original_pins() -> None:
    from packaging.requirements import Requirement

    for line in CPU_LOCK.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        distribution = importlib.metadata.distribution(requirement.name)
        if requirement.url:
            url, commit = requirement.url.removeprefix("git+").rsplit("@", 1)
            origin = json.loads(distribution.read_text("direct_url.json") or "{}")
            vcs = origin.get("vcs_info", {})
            if origin.get("url") != url or vcs.get("vcs") != "git" or vcs.get("commit_id") != commit:
                raise VerificationEnvironmentError(f"original VCS identity changed: {requirement.name}")
        elif not requirement.specifier.contains(distribution.version, prereleases=True):
            raise VerificationEnvironmentError(
                f"original pin changed: {requirement}, installed {distribution.version}"
            )


def runtime_probe() -> dict[str, object]:
    from packaging.requirements import Requirement

    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 11):
        raise VerificationEnvironmentError("the recorded native wheel requires CPython 3.11")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise VerificationEnvironmentError("the recorded native wheel requires Linux x86_64")
    if any(os.environ.get(key) != "1" for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        raise VerificationEnvironmentError("offline backend controls are not active")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise VerificationEnvironmentError("CUDA must remain unavailable")
    verify_original_pins()
    modules = {}
    for name, module_name in (
        ("jsonschema", "jsonschema"),
        ("jsonschema-specifications", "jsonschema_specifications"),
        ("referencing", "referencing"),
        ("rpds-py", "rpds"),
    ):
        distribution = importlib.metadata.distribution(name)
        if distribution.version != VERSIONS[name]:
            raise VerificationEnvironmentError(f"unapproved verification version: {name}")
        for dependency in distribution.requires or []:
            requirement = Requirement(dependency)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            version = importlib.metadata.version(requirement.name)
            if not requirement.specifier.contains(version, prereleases=True):
                raise VerificationEnvironmentError(f"verification dependency conflict: {requirement}")
        module = importlib.import_module(module_name)
        if module.__file__ is None:
            raise VerificationEnvironmentError(f"verification module has no physical origin: {module_name}")
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(Path(sys.prefix).resolve()):
            raise VerificationEnvironmentError(f"borrowed verification import: {path}")
        modules[name] = {"version": distribution.version, "module": str(path)}

    from jsonschema import Draft202012Validator
    from rpds import HashTrieMap

    native = importlib.import_module("rpds.rpds")

    validator = Draft202012Validator({
        "type": "object", "required": ["count"], "additionalProperties": False,
        "properties": {"count": {"type": "integer", "minimum": 0}},
    })
    if not validator.is_valid({"count": 2}) or any(
        validator.is_valid(value) for value in ({}, {"count": -1}, {"count": True}, {"count": 1, "extra": 2})
    ):
        raise VerificationEnvironmentError("Draft202012Validator positive/negative behavior failed")
    native_path = str(native.__file__)
    if not native_path.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)) or HashTrieMap({"count": 2})["count"] != 2:
        raise VerificationEnvironmentError("native rpds loading failed")
    return {
        "executable": sys.executable, "python_version": platform.python_version(),
        "modules": modules, "native_rpds": native_path,
        "validator_positive": 1, "validator_negative": 4,
    }


def preflight() -> dict[str, object]:
    identities = verify_locks()
    parent = runtime_probe()
    child = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker"],
        check=False, capture_output=True, text=True, timeout=60, env=os.environ.copy(),
    )
    if child.returncode != 0:
        raise VerificationEnvironmentError(f"fresh-child preflight failed: {child.stderr}")
    worker = json.loads(child.stdout)
    if parent != worker:
        raise VerificationEnvironmentError("parent and fresh-child import identities differ")
    return {"status": "pass", **identities, "parent": parent, "fresh_child": worker}


def retrieve_wheels(wheels: list[Wheel], destination: Path) -> None:
    for wheel in wheels:
        digest = hashlib.sha256()
        size = 0
        with urllib.request.urlopen(wheel.url, timeout=30) as response, (destination / wheel.filename).open("xb") as output:
            while block := response.read(65536):
                size += len(block)
                if size > 2 * 1024 * 1024:
                    raise VerificationEnvironmentError(f"oversized verification wheel: {wheel.name}")
                output.write(block)
                digest.update(block)
        if digest.hexdigest() != wheel.sha256:
            raise VerificationEnvironmentError(f"verification wheel hash mismatch: {wheel.name}")


def install_extension() -> dict[str, object]:
    verify_locks()
    wheels = wheel_sources()
    verify_original_pins()
    before = snapshot()
    if set(VERSIONS) & before.keys():
        raise VerificationEnvironmentError("extension already present; installation will not be repeated")
    destination = Path(tempfile.mkdtemp(prefix="offshore-verification-wheels-", dir=os.environ.get("RUNNER_TEMP")))
    print(f"verification_wheel_directory={destination}", file=sys.stderr)
    retrieve_wheels(wheels, destination)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-index", "--no-cache-dir", "--no-deps",
         "--only-binary=:all:", "--require-hashes", "--find-links", str(destination), "-r", str(VERIFICATION_LOCK)],
        check=True, timeout=180,
    )
    importlib.invalidate_caches()
    after = snapshot()
    if after.keys() - before.keys() != set(VERSIONS) or any(after.get(name) != value for name, value in before.items()):
        raise VerificationEnvironmentError("verification installation changed an original package identity")
    result = {**preflight(), "wheel_directory": str(destination), "original_packages_unchanged": True}
    with (destination / "verification-environment.json").open("x") as output:
        json.dump(result, output, indent=2, sort_keys=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the base-plus-extension CPU environment")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--install", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    try:
        result = install_extension() if args.install else runtime_probe() if args.worker else preflight()
    except (OSError, ImportError, ValueError, VerificationEnvironmentError, subprocess.SubprocessError) as error:
        print(f"verification environment failure: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
