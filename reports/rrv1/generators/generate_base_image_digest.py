#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
from pathlib import Path


IMAGE = "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04"
EXPECTED_INDEX = "sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6"
EXPECTED_PLATFORMS = {
    "linux/amd64": "sha256:0bb88834d973ca1b450fcc2a05333c6fe45510bee289912a5391274c351c4a4d",
    "linux/arm64": "sha256:db2b1629f7b905dba40d5f3f55e2681c457c0e48910360fa421db7017377dda5",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str]) -> str:
    print("command=" + " ".join(command))
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def buildx_digests(output: str) -> tuple[str, dict[str, str]]:
    index_match = re.search(r"^Digest:\s+(sha256:[0-9a-f]{64})$", output, re.MULTILINE)
    if index_match is None:
        raise ValueError("docker buildx output has no index digest")
    platforms: dict[str, str] = {}
    pending_digest: str | None = None
    for line in output.splitlines():
        name_match = re.search(r"@(?P<digest>sha256:[0-9a-f]{64})$", line.strip())
        if name_match:
            pending_digest = name_match.group("digest")
        if line.strip().startswith("Platform:") and pending_digest is not None:
            platforms[line.split(":", 1)[1].strip()] = pending_digest
            pending_digest = None
    return index_match.group(1), platforms


def manifest_digests(output: str) -> dict[str, str]:
    payload = json.loads(output)
    if not isinstance(payload, list):
        raise TypeError("docker manifest --verbose did not return a descriptor list")
    platforms: dict[str, str] = {}
    for entry in payload:
        descriptor = entry["Descriptor"]
        identity = descriptor["platform"]
        platforms[f"{identity['os']}/{identity['architecture']}"] = descriptor["digest"]
    return platforms


def check(label: str, actual: object, expected: object) -> bool:
    passed = actual == expected
    print(f"CHECK {label}: {'PASS' if passed else 'FAIL'} (actual={actual!r}, expected={expected!r})")
    return passed


def main() -> int:
    script = Path(__file__).resolve()
    print("Phase 6 base-image digest resolution")
    print(f"script={script}")
    print(f"script_sha256={sha256_file(script)}")
    print(f"python_executable={sys.executable}")
    print(f"python={platform.python_version()}")
    print(f"platform={platform.platform()}")
    print(f"image={IMAGE}")
    print("docker_version=" + run(["docker", "version", "--format", "{{.Client.Version}}"]).strip())
    print("buildx_version=" + run(["docker", "buildx", "version"]).strip())

    buildx_output = run(["docker", "buildx", "imagetools", "inspect", IMAGE])
    manifest_output = run(["docker", "manifest", "inspect", "--verbose", IMAGE])
    index_digest, buildx_platforms = buildx_digests(buildx_output)
    manifest_platforms = manifest_digests(manifest_output)

    print(f"index_digest={index_digest}")
    for identity in sorted(set(buildx_platforms) | set(manifest_platforms)):
        print(f"buildx_platform[{identity}]={buildx_platforms.get(identity)}")
        print(f"manifest_platform[{identity}]={manifest_platforms.get(identity)}")

    checks = [check("index digest", index_digest, EXPECTED_INDEX)]
    for identity, expected_digest in sorted(EXPECTED_PLATFORMS.items()):
        checks.append(
            check(f"buildx {identity} digest", buildx_platforms.get(identity), expected_digest)
        )
        checks.append(
            check(f"manifest {identity} digest", manifest_platforms.get(identity), expected_digest)
        )
    checks.append(
        check(
            "buildx/manifest platform agreement",
            {key: buildx_platforms.get(key) for key in EXPECTED_PLATFORMS},
            {key: manifest_platforms.get(key) for key in EXPECTED_PLATFORMS},
        )
    )
    passed = all(checks)
    print(f"RESULT base-image-digest: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"RESULT base-image-digest: FAIL ({type(error).__name__}: {error})")
        raise
