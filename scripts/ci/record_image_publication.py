#!/usr/bin/env python3
"""Record and validate rrv1 campaign-image publication evidence.

The evidence file is created *before* any mutating registry operation and is
rewritten at each stage, so a run that dies during authentication, build or push
still leaves a readable artifact naming the stage it reached. A missing artifact
would otherwise be indistinguishable from a run that never started.

Validation is deliberately remote-first: the campaign identity is the immutable
registry digest, so labels and environment are read from the digest-addressed
image that was actually pulled back, never from the local tag that produced it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Final

IMAGE_SOURCE_COMMIT: Final = "e1abd6d1ad5c4b99e80775637ba372ab0e911f70"
IMAGE_SOURCE_TREE: Final = "9c6ab030b1a6010def471701e387fbad6b1f2bef"

DIGEST_RE: Final = re.compile(r"^sha256:[0-9a-f]{64}$")

REQUIRED_LABELS: Final = {
    "org.opencontainers.image.source": "https://github.com/samaronejr/offshore-dl",
    "org.opencontainers.image.revision": IMAGE_SOURCE_COMMIT,
    "org.opencontainers.image.version": "rrv1-e1abd6d1",
    "org.opencontainers.image.title": "offshore-dl",
}

# Ordered from earliest to latest reachable stage. Only `pass` is success.
STATUSES: Final = (
    "not_started",
    "authentication_failed",
    "build_failed",
    "push_failed",
    "partial_publication",
    "digest_divergence",
    "remote_inspection_failed",
    "validation_failed",
    "pass",
)


def run(*args: str, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args, check=False, capture_output=True, text=True, timeout=timeout
    )


def sha256_file(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def initial_evidence() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "gate": "rrv1-image-publication",
        "status": "not_started",
        "promotion_allowed": False,
        "image_source_commit": IMAGE_SOURCE_COMMIT,
        "image_source_tree": IMAGE_SOURCE_TREE,
        "workflow_commit": os.environ.get("GITHUB_SHA"),
        "registry_repository": os.environ.get("REGISTRY_REPO"),
        "tags": [os.environ.get("TAG_PRIMARY"), os.environ.get("TAG_SHA")],
        "primary_push_exit": None,
        "sha_tag_push_exit": None,
        "primary_tag_present": None,
        "sha_tag_present": None,
        "primary_digest": None,
        "sha_tag_digest": None,
        "manifest_digest": None,
        "tags_resolve_to_same_digest": None,
        "linux_amd64_platform_digest": None,
        "image_config_digest": None,
        "remote_os": None,
        "remote_architecture": None,
        "remote_oci_labels": None,
        "remote_environment_verifier": None,
        "local_image_id": None,
        "local_image_size_bytes": None,
        "gpu_lock_sha256": None,
        "cpu_lock_sha256": None,
        "normalized_pip_freeze_sha256": None,
        "build_log_sha256": None,
        "errors": [],
    }


def write(evidence: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return initial_evidence()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return initial_evidence()
    return payload if isinstance(payload, dict) else initial_evidence()


def remote_digest(reference: str) -> tuple[str | None, str | None]:
    """Return (digest, error) for a remote reference without pulling it."""

    result = run("docker", "buildx", "imagetools", "inspect", reference, "--format", "{{json .Manifest}}")
    if result.returncode != 0:
        return None, result.stderr.strip()[:300]
    try:
        digest = json.loads(result.stdout)["digest"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        return None, f"unparsable manifest for {reference}: {error}"
    return (str(digest), None) if DIGEST_RE.match(str(digest)) else (None, f"malformed digest: {digest!r}")


def validate_remote(evidence: dict[str, Any], repo: str) -> None:
    """Pull by digest and validate the remote object, not the local tag."""

    digest = evidence["manifest_digest"]
    addressed = f"{repo}@{digest}"

    pulled = run("docker", "pull", addressed, timeout=3600)
    if pulled.returncode != 0:
        evidence["status"] = "remote_inspection_failed"
        evidence["errors"].append(f"digest pull failed: {pulled.stderr.strip()[:300]}")
        return

    raw = run("docker", "buildx", "imagetools", "inspect", addressed, "--format", "{{json .Manifest}}")
    if raw.returncode != 0:
        evidence["status"] = "remote_inspection_failed"
        evidence["errors"].append(f"remote inspect failed: {raw.stderr.strip()[:300]}")
        return
    try:
        manifest = json.loads(raw.stdout)
    except json.JSONDecodeError as error:
        evidence["status"] = "remote_inspection_failed"
        evidence["errors"].append(f"unparsable remote manifest: {error}")
        return

    platform_digest: str | None = None
    entries = manifest.get("manifests")
    if isinstance(entries, list) and entries:
        for entry in entries:
            platform = entry.get("platform") or {}
            if platform.get("os") == "linux" and platform.get("architecture") == "amd64":
                platform_digest = entry.get("digest")
    else:
        # Single-platform manifest: only usable as the amd64 digest once the
        # pulled object is confirmed to actually be linux/amd64 below.
        platform_digest = digest

    inspected = run("docker", "image", "inspect", addressed)
    if inspected.returncode != 0:
        evidence["status"] = "remote_inspection_failed"
        evidence["errors"].append(f"image inspect failed: {inspected.stderr.strip()[:300]}")
        return
    try:
        image = json.loads(inspected.stdout)[0]
    except (json.JSONDecodeError, IndexError, KeyError) as error:
        evidence["status"] = "remote_inspection_failed"
        evidence["errors"].append(f"unparsable image inspect: {error}")
        return

    evidence["remote_os"] = image.get("Os")
    evidence["remote_architecture"] = image.get("Architecture")
    evidence["image_config_digest"] = (manifest.get("config") or {}).get("digest") or image.get("Id")
    evidence["linux_amd64_platform_digest"] = platform_digest
    labels = {
        key: value
        for key, value in (image.get("Config", {}).get("Labels") or {}).items()
        if key.startswith("org.opencontainers.image.")
    }
    evidence["remote_oci_labels"] = labels

    problems: list[str] = []
    if image.get("Os") != "linux" or image.get("Architecture") != "amd64":
        problems.append(f"remote platform is {image.get('Os')}/{image.get('Architecture')}, not linux/amd64")
    if not platform_digest or not DIGEST_RE.match(str(platform_digest)):
        problems.append(f"missing or malformed linux/amd64 platform digest: {platform_digest!r}")
    config_digest = evidence["image_config_digest"]
    if not config_digest or not DIGEST_RE.match(str(config_digest)):
        problems.append(f"missing or malformed config digest: {config_digest!r}")
    for key, expected in REQUIRED_LABELS.items():
        if labels.get(key) != expected:
            problems.append(f"remote label {key}={labels.get(key)!r}, expected {expected!r}")

    verifier = run(
        "docker", "run", "--rm", addressed,
        "python", "/tmp/verify_gpu_runtime_environment.py",
        "--lock", "requirements/gpu.lock.txt",
        "--expected-python", "3.11.14",
        "--expected-local-project-root", "/app",
        timeout=1800,
    )
    evidence["remote_environment_verifier"] = {
        "exit_code": verifier.returncode,
        "matched_lock": "environment matches the committed GPU lock" in verifier.stdout,
    }
    if verifier.returncode != 0:
        problems.append(f"digest-addressed environment verifier failed with exit {verifier.returncode}")

    freeze = run("docker", "run", "--rm", addressed, "python", "-m", "pip", "freeze", "--all", timeout=900)
    if freeze.returncode == 0:
        normalized = "\n".join(sorted(l.strip() for l in freeze.stdout.splitlines() if l.strip()))
        evidence["normalized_pip_freeze_sha256"] = hashlib.sha256(normalized.encode()).hexdigest()
    else:
        problems.append("could not read pip freeze from the digest-addressed image")

    if problems:
        evidence["status"] = "validation_failed"
        evidence["errors"].extend(problems)
        return
    evidence["status"] = "pass"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--stage", required=True, choices=("init", "mark", "finalize"))
    parser.add_argument("--status", choices=STATUSES)
    parser.add_argument("--error")
    parser.add_argument("--primary-push-exit", type=int)
    parser.add_argument("--sha-push-exit", type=int)
    parser.add_argument("--build-log", type=Path)
    args = parser.parse_args()

    if args.stage == "init":
        evidence = initial_evidence()
        write(evidence, args.evidence)
        print(f"evidence initialized: status={evidence['status']}")
        return 0

    evidence = load(args.evidence)
    evidence.setdefault("errors", [])

    if args.stage == "mark":
        if args.status:
            evidence["status"] = args.status
        if args.error:
            evidence["errors"].append(args.error)
        write(evidence, args.evidence)
        print(f"evidence status={evidence['status']}")
        return 0

    repo = os.environ["REGISTRY_REPO"]
    primary, sha_tag = os.environ["TAG_PRIMARY"], os.environ["TAG_SHA"]
    evidence["primary_push_exit"] = args.primary_push_exit
    evidence["sha_tag_push_exit"] = args.sha_push_exit

    if args.build_log:
        evidence["build_log_sha256"] = sha256_file(args.build_log)
    evidence["gpu_lock_sha256"] = sha256_file(Path("requirements/gpu.lock.txt"))
    evidence["cpu_lock_sha256"] = sha256_file(Path("requirements/cpu.lock.txt"))

    local = run("docker", "image", "inspect", f"{repo}:{primary}")
    if local.returncode == 0:
        try:
            payload = json.loads(local.stdout)[0]
            evidence["local_image_id"] = payload.get("Id")
            evidence["local_image_size_bytes"] = payload.get("Size")
        except (json.JSONDecodeError, IndexError):
            pass

    # Remote state is inspected regardless of push outcome, so a partial
    # publication is recorded rather than hidden behind an early exit.
    primary_digest, primary_error = remote_digest(f"{repo}:{primary}")
    sha_digest, sha_error = remote_digest(f"{repo}:{sha_tag}")
    evidence["primary_digest"] = primary_digest
    evidence["sha_tag_digest"] = sha_digest
    evidence["primary_tag_present"] = primary_digest is not None
    evidence["sha_tag_present"] = sha_digest is not None
    for message in (primary_error, sha_error):
        if message:
            evidence["errors"].append(message)

    if args.primary_push_exit or args.sha_push_exit:
        evidence["status"] = (
            "partial_publication"
            if (primary_digest is not None) != (sha_digest is not None)
            else "push_failed"
        )
    elif primary_digest is None or sha_digest is None:
        evidence["status"] = "partial_publication"
    elif primary_digest != sha_digest:
        evidence["status"] = "digest_divergence"
        evidence["tags_resolve_to_same_digest"] = False
        evidence["errors"].append(f"tags diverge: {primary_digest} vs {sha_digest}")
    else:
        evidence["tags_resolve_to_same_digest"] = True
        evidence["manifest_digest"] = primary_digest
        validate_remote(evidence, repo)

    write(evidence, args.evidence)
    print(json.dumps(evidence, indent=2, sort_keys=True))
    for message in evidence["errors"]:
        print(f"::error::{message}")
    if evidence["status"] != "pass":
        print(f"::error::publication status is {evidence['status']}, not pass")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
