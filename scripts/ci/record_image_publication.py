#!/usr/bin/env python3
"""Record and validate rrv1 campaign-image publication evidence.

This helper is part of the *publisher mechanism*, which is a different commit
from the *campaign image source*. It is executed from the publisher checkout and
reads lock files from the image-source checkout, so it never has to exist inside
the published tree.

Evidence is created before any mutating registry operation and rewritten at each
stage, so a run that dies during authentication, build or push still leaves a
readable artifact naming the stage it reached. Every write is atomic, and a
missing or corrupt evidence file fails closed rather than being replaced by a
fresh optimistic document.

Status precedence is by root cause, not by the last thing that ran: an
authentication or build failure is never overwritten by a later push or remote
observation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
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

# A GitHub step outcome that means the step did not run. Such a step must never
# be converted into a failure exit code, or it would mask the real root cause.


class EvidenceError(RuntimeError):
    """Raised when evidence cannot be loaded and must fail closed."""


def run(*args: str, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    """Run a command, converting timeout and start failure into a result object."""

    try:
        return subprocess.run(
            args, check=False, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 124, "", f"timeout after {timeout}s")
    except OSError as error:
        return subprocess.CompletedProcess(args, 127, "", f"could not start: {error}")


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def initial_evidence() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "gate": "rrv1-image-publication",
        "status": "not_started",
        "promotion_allowed": False,
        "workflow_commit": os.environ.get("GITHUB_SHA"),
        "image_source_commit": IMAGE_SOURCE_COMMIT,
        "image_source_tree": IMAGE_SOURCE_TREE,
        "registry_repository": os.environ.get("REGISTRY_REPO"),
        "tags": [os.environ.get("TAG_PRIMARY"), os.environ.get("TAG_SHA")],
        "source_outcome": None,
        "login_outcome": None,
        "build_outcome": None,
        "push_outcome": None,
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
        "attestation_manifest_digest": None,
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


def failed_closed_evidence(reason: str) -> dict[str, Any]:
    evidence = initial_evidence()
    evidence["status"] = "validation_failed"
    evidence["errors"] = [reason]
    return evidence


def write_evidence(evidence: dict[str, Any], path: Path) -> None:
    """Write atomically so a crash cannot leave a truncated artifact."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    descriptor, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load_evidence(path: Path) -> dict[str, Any]:
    """Load prior evidence, failing closed instead of inventing a fresh document."""

    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise EvidenceError(f"evidence file is missing: {path}") from None
    except OSError as error:
        raise EvidenceError(f"evidence file is unreadable: {error}") from error
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise EvidenceError(f"evidence file is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise EvidenceError("evidence file does not contain a JSON object")
    payload.setdefault("errors", [])
    return payload


def remote_digest(reference: str) -> tuple[str | None, str | None]:
    result = run(
        "docker", "buildx", "imagetools", "inspect", reference, "--format", "{{json .Manifest}}"
    )
    if result.returncode != 0:
        return None, f"{reference}: {result.stderr.strip()[:300]}"
    try:
        digest = json.loads(result.stdout)["digest"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        return None, f"unparsable manifest for {reference}: {error}"
    if not DIGEST_RE.match(str(digest)):
        return None, f"malformed digest for {reference}: {digest!r}"
    return str(digest), None


def platform_config_digest(repo: str, platform_digest: str) -> tuple[str | None, str | None]:
    """Return the config digest of a platform manifest, or a problem string.

    The selected object must be an image manifest, not another index, and its
    config descriptor must be present. There is deliberately no fallback: a
    missing config digest is an error, never a substitute value.
    """

    raw = run(
        "docker", "buildx", "imagetools", "inspect",
        f"{repo}@{platform_digest}", "--format", "{{json .Manifest}}",
    )
    if raw.returncode != 0:
        return None, f"platform manifest inspect failed: {raw.stderr.strip()[:300]}"
    try:
        selected = json.loads(raw.stdout)
    except json.JSONDecodeError as error:
        return None, f"unparsable platform manifest: {error}"
    if isinstance(selected.get("manifests"), list):
        return None, "selected platform manifest is itself an index"
    descriptor = selected.get("config")
    if not isinstance(descriptor, dict) or not descriptor.get("digest"):
        return None, "selected platform manifest has no config descriptor"
    return descriptor.get("digest"), None


def validate_remote(evidence: dict[str, Any], repo: str, source_root: Path) -> None:
    digest = evidence["manifest_digest"]
    addressed = f"{repo}@{digest}"

    pulled = run("docker", "pull", addressed, timeout=3600)
    if pulled.returncode != 0:
        evidence["status"] = "remote_inspection_failed"
        evidence["errors"].append(f"digest pull failed: {pulled.stderr.strip()[:300]}")
        return

    raw = run(
        "docker", "buildx", "imagetools", "inspect", addressed, "--format", "{{json .Manifest}}"
    )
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

    inspected = run("docker", "image", "inspect", addressed)
    if inspected.returncode != 0:
        evidence["status"] = "remote_inspection_failed"
        evidence["errors"].append(f"image inspect failed: {inspected.stderr.strip()[:300]}")
        return
    try:
        image = json.loads(inspected.stdout)[0]
    except (json.JSONDecodeError, IndexError, KeyError, TypeError) as error:
        evidence["status"] = "remote_inspection_failed"
        evidence["errors"].append(f"unparsable image inspect: {error}")
        return

    problems: list[str] = []
    entries = manifest.get("manifests")
    platform_digest: str | None = None
    config_digest: str | None = None

    if isinstance(entries, list) and entries:
        # An index/manifest-list carries no config descriptor of its own. The
        # config belongs to the selected platform manifest, so it must be read
        # from a second, digest-addressed inspection. Attestation descriptors
        # (unknown/unknown) are never selectable.
        matches = [
            entry.get("digest")
            for entry in entries
            if (entry.get("platform") or {}).get("os") == "linux"
            and (entry.get("platform") or {}).get("architecture") == "amd64"
        ]
        attestations = [
            entry.get("digest")
            for entry in entries
            if (entry.get("platform") or {}).get("os") == "unknown"
            and (entry.get("platform") or {}).get("architecture") == "unknown"
        ]
        evidence["attestation_manifest_digest"] = attestations[0] if len(attestations) == 1 else None
        if len(matches) > 1:
            problems.append(f"manifest lists {len(matches)} ambiguous linux/amd64 entries")
        elif not matches:
            problems.append("manifest list contains no linux/amd64 entry")
        else:
            platform_digest = matches[0]
            config_digest, config_problem = platform_config_digest(repo, platform_digest)
            if config_problem:
                problems.append(config_problem)
    else:
        # Genuinely single-platform top level: it must itself be an image
        # manifest, its platform confirmed by digest-addressed inspection, and
        # its own config descriptor read directly.
        media_type = str(manifest.get("mediaType") or "")
        if media_type and not media_type.endswith("manifest.v1+json") and not media_type.endswith("manifest.v2+json"):
            problems.append(f"top-level object is not an image manifest: {media_type}")
        if image.get("Os") == "linux" and image.get("Architecture") == "amd64":
            platform_digest = digest
            descriptor = manifest.get("config")
            if not isinstance(descriptor, dict) or not descriptor.get("digest"):
                problems.append("single-platform manifest has no config descriptor")
            else:
                config_digest = descriptor.get("digest")
        else:
            problems.append("single-platform manifest is not linux/amd64")

    evidence["remote_os"] = image.get("Os")
    evidence["remote_architecture"] = image.get("Architecture")
    evidence["linux_amd64_platform_digest"] = platform_digest
    # Never fall back to docker image inspect Id, the index digest, or the
    # platform digest: each is a different object and recording one as the
    # config digest silently misidentifies the image.
    evidence["image_config_digest"] = config_digest
    labels = {
        key: value
        for key, value in (image.get("Config", {}).get("Labels") or {}).items()
        if key.startswith("org.opencontainers.image.")
    }
    evidence["remote_oci_labels"] = labels

    if image.get("Os") != "linux" or image.get("Architecture") != "amd64":
        problems.append(
            f"remote platform is {image.get('Os')}/{image.get('Architecture')}, not linux/amd64"
        )
    if not platform_digest or not DIGEST_RE.match(str(platform_digest)):
        problems.append(f"missing or malformed linux/amd64 platform digest: {platform_digest!r}")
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

    freeze = run("docker", "run", "--rm", addressed, "python", "-m", "pip", "freeze", "--all")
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


# Every stage outcome is required. An absent outcome is not permission to
# continue: `if: always()` runs the finalizer during cancellation, when outcomes
# are missing and a push never happened, so treating absence as acceptable would
# let pre-existing tags certify a publication this run did not perform.
REQUIRED_STAGES: Final = (
    ("source_outcome", "source", "validation_failed"),
    ("login_outcome", "login", "authentication_failed"),
    ("build_outcome", "build", "build_failed"),
)


def describe_outcome(value: Any) -> str:
    """Render an outcome for an error message, naming absence explicitly."""

    text = "" if value is None else str(value)
    return text if text and text != "None" else "missing"


def root_cause_status(evidence: dict[str, Any]) -> str | None:
    """Return a terminal status implied by an earlier stage, if any.

    Precedence is by root cause, and every stage must be exactly ``success``.
    A later remote observation must not overwrite an earlier failure.
    """

    for key, label, status in REQUIRED_STAGES:
        outcome = describe_outcome(evidence.get(key))
        if outcome != "success":
            if outcome == "missing":
                evidence["errors"].append(f"{label} step outcome is missing; expected success")
            else:
                evidence["errors"].append(
                    f"{label} step outcome was {outcome}; expected success"
                )
            return status
    return None


def push_stage_status(evidence: dict[str, Any]) -> str | None:
    """Return a terminal status unless the push stage completed cleanly.

    Remote validation may only begin after an observed, fully captured, wholly
    successful push. Anything else is a push failure, regardless of what already
    exists in the registry.
    """

    outcome = describe_outcome(evidence.get("push_outcome"))
    exits = (evidence.get("primary_push_exit"), evidence.get("sha_tag_push_exit"))

    if outcome == "missing":
        evidence["errors"].append("push outcome is missing")
        return "push_failed"
    if outcome != "success":
        evidence["errors"].append(f"push step outcome was {outcome}; expected success")
        if outcome == "failure" and any(code is None for code in exits):
            evidence["errors"].append("push step failed before complete exit-code capture")
            return "push_failed"
        if any(code not in (0, None) for code in exits):
            # A captured nonzero push with exactly one remote tag is partial.
            primary, sha_tag = evidence.get("primary_tag_present"), evidence.get("sha_tag_present")
            return "partial_publication" if bool(primary) != bool(sha_tag) else "push_failed"
        return "push_failed"

    if any(code is None for code in exits):
        evidence["errors"].append("push step did not provide both exit codes")
        return "push_failed"
    if any(code != 0 for code in exits):
        evidence["errors"].append(f"push exit codes were {exits[0]} and {exits[1]}; expected 0 and 0")
        primary, sha_tag = evidence.get("primary_tag_present"), evidence.get("sha_tag_present")
        return "partial_publication" if bool(primary) != bool(sha_tag) else "push_failed"
    return None


def finalize(evidence: dict[str, Any], source_root: Path) -> None:
    repo = os.environ["REGISTRY_REPO"]
    primary, sha_tag = os.environ["TAG_PRIMARY"], os.environ["TAG_SHA"]

    evidence["gpu_lock_sha256"] = sha256_file(source_root / "requirements" / "gpu.lock.txt")
    evidence["cpu_lock_sha256"] = sha256_file(source_root / "requirements" / "cpu.lock.txt")

    local = run("docker", "image", "inspect", f"{repo}:{primary}")
    if local.returncode == 0:
        try:
            payload = json.loads(local.stdout)[0]
            evidence["local_image_id"] = payload.get("Id")
            evidence["local_image_size_bytes"] = payload.get("Size")
        except (json.JSONDecodeError, IndexError, KeyError, TypeError):
            pass

    # Remote state is always observed, but only as supplemental evidence when an
    # earlier stage already failed.
    primary_digest, primary_error = remote_digest(f"{repo}:{primary}")
    sha_digest, sha_error = remote_digest(f"{repo}:{sha_tag}")
    evidence["primary_digest"] = primary_digest
    evidence["sha_tag_digest"] = sha_digest
    evidence["primary_tag_present"] = primary_digest is not None
    evidence["sha_tag_present"] = sha_digest is not None

    root_cause = root_cause_status(evidence)
    if root_cause is not None:
        evidence["status"] = root_cause
        return

    for message in (primary_error, sha_error):
        if message:
            evidence["errors"].append(message)

    # The push stage must have run, been fully captured and wholly succeeded
    # before any remote observation is allowed to influence the verdict.
    push_status = push_stage_status(evidence)
    if push_status is not None:
        evidence["status"] = push_status
        return

    if primary_digest is None or sha_digest is None:
        evidence["status"] = "partial_publication"
        return
    if primary_digest != sha_digest:
        evidence["status"] = "digest_divergence"
        evidence["tags_resolve_to_same_digest"] = False
        evidence["errors"].append(f"tags diverge: {primary_digest} vs {sha_digest}")
        return

    evidence["tags_resolve_to_same_digest"] = True
    evidence["manifest_digest"] = primary_digest
    validate_remote(evidence, repo, source_root)


def optional_int(value: str | None) -> int | None:
    if value is None or value.strip() == "" or value.strip().lower() in {"none", "null"}:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--stage", required=True, choices=("init", "mark", "finalize"))
    parser.add_argument("--repository-root", type=Path, default=Path())
    parser.add_argument("--status", choices=STATUSES)
    parser.add_argument("--error")
    parser.add_argument("--source-outcome")
    parser.add_argument("--login-outcome")
    parser.add_argument("--build-outcome")
    parser.add_argument("--push-outcome")
    parser.add_argument("--primary-push-exit")
    parser.add_argument("--sha-push-exit")
    parser.add_argument("--build-log", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.stage == "init":
        evidence = initial_evidence()
        write_evidence(evidence, args.evidence)
        print(f"evidence initialized: status={evidence['status']}")
        return 0

    try:
        evidence = load_evidence(args.evidence)
    except EvidenceError as error:
        evidence = failed_closed_evidence(str(error))
        write_evidence(evidence, args.evidence)
        print(f"::error::{error}")
        return 1

    for field, value in (
        ("source_outcome", args.source_outcome),
        ("login_outcome", args.login_outcome),
        ("build_outcome", args.build_outcome),
        ("push_outcome", args.push_outcome),
    ):
        if value is not None:
            evidence[field] = value

    if args.stage == "mark":
        if args.status:
            evidence["status"] = args.status
        if args.error:
            evidence["errors"].append(args.error)
        write_evidence(evidence, args.evidence)
        print(f"evidence status={evidence['status']}")
        return 0

    evidence["primary_push_exit"] = optional_int(args.primary_push_exit)
    evidence["sha_tag_push_exit"] = optional_int(args.sha_push_exit)
    if args.build_log:
        evidence["build_log_sha256"] = sha256_file(args.build_log)

    try:
        finalize(evidence, args.repository_root)
    except Exception as error:  # noqa: BLE001 - must still emit an artifact
        evidence["status"] = "validation_failed"
        evidence["errors"].append(f"unexpected finalize failure: {type(error).__name__}: {error}")

    write_evidence(evidence, args.evidence)
    print(json.dumps(evidence, indent=2, sort_keys=True))
    for message in evidence["errors"]:
        print(f"::error::{message}")
    if evidence["status"] != "pass":
        print(f"::error::publication status is {evidence['status']}, not pass")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
