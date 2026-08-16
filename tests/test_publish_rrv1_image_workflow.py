"""Structural guards for the manual rrv1 image-publication workflow.

This workflow runs on a dedicated self-hosted GPU runner attached to a public
repository. The dangerous failure is not a broken build; it is a trigger that
lets untrusted pull-request code reach that runner, or a credential wider than
the repository scope. These checks assert those properties without a runner.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Final

import pytest
import yaml

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
WORKFLOW: Final = REPO_ROOT / ".github" / "workflows" / "publish-rrv1-image.yml"

IMAGE_SOURCE_COMMIT: Final = "e1abd6d1ad5c4b99e80775637ba372ab0e911f70"
IMAGE_SOURCE_TREE: Final = "9c6ab030b1a6010def471701e387fbad6b1f2bef"
REGISTRY_REPO: Final = "ghcr.io/samaronejr/offshore-dl"
PERMITTED_TAGS: Final = ("rrv1-e1abd6d1", "sha-e1abd6d1ad5c")
REQUIRED_RUNNER_LABELS: Final = ("self-hosted", "linux", "x64", "rrv1-gpu")

# Events that can carry code or input from outside the repository. None may
# reach a self-hosted runner in a public repository.
UNTRUSTED_EVENTS: Final = (
    "pull_request",
    "pull_request_target",
    "issue_comment",
    "fork",
    "public",
    "watch",
    "workflow_call",
    "repository_dispatch",
)


@pytest.fixture(scope="module")
def raw() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def document(raw: str) -> dict[str, Any]:
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return parsed


@pytest.fixture(scope="module")
def job(document: dict[str, Any]) -> dict[str, Any]:
    jobs = document["jobs"]
    assert len(jobs) == 1, "the publisher must define exactly one job"
    return next(iter(jobs.values()))


def test_workflow_exists() -> None:
    assert WORKFLOW.is_file(), f"missing {WORKFLOW}"


# ── trigger surface ───────────────────────────────────────────────────────────


def test_workflow_dispatch_is_the_only_trigger(document: dict[str, Any]) -> None:
    # PyYAML parses a bare `on:` key as the boolean True.
    triggers = document.get("on", document.get(True))
    assert isinstance(triggers, dict), "triggers must be a mapping"
    assert list(triggers) == ["workflow_dispatch"], f"unexpected triggers: {list(triggers)}"


@pytest.mark.parametrize("event", UNTRUSTED_EVENTS)
def test_no_untrusted_event_can_reach_the_self_hosted_runner(
    document: dict[str, Any], event: str
) -> None:
    triggers = document.get("on", document.get(True))
    assert event not in triggers, (
        f"{event} must never trigger a self-hosted runner in a public repository"
    )


# ── permissions and credentials ───────────────────────────────────────────────


def test_permissions_are_exactly_contents_read_and_packages_write(
    document: dict[str, Any],
) -> None:
    assert document["permissions"] == {"contents": "read", "packages": "write"}


def test_no_personal_access_token_secret_is_referenced(raw: str) -> None:
    referenced = set(re.findall(r"secrets\.([A-Za-z0-9_]+)", raw))
    assert referenced == {"GITHUB_TOKEN"}, f"unexpected secrets referenced: {referenced}"
    for forbidden in ("GITHUB_PAT", "GHCR_TOKEN", "CR_PAT", "PERSONAL_ACCESS_TOKEN"):
        assert forbidden not in raw


def test_credential_is_passed_through_stdin_not_argv(raw: str) -> None:
    assert "--password-stdin" in raw
    assert "--password " not in raw, "the credential must never appear as an argument"


def test_actor_is_used_as_the_registry_username(raw: str) -> None:
    assert "${{ github.actor }}" in raw


# ── source identity ───────────────────────────────────────────────────────────


def test_checkout_pins_the_exact_campaign_source(job: dict[str, Any]) -> None:
    checkout = next(
        step for step in job["steps"] if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    assert checkout["with"]["ref"] == IMAGE_SOURCE_COMMIT
    assert checkout["with"]["persist-credentials"] is False


def test_checked_out_identity_is_verified_at_runtime(raw: str) -> None:
    assert "git rev-parse HEAD" in raw
    assert "git rev-parse HEAD^{tree}" in raw
    assert "git status --porcelain" in raw
    assert IMAGE_SOURCE_COMMIT in raw
    assert IMAGE_SOURCE_TREE in raw


def test_workflow_does_not_build_the_implicit_ref(raw: str) -> None:
    """The image source is a fixed commit, never the branch the workflow runs from."""

    assert "ref: ${{ github.sha }}" not in raw
    assert "ref: ${{ github.ref }}" not in raw


# ── runner ────────────────────────────────────────────────────────────────────


def test_runner_requires_every_dedicated_label(job: dict[str, Any]) -> None:
    labels = job["runs-on"]
    assert isinstance(labels, list), "runs-on must be an explicit label list"
    for label in REQUIRED_RUNNER_LABELS:
        assert label in labels, f"missing runner label {label}"


def test_runner_is_not_a_github_hosted_label(job: dict[str, Any]) -> None:
    labels = job["runs-on"]
    assert not any(str(label).startswith("ubuntu-") for label in labels)


# ── tags ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tag", PERMITTED_TAGS)
def test_both_permitted_tags_are_present(raw: str, tag: str) -> None:
    assert tag in raw


def test_latest_is_never_referenced(raw: str) -> None:
    assert not re.search(r":latest\b", raw), "the latest tag is prohibited"
    assert "TAG_LATEST" not in raw


def test_only_the_authorized_registry_repository_is_pushed(raw: str) -> None:
    pushes = re.findall(r"docker push \"?([^\"\n]+)", raw)
    assert pushes, "expected at least one push"
    for target in pushes:
        assert "REGISTRY_REPO" in target or target.startswith(REGISTRY_REPO)


def test_registry_repository_is_the_authorized_one(document: dict[str, Any]) -> None:
    assert document["env"]["REGISTRY_REPO"] == REGISTRY_REPO


# ── action pinning ────────────────────────────────────────────────────────────


def test_every_action_is_pinned_to_a_full_commit_sha(job: dict[str, Any]) -> None:
    uses = [str(step["uses"]) for step in job["steps"] if step.get("uses")]
    assert uses, "expected at least one action"
    for reference in uses:
        _, _, version = reference.partition("@")
        assert re.fullmatch(r"[0-9a-f]{40}", version), f"action is not SHA-pinned: {reference}"


def test_no_floating_action_tag_anywhere(raw: str) -> None:
    assert not re.search(r"uses:\s*\S+@v\d", raw), "floating action tags are prohibited"


# ── evidence ──────────────────────────────────────────────────────────────────


def test_workflow_proves_both_tags_share_one_digest(raw: str) -> None:
    assert "tags_resolve_to_same_digest" in raw
    assert "resolve to different digests" in raw, "digest divergence must fail the run"


@pytest.mark.parametrize(
    "field",
    [
        "manifest_digest",
        "linux_amd64_platform_digest",
        "image_config_digest",
        "image_source_commit",
        "image_source_tree",
        "oci_labels",
        "gpu_lock_sha256",
        "normalized_pip_freeze_sha256",
    ],
)
def test_evidence_records_every_required_identity(raw: str, field: str) -> None:
    assert field in raw


def test_evidence_artifact_is_uploaded(job: dict[str, Any]) -> None:
    upload = next(
        step
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    )
    assert upload["with"]["if-no-files-found"] == "error"


@pytest.mark.parametrize(
    "label",
    [
        "org.opencontainers.image.source=https://github.com/samaronejr/offshore-dl",
        f"org.opencontainers.image.revision={IMAGE_SOURCE_COMMIT}",
        "org.opencontainers.image.version=rrv1-e1abd6d1",
        "org.opencontainers.image.title=offshore-dl",
    ],
)
def test_required_oci_labels_are_applied(raw: str, label: str) -> None:
    assert label in raw


def test_build_targets_the_train_stage_on_amd64(raw: str) -> None:
    assert "--platform linux/amd64" in raw
    assert "--target train" in raw


def test_publication_identity_note_is_documented() -> None:
    note = REPO_ROOT / "docs" / "rrv1_image_publication.md"
    assert note.is_file(), "the publisher/source identity distinction must be documented"
    text = note.read_text(encoding="utf-8")
    assert IMAGE_SOURCE_COMMIT in text
    assert IMAGE_SOURCE_TREE in text
