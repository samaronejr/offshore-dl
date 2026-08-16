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


def test_publisher_proves_both_tags_share_one_digest() -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert "tags_resolve_to_same_digest" in helper
    assert "digest_divergence" in helper, "digest divergence must be its own terminal status"


@pytest.mark.parametrize(
    "field",
    [
        "manifest_digest",
        "linux_amd64_platform_digest",
        "image_config_digest",
        "image_source_commit",
        "image_source_tree",
        "remote_oci_labels",
        "gpu_lock_sha256",
        "normalized_pip_freeze_sha256",
    ],
)
def test_evidence_records_every_required_identity(raw: str, field: str) -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert field in helper or field in raw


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


# ── Finding 1: runner threat model and defense in depth ───────────────────────


def test_job_is_guarded_by_event_repository_ref_and_actor(job: dict[str, Any]) -> None:
    guard = " ".join(str(job["if"]).split())
    for clause in (
        "github.event_name == 'workflow_dispatch'",
        "github.repository == 'samaronejr/offshore-dl'",
        "github.ref == 'refs/heads/main'",
        "github.actor == github.repository_owner",
    ):
        assert clause in guard, f"missing defense-in-depth clause: {clause}"


def test_job_is_bound_to_the_protected_environment(job: dict[str, Any]) -> None:
    assert job["environment"] == "rrv1-image-publication"


def test_no_other_workflow_requests_the_dedicated_runner() -> None:
    """Labels are routing, not authorization: only this workflow may request them."""

    workflows = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
    assert workflows, "expected workflow files"
    offenders: list[str] = []
    for path in workflows:
        if path.name == WORKFLOW.name:
            continue
        body = path.read_text(encoding="utf-8")
        if "self-hosted" in body or "rrv1-gpu" in body:
            offenders.append(path.name)
    assert offenders == [], f"these workflows also request the dedicated runner: {offenders}"


def test_documentation_does_not_claim_dispatch_protects_the_runner() -> None:
    note = (REPO_ROOT / "docs" / "rrv1_image_publication.md").read_text(encoding="utf-8")
    assert "does not protect the runner" in note
    assert "--ephemeral" in note
    assert "only after this pull request has merged" in note
    assert "Runner labels are *routing*, not authorization" in note


# ── Finding 2: Docker credential isolation ────────────────────────────────────


def test_docker_config_is_isolated_under_runner_temp(job: dict[str, Any]) -> None:
    assert job["env"]["DOCKER_CONFIG"] == "${{ runner.temp }}/docker-config"


def test_docker_config_directory_is_created_restrictively(raw: str) -> None:
    assert 'mkdir -p -m 0700 "$DOCKER_CONFIG"' in raw


def test_cleanup_always_runs_and_removes_the_config(job: dict[str, Any]) -> None:
    cleanup = job["steps"][-1]
    assert cleanup["if"] == "always()"
    assert "docker logout ghcr.io" in cleanup["run"]
    assert 'rm -rf "$DOCKER_CONFIG"' in cleanup["run"]


def test_no_persistent_docker_config_path_is_referenced(raw: str) -> None:
    for forbidden in ("~/.docker", "$HOME/.docker", "/root/.docker"):
        assert forbidden not in raw


def test_cleanup_never_reads_the_credential_directory(raw: str) -> None:
    for forbidden in ("cat $DOCKER_CONFIG", 'cat "$DOCKER_CONFIG', "config.json"):
        assert forbidden not in raw


# ── Finding 3: evidence exists before any mutating operation ──────────────────


def test_evidence_is_initialized_before_login_build_or_push(job: dict[str, Any]) -> None:
    names = [str(step.get("name", "")) for step in job["steps"]]
    init = next(i for i, n in enumerate(names) if "Initialize publication evidence" in n)
    for later in ("Authenticate to the registry", "Build the campaign image", "Push the two authorized tags"):
        assert init < names.index(later), f"evidence must be initialized before {later}"


def test_initial_status_is_not_started(raw: str) -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert '"status": "not_started"' in helper
    assert '"promotion_allowed": False' in helper


def test_failure_paths_record_their_stage(raw: str) -> None:
    for status in ("authentication_failed", "build_failed"):
        assert f"--status {status}" in raw


# ── Finding 4: partial publication is fail-closed and observable ──────────────


def test_each_push_exit_is_captured_separately(raw: str) -> None:
    assert "primary_exit=$?" in raw
    assert "sha_exit=$?" in raw
    assert "primary_push_exit=" in raw and "sha_push_exit=" in raw


def test_push_step_does_not_abort_before_remote_inspection(job: dict[str, Any]) -> None:
    push = next(s for s in job["steps"] if str(s.get("name", "")).startswith("Push the two"))
    assert "set -e" not in push["run"], "set -e would abort before remote state is recorded"
    assert push["run"].rstrip().endswith("exit 0")


def test_finalize_runs_even_when_a_push_failed(job: dict[str, Any]) -> None:
    finalize = next(s for s in job["steps"] if "finalize evidence" in str(s.get("name", "")))
    assert finalize["if"] == "always()"


@pytest.mark.parametrize(
    "status",
    [
        "not_started", "authentication_failed", "build_failed", "push_failed",
        "partial_publication", "digest_divergence", "remote_inspection_failed",
        "validation_failed", "pass",
    ],
)
def test_status_vocabulary_is_complete(status: str) -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert f'"{status}"' in helper


def test_partial_publication_is_not_auto_deleted(raw: str) -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    for forbidden in ("docker rmi", "docker manifest rm", "delete", "docker tag "):
        assert forbidden not in helper, f"partial publication must not be auto-repaired: {forbidden}"


def test_job_fails_unless_status_is_pass() -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert 'if evidence["status"] != "pass":' in helper
    assert "return 1" in helper


@pytest.mark.parametrize(
    "field",
    [
        "primary_push_exit", "sha_tag_push_exit", "primary_tag_present", "sha_tag_present",
        "primary_digest", "sha_tag_digest", "tags_resolve_to_same_digest", "errors", "status",
    ],
)
def test_required_partial_publication_fields_exist(field: str) -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert field in helper


# ── Finding 5: remote digest-addressed validation ─────────────────────────────


def test_digest_format_is_validated() -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert r"^sha256:[0-9a-f]{64}$" in helper


def test_image_is_pulled_by_digest_not_tag() -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert 'addressed = f"{repo}@{digest}"' in helper
    assert '"docker", "pull", addressed' in helper


def test_remote_platform_is_asserted_linux_amd64() -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert 'image.get("Os") != "linux"' in helper
    assert 'image.get("Architecture") != "amd64"' in helper


def test_platform_digest_fallback_is_guarded() -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert "Single-platform manifest" in helper, "the fallback must be explicitly justified"
    assert "missing or malformed linux/amd64 platform digest" in helper


def test_labels_are_read_from_the_digest_addressed_image() -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert '"docker", "image", "inspect", addressed' in helper
    assert "remote_oci_labels" in helper
    assert "REQUIRED_LABELS" in helper


def test_environment_verifier_runs_inside_the_digest_image() -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert "verify_gpu_runtime_environment.py" in helper
    assert '"--expected-python", "3.11.14"' in helper
    assert '"--expected-local-project-root", "/app"' in helper


def test_local_identity_is_supplemental_only() -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert "local_image_id" in helper and "local_image_size_bytes" in helper
    assert "manifest_digest" in helper


# ── Finding 6: reopenable evidence ────────────────────────────────────────────


def test_both_evidence_files_are_uploaded(job: dict[str, Any]) -> None:
    upload = next(
        s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact@")
    )
    path = str(upload["with"]["path"])
    assert "rrv1-image-publication.json" in path
    assert "build.log" in path
    assert upload["if"] == "always()"


def test_upload_does_not_mask_an_earlier_failure(job: dict[str, Any]) -> None:
    upload = next(
        s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact@")
    )
    assert upload["with"]["if-no-files-found"] == "warn"


def test_no_layer_or_credential_artifact_is_uploaded(raw: str) -> None:
    for forbidden in ("docker save", "config.json", "/var/lib/docker"):
        assert forbidden not in raw


# ── Finding 7: exact publication surface ──────────────────────────────────────


def test_exactly_two_push_targets(raw: str) -> None:
    pushes = re.findall(r'docker push "([^"]+)"', raw)
    assert pushes == [
        "${REGISTRY_REPO}:${TAG_PRIMARY}",
        "${REGISTRY_REPO}:${TAG_SHA}",
    ], f"unexpected push targets: {pushes}"


def test_no_hidden_buildx_push_path(raw: str) -> None:
    assert "--push" not in raw, "buildx --push would bypass the recorded push surface"
    assert "docker tag " not in raw, "retagging would widen the publication surface"


def test_publication_identity_note_is_documented() -> None:
    note = REPO_ROOT / "docs" / "rrv1_image_publication.md"
    assert note.is_file(), "the publisher/source identity distinction must be documented"
    text = note.read_text(encoding="utf-8")
    assert IMAGE_SOURCE_COMMIT in text
    assert IMAGE_SOURCE_TREE in text
