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


def _checkouts(job: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/checkout@")]


def test_there_are_exactly_two_checkouts_with_distinct_paths(job: dict[str, Any]) -> None:
    checkouts = _checkouts(job)
    assert len(checkouts) == 2, "publisher mechanism and image source must be separate checkouts"
    paths = [c["with"]["path"] for c in checkouts]
    assert paths == ["publisher", "source"]
    assert len(set(paths)) == 2


def test_publisher_checkout_uses_the_workflow_commit(job: dict[str, Any]) -> None:
    publisher = next(c for c in _checkouts(job) if c["with"]["path"] == "publisher")
    assert publisher["with"]["ref"] == "${{ github.sha }}"
    assert publisher["with"]["persist-credentials"] is False


def test_source_checkout_pins_the_exact_campaign_source(job: dict[str, Any]) -> None:
    source = next(c for c in _checkouts(job) if c["with"]["path"] == "source")
    assert source["with"]["ref"] == IMAGE_SOURCE_COMMIT
    assert source["with"]["persist-credentials"] is False


def test_helper_is_invoked_from_the_publisher_checkout(raw: str) -> None:
    assert '"$PUBLISHER_ROOT/scripts/ci/record_image_publication.py"' in raw
    assert '"$SOURCE_ROOT/scripts/ci/record_image_publication.py"' not in raw


def test_helper_is_not_assumed_to_exist_at_the_image_source() -> None:
    """The helper is introduced by the publisher PR and is absent at e1abd6d1."""

    import subprocess

    probe = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "-e",
         f"{IMAGE_SOURCE_COMMIT}:scripts/ci/record_image_publication.py"],
        check=False, capture_output=True,
    )
    assert probe.returncode != 0, "helper must not be expected inside the published tree"


def test_build_context_and_dockerfile_come_from_the_source_checkout(raw: str) -> None:
    assert '-f "$SOURCE_ROOT/docker/Dockerfile"' in raw
    assert '"$SOURCE_ROOT" 2>&1' in raw
    assert "-f docker/Dockerfile ." not in raw


def test_helper_receives_the_source_repository_root(raw: str) -> None:
    assert '--repository-root "$SOURCE_ROOT"' in raw


def test_explicit_roots_are_declared(document: dict[str, Any]) -> None:
    assert document["env"]["PUBLISHER_ROOT"] == "${{ github.workspace }}/publisher"
    assert document["env"]["SOURCE_ROOT"] == "${{ github.workspace }}/source"


def test_both_identities_are_verified_at_runtime(raw: str) -> None:
    assert 'git -C "$PUBLISHER_ROOT" rev-parse HEAD' in raw
    assert 'git -C "$SOURCE_ROOT" rev-parse HEAD' in raw
    assert 'git -C "$SOURCE_ROOT" rev-parse HEAD^{tree}' in raw
    assert 'git -C "$PUBLISHER_ROOT" status --porcelain' in raw
    assert 'git -C "$SOURCE_ROOT" status --porcelain' in raw
    assert IMAGE_SOURCE_COMMIT in raw
    assert IMAGE_SOURCE_TREE in raw
    assert 'publisher_head" != "$GITHUB_SHA' in raw


def test_image_source_never_uses_github_sha_or_ref(job: dict[str, Any]) -> None:
    """github.sha identifies the publisher only; the image source is fixed."""

    source = next(c for c in _checkouts(job) if c["with"]["path"] == "source")
    assert source["with"]["ref"] == IMAGE_SOURCE_COMMIT
    assert "github.sha" not in str(source["with"]["ref"])
    assert "github.ref" not in str(source["with"]["ref"])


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


def _all_workflow_files() -> list[Path]:
    root = REPO_ROOT / ".github" / "workflows"
    return sorted({*root.glob("*.yml"), *root.glob("*.yaml")})


def test_no_other_workflow_requests_the_dedicated_runner_by_text() -> None:
    """Labels are routing, not authorization: only this workflow may request them."""

    workflows = _all_workflow_files()
    assert workflows, "expected workflow files"
    offenders = [
        path.name
        for path in workflows
        if path.name != WORKFLOW.name
        and ("self-hosted" in path.read_text(encoding="utf-8")
             or "rrv1-gpu" in path.read_text(encoding="utf-8"))
    ]
    assert offenders == [], f"these workflows also request the dedicated runner: {offenders}"


def test_no_other_workflow_requests_the_dedicated_runner_structurally() -> None:
    """Parse jobs.*.runs-on rather than relying on raw text alone."""

    offenders: list[str] = []
    for path in _all_workflow_files():
        if path.name == WORKFLOW.name:
            continue
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            continue
        for job_name, job in (document.get("jobs") or {}).items():
            if not isinstance(job, dict):
                continue
            runs_on = job.get("runs-on")
            labels = runs_on if isinstance(runs_on, list) else [runs_on]
            flat: list[str] = []
            for label in labels:
                if isinstance(label, dict):
                    value = label.get("labels")
                    flat.extend(value if isinstance(value, list) else [value])
                else:
                    flat.append(label)
            if any(str(label) in {"self-hosted", "rrv1-gpu"} for label in flat if label):
                offenders.append(f"{path.name}:{job_name}")
    assert offenders == [], f"these jobs request the dedicated runner: {offenders}"


def test_both_workflow_extensions_are_scanned() -> None:
    root = REPO_ROOT / ".github" / "workflows"
    discovered = {p.name for p in _all_workflow_files()}
    assert discovered == {p.name for p in root.iterdir() if p.suffix in {".yml", ".yaml"}}


def test_documentation_does_not_claim_dispatch_protects_the_runner() -> None:
    note = (REPO_ROOT / "docs" / "rrv1_image_publication.md").read_text(encoding="utf-8")
    assert "does not protect the runner" in note
    assert "--ephemeral" in note
    assert "only after this pull request has merged" in note
    assert "Runner labels are *routing*, not authorization" in note


# ── Finding 2: Docker credential isolation ────────────────────────────────────


def test_docker_config_is_isolated_under_runner_temp(job: dict[str, Any]) -> None:
    """Declared per step, because the runner context is illegal in jobs.<id>.env.

    Scope enforcement lives in tests/test_workflow_context_scope.py.
    """

    assert "env" not in job, "a job-level env using runner.* makes GitHub reject the file"
    declaring = [
        step
        for step in job["steps"]
        if (step.get("env") or {}).get("DOCKER_CONFIG") == "${{ runner.temp }}/docker-config"
    ]
    assert len(declaring) == 6, "every docker-touching step must declare the isolated config"
    for step in job["steps"]:
        env = step.get("env") or {}
        if "DOCKER_CONFIG" in env:
            assert env["DOCKER_CONFIG"] == "${{ runner.temp }}/docker-config"


def test_docker_config_directory_is_created_restrictively(raw: str) -> None:
    assert 'mkdir -p -m 0700 "$DOCKER_CONFIG"' in raw


def test_cleanup_always_runs_and_removes_the_config(job: dict[str, Any]) -> None:
    cleanup = job["steps"][-1]
    assert cleanup["if"] == "always()"
    assert "docker logout ghcr.io" in cleanup["run"]
    assert 'rm -rf -- "$DOCKER_CONFIG"' in cleanup["run"]
    assert (cleanup.get("env") or {})["DOCKER_CONFIG"] == "${{ runner.temp }}/docker-config"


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
    for later in ("Authenticate to the registry", "Build the campaign image", "Push the two"):
        index = next(i for i, n in enumerate(names) if n.startswith(later))
        assert init < index, f"evidence must be initialized before {later}"


def test_initial_status_is_not_started(raw: str) -> None:
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert '"status": "not_started"' in helper
    assert '"promotion_allowed": False' in helper


def test_failure_stage_is_derived_from_step_outcomes(raw: str) -> None:
    """Stage is inferred from real step outcomes rather than hand-marked."""

    assert '--login-outcome "${{ steps.login.outcome }}"' in raw
    assert '--build-outcome "${{ steps.build.outcome }}"' in raw
    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert "def root_cause_status" in helper
    for status in ("authentication_failed", "build_failed", "validation_failed"):
        assert status in helper


# ── Finding 4: partial publication is fail-closed and observable ──────────────


def test_each_push_exit_is_captured_separately(raw: str) -> None:
    assert "primary_exit=$?" in raw
    assert "sha_exit=$?" in raw
    assert "primary_push_exit=" in raw and "sha_push_exit=" in raw


def test_push_step_does_not_abort_before_remote_inspection(job: dict[str, Any]) -> None:
    """The runner supplies errexit, so the step must disable it explicitly.

    Asserting that `set -e` is absent from the body is meaningless: GitHub runs
    `shell: bash` as `bash --noprofile --norc -eo pipefail {0}`. Execution of
    this contract lives in tests/test_workflow_shell_semantics.py.
    """

    push = next(s for s in job["steps"] if str(s.get("name", "")).startswith("Push the two"))
    statements = [
        line.strip()
        for line in push["run"].splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert "set +e" in statements, "errexit must be disabled around the two pushes"
    assert "set -e" in statements, "and restored before the outputs are written"
    assert statements.index("set +e") < statements.index("primary_exit=$?")
    assert statements.index("sha_exit=$?") < statements.index("set -e")
    assert push["run"].rstrip().endswith("exit 0")


def test_finalize_receives_every_step_outcome(raw: str) -> None:
    for flag in ("--source-outcome", "--login-outcome", "--build-outcome", "--push-outcome"):
        assert flag in raw


def test_no_expression_default_converts_a_skipped_step_into_failure(raw: str) -> None:
    assert "|| 1 }}" not in raw, "a skipped step must stay null, not become exit code 1"


def test_later_steps_are_gated_on_earlier_outcomes(job: dict[str, Any]) -> None:
    by_id = {s.get("id"): s for s in job["steps"] if s.get("id")}
    assert by_id["login"]["if"] == "steps.source.outcome == 'success'"
    assert by_id["build"]["if"] == "steps.login.outcome == 'success'"
    assert by_id["push"]["if"] == "steps.build.outcome == 'success'"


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
    for forbidden in ("docker rmi", "docker manifest rm", '"rm",', "docker tag "):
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
    assert "single-platform manifest is not linux/amd64" in helper
    assert "missing or malformed linux/amd64 platform digest" in helper


def test_config_digest_has_no_image_id_fallback() -> None:
    """An index has no config descriptor; falling back to the image ID misreports it."""

    helper = (REPO_ROOT / "scripts" / "ci" / "record_image_publication.py").read_text(encoding="utf-8")
    assert 'get("digest") or image.get("Id")' not in helper
    assert 'or image.get("Id")' not in helper
    assert "def platform_config_digest" in helper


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
    """A buildx --push would publish outside the recorded two-push surface."""

    assert "buildx build" not in raw
    assert not re.search(r"--push(\s|$)", raw), "buildx --push bypasses the recorded push surface"
    assert "docker tag " not in raw, "retagging would widen the publication surface"


def test_publication_identity_note_is_documented() -> None:
    note = REPO_ROOT / "docs" / "rrv1_image_publication.md"
    assert note.is_file(), "the publisher/source identity distinction must be documented"
    text = note.read_text(encoding="utf-8")
    assert IMAGE_SOURCE_COMMIT in text
    assert IMAGE_SOURCE_TREE in text
