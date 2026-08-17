"""Reject the `runner` context where GitHub does not provide it.

The `runner` context is unavailable in workflow-level `env` and in
`jobs.<id>.env`. Using it there does not degrade gracefully: GitHub rejects the
entire workflow file and creates a run record with zero jobs, so the workflow
can never be dispatched. `.github/workflows/hosted-cpu-baseline.yml` already
records this exact failure, and the publisher reintroduced it.

The context is legal at step scope, so this guard must reject the two illegal
positions without touching step-level `env`, `with`, or `run`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
PUBLISHER = WORKFLOW_DIR / "publish-rrv1-image.yml"

RUNNER_EXPRESSION = re.compile(r"\$\{\{\s*runner\.")

TEMP = "${{ runner.temp }}"
DOCKER_CONFIG = f"{TEMP}/docker-config"
EVIDENCE_JSON = f"{TEMP}/rrv1-image-publication.json"
BUILD_LOG = f"{TEMP}/build.log"


def workflow_files() -> list[Path]:
    return sorted({*WORKFLOW_DIR.glob("*.yml"), *WORKFLOW_DIR.glob("*.yaml")})


def illegal_runner_references(document: Any) -> list[str]:
    """Return every `runner.*` expression found in an illegal env position."""

    offenders: list[str] = []
    if not isinstance(document, dict):
        return offenders

    for key, value in (document.get("env") or {}).items():
        if RUNNER_EXPRESSION.search(str(value)):
            offenders.append(f"env.{key}")

    for job_name, job in (document.get("jobs") or {}).items():
        if not isinstance(job, dict):
            continue
        for key, value in (job.get("env") or {}).items():
            if RUNNER_EXPRESSION.search(str(value)):
                offenders.append(f"jobs.{job_name}.env.{key}")

    return offenders


def parse(text: str) -> Any:
    return yaml.safe_load(text)


# --------------------------------------------------------------------------
# The guard itself, proven against synthetic workflows.
# --------------------------------------------------------------------------

WORKFLOW_LEVEL = """
name: bad
on:
  workflow_dispatch:
env:
  DOCKER_CONFIG: ${{ runner.temp }}/docker-config
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: 'true'
"""

JOB_LEVEL = """
name: bad
on:
  workflow_dispatch:
jobs:
  build:
    runs-on: ubuntu-24.04
    env:
      DOCKER_CONFIG: ${{ runner.temp }}/docker-config
    steps:
      - run: 'true'
"""

STEP_LEVEL = """
name: good
on:
  workflow_dispatch:
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - shell: bash
        env:
          DOCKER_CONFIG: ${{ runner.temp }}/docker-config
        run: 'true'
      - uses: actions/upload-artifact@v4
        with:
          path: ${{ runner.temp }}/build.log
"""

WORKSPACE_JOB_LEVEL = """
name: good
on:
  workflow_dispatch:
jobs:
  build:
    runs-on: ubuntu-24.04
    env:
      EVIDENCE_DIR: ${{ github.workspace }}/evidence
    steps:
      - run: 'true'
"""


def test_workflow_level_runner_env_is_rejected() -> None:
    assert illegal_runner_references(parse(WORKFLOW_LEVEL)) == ["env.DOCKER_CONFIG"]


def test_job_level_runner_env_is_rejected() -> None:
    assert illegal_runner_references(parse(JOB_LEVEL)) == ["jobs.build.env.DOCKER_CONFIG"]


def test_step_level_runner_env_and_with_are_accepted() -> None:
    assert illegal_runner_references(parse(STEP_LEVEL)) == []


def test_github_workspace_at_job_level_is_accepted() -> None:
    """Only the runner context is illegal there; github is legal."""

    assert illegal_runner_references(parse(WORKSPACE_JOB_LEVEL)) == []


# --------------------------------------------------------------------------
# The repository.
# --------------------------------------------------------------------------


def test_every_workflow_file_is_scanned() -> None:
    discovered = {p.name for p in workflow_files()}
    expected = {p.name for p in WORKFLOW_DIR.iterdir() if p.suffix in {".yml", ".yaml"}}
    assert discovered == expected
    assert discovered, "expected at least one workflow"


@pytest.mark.parametrize("path", workflow_files(), ids=lambda p: p.name)
def test_no_workflow_uses_runner_context_in_env(path: Path) -> None:
    offenders = illegal_runner_references(parse(path.read_text(encoding="utf-8")))
    assert offenders == [], (
        f"{path.name} uses the runner context where GitHub does not provide it: {offenders}. "
        "GitHub rejects the entire file and creates zero jobs."
    )


def test_hosted_cpu_baseline_remains_accepted() -> None:
    path = WORKFLOW_DIR / "hosted-cpu-baseline.yml"
    document = parse(path.read_text(encoding="utf-8"))
    assert illegal_runner_references(document) == []
    job = document["jobs"]["measure-hosted-cpu"]
    assert job["env"]["EVIDENCE_DIR"] == "${{ github.workspace }}/hosted-cpu-evidence"


# --------------------------------------------------------------------------
# The publisher's step-level allocation.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def publisher() -> dict[str, Any]:
    return parse(PUBLISHER.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def steps(publisher: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(s.get("name", "")): s for s in publisher["jobs"]["publish"]["steps"]}


def step_env(steps: dict[str, dict[str, Any]], prefix: str) -> dict[str, str]:
    name = next(n for n in steps if n.startswith(prefix))
    return steps[name].get("env") or {}


def test_publisher_has_no_job_level_env(publisher: dict[str, Any]) -> None:
    assert "env" not in publisher["jobs"]["publish"], "the illegal block must be gone"


def test_publisher_workflow_level_identities_are_unchanged(publisher: dict[str, Any]) -> None:
    env = publisher["env"]
    assert env["IMAGE_SOURCE_COMMIT"] == "e1abd6d1ad5c4b99e80775637ba372ab0e911f70"
    assert env["IMAGE_SOURCE_TREE"] == "9c6ab030b1a6010def471701e387fbad6b1f2bef"
    assert env["PUBLISHER_ROOT"] == "${{ github.workspace }}/publisher"
    assert env["SOURCE_ROOT"] == "${{ github.workspace }}/source"
    assert env["REGISTRY_REPO"] == "ghcr.io/samaronejr/offshore-dl"
    assert env["TAG_PRIMARY"] == "rrv1-e1abd6d1"
    assert env["TAG_SHA"] == "sha-e1abd6d1ad5c"
    assert not any(RUNNER_EXPRESSION.search(str(v)) for v in env.values())


def test_initialize_step_declares_all_three_paths(steps: dict[str, dict[str, Any]]) -> None:
    env = step_env(steps, "Initialize publication evidence")
    assert env["DOCKER_CONFIG"] == DOCKER_CONFIG
    assert env["EVIDENCE_JSON"] == EVIDENCE_JSON
    assert env["BUILD_LOG"] == BUILD_LOG


def test_login_step_has_the_isolated_docker_config(steps: dict[str, dict[str, Any]]) -> None:
    env = step_env(steps, "Authenticate to the registry")
    assert env["DOCKER_CONFIG"] == DOCKER_CONFIG
    assert env["REGISTRY_PASSWORD"] == "${{ secrets.GITHUB_TOKEN }}"


def test_build_step_has_docker_config_and_build_log(steps: dict[str, dict[str, Any]]) -> None:
    env = step_env(steps, "Build the campaign image")
    assert env["DOCKER_CONFIG"] == DOCKER_CONFIG
    assert env["BUILD_LOG"] == BUILD_LOG


def test_push_step_has_docker_config(steps: dict[str, dict[str, Any]]) -> None:
    assert step_env(steps, "Push the two")["DOCKER_CONFIG"] == DOCKER_CONFIG


def test_finalize_step_has_all_three_paths(steps: dict[str, dict[str, Any]]) -> None:
    env = step_env(steps, "Validate remote publication")
    assert env["DOCKER_CONFIG"] == DOCKER_CONFIG
    assert env["EVIDENCE_JSON"] == EVIDENCE_JSON
    assert env["BUILD_LOG"] == BUILD_LOG


def test_cleanup_has_docker_config_and_removes_it(steps: dict[str, dict[str, Any]]) -> None:
    name = next(n for n in steps if n.startswith("Log out and destroy"))
    step = steps[name]
    assert (step.get("env") or {})["DOCKER_CONFIG"] == DOCKER_CONFIG
    assert "docker logout ghcr.io || true" in step["run"]
    assert 'rm -rf -- "$DOCKER_CONFIG"' in step["run"]


def test_cleanup_does_not_read_or_display_the_configuration(
    steps: dict[str, dict[str, Any]],
) -> None:
    name = next(n for n in steps if n.startswith("Log out and destroy"))
    body = steps[name]["run"]
    for forbidden in ("cat ", "ls ", "find ", "base64", "printf '%s' \"$DOCKER_CONFIG\""):
        assert forbidden not in body, f"cleanup must not inspect the config: {forbidden}"


def test_upload_artifact_references_the_runner_temp_paths(
    steps: dict[str, dict[str, Any]],
) -> None:
    name = next(n for n in steps if n.startswith("Upload the publication evidence"))
    paths = [line.strip() for line in str(steps[name]["with"]["path"]).splitlines() if line.strip()]
    assert paths == [EVIDENCE_JSON, BUILD_LOG]


def test_every_step_needing_a_path_declares_it(steps: dict[str, dict[str, Any]]) -> None:
    """No step may rely on an inherited value that no longer exists."""

    for name, step in steps.items():
        env = step.get("env") or {}
        body = str(step.get("run", ""))
        for variable in ("DOCKER_CONFIG", "EVIDENCE_JSON", "BUILD_LOG"):
            if f"${variable}" in body or f'"${variable}"' in body:
                assert variable in env, f"step {name!r} uses {variable} without declaring it"


def test_paths_are_not_supplied_through_github_env(steps: dict[str, dict[str, Any]]) -> None:
    """GITHUB_ENV would not reach the always-run finalizer after an early failure.

    Only executable lines are examined, so prose in a comment cannot fail this.
    """

    for name, step in steps.items():
        statements = [
            line.strip()
            for line in str(step.get("run", "")).splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for line in statements:
            if "GITHUB_ENV" not in line:
                continue
            for variable in ("DOCKER_CONFIG", "EVIDENCE_JSON", "BUILD_LOG"):
                assert variable not in line, (
                    f"step {name!r} publishes {variable} through GITHUB_ENV; "
                    "the always-run finalizer and cleanup would not receive it"
                )


def test_always_run_steps_declare_their_own_paths(steps: dict[str, dict[str, Any]]) -> None:
    """The finalizer and cleanup run after failures, so nothing may be inherited."""

    for prefix in ("Validate remote publication", "Log out and destroy"):
        name = next(n for n in steps if n.startswith(prefix))
        assert steps[name]["if"] == "always()"
        assert (steps[name].get("env") or {}).get("DOCKER_CONFIG") == DOCKER_CONFIG


def test_no_persistent_docker_configuration_path_is_introduced() -> None:
    raw = PUBLISHER.read_text(encoding="utf-8")
    for forbidden in ("~/.docker", "$HOME/.docker", "/root/.docker"):
        assert forbidden not in raw, f"credentials must stay isolated: {forbidden}"


def test_docker_config_is_never_inside_a_checkout() -> None:
    raw = PUBLISHER.read_text(encoding="utf-8")
    assert "${{ github.workspace }}/docker-config" not in raw
    assert "$PUBLISHER_ROOT/docker-config" not in raw
    assert "$SOURCE_ROOT/docker-config" not in raw
