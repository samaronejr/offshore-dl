"""Execute the publisher's shell bodies under GitHub's real Bash wrapper.

GitHub runs a step declared as ``shell: bash`` with::

    bash --noprofile --norc -eo pipefail {0}

so ``errexit`` is supplied by the runner. A step body that merely omits the
literal text ``set -e`` is still running under it. Asserting on the absence of
that text therefore proves nothing, which is why these tests extract the real
step bodies from the workflow and run them under the same wrapper.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "publish-rrv1-image.yml"

# The exact wrapper GitHub uses for `shell: bash`.
GITHUB_BASH: tuple[str, ...] = ("bash", "--noprofile", "--norc", "-eo", "pipefail")

REGISTRY_REPO = "ghcr.io/samaronejr/offshore-dl"
TAG_PRIMARY = "rrv1-e1abd6d1"
TAG_SHA = "sha-e1abd6d1ad5c"


def _steps() -> list[dict[str, Any]]:
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return document["jobs"]["publish"]["steps"]


def _step_body(*, step_id: str | None = None, name_prefix: str | None = None) -> str:
    """Return the verbatim ``run:`` body of a step, as the runner would see it."""

    for step in _steps():
        if step_id is not None and step.get("id") == step_id:
            return step["run"]
        if name_prefix is not None and str(step.get("name", "")).startswith(name_prefix):
            return step["run"]
    raise AssertionError(f"step not found: id={step_id} name={name_prefix}")


def _substitute_expressions(body: str, values: dict[str, str]) -> str:
    """Resolve ``${{ ... }}`` the way the runner does before invoking bash."""

    def replace(match: re.Match[str]) -> str:
        return values[match.group(1).strip()]

    return re.sub(r"\$\{\{([^}]+)\}\}", replace, body)


def _run(body: str, env: dict[str, str], tmp_path: Path) -> subprocess.CompletedProcess[str]:
    script = tmp_path / "step.sh"
    script.write_text(body, encoding="utf-8")
    return subprocess.run(
        [*GITHUB_BASH, str(script)],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _install_fake(tmp_path: Path, name: str, script: str) -> Path:
    binary = tmp_path / "bin"
    binary.mkdir(exist_ok=True)
    executable = binary / name
    executable.write_text(script, encoding="utf-8")
    executable.chmod(executable.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return binary


FAKE_DOCKER = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$DOCKER_LOG"
for bad in ${FAIL_TAGS:-}; do
  case "$*" in *"$bad"*) exit 1 ;; esac
done
exit 0
"""


def _run_push(tmp_path: Path, fail_tags: str) -> tuple[subprocess.CompletedProcess[str], dict[str, str], list[str]]:
    output = tmp_path / "github_output"
    output.write_text("", encoding="utf-8")
    log = tmp_path / "docker.log"
    log.write_text("", encoding="utf-8")
    binary = _install_fake(tmp_path, "docker", FAKE_DOCKER)

    result = _run(
        _step_body(step_id="push"),
        {
            "PATH": f"{binary}{os.pathsep}{os.environ['PATH']}",
            "REGISTRY_REPO": REGISTRY_REPO,
            "TAG_PRIMARY": TAG_PRIMARY,
            "TAG_SHA": TAG_SHA,
            "GITHUB_OUTPUT": str(output),
            "DOCKER_LOG": str(log),
            "FAIL_TAGS": fail_tags,
        },
        tmp_path,
    )
    parsed = dict(
        line.split("=", 1)
        for line in output.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    invocations = [line for line in log.read_text(encoding="utf-8").splitlines() if line]
    return result, parsed, invocations


# --------------------------------------------------------------------------
# The premise: prove the wrapper really does impose errexit.
# --------------------------------------------------------------------------


def test_the_runner_wrapper_imposes_errexit(tmp_path: Path) -> None:
    """Without `set +e`, a failing command aborts before the next statement."""

    body = 'set -uo pipefail\nfalse\necho "reached" > "$MARKER"\nexit 0\n'
    marker = tmp_path / "marker"
    result = _run(body, {"MARKER": str(marker)}, tmp_path)
    assert result.returncode != 0, "the wrapper must supply errexit"
    assert not marker.exists(), "statements after a failure must not run"


def test_set_plus_e_is_what_restores_capture(tmp_path: Path) -> None:
    body = 'set -uo pipefail\nset +e\nfalse\necho "reached" > "$MARKER"\nset -e\nexit 0\n'
    marker = tmp_path / "marker"
    result = _run(body, {"MARKER": str(marker)}, tmp_path)
    assert result.returncode == 0
    assert marker.read_text(encoding="utf-8").strip() == "reached"


# --------------------------------------------------------------------------
# Finding 1 - the push step must capture both exits under errexit.
# --------------------------------------------------------------------------


def test_push_step_disables_errexit_around_the_pushes() -> None:
    body = _step_body(step_id="push")
    assert "set +e" in body, "both pushes must run even when the first fails"
    assert "set -e" in body.split("sha_exit=$?", 1)[1], "errexit must be restored"


def test_first_push_failure_still_runs_second_and_records_both(tmp_path: Path) -> None:
    result, parsed, invocations = _run_push(tmp_path, TAG_PRIMARY)
    assert len(invocations) == 2, f"second push must still run, saw {invocations}"
    assert parsed == {"primary_push_exit": "1", "sha_push_exit": "0"}
    assert result.returncode == 0, "the push step reports through evidence, not exit code"


def test_second_push_failure_records_both(tmp_path: Path) -> None:
    result, parsed, invocations = _run_push(tmp_path, TAG_SHA)
    assert len(invocations) == 2
    assert parsed == {"primary_push_exit": "0", "sha_push_exit": "1"}
    assert result.returncode == 0


def test_both_pushes_failing_execute_both_and_record_nonzero(tmp_path: Path) -> None:
    result, parsed, invocations = _run_push(tmp_path, f"{TAG_PRIMARY} {TAG_SHA}")
    assert len(invocations) == 2, "both commands must execute"
    assert parsed == {"primary_push_exit": "1", "sha_push_exit": "1"}
    assert all(value != "0" for value in parsed.values())
    assert result.returncode == 0


def test_successful_pushes_record_zero(tmp_path: Path) -> None:
    result, parsed, invocations = _run_push(tmp_path, "")
    assert len(invocations) == 2
    assert parsed == {"primary_push_exit": "0", "sha_push_exit": "0"}
    assert result.returncode == 0


def test_push_step_pushes_exactly_the_two_authorized_tags(tmp_path: Path) -> None:
    _, _, invocations = _run_push(tmp_path, "")
    assert invocations == [
        f"push {REGISTRY_REPO}:{TAG_PRIMARY}",
        f"push {REGISTRY_REPO}:{TAG_SHA}",
    ]
    assert not any("latest" in line for line in invocations)


# --------------------------------------------------------------------------
# Finding 2 - the finalizer must survive a nonzero helper and still exit with it.
# --------------------------------------------------------------------------

FAKE_PYTHON = """#!/usr/bin/env bash
for arg in "$@"; do
  case "$arg" in
    *record_image_publication.py)
      printf 'helper\\n' >> "$PYTHON_LOG"
      exit "${HELPER_EXIT:-0}"
      ;;
  esac
done
# The heredoc summary invocation.
cat > /dev/null
printf 'summary\\n' >> "$PYTHON_LOG"
exit "${SUMMARY_EXIT:-0}"
"""

FINALIZE_EXPRESSIONS = {
    "steps.source.outcome": "success",
    "steps.login.outcome": "success",
    "steps.build.outcome": "success",
    "steps.push.outcome": "success",
    "steps.push.outputs.primary_push_exit": "0",
    "steps.push.outputs.sha_push_exit": "0",
}


def _run_finalize(tmp_path: Path, helper_exit: str, summary_exit: str = "0") -> tuple[
    subprocess.CompletedProcess[str], list[str]
]:
    log = tmp_path / "python.log"
    log.write_text("", encoding="utf-8")
    binary = _install_fake(tmp_path, "python3", FAKE_PYTHON)
    body = _substitute_expressions(
        _step_body(name_prefix="Validate remote publication"), FINALIZE_EXPRESSIONS
    )
    result = _run(
        body,
        {
            "PATH": f"{binary}{os.pathsep}{os.environ['PATH']}",
            "PUBLISHER_ROOT": str(tmp_path / "publisher"),
            "SOURCE_ROOT": str(tmp_path / "source"),
            "EVIDENCE_JSON": str(tmp_path / "evidence.json"),
            "BUILD_LOG": str(tmp_path / "build.log"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
            "PYTHON_LOG": str(log),
            "HELPER_EXIT": helper_exit,
            "SUMMARY_EXIT": summary_exit,
        },
        tmp_path,
    )
    return result, [line for line in log.read_text(encoding="utf-8").splitlines() if line]


def test_finalizer_disables_errexit_around_the_helper() -> None:
    body = _step_body(name_prefix="Validate remote publication")
    assert "set +e" in body
    assert "set -e" in body.split("status=$?", 1)[1], "errexit must be restored"
    assert 'exit "$status"' in body


def test_nonzero_helper_still_writes_summary_and_propagates_status(tmp_path: Path) -> None:
    result, calls = _run_finalize(tmp_path, helper_exit="1")
    assert calls == ["helper", "summary"], "the summary must still run"
    assert result.returncode == 1, "the helper's real exit code must survive"


def test_passing_helper_exits_zero(tmp_path: Path) -> None:
    result, calls = _run_finalize(tmp_path, helper_exit="0")
    assert calls == ["helper", "summary"]
    assert result.returncode == 0


@pytest.mark.parametrize("helper_exit", ["1", "2", "7"])
def test_every_nonzero_helper_status_is_propagated(tmp_path: Path, helper_exit: str) -> None:
    result, _ = _run_finalize(tmp_path, helper_exit=helper_exit)
    assert result.returncode == int(helper_exit)


def test_summary_failure_cannot_mask_the_verdict(tmp_path: Path) -> None:
    """A broken summary is diagnostic noise and must not overwrite the status."""

    result, calls = _run_finalize(tmp_path, helper_exit="1", summary_exit="3")
    assert calls == ["helper", "summary"]
    assert result.returncode == 1, "the verdict, not the summary, decides the step"


def test_summary_failure_does_not_invent_a_failure(tmp_path: Path) -> None:
    result, _ = _run_finalize(tmp_path, helper_exit="0", summary_exit="3")
    assert result.returncode == 0


# --------------------------------------------------------------------------
# The wrapper contract itself.
# --------------------------------------------------------------------------


def _statements(body: str) -> list[str]:
    """Return executable lines, so prose in comments cannot satisfy an assertion."""

    lines = []
    for raw in body.splitlines():
        stripped = raw.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(stripped)
    return lines


def test_every_bash_step_keeps_pipefail_and_nounset() -> None:
    for step in _steps():
        if step.get("shell") != "bash":
            continue
        options = [line for line in _statements(step["run"]) if line.startswith("set -")]
        assert options, f"step {step.get('name')} sets no shell options"
        first = options[0]
        assert "pipefail" in first, f"step {step.get('name')} must keep pipefail"
        assert "u" in first.split()[1].lstrip("-"), f"step {step.get('name')} must keep nounset"


def test_no_step_leaves_errexit_disabled_at_its_end() -> None:
    for step in _steps():
        if step.get("shell") != "bash":
            continue
        statements = _statements(step["run"])
        if "set +e" not in statements:
            continue
        assert "set -e" in statements, (
            f"step {step.get('name')} disables errexit without restoring it"
        )
        assert statements.index("set -e") > statements.index("set +e"), (
            f"step {step.get('name')} restores errexit before disabling it"
        )


def test_comment_prose_cannot_satisfy_the_errexit_assertions() -> None:
    """The push step mentions `set -e` in prose; only statements may count."""

    body = _step_body(step_id="push")
    comments = [line.strip() for line in body.splitlines() if line.strip().startswith("#")]
    assert any("set -e" in line for line in comments), "expected the prose to mention it"
    assert "set -e" in _statements(body), "and a real statement must also exist"
