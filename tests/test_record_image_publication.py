"""Behavioral coverage for the publication-evidence helper.

These tests execute the helper against temporary evidence files with mocked
subprocess results. They assert the resulting status, errors, identity fields and
exit code, because the property that matters is what the artifact says after a
failure, not what the source text looks like.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import pytest

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
SCRIPT: Final = REPO_ROOT / "scripts" / "ci" / "record_image_publication.py"

DIGEST_A: Final = "sha256:" + "a" * 64
DIGEST_B: Final = "sha256:" + "b" * 64
CONFIG_DIGEST: Final = "sha256:" + "c" * 64
SOURCE_COMMIT: Final = "e1abd6d1ad5c4b99e80775637ba372ab0e911f70"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("record_image_publication_under_test", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


helper = _load()


@pytest.fixture(autouse=True)
def registry_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGISTRY_REPO", "ghcr.io/samaronejr/offshore-dl")
    monkeypatch.setenv("TAG_PRIMARY", "rrv1-e1abd6d1")
    monkeypatch.setenv("TAG_SHA", "sha-e1abd6d1ad5c")
    monkeypatch.setenv("GITHUB_SHA", "0" * 40)


def result(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["docker"], returncode, stdout, stderr)


def good_labels() -> dict[str, str]:
    return dict(helper.REQUIRED_LABELS)


def image_payload(
    os_name: str = "linux", arch: str = "amd64", labels: dict[str, str] | None = None,
    image_id: str = CONFIG_DIGEST,
) -> str:
    return json.dumps(
        [{"Os": os_name, "Architecture": arch, "Id": image_id,
          "Config": {"Labels": labels if labels is not None else good_labels()},
          "Size": 123}]
    )


def fake_docker(responses: dict[str, subprocess.CompletedProcess[str]]):
    """Route mocked docker calls by a distinguishing token in the argument list."""

    def _run(*args: str, timeout: int = 900) -> subprocess.CompletedProcess[str]:
        joined = " ".join(args)
        for token, response in responses.items():
            if token in joined:
                return response
        return result(0, "{}")

    return _run


def init(tmp_path: Path) -> Path:
    evidence = tmp_path / "evidence.json"
    assert helper.main(["--evidence", str(evidence), "--stage", "init"]) == 0
    return evidence


def read(evidence: Path) -> dict[str, Any]:
    return json.loads(evidence.read_text(encoding="utf-8"))


def finalize(
    evidence: Path,
    tmp_path: Path,
    *,
    source: str = "success",
    login: str = "success",
    build: str = "success",
    push: str = "success",
    primary_exit: str = "0",
    sha_exit: str = "0",
) -> int:
    return helper.main(
        [
            "--evidence", str(evidence), "--stage", "finalize",
            "--repository-root", str(tmp_path),
            "--source-outcome", source, "--login-outcome", login,
            "--build-outcome", build, "--push-outcome", push,
            "--primary-push-exit", primary_exit, "--sha-push-exit", sha_exit,
        ]
    )


# ── init and mark ─────────────────────────────────────────────────────────────


def test_init_writes_complete_not_started_evidence(tmp_path: Path) -> None:
    payload = read(init(tmp_path))

    assert payload["status"] == "not_started"
    assert payload["promotion_allowed"] is False
    assert payload["image_source_commit"] == SOURCE_COMMIT
    assert payload["image_source_tree"] == helper.IMAGE_SOURCE_TREE
    assert payload["workflow_commit"] == "0" * 40
    assert payload["errors"] == []
    for field in ("primary_push_exit", "manifest_digest", "remote_oci_labels"):
        assert payload[field] is None


def test_mark_preserves_prior_evidence(tmp_path: Path) -> None:
    evidence = init(tmp_path)
    code = helper.main(
        ["--evidence", str(evidence), "--stage", "mark",
         "--status", "build_failed", "--error", "docker build failed"]
    )
    payload = read(evidence)

    assert code == 0
    assert payload["status"] == "build_failed"
    assert payload["errors"] == ["docker build failed"]
    assert payload["image_source_commit"] == SOURCE_COMMIT


def test_mark_on_missing_evidence_fails_closed(tmp_path: Path) -> None:
    evidence = tmp_path / "absent.json"
    code = helper.main(["--evidence", str(evidence), "--stage", "mark", "--status", "pass"])
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "validation_failed"
    assert any("missing" in e for e in payload["errors"])


def test_malformed_evidence_fails_closed(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence.json"
    evidence.write_text("{not json", encoding="utf-8")
    code = helper.main(["--evidence", str(evidence), "--stage", "mark", "--status", "pass"])
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "validation_failed"
    assert any("not valid JSON" in e for e in payload["errors"])


def test_non_object_evidence_fails_closed(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence.json"
    evidence.write_text("[1, 2, 3]", encoding="utf-8")
    code = helper.main(["--evidence", str(evidence), "--stage", "mark", "--status", "pass"])

    assert code == 1
    assert read(evidence)["status"] == "validation_failed"


# ── failure precedence: root cause survives ───────────────────────────────────


def test_authentication_failure_survives_finalize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", fake_docker({}))
    code = finalize(
        evidence, tmp_path, login="failure", build="skipped", push="skipped",
        primary_exit="", sha_exit="",
    )
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "authentication_failed"
    assert payload["primary_push_exit"] is None
    assert payload["sha_tag_push_exit"] is None


def test_build_failure_survives_finalize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", fake_docker({}))
    code = finalize(
        evidence, tmp_path, build="failure", push="skipped", primary_exit="", sha_exit=""
    )
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "build_failed"


def test_source_identity_failure_survives_finalize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", fake_docker({}))
    code = finalize(
        evidence, tmp_path, source="failure", login="skipped", build="skipped",
        push="skipped", primary_exit="", sha_exit="",
    )

    assert code == 1
    assert read(evidence)["status"] == "validation_failed"


def test_skipped_push_is_never_recorded_as_push_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", fake_docker({}))
    finalize(evidence, tmp_path, login="failure", build="skipped", push="skipped",
             primary_exit="", sha_exit="")

    assert read(evidence)["status"] != "push_failed"


# ── push and remote-tag states ────────────────────────────────────────────────


def test_both_pushes_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", fake_docker({"imagetools": result(1, "", "denied")}))
    code = finalize(evidence, tmp_path, primary_exit="1", sha_exit="1")
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "push_failed"
    assert payload["primary_tag_present"] is False
    assert payload["sha_tag_present"] is False


def test_primary_only_publication_is_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _run(*args: str, timeout: int = 900):
        joined = " ".join(args)
        if "imagetools" in joined and "rrv1-e1abd6d1" in joined:
            return result(0, json.dumps({"digest": DIGEST_A}))
        if "imagetools" in joined:
            return result(1, "", "not found")
        return result(0, "{}")

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", _run)
    code = finalize(evidence, tmp_path, primary_exit="0", sha_exit="1")
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "partial_publication"
    assert payload["primary_tag_present"] is True
    assert payload["sha_tag_present"] is False


def test_sha_tag_only_publication_is_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _run(*args: str, timeout: int = 900):
        joined = " ".join(args)
        if "imagetools" in joined and "sha-e1abd6d1ad5c" in joined:
            return result(0, json.dumps({"digest": DIGEST_A}))
        if "imagetools" in joined:
            return result(1, "", "not found")
        return result(0, "{}")

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", _run)
    code = finalize(evidence, tmp_path, primary_exit="1", sha_exit="0")
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "partial_publication"
    assert payload["sha_tag_present"] is True


def test_both_tags_absent_after_clean_push_is_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", fake_docker({"imagetools": result(1, "", "not found")}))
    code = finalize(evidence, tmp_path)

    assert code == 1
    assert read(evidence)["status"] == "partial_publication"


def test_digest_divergence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _run(*args: str, timeout: int = 900):
        joined = " ".join(args)
        if "imagetools" in joined and "rrv1-e1abd6d1" in joined:
            return result(0, json.dumps({"digest": DIGEST_A}))
        if "imagetools" in joined:
            return result(0, json.dumps({"digest": DIGEST_B}))
        return result(0, "{}")

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", _run)
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "digest_divergence"
    assert payload["tags_resolve_to_same_digest"] is False


def test_malformed_digest_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(
        helper, "run", fake_docker({"imagetools": result(0, json.dumps({"digest": "sha256:zz"}))})
    )
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "partial_publication"
    assert any("malformed digest" in e for e in payload["errors"])


# ── remote validation ─────────────────────────────────────────────────────────


def remote_run(
    *,
    pull: subprocess.CompletedProcess[str] | None = None,
    manifest: dict[str, Any] | None = None,
    image: str | None = None,
    verifier: subprocess.CompletedProcess[str] | None = None,
    freeze: subprocess.CompletedProcess[str] | None = None,
):
    payload = manifest if manifest is not None else {"digest": DIGEST_A, "config": {"digest": CONFIG_DIGEST}}

    def _run(*args: str, timeout: int = 900):
        joined = " ".join(args)
        if "docker pull" in joined or ("pull" in args):
            return pull if pull is not None else result(0, "")
        if "imagetools" in joined:
            return result(0, json.dumps(payload))
        if "image inspect" in joined or ("inspect" in args and "image" in args):
            return result(0, image if image is not None else image_payload())
        if "verify_gpu_runtime_environment.py" in joined:
            return verifier if verifier is not None else result(0, "environment matches the committed GPU lock")
        if "freeze" in joined:
            return freeze if freeze is not None else result(0, "torch==2.5.1+cu124")
        return result(0, "{}")

    return _run


def test_successful_complete_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run())
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 0, payload["errors"]
    assert payload["status"] == "pass"
    assert payload["manifest_digest"] == DIGEST_A
    assert payload["linux_amd64_platform_digest"] == DIGEST_A
    assert payload["image_config_digest"] == CONFIG_DIGEST
    assert payload["tags_resolve_to_same_digest"] is True
    assert payload["remote_oci_labels"] == helper.REQUIRED_LABELS
    assert payload["remote_environment_verifier"]["exit_code"] == 0
    assert payload["normalized_pip_freeze_sha256"]


def test_digest_pull_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run(pull=result(1, "", "manifest unknown")))
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "remote_inspection_failed"
    assert any("digest pull failed" in e for e in payload["errors"])


def test_remote_inspection_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def _run(*args: str, timeout: int = 900):
        joined = " ".join(args)
        if "imagetools" in joined:
            calls["n"] += 1
            if calls["n"] <= 2:
                return result(0, json.dumps({"digest": DIGEST_A}))
            return result(1, "", "inspect exploded")
        if "pull" in args:
            return result(0, "")
        return result(0, "{}")

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", _run)
    code = finalize(evidence, tmp_path)

    assert code == 1
    assert read(evidence)["status"] == "remote_inspection_failed"


def test_non_linux_image_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run(image=image_payload(os_name="windows")))
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "validation_failed"
    assert any("not linux/amd64" in e for e in payload["errors"])


def test_non_amd64_image_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run(image=image_payload(arch="arm64")))
    code = finalize(evidence, tmp_path)

    assert code == 1
    assert read(evidence)["status"] == "validation_failed"


def test_manifest_list_without_amd64_entry_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = {
        "digest": DIGEST_A,
        "config": {"digest": CONFIG_DIGEST},
        "manifests": [{"digest": DIGEST_B, "platform": {"os": "linux", "architecture": "arm64"}}],
    }
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run(manifest=manifest))
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "validation_failed"
    assert any("no linux/amd64 entry" in e for e in payload["errors"])


def test_ambiguous_amd64_entries_are_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = {"digest": DIGEST_B, "platform": {"os": "linux", "architecture": "amd64"}}
    manifest = {"digest": DIGEST_A, "config": {"digest": CONFIG_DIGEST}, "manifests": [entry, dict(entry)]}
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run(manifest=manifest))
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert any("ambiguous linux/amd64" in e for e in payload["errors"])


def test_malformed_config_digest_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = {"digest": DIGEST_A, "config": {"digest": "sha256:short"}}
    image = json.dumps([{"Os": "linux", "Architecture": "amd64", "Id": "sha256:short",
                         "Config": {"Labels": good_labels()}, "Size": 1}])
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run(manifest=manifest, image=image))
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert any("config digest" in e for e in payload["errors"])


def test_label_mismatch_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    labels = good_labels()
    labels["org.opencontainers.image.revision"] = "0" * 40
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run(image=image_payload(labels=labels)))
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "validation_failed"
    assert any("remote label org.opencontainers.image.revision" in e for e in payload["errors"])


def test_environment_verifier_failure_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run(verifier=result(1, "", "drift")))
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "validation_failed"
    assert payload["remote_environment_verifier"]["exit_code"] == 1


def test_pip_freeze_failure_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run(freeze=result(1, "", "boom")))
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert any("pip freeze" in e for e in payload["errors"])


# ── subprocess robustness ─────────────────────────────────────────────────────


def test_timeout_produces_a_result_not_an_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: object, **_kwargs: object):
        raise subprocess.TimeoutExpired(cmd="docker", timeout=1)

    monkeypatch.setattr(helper.subprocess, "run", _boom)
    outcome = helper.run("docker", "pull", "x", timeout=1)

    assert outcome.returncode == 124
    assert "timeout" in outcome.stderr


def test_executable_start_failure_produces_a_result(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: object, **_kwargs: object):
        raise OSError("no docker binary")

    monkeypatch.setattr(helper.subprocess, "run", _boom)
    outcome = helper.run("docker", "pull", "x")

    assert outcome.returncode == 127
    assert "could not start" in outcome.stderr


def test_timeout_during_finalize_still_writes_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)

    def _boom(*_args: object, **_kwargs: object):
        raise subprocess.TimeoutExpired(cmd="docker", timeout=1)

    monkeypatch.setattr(helper.subprocess, "run", _boom)
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 1
    assert payload["status"] != "pass"
    assert evidence.is_file()


# ── atomic writes ─────────────────────────────────────────────────────────────


def test_write_is_atomic_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence.json"
    helper.write_evidence(helper.initial_evidence(), evidence)
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != evidence.name]

    assert leftovers == []
    assert json.loads(evidence.read_text(encoding="utf-8"))["status"] == "not_started"


def test_write_replaces_previous_content_completely(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence.json"
    evidence.write_text("x" * 5000, encoding="utf-8")
    helper.write_evidence(helper.initial_evidence(), evidence)

    assert json.loads(evidence.read_text(encoding="utf-8"))["status"] == "not_started"


@pytest.mark.parametrize("status", list(helper.STATUSES))
def test_status_vocabulary_is_exposed(status: str) -> None:
    assert status in helper.STATUSES


# ── indeterminate push: the step died before capturing its own exit codes ─────


def test_failed_push_with_absent_exits_is_push_failed_not_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two absent tags plus a missing exit code means the push never completed."""

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", fake_docker({"imagetools": result(1, "", "not found")}))
    code = finalize(evidence, tmp_path, push="failure", primary_exit="", sha_exit="")
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "push_failed"
    assert payload["status"] != "partial_publication"
    assert any("before complete exit-code capture" in e for e in payload["errors"])


def test_failed_push_with_one_absent_exit_is_push_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", fake_docker({"imagetools": result(1, "", "not found")}))
    code = finalize(evidence, tmp_path, push="failure", primary_exit="0", sha_exit="")

    assert code == 1
    assert read(evidence)["status"] == "push_failed"


def test_failed_push_with_absent_exits_does_not_become_partial_when_a_tag_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even a visible tag cannot upgrade an indeterminate push into a partial one."""

    def _run(*args: str, timeout: int = 900):
        joined = " ".join(args)
        if "imagetools" in joined and "rrv1-e1abd6d1" in joined:
            return result(0, json.dumps({"digest": DIGEST_A}))
        if "imagetools" in joined:
            return result(1, "", "not found")
        return result(0, "{}")

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", _run)
    code = finalize(evidence, tmp_path, push="failure", primary_exit="", sha_exit="")

    assert code == 1
    assert read(evidence)["status"] == "push_failed"


def test_failed_push_with_complete_exits_still_classifies_normally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fully captured failure keeps the existing partial/push distinction."""

    def _run(*args: str, timeout: int = 900):
        joined = " ".join(args)
        if "imagetools" in joined and "rrv1-e1abd6d1" in joined:
            return result(0, json.dumps({"digest": DIGEST_A}))
        if "imagetools" in joined:
            return result(1, "", "not found")
        return result(0, "{}")

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", _run)
    code = finalize(evidence, tmp_path, push="failure", primary_exit="0", sha_exit="1")
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "partial_publication"
    assert not any("before complete exit-code capture" in e for e in payload["errors"])


def test_skipped_push_is_not_reported_as_a_push_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A push that never ran keeps null exits and must not be a push failure."""

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", fake_docker({"imagetools": result(1, "", "not found")}))
    code = finalize(
        evidence, tmp_path, build="failure", push="skipped", primary_exit="", sha_exit=""
    )
    payload = read(evidence)

    assert code == 1
    assert payload["status"] == "build_failed"
    assert payload["primary_push_exit"] is None


# ── every stage outcome is required, not optional ─────────────────────────────
#
# GitHub runs `if: always()` steps during cancellation, so the finalizer can run
# with a skipped push while both tags already exist from an earlier publication.
# Valid remote state must never certify a publication this run did not perform.


@pytest.mark.parametrize(
    "outcome",
    ["skipped", "cancelled", "", "failure"],
)
def test_push_that_did_not_succeed_cannot_pass_on_pre_existing_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run())
    code = finalize(evidence, tmp_path, push=outcome, primary_exit="", sha_exit="")
    payload = read(evidence)

    assert payload["status"] != "pass", f"push_outcome={outcome!r} must not pass"
    assert payload["status"] == "push_failed"
    assert code == 1


def test_cancelled_push_names_the_outcome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run())
    finalize(evidence, tmp_path, push="cancelled", primary_exit="", sha_exit="")

    assert any("cancelled" in e for e in read(evidence)["errors"])


def test_skipped_push_names_the_outcome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run())
    finalize(evidence, tmp_path, push="skipped", primary_exit="", sha_exit="")

    assert any("skipped" in e for e in read(evidence)["errors"])


def test_missing_push_outcome_names_the_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run())
    finalize(evidence, tmp_path, push="", primary_exit="", sha_exit="")

    assert any("missing" in e for e in read(evidence)["errors"])


@pytest.mark.parametrize(
    ("primary_exit", "sha_exit"),
    [("", "0"), ("0", ""), ("", "")],
)
def test_successful_push_without_both_exit_codes_cannot_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, primary_exit: str, sha_exit: str
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run())
    code = finalize(
        evidence, tmp_path, push="success", primary_exit=primary_exit, sha_exit=sha_exit
    )
    payload = read(evidence)

    assert payload["status"] == "push_failed"
    assert any("both exit codes" in e for e in payload["errors"])
    assert code == 1


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("source", "validation_failed"),
        ("login", "authentication_failed"),
        ("build", "build_failed"),
    ],
)
def test_missing_earlier_stage_outcome_cannot_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, expected: str
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run())
    code = finalize(evidence, tmp_path, **{stage: ""})
    payload = read(evidence)

    assert payload["status"] == expected
    assert any("missing" in e for e in payload["errors"])
    assert code == 1


@pytest.mark.parametrize("stage", ["source", "login", "build"])
def test_cancelled_earlier_stage_cannot_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run())
    code = finalize(evidence, tmp_path, **{stage: "cancelled"})

    assert read(evidence)["status"] != "pass"
    assert code == 1


def test_exact_all_stage_success_with_zero_exits_may_reach_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The single permitted route to pass."""

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run())
    code = finalize(
        evidence,
        tmp_path,
        source="success",
        login="success",
        build="success",
        push="success",
        primary_exit="0",
        sha_exit="0",
    )
    payload = read(evidence)

    assert payload["status"] == "pass", payload["errors"]
    assert code == 0


def test_remote_tags_are_still_recorded_after_a_skipped_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Supplemental evidence is preserved; it just cannot decide the verdict."""

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", remote_run())
    finalize(evidence, tmp_path, push="skipped", primary_exit="", sha_exit="")
    payload = read(evidence)

    assert payload["status"] == "push_failed"
    assert payload["primary_tag_present"] is True
    assert payload["sha_tag_present"] is True
    assert payload["primary_push_exit"] is None


def test_no_stage_combination_other_than_full_success_reaches_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exhaustive sweep: only the all-success tuple may certify a publication."""

    outcomes = ["success", "failure", "skipped", "cancelled", ""]
    passing = []
    for source in outcomes:
        for login in outcomes:
            for build in outcomes:
                for push in outcomes:
                    evidence = init(tmp_path / f"{source}{login}{build}{push}")
                    monkeypatch.setattr(helper, "run", remote_run())
                    finalize(
                        evidence,
                        tmp_path,
                        source=source,
                        login=login,
                        build=build,
                        push=push,
                        primary_exit="0",
                        sha_exit="0",
                    )
                    if read(evidence)["status"] == "pass":
                        passing.append((source, login, build, push))

    assert passing == [("success", "success", "success", "success")], passing


# ── OCI config-digest extraction (schema 2) ───────────────────────────────────
#
# The top-level object of a buildx push is an OCI index. An index carries no
# config descriptor: the config belongs to the selected linux/amd64 platform
# manifest and must be read from a second, digest-addressed inspection. The
# schema-1 helper fell back to `docker image inspect .Id`, which for a buildx
# push equals the index digest, so it silently recorded the wrong object.

INDEX_DIGEST: Final = "sha256:" + "1" * 64
PLATFORM_DIGEST: Final = "sha256:" + "2" * 64
PLATFORM_CONFIG_DIGEST: Final = "sha256:" + "3" * 64
ATTEST_DIGEST: Final = "sha256:" + "4" * 64


def index_payload(entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if entries is None:
        entries = [
            {"digest": PLATFORM_DIGEST, "platform": {"os": "linux", "architecture": "amd64"},
             "mediaType": "application/vnd.oci.image.manifest.v1+json"},
            {"digest": ATTEST_DIGEST, "platform": {"os": "unknown", "architecture": "unknown"},
             "mediaType": "application/vnd.oci.image.manifest.v1+json"},
        ]
    return {"mediaType": "application/vnd.oci.image.index.v1+json",
            "digest": INDEX_DIGEST, "manifests": entries}


_OMITTED: Final = object()


def platform_payload(config: Any = _OMITTED) -> dict[str, Any]:
    payload: dict[str, Any] = {"mediaType": "application/vnd.oci.image.manifest.v1+json",
                               "digest": PLATFORM_DIGEST, "layers": []}
    descriptor = {"digest": PLATFORM_CONFIG_DIGEST} if config is _OMITTED else config
    if descriptor is not None:
        payload["config"] = descriptor
    return payload


def hierarchy_run(
    *,
    index: dict[str, Any] | None = None,
    platform: dict[str, Any] | None = None,
    platform_rc: int = 0,
    image_id: str = INDEX_DIGEST,
):
    """Mock the two-step inspection: index first, then the platform manifest."""

    idx = index if index is not None else index_payload()
    plat = platform if platform is not None else platform_payload()

    def _run(*args: str, timeout: int = 900):
        joined = " ".join(args)
        if "imagetools" in joined:
            if PLATFORM_DIGEST in joined or ATTEST_DIGEST in joined:
                if platform_rc != 0:
                    return result(platform_rc, "", "platform inspect exploded")
                return result(0, json.dumps(plat))
            return result(0, json.dumps(idx))
        if "image inspect" in joined or ("inspect" in args and "image" in args):
            return result(0, image_payload(image_id=image_id))
        if "verify_gpu_runtime_environment.py" in joined:
            return result(0, "environment matches the committed GPU lock")
        if "freeze" in joined:
            return result(0, "torch==2.5.1+cu124")
        return result(0, "{}")

    return _run


def test_schema_version_is_two(tmp_path: Path) -> None:
    assert read(init(tmp_path))["schema_version"] == 2


def test_config_digest_comes_from_the_platform_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run())
    code = finalize(evidence, tmp_path)
    payload = read(evidence)

    assert code == 0, payload["errors"]
    assert payload["status"] == "pass"
    assert payload["image_config_digest"] == PLATFORM_CONFIG_DIGEST
    assert payload["linux_amd64_platform_digest"] == PLATFORM_DIGEST
    assert payload["attestation_manifest_digest"] == ATTEST_DIGEST


def test_index_platform_and_config_digests_are_all_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run())
    finalize(evidence, tmp_path)
    p = read(evidence)

    assert len({p["manifest_digest"], p["linux_amd64_platform_digest"], p["image_config_digest"]}) == 3


def test_local_image_id_is_never_used_as_the_config_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """docker image inspect .Id equals the index digest for a buildx push."""

    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run(image_id=INDEX_DIGEST))
    finalize(evidence, tmp_path)
    p = read(evidence)

    assert p["image_config_digest"] == PLATFORM_CONFIG_DIGEST
    assert p["image_config_digest"] != INDEX_DIGEST
    assert p["image_config_digest"] != p["manifest_digest"]


def test_single_platform_manifest_uses_its_own_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    single = {"mediaType": "application/vnd.oci.image.manifest.v1+json",
              "digest": INDEX_DIGEST, "config": {"digest": PLATFORM_CONFIG_DIGEST}, "layers": []}
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run(index=single))
    code = finalize(evidence, tmp_path)
    p = read(evidence)

    assert code == 0, p["errors"]
    assert p["image_config_digest"] == PLATFORM_CONFIG_DIGEST
    assert p["linux_amd64_platform_digest"] == p["manifest_digest"]


def test_missing_config_descriptor_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run(platform=platform_payload(config=None)))
    code = finalize(evidence, tmp_path)
    p = read(evidence)

    assert code == 1
    assert p["status"] == "validation_failed"
    assert p["image_config_digest"] is None
    assert any("config descriptor" in e for e in p["errors"])


def test_malformed_config_digest_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run(platform=platform_payload(config={"digest": "sha256:short"})))
    code = finalize(evidence, tmp_path)
    p = read(evidence)

    assert code == 1
    assert p["status"] == "validation_failed"
    assert any("config digest" in e for e in p["errors"])


def test_platform_manifest_that_is_itself_an_index_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run(platform=index_payload()))
    code = finalize(evidence, tmp_path)
    p = read(evidence)

    assert code == 1
    assert any("itself an index" in e for e in p["errors"])
    assert p["image_config_digest"] is None


def test_no_linux_amd64_entry_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [{"digest": ATTEST_DIGEST, "platform": {"os": "unknown", "architecture": "unknown"}}]
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run(index=index_payload(entries)))
    code = finalize(evidence, tmp_path)
    p = read(evidence)

    assert code == 1
    assert any("no linux/amd64 entry" in e for e in p["errors"])
    assert p["image_config_digest"] is None


def test_multiple_linux_amd64_entries_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [
        {"digest": PLATFORM_DIGEST, "platform": {"os": "linux", "architecture": "amd64"}},
        {"digest": "sha256:" + "5" * 64, "platform": {"os": "linux", "architecture": "amd64"}},
    ]
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run(index=index_payload(entries)))
    code = finalize(evidence, tmp_path)
    p = read(evidence)

    assert code == 1
    assert any("ambiguous linux/amd64" in e for e in p["errors"])
    assert p["image_config_digest"] is None


def test_attestation_only_index_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown/unknown descriptor must never be selected as the image."""

    entries = [{"digest": ATTEST_DIGEST, "platform": {"os": "unknown", "architecture": "unknown"}}]
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run(index=index_payload(entries)))
    code = finalize(evidence, tmp_path)
    p = read(evidence)

    assert code == 1
    assert p["status"] == "validation_failed"
    assert p["image_config_digest"] != ATTEST_DIGEST


def test_platform_manifest_inspection_failure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run(platform_rc=1))
    code = finalize(evidence, tmp_path)
    p = read(evidence)

    assert code == 1
    assert any("platform manifest inspect failed" in e for e in p["errors"])
    assert p["image_config_digest"] is None


def test_pass_requires_a_real_config_digest_and_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = init(tmp_path)
    monkeypatch.setattr(helper, "run", hierarchy_run())
    code = finalize(evidence, tmp_path)
    p = read(evidence)

    assert code == 0
    assert p["status"] == "pass"
    assert p["remote_environment_verifier"] == {"exit_code": 0, "matched_lock": True}
    assert p["image_config_digest"] == PLATFORM_CONFIG_DIGEST


def test_no_pass_route_when_config_would_come_from_a_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sweep the fallback candidates: none may ever produce a passing evidence."""

    for candidate in (INDEX_DIGEST, PLATFORM_DIGEST):
        evidence = init(tmp_path / f"c{candidate[-4:]}")
        monkeypatch.setattr(helper, "run", hierarchy_run(platform=platform_payload(config=None),
                                                         image_id=candidate))
        finalize(evidence, tmp_path)
        p = read(evidence)
        assert p["status"] != "pass"
        assert p["image_config_digest"] is None, "a fallback value leaked into the config field"
