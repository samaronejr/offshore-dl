"""Regression coverage for the hosted CPU inherited-failure baseline gate.

These tests exercise ``scripts/ci/hosted_baseline_policy.py`` against real
temporary Git repositories and synthetic GitHub event payloads so the gate is
proven by executable evidence rather than by historical CI outcomes.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
POLICY_PATH: Final = REPO_ROOT / "scripts" / "ci" / "hosted_baseline_policy.py"
BASELINE_TXT: Final = "tests/baselines/inherited_failures_hosted_cpu_py311.txt"
BASELINE_MD: Final = "tests/baselines/inherited_failures_hosted_cpu_py311.md"
BOOTSTRAP: Final = "baseline-bootstrap: yes"
BASELINE_CHANGE: Final = "baseline-change: yes"

NODE_A: Final = "tests/test_alpha.py::test_one"
NODE_B: Final = "tests/test_beta.py::test_two"
NODE_C: Final = "tests/test_gamma.py::test_three"


def _load_policy() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "hosted_baseline_policy_under_test", POLICY_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load policy module from {POLICY_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


policy = _load_policy()


def _git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write(repo: Path, relative: str, content: str) -> None:
    target = repo / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _baseline_text(*nodes: str) -> str:
    header = "# hosted baseline fixture\n"
    return header + "".join(f"{node}\n" for node in nodes)


def build_repo(
    tmp_path: Path,
    *,
    base_files: dict[str, str] | None = None,
    head_files: dict[str, str] | None = None,
) -> tuple[Path, str, str]:
    """Create a repo with a base commit and a head commit.

    ``base_files``/``head_files`` map repository-relative paths to contents.
    A path absent from ``head_files`` but present in ``base_files`` is deleted
    in the head commit, which lets tests express additions and removals.
    """

    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "policy-test@example.invalid")
    _git(repo, "config", "user.name", "policy test")
    _git(repo, "config", "commit.gpgsign", "false")

    _write(repo, "README.md", "fixture repository\n")
    for relative, content in (base_files or {}).items():
        _write(repo, relative, content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base commit")
    base_sha = _git(repo, "rev-parse", "HEAD")

    for relative in (base_files or {}):
        if relative not in (head_files or {}):
            (repo / relative).unlink(missing_ok=True)
    for relative, content in (head_files or {}).items():
        _write(repo, relative, content)
    _write(repo, "head-marker.txt", "head\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "head commit")
    head_sha = _git(repo, "rev-parse", "HEAD")
    return repo, base_sha, head_sha


def write_pull_request_event(
    path: Path, base_sha: str, head_sha: str, body: str
) -> Path:
    path.write_text(
        json.dumps(
            {
                "pull_request": {
                    "base": {"sha": base_sha},
                    "head": {"sha": head_sha},
                    "body": body,
                }
            }
        ),
        encoding="utf-8",
    )
    return path


def write_push_event(path: Path, before: str | None) -> Path:
    payload: dict[str, object] = {}
    if before is not None:
        payload["before"] = before
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def run_prepare(
    monkeypatch: pytest.MonkeyPatch,
    repo: Path,
    event_name: str,
    event_path: Path,
    output: Path,
) -> tuple[int, dict[str, object]]:
    """Invoke ``prepare`` with both the git root and the CWD bound to ``repo``.

    ``_git`` runs with ``cwd=module.ROOT`` while the ``BASELINE_*`` constants are
    relative paths resolved against the process working directory, so both must
    point at the fixture repository for the run to be coherent.
    """

    monkeypatch.setattr(policy, "ROOT", repo)
    monkeypatch.chdir(repo)
    args = policy.build_parser().parse_args(
        [
            "prepare",
            "--event-name",
            event_name,
            "--event-json",
            str(event_path),
            "--output",
            str(output),
        ]
    )
    code = policy._prepare(args)
    return code, json.loads(output.read_text(encoding="utf-8"))


def run_evaluate(
    monkeypatch: pytest.MonkeyPatch,
    workdir: Path,
    *,
    policy_payload: object,
    summary_payload: object,
    measured_nodes: str,
    head_baseline: str,
    repo: Path | None = None,
) -> tuple[int, dict[str, object], dict[str, object]]:
    monkeypatch.setattr(policy, "ROOT", repo if repo is not None else REPO_ROOT)
    policy_path = workdir / "baseline-policy.json"
    summary_path = workdir / "collection-summary.json"
    measured_path = workdir / "failed-node-ids.txt"
    head_path = workdir / "head-baseline.txt"
    cpu_lock = workdir / "cpu.lock.txt"
    manifest = workdir / "manifest.txt"
    verdict_path = workdir / "baseline-verdict.json"
    receipt_path = workdir / "baseline-receipt.json"

    if isinstance(policy_payload, str):
        policy_path.write_text(policy_payload, encoding="utf-8")
    else:
        policy_path.write_text(json.dumps(policy_payload), encoding="utf-8")
    if isinstance(summary_payload, str):
        summary_path.write_text(summary_payload, encoding="utf-8")
    else:
        summary_path.write_text(json.dumps(summary_payload), encoding="utf-8")
    measured_path.write_text(measured_nodes, encoding="utf-8")
    head_path.write_text(head_baseline, encoding="utf-8")
    cpu_lock.write_text("torch==2.5.1+cpu\n", encoding="utf-8")
    verification_lock = workdir / "verification.lock.txt"
    verification_lock.write_text("jsonschema==4.26.0\n", encoding="utf-8")
    manifest.write_text("tests\n", encoding="utf-8")

    args = policy.build_parser().parse_args(
        [
            "evaluate",
            "--policy",
            str(policy_path),
            "--summary",
            str(summary_path),
            "--failed-nodes",
            str(measured_path),
            "--head-baseline",
            str(head_path),
            "--cpu-lock",
            str(cpu_lock),
            "--verification-lock",
            str(verification_lock),
            "--partition-manifest",
            str(manifest),
            "--verdict",
            str(verdict_path),
            "--receipt",
            str(receipt_path),
        ]
    )
    code = policy._evaluate(args)
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    return code, verdict, receipt


def passing_policy(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "policy_status": "pass",
        "bootstrap_mode": True,
        "base_baseline_present": False,
        "head_baseline_present": True,
        "base_failed_node_ids": [],
        "declared_resolved_node_ids": [],
    }
    payload.update(overrides)
    return payload


def passing_summary(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "collected": 10,
        "selected": 9,
        "deselected": 1,
        "passed": 8,
        "failed": 1,
        "skipped": 0,
        "xfailed": 0,
        "xpassed": 0,
        "collection_errors": 0,
        "pytest_exit_code": 1,
        "exact_pytest_command": "python -m pytest tests",
    }
    payload.update(overrides)
    return payload


# --------------------------------------------------------------------------
# 1. Valid first bootstrap
# --------------------------------------------------------------------------


def test_valid_first_bootstrap_authorizes_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={},
        head_files={
            BASELINE_TXT: _baseline_text(NODE_A, NODE_B),
            BASELINE_MD: "rationale\n",
        },
    )
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, f"{BOOTSTRAP}\n\nbody text\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 0, report["errors"]
    assert report["policy_status"] == "pass"
    assert report["bootstrap_mode"] is True
    assert report["base_baseline_present"] is False
    assert report["head_baseline_present"] is True
    assert report["errors"] == []
    assert report["head_baseline_node_ids"] == sorted([NODE_A, NODE_B])


# --------------------------------------------------------------------------
# 2. Bootstrap failure cases
# --------------------------------------------------------------------------


def test_bootstrap_without_declaration_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={},
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why\n"},
    )
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, "no declaration here\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert report["bootstrap_mode"] is False
    assert any("baseline-bootstrap: yes" in error for error in report["errors"])


def test_duplicated_bootstrap_declaration_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={},
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why\n"},
    )
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, f"{BOOTSTRAP}\n{BOOTSTRAP}\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert report["bootstrap_declaration_count"] == 2
    assert report["bootstrap_mode"] is False


def test_bootstrap_with_only_the_txt_added_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={},
        head_files={BASELINE_TXT: _baseline_text(NODE_A)},
    )
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, f"{BOOTSTRAP}\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert any("newly added together" in error for error in report["errors"])


def test_bootstrap_with_only_the_md_added_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={},
        head_files={BASELINE_MD: "rationale only\n"},
    )
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, f"{BOOTSTRAP}\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert any("both hosted baseline files at HEAD" in error for error in report["errors"])


def test_rationale_already_present_at_base_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={BASELINE_MD: "pre-existing rationale\n"},
        head_files={
            BASELINE_MD: "pre-existing rationale\n",
            BASELINE_TXT: _baseline_text(NODE_A),
        },
    )
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, f"{BOOTSTRAP}\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert report["base_rationale_present"] is True
    assert any(
        "rationale exists at the base" in error for error in report["errors"]
    )


def test_bootstrap_with_resolved_nodes_declaration_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={},
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why\n"},
    )
    body = f"{BOOTSTRAP}\n\nresolved-nodes:\n- {NODE_B}\n"
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, body
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert report["resolved_nodes_declared"] is True
    assert any("must not contain a resolved-nodes" in e for e in report["errors"])


def test_bootstrap_with_head_baseline_missing_on_disk_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={},
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why\n"},
    )
    (repo / BASELINE_TXT).unlink()
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, f"{BOOTSTRAP}\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert report["head_baseline_present"] is False


# --------------------------------------------------------------------------
# 3. Normal comparison
# --------------------------------------------------------------------------


def test_unchanged_baseline_pull_request_passes_without_declarations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stable = _baseline_text(NODE_A, NODE_B)
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={BASELINE_TXT: stable, BASELINE_MD: "why\n"},
        head_files={BASELINE_TXT: stable, BASELINE_MD: "why\n"},
    )
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, "ordinary change\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 0, report["errors"]
    assert report["bootstrap_mode"] is False
    assert report["base_baseline_present"] is True
    assert report["errors"] == []


# --------------------------------------------------------------------------
# 4. Valid baseline shrink
# --------------------------------------------------------------------------


def test_declared_baseline_shrink_passes_prepare_and_evaluate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={
            BASELINE_TXT: _baseline_text(NODE_A, NODE_B),
            BASELINE_MD: "why\n",
        },
        head_files={
            BASELINE_TXT: _baseline_text(NODE_A),
            BASELINE_MD: "why, revised\n",
        },
    )
    body = f"{BASELINE_CHANGE}\n\nresolved-nodes:\n- {NODE_B}\n"
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, body
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 0, report["errors"]
    assert report["declared_resolved_node_ids"] == [NODE_B]
    assert report["errors"] == []

    evaluate_code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=report,
        summary_payload=passing_summary(),
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
        repo=repo,
    )

    assert evaluate_code == 0, verdict["errors"]
    assert verdict["status"] == "pass"
    assert verdict["resolved_node_ids"] == [NODE_B]
    assert verdict["new_failure_node_ids"] == []


# --------------------------------------------------------------------------
# 5. Invalid normal changes
# --------------------------------------------------------------------------


def test_baseline_growth_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why\n"},
        head_files={
            BASELINE_TXT: _baseline_text(NODE_A, NODE_C),
            BASELINE_MD: "why 2\n",
        },
    )
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, f"{BASELINE_CHANGE}\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert any("may never grow" in error for error in report["errors"])


def test_undeclared_removed_node_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={
            BASELINE_TXT: _baseline_text(NODE_A, NODE_B),
            BASELINE_MD: "why\n",
        },
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why 2\n"},
    )
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, f"{BASELINE_CHANGE}\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert any("must exactly equal the node IDs removed" in e for e in report["errors"])


def test_declared_set_differing_from_removed_set_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={
            BASELINE_TXT: _baseline_text(NODE_A, NODE_B),
            BASELINE_MD: "why\n",
        },
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why 2\n"},
    )
    body = f"{BASELINE_CHANGE}\n\nresolved-nodes:\n- {NODE_C}\n"
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, body
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert any("must exactly equal the node IDs removed" in e for e in report["errors"])


def test_duplicate_resolved_node_declaration_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={
            BASELINE_TXT: _baseline_text(NODE_A, NODE_B),
            BASELINE_MD: "why\n",
        },
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why 2\n"},
    )
    body = f"{BASELINE_CHANGE}\n\nresolved-nodes:\n- {NODE_B}\n- {NODE_B}\n"
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, body
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert any("duplicate node IDs" in error for error in report["errors"])


def test_baseline_change_without_declaration_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={
            BASELINE_TXT: _baseline_text(NODE_A, NODE_B),
            BASELINE_MD: "why\n",
        },
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why 2\n"},
    )
    body = f"resolved-nodes:\n- {NODE_B}\n"
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, body
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert any("exactly one exact" in error for error in report["errors"])


def test_duplicated_baseline_change_declaration_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={
            BASELINE_TXT: _baseline_text(NODE_A, NODE_B),
            BASELINE_MD: "why\n",
        },
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why 2\n"},
    )
    body = f"{BASELINE_CHANGE}\n{BASELINE_CHANGE}\n\nresolved-nodes:\n- {NODE_B}\n"
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, body
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert report["baseline_change_declaration_count"] == 2
    assert any("exactly one exact" in error for error in report["errors"])


def test_changing_only_one_baseline_file_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stable = _baseline_text(NODE_A, NODE_B)
    repo, base_sha, head_sha = build_repo(
        tmp_path,
        base_files={BASELINE_TXT: stable, BASELINE_MD: "why\n"},
        head_files={BASELINE_TXT: stable, BASELINE_MD: "why, edited\n"},
    )
    event = write_pull_request_event(
        tmp_path / "event.json", base_sha, head_sha, f"{BASELINE_CHANGE}\n"
    )
    code, report = run_prepare(
        monkeypatch, repo, "pull_request", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert any("must change together" in error for error in report["errors"])


# --------------------------------------------------------------------------
# 6. Direct-push behavior
# --------------------------------------------------------------------------


def test_direct_push_with_unchanged_baseline_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stable = _baseline_text(NODE_A)
    repo, base_sha, _ = build_repo(
        tmp_path,
        base_files={BASELINE_TXT: stable, BASELINE_MD: "why\n"},
        head_files={BASELINE_TXT: stable, BASELINE_MD: "why\n"},
    )
    event = write_push_event(tmp_path / "event.json", base_sha)
    code, report = run_prepare(
        monkeypatch, repo, "push", event, tmp_path / "policy.json"
    )

    assert code == 0, report["errors"]
    assert report["bootstrap_mode"] is False
    assert report["errors"] == []


def test_direct_push_mutating_the_baseline_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, _ = build_repo(
        tmp_path,
        base_files={
            BASELINE_TXT: _baseline_text(NODE_A, NODE_B),
            BASELINE_MD: "why\n",
        },
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why\n"},
    )
    event = write_push_event(tmp_path / "event.json", base_sha)
    code, report = run_prepare(
        monkeypatch, repo, "push", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert any("use a reviewed PR" in error for error in report["errors"])


def test_direct_push_without_comparison_base_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stable = _baseline_text(NODE_A)
    repo, _, _ = build_repo(
        tmp_path,
        base_files={BASELINE_TXT: stable, BASELINE_MD: "why\n"},
        head_files={BASELINE_TXT: stable, BASELINE_MD: "why\n"},
    )
    event = write_push_event(tmp_path / "event.json", "0" * 40)
    code, report = run_prepare(
        monkeypatch, repo, "push", event, tmp_path / "policy.json"
    )

    assert code == 1
    assert report["base_baseline_present"] is False
    assert any("cannot bootstrap it" in error for error in report["errors"])


def test_bootstrap_declaration_on_a_push_event_is_illegal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stable = _baseline_text(NODE_A)
    repo, base_sha, _ = build_repo(
        tmp_path,
        base_files={BASELINE_TXT: stable, BASELINE_MD: "why\n"},
        head_files={BASELINE_TXT: stable, BASELINE_MD: "why\n"},
    )
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"before": base_sha, "body": BOOTSTRAP}), encoding="utf-8"
    )
    code, report = run_prepare(
        monkeypatch, repo, "push", event, tmp_path / "policy.json"
    )

    # A push payload carries no PR body, so the declaration cannot be honoured.
    assert code == 0
    assert report["bootstrap_declaration_count"] == 0
    assert report["bootstrap_mode"] is False


# --------------------------------------------------------------------------
# 7. Evaluate failures
# --------------------------------------------------------------------------


def test_evaluate_rejects_measured_set_differing_from_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(),
        summary_payload=passing_summary(failed=1),
        measured_nodes=f"{NODE_C}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert code == 1
    assert verdict["unexpected_measured_node_ids"] == [NODE_C]
    assert verdict["missing_measured_node_ids"] == [NODE_A]
    assert any("must exactly equal the committed HEAD baseline" in e for e in verdict["errors"])


def test_evaluate_rejects_nonzero_collection_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(),
        summary_payload=passing_summary(collection_errors=3),
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert code == 1
    assert any("zero collection errors" in error for error in verdict["errors"])


def test_evaluate_rejects_invalid_pytest_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(),
        summary_payload=passing_summary(pytest_exit_code=2),
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert code == 1
    assert any("must exit 0 or 1" in error for error in verdict["errors"])


def test_evaluate_rejects_zero_selected_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(),
        summary_payload=passing_summary(selected=0),
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert code == 1
    assert any("positive selected-test count" in error for error in verdict["errors"])


def test_evaluate_rejects_failed_count_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(),
        summary_payload=passing_summary(failed=7),
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert code == 1
    assert any("reported failed count" in error for error in verdict["errors"])


def test_evaluate_reports_infrastructure_error_from_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(),
        summary_payload=passing_summary(infrastructure_error="measurement not started"),
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert code == 1
    assert any("infrastructure error" in error for error in verdict["errors"])


def test_evaluate_rejects_malformed_policy_and_summary_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload="{not json",
        summary_payload="[]",
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert code == 1
    assert verdict["status"] == "fail"
    assert len(verdict["errors"]) >= 2


def test_evaluate_rejects_missing_measured_and_baseline_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(policy, "ROOT", REPO_ROOT)
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "policy.json").write_text(json.dumps(passing_policy()), encoding="utf-8")
    (workdir / "summary.json").write_text(
        json.dumps(passing_summary()), encoding="utf-8"
    )
    (workdir / "cpu.lock.txt").write_text("torch\n", encoding="utf-8")
    (workdir / "manifest.txt").write_text("tests\n", encoding="utf-8")

    args = policy.build_parser().parse_args(
        [
            "evaluate",
            "--policy",
            str(workdir / "policy.json"),
            "--summary",
            str(workdir / "summary.json"),
            "--failed-nodes",
            str(workdir / "absent-nodes.txt"),
            "--head-baseline",
            str(workdir / "absent-baseline.txt"),
            "--cpu-lock",
            str(workdir / "cpu.lock.txt"),
            "--verification-lock",
            str(REPO_ROOT / "requirements/verification-jsonschema.lock.txt"),
            "--partition-manifest",
            str(workdir / "manifest.txt"),
            "--verdict",
            str(workdir / "verdict.json"),
            "--receipt",
            str(workdir / "receipt.json"),
        ]
    )
    code = policy._evaluate(args)
    verdict = json.loads((workdir / "verdict.json").read_text(encoding="utf-8"))

    assert code == 1
    assert any("does not exist" in error for error in verdict["errors"])


def test_evaluate_bootstrap_rejects_present_base_and_missing_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(
            base_baseline_present=True,
            head_baseline_present=False,
            declared_resolved_node_ids=[NODE_B],
        ),
        summary_payload=passing_summary(),
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert code == 1
    joined = " ".join(verdict["errors"])
    assert "base_baseline_present=false" in joined
    assert "head_baseline_present=true" in joined
    assert "cannot declare resolved nodes" in joined


def test_evaluate_normal_mode_requires_an_existing_base_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(
            bootstrap_mode=False, base_baseline_present=False
        ),
        summary_payload=passing_summary(),
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert code == 1
    assert any("requires an existing base baseline" in e for e in verdict["errors"])


def test_evaluate_normal_mode_rejects_a_new_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(
            bootstrap_mode=False,
            base_baseline_present=True,
            base_failed_node_ids=[NODE_A],
        ),
        summary_payload=passing_summary(failed=2),
        measured_nodes=f"{NODE_A}\n{NODE_C}\n",
        head_baseline=_baseline_text(NODE_A, NODE_C),
    )

    assert code == 1
    assert verdict["new_failure_node_ids"] == [NODE_C]
    assert any("new hosted failed-node IDs" in error for error in verdict["errors"])


def test_evaluate_rejects_invalid_policy_node_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, verdict, _ = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(
            base_failed_node_ids="not-a-list",
            declared_resolved_node_ids=[1, 2],
        ),
        summary_payload=passing_summary(),
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert code == 1
    joined = " ".join(verdict["errors"])
    assert "invalid base failed-node list" in joined
    assert "invalid resolved-node declaration list" in joined


# --------------------------------------------------------------------------
# 8. Receipt content
# --------------------------------------------------------------------------


def test_receipt_records_provenance_totals_and_sorted_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, head_sha = build_repo(
        tmp_path,
        base_files={},
        head_files={BASELINE_TXT: _baseline_text(NODE_A), BASELINE_MD: "why\n"},
    )
    tree_hash = _git(repo, "rev-parse", "HEAD^{tree}")

    code, verdict, receipt = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(),
        summary_payload=passing_summary(failed=3),
        measured_nodes=f"{NODE_C}\n{NODE_A}\n{NODE_B}\n",
        head_baseline=_baseline_text(NODE_A, NODE_B, NODE_C),
        repo=repo,
    )

    assert code == 0, verdict["errors"]
    assert receipt["source_sha"] == head_sha
    assert receipt["repository_tree_hash"] == tree_hash
    assert receipt["label"] == "baseline bootstrap"
    assert receipt["verdict"] == "pass"
    assert receipt["collected"] == 10
    assert receipt["selected"] == 9
    assert receipt["deselected"] == 1
    assert receipt["passed"] == 8
    assert receipt["failed"] == 3
    assert receipt["skipped"] == 0
    assert receipt["collection_errors"] == 0
    assert receipt["pytest_exit_code"] == 1
    assert receipt["sorted_failed_node_ids"] == sorted([NODE_A, NODE_B, NODE_C])
    assert len(receipt["cpu_lock_sha256"]) == 64
    verification_digest = receipt["verification_lock_sha256"]
    assert isinstance(verification_digest, str)
    assert len(verification_digest) == 64
    assert receipt["cpu_verification_lockset"] == {
        "base": receipt["cpu_lock_sha256"],
        "verification": receipt["verification_lock_sha256"],
    }
    assert len(receipt["partition_manifest_sha256"]) == 64
    assert receipt["policy_errors"] == []


def test_receipt_labels_normal_comparison_distinctly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, receipt = run_evaluate(
        monkeypatch,
        tmp_path,
        policy_payload=passing_policy(
            bootstrap_mode=False,
            base_baseline_present=True,
            base_failed_node_ids=[NODE_A],
        ),
        summary_payload=passing_summary(),
        measured_nodes=f"{NODE_A}\n",
        head_baseline=_baseline_text(NODE_A),
    )

    assert receipt["label"] == "normal three-set comparison"


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------


def test_node_reader_ignores_comments_and_blank_lines() -> None:
    text = f"# header\n\n{NODE_A}\n   \n# trailing\n{NODE_B}\n"
    assert policy._read_nodes_text(text) == {NODE_A, NODE_B}


def test_resolved_nodes_parser_strips_bullets_and_backticks() -> None:
    body = f"resolved-nodes:\n- `{NODE_B}`\n{NODE_A}\n"
    declared, nodes = policy._parse_resolved_nodes(body)

    assert declared is True
    assert nodes == sorted([NODE_A, NODE_B])


def test_resolved_nodes_parser_stops_at_the_first_non_node_line() -> None:
    body = f"resolved-nodes:\n- {NODE_A}\nprose that ends the block\n- {NODE_B}\n"
    declared, nodes = policy._parse_resolved_nodes(body)

    assert declared is True
    assert nodes == [NODE_A]


def test_exact_line_count_requires_a_full_line_match() -> None:
    assert policy._exact_line_count(f"{BOOTSTRAP}\n", BOOTSTRAP) == 1
    assert policy._exact_line_count(f"  {BOOTSTRAP}\n", BOOTSTRAP) == 0
    assert policy._exact_line_count(f"{BOOTSTRAP} please\n", BOOTSTRAP) == 0
