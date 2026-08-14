"""Coverage for the ruff no-new-diagnostics comparator."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
SCRIPT_PATH: Final = REPO_ROOT / "scripts" / "ci" / "ruff_delta.py"

FILE_A: Final = "src/alpha.py"
FILE_B: Final = "src/beta.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ruff_delta_under_test", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


delta = _load()


def key(path: str, code: str, message: str = "msg") -> tuple[str, str, str]:
    return (path, code, message)


def test_identical_diagnostics_pass() -> None:
    base = Counter({key(FILE_A, "E501"): 2})
    report = delta.compare_diagnostics(base, Counter({key(FILE_A, "E501"): 2}))

    assert report["status"] == "pass"
    assert report["introduced_count"] == 0
    assert report["inherited_count"] == 2
    assert report["resolved_count"] == 0


def test_new_diagnostic_fails() -> None:
    base: Counter[tuple[str, str, str]] = Counter()
    report = delta.compare_diagnostics(base, Counter({key(FILE_A, "F401"): 1}))

    assert report["status"] == "fail"
    assert report["introduced_count"] == 1
    assert report["introduced"][0]["code"] == "F401"
    assert any("introduces 1 new ruff diagnostic" in e for e in report["errors"])


def test_additional_occurrence_of_an_inherited_code_is_new() -> None:
    base = Counter({key(FILE_A, "E501"): 1})
    report = delta.compare_diagnostics(base, Counter({key(FILE_A, "E501"): 3}))

    assert report["status"] == "fail"
    assert report["introduced_count"] == 2
    assert report["inherited_count"] == 1


def test_resolving_old_debt_does_not_pay_for_a_new_diagnostic() -> None:
    base = Counter({key(FILE_A, "E501"): 5})
    head = Counter({key(FILE_B, "F821"): 1})
    report = delta.compare_diagnostics(base, head)

    assert report["status"] == "fail"
    assert report["resolved_count"] == 5
    assert report["introduced_count"] == 1


def test_resolved_only_change_passes() -> None:
    base = Counter({key(FILE_A, "E501"): 2})
    report = delta.compare_diagnostics(base, Counter())

    assert report["status"] == "pass"
    assert report["resolved_count"] == 2
    assert report["head_is_clean"] is True


def test_clean_head_is_reported_as_clean() -> None:
    report = delta.compare_diagnostics(Counter(), Counter())

    assert report["head_is_clean"] is True
    assert report["status"] == "pass"


def test_same_code_different_message_is_a_distinct_diagnostic() -> None:
    base = Counter({key(FILE_A, "B009", "old message"): 1})
    head = Counter({key(FILE_A, "B009", "new message"): 1})
    report = delta.compare_diagnostics(base, head)

    assert report["status"] == "fail"
    assert report["introduced_count"] == 1
    assert report["resolved_count"] == 1


def test_diagnostic_key_is_relative_and_line_independent(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    target = tmp_path / "pkg" / "mod.py"
    target.write_text("x = 1\n", encoding="utf-8")
    first = delta.diagnostic_key(
        {"filename": str(target), "code": "E501", "message": "m", "location": {"row": 1}},
        tmp_path,
    )
    second = delta.diagnostic_key(
        {"filename": str(target), "code": "E501", "message": "m", "location": {"row": 99}},
        tmp_path,
    )

    assert first == second == ("pkg/mod.py", "E501", "m")


def test_load_diagnostics_accepts_empty_output() -> None:
    assert delta.load_diagnostics("") == []
    assert delta.load_diagnostics("[]") == []


def test_load_diagnostics_rejects_malformed_json() -> None:
    with pytest.raises(delta.RuffDeltaError, match="valid JSON"):
        delta.load_diagnostics("{not json")


def test_load_diagnostics_rejects_non_list_payload() -> None:
    with pytest.raises(delta.RuffDeltaError, match="must be a list"):
        delta.load_diagnostics('{"a": 1}')


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _repo_with_history(tmp_path: Path, base_body: str, head_body: str) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / "mod.py").write_text(base_body, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")
    (repo / "mod.py").write_text(head_body, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "head")
    return repo, base_sha, _git(repo, "rev-parse", "HEAD")


def test_changed_python_paths_lists_only_python_files(tmp_path: Path) -> None:
    repo, base_sha, head_sha = _repo_with_history(tmp_path, "x = 1\n", "x = 2\n")
    (repo / "notes.md").write_text("hi\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "docs")
    head_sha = _git(repo, "rev-parse", "HEAD")

    assert delta.changed_python_paths(repo, base_sha, head_sha) == ["mod.py"]


def test_unreadable_base_revision_is_reported(tmp_path: Path) -> None:
    repo, _, head_sha = _repo_with_history(tmp_path, "x = 1\n", "x = 2\n")

    with pytest.raises(delta.RuffDeltaError, match="cannot list changed python paths"):
        delta.changed_python_paths(repo, "0" * 40, head_sha)


def test_missing_ruff_binary_is_reported(tmp_path: Path) -> None:
    repo, _, _ = _repo_with_history(tmp_path, "x = 1\n", "x = 2\n")

    with pytest.raises(delta.RuffDeltaError):
        delta.run_ruff("definitely-not-a-real-ruff-binary", repo, ["mod.py"])


def test_paths_absent_on_disk_yield_no_diagnostics(tmp_path: Path) -> None:
    repo, _, _ = _repo_with_history(tmp_path, "x = 1\n", "x = 2\n")

    assert delta.run_ruff("ruff", repo, ["does_not_exist.py"]) == Counter()


def test_report_json_is_serializable() -> None:
    report = delta.compare_diagnostics(
        Counter({key(FILE_A, "E501"): 1}), Counter({key(FILE_B, "F401"): 1})
    )

    assert json.loads(json.dumps(report))["status"] == "fail"
