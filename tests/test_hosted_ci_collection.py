from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Final

import pytest

ROOT: Final = Path(__file__).resolve().parents[1]
SOURCE: Final = "a" * 40
TREE: Final = "b" * 40
SURFACE: Final = '''import os
from pathlib import Path
import pytest

@pytest.fixture
def real_model():
    Path(os.environ["LOADER_SENTINEL"]).write_text("called")
    raise AssertionError("loader reached")

@pytest.fixture
def alias(real_model):
    return real_model

@pytest.fixture
def marked_loader():
    Path(os.environ["LOADER_SENTINEL"]).write_text("marked loader called")
    raise AssertionError("marked loader reached")

@pytest.mark.real_weights
def test_marked(marked_loader):
    assert marked_loader

def test_transitive(alias):
    assert alias

def test_fake():
    assert 2 + 2 == 4

def test_deselected():
    raise AssertionError("deselected sentinel ran")
'''
CHILD: Final = '''import os
import subprocess
import sys
from pathlib import Path

def test_child():
    child = Path(os.environ["CHILD_ROOT"])
    child.mkdir()
    (child / "test_child.py").write_text("""import pytest
@pytest.mark.real_weights
def test_real_weights():
    raise AssertionError('body reached')
""")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_child.py"],
        cwd=child, text=True, capture_output=True, timeout=30, check=False,
    )
    (child / "pytest.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "ExecutionPolicyRefusal" in result.stdout
    assert not Path(os.environ["OFFSHORE_DL_OWNERSHIP_COLLECTION"]).exists()
'''


def _measure(
    directory: Path,
    *,
    observe: bool = True,
    broken: bool = False,
    child: bool = False,
    claimed_pid: str | None = None,
    duplicate: bool = False,
    preexisting: bool = False,
    missing_manifest: bool = False,
    subtest_outcome: str | None = None,
) -> subprocess.CompletedProcess[str]:
    directory.mkdir()
    (directory / "test_surface.py").write_text(SURFACE, encoding="utf-8")
    (directory / "pytest.ini").write_text(
        "[pytest]\nmarkers = real_weights: separately authorized weights\n", encoding="utf-8"
    )
    manifest = directory / "partition.txt"
    manifest.write_text("deselect test_surface.py::test_deselected\n", encoding="utf-8")
    if broken:
        (directory / "test_broken.py").write_text(
            'raise ImportError("collection sentinel")\n', encoding="utf-8"
        )
    if child:
        (directory / "test_child_route.py").write_text(CHILD, encoding="utf-8")
    if subtest_outcome is not None:
        assertion = {
            "passed": "self.assertEqual(index, index)",
            "failed": "self.assertEqual(index, -1)",
            "skipped": 'self.skipTest("subtest skip sentinel")',
        }[subtest_outcome]
        (directory / "test_subtests.py").write_text(
            "import unittest\n"
            "class TestStorageShape(unittest.TestCase):\n"
            "    def test_variants(self):\n"
            "        for index in range(3):\n"
            '            with self.subTest("storage synthetic", variant=index):\n'
            f"                {assertion}\n",
            encoding="utf-8",
        )
    environment = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_PLUGINS": (
            "scripts.ci.pytest_execution_policy,scripts.ci.hosted_ci_collection"
        ),
        "OFFSHORE_DL_TEST_EXECUTION_POLICY": "synthetic-cpu",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OWNERSHIP_SOURCE_SHA": SOURCE,
        "OWNERSHIP_SOURCE_TREE": TREE,
        "PARTITION_MANIFEST": str(manifest),
        "LOADER_SENTINEL": str(directory / "loader-called"),
        "CHILD_ROOT": str(directory / "child"),
    }
    environment.pop("OFFSHORE_DL_OWNERSHIP_COLLECTION", None)
    environment.pop("OFFSHORE_DL_OWNERSHIP_COLLECTION_PID", None)
    if observe:
        environment["OFFSHORE_DL_OWNERSHIP_COLLECTION"] = str(directory / "collection.json")
    if claimed_pid is not None:
        environment["OFFSHORE_DL_OWNERSHIP_COLLECTION_PID"] = claimed_pid
    if preexisting:
        (directory / "collection.json").write_text("preserved original", encoding="utf-8")
    if missing_manifest:
        environment["PARTITION_MANIFEST"] = str(directory / "absent-manifest.txt")
    paths = ["--keep-duplicates", "test_surface.py", "test_surface.py"] if duplicate else ["."]
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "--continue-on-collection-errors", "--deselect=test_surface.py::test_deselected",
            "--junitxml=junit.xml", *paths,
        ],
        cwd=directory, env=environment, capture_output=True, text=True,
        timeout=45, check=False,
    )
    (directory / "pytest.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    return result


def _outcomes(path: Path) -> list[tuple[str, str]]:
    return sorted(
        (
            case.attrib["name"],
            "error" if case.find("error") is not None else "pass",
        )
        for case in ET.parse(path).iter("testcase")
    )


def test_observation_preserves_selection_outcomes_and_source_binding(tmp_path: Path) -> None:
    observed = _measure(tmp_path / "observed")
    control = _measure(tmp_path / "control", observe=False)
    assert observed.returncode == control.returncode == 1
    assert _outcomes(tmp_path / "observed/junit.xml") == _outcomes(tmp_path / "control/junit.xml")
    report = json.loads((tmp_path / "observed/collection.json").read_text())
    assert report == {
        "schema_version": 1,
        "origin": "same-measurement",
        "source_sha": SOURCE,
        "source_tree": TREE,
        "selection_manifest_sha256": hashlib.sha256(
            (tmp_path / "observed/partition.txt").read_bytes()
        ).hexdigest(),
        "selected_node_ids": [
            "test_surface.py::test_fake", "test_surface.py::test_marked",
            "test_surface.py::test_transitive",
        ],
        "deselected_node_ids": ["test_surface.py::test_deselected"],
        "model_required_node_ids": [
            "test_surface.py::test_marked", "test_surface.py::test_transitive",
        ],
        "collection_error_nodes": [],
        "collection_errors": 0,
        "collection_finished": True,
        "pytest_exit_code": 1,
        "binding_errors": [],
        "subtest_reports": [],
    }
    assert not (tmp_path / "observed/loader-called").exists()
    assert not (tmp_path / "control/collection.json").exists()


def test_collection_errors_remain_visible_with_selected_refusals(tmp_path: Path) -> None:
    result = _measure(tmp_path / "broken", broken=True)
    assert result.returncode == 1
    report = json.loads((tmp_path / "broken/collection.json").read_text())
    assert report["collection_finished"] is True
    assert report["collection_error_nodes"] == ["test_broken.py"]
    assert report["collection_errors"] == 1
    assert len(report["selected_node_ids"]) == 3
    assert len(list(ET.parse(tmp_path / "broken/junit.xml").iter("error"))) == 3
    assert "collection sentinel" in result.stdout
    assert not (tmp_path / "broken/loader-called").exists()


def test_child_inherits_refusal_without_overwriting_parent_collection(tmp_path: Path) -> None:
    result = _measure(tmp_path / "parent", child=True)
    assert result.returncode == 1
    report = json.loads((tmp_path / "parent/collection.json").read_text())
    assert len(report["selected_node_ids"]) == 4
    assert "test_child_route.py::test_child" in report["selected_node_ids"]
    assert "ExecutionPolicyRefusal" in (tmp_path / "parent/child/pytest.log").read_text()
    assert ("test_child", "pass") in _outcomes(tmp_path / "parent/junit.xml")


@pytest.mark.parametrize("claim", ["not-a-pid", "-1"])
def test_foreign_process_claim_is_inert(tmp_path: Path, claim: str) -> None:
    result = _measure(tmp_path / "foreign", claimed_pid=claim)
    assert result.returncode == 1
    assert not (tmp_path / "foreign/collection.json").exists()


def test_duplicate_identities_are_retained_for_validator_rejection(tmp_path: Path) -> None:
    result = _measure(tmp_path / "duplicate", duplicate=True)
    assert result.returncode == 1
    report = json.loads((tmp_path / "duplicate/collection.json").read_text())
    assert len(report["selected_node_ids"]) == 6
    assert report["selected_node_ids"].count("test_surface.py::test_fake") == 2
    assert report["deselected_node_ids"] == ["test_surface.py::test_deselected"] * 2


def test_existing_collection_output_is_never_overwritten(tmp_path: Path) -> None:
    result = _measure(tmp_path / "preexisting", preexisting=True)
    assert result.returncode != 0
    assert "FileExistsError" in result.stdout + result.stderr
    assert (tmp_path / "preexisting/collection.json").read_text() == "preserved original"


def test_missing_manifest_is_an_explicit_binding_error(tmp_path: Path) -> None:
    result = _measure(tmp_path / "missing", missing_manifest=True)
    assert result.returncode == 1
    report = json.loads((tmp_path / "missing/collection.json").read_text())
    assert report["selection_manifest_sha256"] is None
    assert len(report["binding_errors"]) == 1
    assert "cannot read selection manifest" in report["binding_errors"][0]
    assert len(report["selected_node_ids"]) == 3


@pytest.mark.parametrize("outcome", ["passed", "failed", "skipped"])
def test_subtest_reports_explain_junit_counts_without_new_node_ownership(
    tmp_path: Path, outcome: str
) -> None:
    result = _measure(tmp_path / "subtests", subtest_outcome=outcome)
    assert result.returncode == 1
    report = json.loads((tmp_path / "subtests/collection.json").read_text())
    node = "test_subtests.py::TestStorageShape::test_variants"
    assert report["selected_node_ids"].count(node) == 1
    assert report["subtest_reports"] == [
        {
            "node_id": node,
            "outcome": outcome,
            "when": "call",
            "context": {"message": "storage synthetic", "parameters": {"variant": str(index)}},
        }
        for index in range(3)
    ]
    suite = ET.parse(tmp_path / "subtests/junit.xml").getroot().find("testsuite")
    assert suite is not None
    cases = list(suite.iter("testcase"))
    if outcome == "passed":
        assert int(suite.attrib["tests"]) - len(cases) == len(report["subtest_reports"])
    else:
        tag = "failure" if outcome == "failed" else "skipped"
        assert len(list(suite.iter(tag))) >= 3
