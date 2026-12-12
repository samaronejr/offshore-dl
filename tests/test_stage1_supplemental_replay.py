from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ci import stage1_same_runtime_replay as replay


@pytest.fixture
def safe_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in replay.CONTROLS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(replay.REPO / "src"), str(replay.REPO))))


def synthetic_helpers(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    section = {
        "trials": [{"number": number, "state": "PRUNED" if number == 1 else "COMPLETE"}
                   for number in range(30)],
        "best_trial": {"number": 4},
    }
    helpers = SimpleNamespace()
    helpers.__file__ = str(replay.REPO / "tests/test_stage1_trial_segments.py")
    helpers.COMMAND = [sys.executable, "tests/stage1_fixture/run_fixture.py"]
    helpers.RECEIPTS = []

    def fixture_process(root: Path, *, mode: str) -> tuple[int, str]:
        assert mode == "plain"
        root.mkdir()
        helpers.RECEIPTS.append({"command": helpers.COMMAND, "returncode": 0})
        return 0, "synthetic process output"

    def forbidden_plain(*_args: object) -> None:
        pytest.fail("frozen plain fixture must never be called")

    def scenario(root: Path, plain: dict[str, object]) -> None:
        assert plain == section
        root.mkdir()
        helpers.RECEIPTS.append({"scenario": root.name, "returncode": 0})

    helpers.fixture_process = fixture_process
    helpers.plain = forbidden_plain
    helpers.trial_section = lambda _root: copy.deepcopy(section)
    helpers.canonical_section = lambda value: json.dumps(value, sort_keys=True).encode()
    for _label, name in replay.SCENARIOS:
        setattr(helpers, name, scenario)
    monkeypatch.setattr(replay, "_load_helpers", lambda: helpers)
    identity = {"executable": sys.executable, "interpreter_sha256": "controlled",
                "packages": {}, "source_sha256": {}, "controls": replay.CONTROLS}
    monkeypatch.setattr(replay, "_runtime_identity", lambda: identity)
    monkeypatch.setattr(replay, "_fresh_child_identity", lambda _destination: identity.copy())
    return helpers


@pytest.mark.usefixtures("safe_environment")
def test_supplemental_success_is_not_historical_acceptance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    synthetic_helpers(monkeypatch)
    destination = tmp_path / "fresh"
    assert replay.run(destination) == 0
    report = json.loads((destination / "supplemental-replay.json").read_text())
    assert report["status"] == "passed"
    assert report["kind"] == "supplemental_same_runtime_replay"
    assert report["historical_frozen_oracle_evaluated"] is False
    assert report["required_original_tests_satisfied"] is False
    assert report["scientific_acceptance"] is False
    assert [row["scenario"] for row in report["scenarios"]] == [label for label, _name in replay.SCENARIOS]
    assert all(row["status"] == "passed" for row in report["scenarios"])
    assert all(row["summary"]["terminal_trials"] == 30 for row in report["scenarios"])
    assert len(json.loads((destination / "fixture-process-receipts.json").read_text())) == 4


@pytest.mark.usefixtures("safe_environment")
@pytest.mark.parametrize("key,value", [
    ("HF_HUB_OFFLINE", "0"), ("TRANSFORMERS_OFFLINE", "0"),
    ("CUDA_VISIBLE_DEVICES", "0"), ("OFFSHORE_DL_TEST_EXECUTION_POLICY", ""),
    ("STAGE1_FIXTURE_CRASH_AFTER_TELL", "12"), ("STAGE1_FIXTURE_UNKNOWN", ""),
    ("PYTHONPATH", "/unrelated/source"),
])
def test_contaminated_environment_refused_before_outputs_or_imports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str, value: str,
) -> None:
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(replay, "_runtime_identity", lambda: pytest.fail("imported backend before refusal"))
    with pytest.raises(RuntimeError, match="supplemental_replay_"):
        replay.run(tmp_path / "refused")
    assert not (tmp_path / "refused").exists()


@pytest.mark.usefixtures("safe_environment")
def test_occupied_destination_preserved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sentinel = tmp_path / "original"
    sentinel.write_bytes(b"untouched")
    monkeypatch.setattr(replay, "_runtime_identity", lambda: pytest.fail("imported before destination guard"))
    with pytest.raises(FileExistsError):
        replay.run(tmp_path)
    assert sentinel.read_bytes() == b"untouched"
    assert list(tmp_path.iterdir()) == [sentinel]


@pytest.mark.usefixtures("safe_environment")
def test_changed_trial_section_fails_and_preserves_receipts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    helpers = synthetic_helpers(monkeypatch)
    original = helpers.trial_section

    def changed(root: Path) -> dict[str, object]:
        section = original(root)
        if root.name != "fresh-uninterrupted":
            section["best_trial"] = {"number": 5}
        return section

    helpers.trial_section = changed
    destination = tmp_path / "changed"
    assert replay.run(destination) == 1
    report = json.loads((destination / "supplemental-replay.json").read_text())
    assert report["error_type"] == "AssertionError"
    assert report["error"] == "supplemental trial section differs"
    assert len(report["scenarios"]) == 1
    assert report["scenarios"][0]["status"] == "failed"
    assert report["status"] == "failed"
    assert len(json.loads((destination / "fixture-process-receipts.json").read_text())) == 2
    assert "AssertionError" in (destination / "failure-traceback.txt").read_text()


@pytest.mark.usefixtures("safe_environment")
def test_timeout_is_failed_and_partial_bytes_are_retained(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    helpers = synthetic_helpers(monkeypatch)

    def timed_out(_root: Path, _plain: dict[str, object]) -> None:
        raise subprocess.TimeoutExpired([sys.executable, "controlled-test"], 120,
                                        output=b"partial stdout", stderr=b"partial stderr")

    setattr(helpers, replay.SCENARIOS[0][1], timed_out)
    destination = tmp_path / "timeout"
    assert replay.run(destination) == 1
    report = json.loads((destination / "supplemental-replay.json").read_text())
    assert report["status"] == "failed"
    assert report["error_type"] == "TimeoutExpired"
    assert report["timeout_seconds"] == 120
    assert (destination / "timeout.stdout").read_bytes() == b"partial stdout"
    assert (destination / "timeout.stderr").read_bytes() == b"partial stderr"
    assert len(json.loads((destination / "fixture-process-receipts.json").read_text())) == 1


@pytest.mark.usefixtures("safe_environment")
def test_child_identity_mismatch_refuses_fixture_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    helpers = synthetic_helpers(monkeypatch)
    helpers.fixture_process = lambda *_args, **_kwargs: pytest.fail("fixture ran with mismatched child")
    child = replay._runtime_identity().copy()
    child["interpreter_sha256"] = "different-child"
    monkeypatch.setattr(replay, "_fresh_child_identity", lambda _destination: child)
    destination = tmp_path / "different-child"
    assert replay.run(destination) == 1
    report = json.loads((destination / "supplemental-replay.json").read_text())
    assert report["error"] == "interpreter_sha256"
    assert report["scenarios"] == []
    assert report["historical_frozen_oracle_evaluated"] is False
