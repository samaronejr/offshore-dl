from __future__ import annotations

import copy
import hashlib
import json
import linecache
import math
import os
import signal
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from inspect import unwrap
from pathlib import Path
from typing import TypedDict

import pytest

from tests import test_stage1_trial_segments as stage1

REPLAY_NAMES = (
    "test_a_b_multisegment_and_sigkill",
    "test_c_tell_checkpoint_crash",
    "test_d_pruned_resume_and_l_last_fold",
)
FROZEN_NAME = "test_frozen_reference_trace_agreement"


class Trial(TypedDict):
    number: int
    state: str
    params: dict[str, float]
    intermediate_values: dict[str, float]


class Section(TypedDict):
    trials: list[Trial]
    best_trial: dict[str, int]


def _synthetic_section() -> Section:
    return {
        "trials": [
            {"number": number, "state": "PRUNED" if number == 1 else "COMPLETE",
             "params": {"lr": 0.07321173243252596}, "intermediate_values": {"0": 0.5}}
            for number in range(30)
        ],
        "best_trial": {"number": 0},
    }


def _sentinel_process(
    section: Section, calls_path: Path | None = None,
) -> Callable[..., tuple[int, str]]:
    def process(
        root: Path, *, stop: str | None = None, env: dict[str, str] | None = None,
        kill_trial: int | None = None, mode: str = "segmented",
        kill_signal: int = signal.SIGKILL,
    ) -> tuple[int, str]:
        root.mkdir(parents=True, exist_ok=True)
        (root / "trace.json").write_text(json.dumps(section))
        if calls_path is not None:
            with calls_path.open("a") as stream:
                stream.write(json.dumps({"root": str(root), "mode": mode,
                                         "stop": stop, "kill_trial": kill_trial,
                                         "env": env}) + "\n")
        if kill_trial is not None:
            return -kill_signal, "controlled signal boundary"
        if env and env.get("STAGE1_FIXTURE_CRASH_AFTER_TELL"):
            return 86, "controlled tell boundary"
        return 0, "PAUSED" if stop else "controlled completed output"

    return process


def test_frozen_reference_digest_is_exact_and_changed_trace_is_rejected(tmp_path: Path) -> None:
    assert stage1.FROZEN_REFERENCE_SHA256 == (
        "0d1312c2ecbe927580ebf6e76196c3aa0a645e2e89329de755f1c02d0bdf311a"
    )
    trace = json.dumps(_synthetic_section()).encode()
    reference = stage1.PlainRun(root=tmp_path, trace_bytes=trace)
    with pytest.raises(AssertionError) as caught:
        stage1.test_frozen_reference_trace_agreement(reference)
    diagnostic, _end = json.JSONDecoder().raw_decode(str(caught.value))
    assert diagnostic["kind"] == "stage1_frozen_trace_mismatch"
    assert diagnostic["trace_utf8"].encode() == trace
    assert diagnostic["trace_sha256"] == hashlib.sha256(trace).hexdigest()
    assert reference.trace_bytes == trace


@pytest.mark.parametrize("attribute", ("root", "trace_bytes"))
def test_uninterrupted_reference_is_immutable(tmp_path: Path, attribute: str) -> None:
    reference = stage1.PlainRun(root=tmp_path, trace_bytes=b"original")
    with pytest.raises(FrozenInstanceError):
        setattr(reference, attribute, b"changed")
    assert reference == stage1.PlainRun(root=tmp_path, trace_bytes=b"original")


def test_replay_sections_are_independent(tmp_path: Path) -> None:
    trace = json.dumps(_synthetic_section()).encode()
    reference = stage1.PlainRun(root=tmp_path, trace_bytes=trace)
    first = unwrap(stage1.plain)(reference)
    second = unwrap(stage1.plain)(reference)
    first["trials"][0]["params"]["lr"] = 99
    first["best_trial"]["number"] = 29
    assert second == _synthetic_section()
    assert unwrap(stage1.plain)(reference) == second
    assert reference.trace_bytes == trace


@pytest.mark.parametrize("scenario", REPLAY_NAMES)
@pytest.mark.parametrize("mutation", (
    "parameter", "one_representable_step", "trial_identity", "state",
    "order", "winner", "missing_trial", "extra_trial",
))
def test_actual_replay_assertion_rejects_changed_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str, mutation: str,
) -> None:
    reference = _synthetic_section()
    original = stage1.canonical_section(reference)
    candidate = copy.deepcopy(reference)
    if mutation == "parameter":
        candidate["trials"][0]["params"]["lr"] = 0.2
    elif mutation == "one_representable_step":
        value = candidate["trials"][0]["params"]["lr"]
        candidate["trials"][0]["params"]["lr"] = math.nextafter(value, math.inf)
        assert candidate["trials"][0]["params"]["lr"] != value
    elif mutation == "trial_identity":
        candidate["trials"][0]["number"] = 99
    elif mutation == "state":
        candidate["trials"][0]["state"] = "RUNNING"
    elif mutation == "order":
        candidate["trials"][0], candidate["trials"][1] = candidate["trials"][1], candidate["trials"][0]
    elif mutation == "winner":
        candidate["best_trial"]["number"] = 29
    elif mutation == "missing_trial":
        candidate["trials"].pop()
    elif mutation == "extra_trial":
        candidate["trials"].append(copy.deepcopy(candidate["trials"][-1]))
    else:
        raise AssertionError(f"unhandled mutation: {mutation}")
    monkeypatch.setattr(stage1, "fixture_process", _sentinel_process(candidate))
    with pytest.raises(AssertionError) as caught:
        getattr(stage1, scenario)(tmp_path, reference)
    last = caught.traceback[-1]
    assert last.name == scenario
    assert "canonical_section" in linecache.getline(str(last.path), last.lineno + 1)
    assert stage1.canonical_section(reference) == original


def test_historical_failure_does_not_block_original_replay_bodies(tmp_path: Path) -> None:
    plugin = tmp_path / "stage1_contract_sentinels.py"
    plugin.write_text('''import os
from pathlib import Path
import pytest
from tests import test_stage1_trial_segments as stage1
from tests.test_stage1_replay_contract import _sentinel_process, _synthetic_section

@pytest.fixture(scope="module", autouse=True)
def controlled_fixture_process():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stage1, "fixture_process", _sentinel_process(
            _synthetic_section(), Path(os.environ["STAGE1_CONTRACT_CALLS"])))
        yield
''')
    calls_path = tmp_path / "sentinel-calls.jsonl"
    junit_path = tmp_path / "child-junit.xml"
    environment = {
        **os.environ,
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "",
        "OFFSHORE_DL_TEST_EXECUTION_POLICY": "synthetic-cpu",
        "PYTEST_PLUGINS": "scripts.ci.pytest_execution_policy",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join((str(tmp_path), str(stage1.REPO / "src"), str(stage1.REPO))),
        "STAGE1_CONTRACT_CALLS": str(calls_path),
    }
    nodes = [f"tests/test_stage1_trial_segments.py::{name}" for name in (FROZEN_NAME, *REPLAY_NAMES)]
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "-p", "stage1_contract_sentinels", f"--junitxml={junit_path}",
               f"--basetemp={tmp_path / 'child-outputs'}", *nodes]
    completed = subprocess.run(command, cwd=stage1.REPO, env=environment, capture_output=True,
                               text=True, timeout=120, check=False)
    (tmp_path / "child-pytest.log").write_text(completed.stdout + completed.stderr)
    (tmp_path / "child-command.json").write_text(json.dumps(command))
    assert completed.returncode == 1, completed.stdout + completed.stderr
    cases = {case.attrib["name"]: case for case in ET.parse(junit_path).iter("testcase")}
    assert set(cases) == {FROZEN_NAME, *REPLAY_NAMES}
    assert len(cases[FROZEN_NAME].findall("failure")) == 1
    assert "stage1_frozen_trace_mismatch" in (cases[FROZEN_NAME].findall("failure")[0].text or "")
    for name in REPLAY_NAMES:
        assert not any(child.tag in {"failure", "error", "skipped"} for child in cases[name])
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert len(calls) == 14
    assert sum(call["mode"] == "plain" for call in calls) == 1
    assert len({call["root"] for call in calls}) == 4
    assert any(call["kill_trial"] == 12 for call in calls)
    assert any(call["env"] == {"STAGE1_FIXTURE_CRASH_AFTER_TELL": "12"} for call in calls)
    assert any(call["stop"] == "FOLD_DONE:28:4" for call in calls)
