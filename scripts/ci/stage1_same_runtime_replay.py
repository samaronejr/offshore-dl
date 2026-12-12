"""Supplemental replay diagnostics; the frozen historical oracle is not evaluated."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import traceback
from collections import Counter
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[2]
CONTROLS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "OFFSHORE_DL_TEST_EXECUTION_POLICY": "synthetic-cpu",
}
SCENARIOS = (
    ("multisegment_sigkill", "test_a_b_multisegment_and_sigkill"),
    ("tell_checkpoint_crash", "test_c_tell_checkpoint_crash"),
    ("pruned_resume_last_fold", "test_d_pruned_resume_and_l_last_fold"),
)


def _guard_environment() -> None:
    for key, expected in CONTROLS.items():
        if os.environ.get(key) != expected:
            raise RuntimeError(f"supplemental_replay_policy_refusal: {key} must equal {expected!r}")
    inherited = sorted(key for key in os.environ if key.startswith("STAGE1_FIXTURE_"))
    if inherited:
        raise RuntimeError(f"supplemental_replay_control_contamination: {inherited}")
    roots = os.pathsep.join((str(REPO / "src"), str(REPO)))
    if os.environ.get("PYTHONPATH") != roots:
        raise RuntimeError(f"supplemental_replay_source_refusal: PYTHONPATH must equal {roots!r}")
    if sys.flags.optimize:
        raise RuntimeError("supplemental_replay_policy_refusal: assertions must be enabled")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _runtime_identity() -> dict[str, Any]:
    _guard_environment()
    modules = {name: import_module(name) for name in ("numpy", "optuna", "torch")}
    segments = import_module("offshore_dl.training.stage1_segments")
    assert segments.__file__ is not None
    segment_path = Path(segments.__file__).resolve()
    if segment_path != REPO / "src/offshore_dl/training/stage1_segments.py":
        raise RuntimeError(f"supplemental_replay_source_refusal: {segment_path}")
    torch = modules["torch"]
    if torch.cuda.is_available():
        raise RuntimeError("supplemental_replay_policy_refusal: CUDA is available")
    sources = (
        "scripts/ci/stage1_same_runtime_replay.py",
        "tests/test_stage1_trial_segments.py",
        "tests/stage1_fixture/fixture.py",
        "tests/stage1_fixture/run_fixture.py",
        "src/offshore_dl/training/stage1_segments.py",
    )
    return {
        "executable": sys.executable,
        "interpreter_sha256": _sha(Path(sys.executable)),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {name: {"version": module.__version__, "path": module.__file__}
                     for name, module in modules.items()},
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "cuda_available": False,
        "source_sha256": {name: _sha(REPO / name) for name in sources},
        "controls": {key: os.environ[key] for key in CONTROLS},
    }


def _fresh_child_identity(destination: Path) -> dict[str, Any]:
    command = [sys.executable, "-m", "scripts.ci.stage1_same_runtime_replay", "--runtime-identity"]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(REPO / "src"), str(REPO)))}
    completed = subprocess.run(command, check=False, cwd=REPO, env=environment,
                               capture_output=True, timeout=60)
    (destination / "runtime-child.stdout").write_bytes(completed.stdout)
    (destination / "runtime-child.stderr").write_bytes(completed.stderr)
    _write_json(destination / "runtime-child-receipt.json", {
        "command": command, "cwd": str(REPO), "returncode": completed.returncode,
        "PYTHONPATH": environment["PYTHONPATH"], "timeout_seconds": 60,
        "role": "fresh preflight child; fixture children are separately invoked by the reused helper",
    })
    if completed.returncode != 0:
        raise RuntimeError(f"supplemental_replay_child_preflight_failed: {completed.returncode}")
    return json.loads(completed.stdout)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _section_summary(section: dict[str, Any]) -> dict[str, Any]:
    trials = section["trials"]
    assert len(trials) == 30, "supplemental trial count differs"
    assert [trial["number"] for trial in trials] == list(range(30)), "supplemental trial identity differs"
    assert all(trial["state"] in {"COMPLETE", "PRUNED"} for trial in trials), "unfinished or failed trial"
    assert any(trial["state"] == "PRUNED" for trial in trials), "pruning was not exercised"
    return {"terminal_trials": len(trials), "states": dict(Counter(trial["state"] for trial in trials)),
            "trial_numbers": [trial["number"] for trial in trials], "winner": section["best_trial"]}


def _load_helpers() -> ModuleType:
    return import_module("tests.test_stage1_trial_segments")


def run(destination: Path) -> int:
    _guard_environment()
    destination.mkdir(parents=False, exist_ok=False)
    report: dict[str, Any] = {
        "kind": "supplemental_same_runtime_replay",
        "status": "running",
        "historical_frozen_oracle_evaluated": False,
        "required_original_tests_satisfied": False,
        "scientific_acceptance": False,
        "scenarios": [],
    }
    helpers = None
    receipt_start = 0
    _write_json(destination / "supplemental-replay.json", report)
    try:
        report["parent_runtime"] = _runtime_identity()
        report["fresh_child_runtime"] = _fresh_child_identity(destination)
        for key in ("executable", "interpreter_sha256", "packages", "source_sha256", "controls"):
            assert report["parent_runtime"][key] == report["fresh_child_runtime"][key], key
        helpers = _load_helpers()
        assert helpers.__file__ is not None
        assert Path(helpers.__file__).resolve() == REPO / "tests/test_stage1_trial_segments.py"
        assert helpers.COMMAND == [sys.executable, "tests/stage1_fixture/run_fixture.py"]
        receipt_start = len(helpers.RECEIPTS)
        plain_root = destination / "fresh-uninterrupted"
        report["active_scenario"] = "fresh_uninterrupted"
        report["fixture_command_prefix"] = helpers.COMMAND
        report["fixture_process_timeout_seconds"] = 120
        _write_json(destination / "supplemental-replay.json", report)
        code, output = helpers.fixture_process(plain_root, mode="plain")
        assert code == 0, output
        section = helpers.trial_section(plain_root)
        expected = helpers.canonical_section(section)
        report["uninterrupted"] = _section_summary(section)
        report["trial_section_sha256"] = hashlib.sha256(expected).hexdigest()
        for label, callable_name in SCENARIOS:
            row: dict[str, Any] = {"scenario": label, "status": "running"}
            report["scenarios"].append(row)
            report["active_scenario"] = label
            _write_json(destination / "supplemental-replay.json", report)
            root = destination / label
            getattr(helpers, callable_name)(root, section)
            actual = helpers.trial_section(root)
            assert helpers.canonical_section(actual) == expected, "supplemental trial section differs"
            row.update(status="passed", summary=_section_summary(actual))
        report["status"] = "passed"
        return 0
    except Exception as error:
        logging.getLogger(__name__).exception("Supplemental replay failed; see the preserved diagnostic receipt")
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        if report["scenarios"] and report["scenarios"][-1]["status"] == "running":
            report["scenarios"][-1]["status"] = "failed"
        if isinstance(error, subprocess.TimeoutExpired):
            report["timeout_command"] = error.cmd
            report["timeout_seconds"] = error.timeout
            for label, data in (("stdout", error.stdout), ("stderr", error.stderr)):
                if data is not None:
                    (destination / f"timeout.{label}").write_bytes(data.encode() if isinstance(data, str) else data)
        (destination / "failure-traceback.txt").write_text(traceback.format_exc())
        return 1
    finally:
        if helpers is not None:
            _write_json(destination / "fixture-process-receipts.json", helpers.RECEIPTS[receipt_start:])
        _write_json(destination / "supplemental-replay.json", report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--destination", type=Path)
    group.add_argument("--runtime-identity", action="store_true")
    args = parser.parse_args(argv)
    if args.runtime_identity:
        print(json.dumps(_runtime_identity(), sort_keys=True, allow_nan=False))
        return 0
    return run(args.destination.absolute())


if __name__ == "__main__":
    raise SystemExit(main())
