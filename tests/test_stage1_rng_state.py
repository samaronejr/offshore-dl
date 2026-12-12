"""Fresh-process state equivalence oracle; also executable for manual trace QA."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import TypedDict, cast
from unittest.mock import patch

import numpy as np
import optuna
import pytest
import torch

from offshore_dl.training.stage1_claim_contract import Stage1ClaimError
from offshore_dl.training.stage1_rng_state import (
    capture_rng_state,
    open_study_from_snapshot,
    pickle_sampler,
    reconstruct_running_trial,
    restore_rng_state,
    unpickle_sampler,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
PROBES = (
    "rng", "cuda_mismatch", "cuda_streams", "version_pickle", "version_unpickle",
    "sampler_random_bytes", "sampler_empty", "sampler_wrong_type",
    "pickle_wrong_type", "rng_truncated", "rng_schema", "reconstruction",
    "stale_observations",
)


class TrialTrace(TypedDict):
    number: int
    params: dict[str, object]
    state: str
    intermediate_values: dict[int, float]
    value: float | None


TraceResults = tuple[dict[str, list[TrialTrace]], dict[str, str]]


def _draw() -> tuple[float, float, list[float]]:
    tensor = torch.rand(3)
    return random.random(), float(np.random.rand()), [float(x.item()) for x in tensor]


def _trace(study: optuna.Study) -> list[TrialTrace]:
    return [
        {"number": t.number, "params": t.params, "state": t.state.name,
         "intermediate_values": t.intermediate_values, "value": t.value}
        for t in study.trials
    ]


def _dump(path: Path, payload: list[TrialTrace]) -> None:
    _ = path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")


def _new_study(db: Path) -> optuna.Study:
    return optuna.create_study(
        study_name="roundtrip", storage=f"sqlite:///{db}", direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42), pruner=optuna.pruners.MedianPruner(),
    )


def _snapshot(root: Path, study: optuna.Study, db: Path) -> None:
    _ = (root / "sampler.pkl").write_bytes(pickle_sampler(study.sampler))
    _ = (root / "rng.pkl").write_bytes(capture_rng_state())
    with sqlite3.connect(db) as src, sqlite3.connect(root / "snapshot.db") as dst:
        src.backup(dst)


def _contaminate(study: optuna.Study) -> None:
    stale = study.ask()
    _ = stale.suggest_float("x", -3, 3)
    _ = study.tell(stale, -999999)
    study.ask().set_user_attr("stale", True)
    study.set_user_attr("stale", True)


def run_trace(mode: str, root: Path, out: Path) -> None:
    """A/B/D initialize once; C/E/N restore without seeding any RNG."""
    root.mkdir(parents=True, exist_ok=True)
    db = root / "live.db"
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    torch.set_num_threads(1)
    active = None
    if mode in ("A", "B", "D"):
        random.seed(42)
        np.random.seed(42)
        _ = torch.manual_seed(42)
        study = _new_study(db)
        start = 0
    else:
        # The checkpoint-store caller owns replacement; open_study only loads it.
        with sqlite3.connect(db) as live:
            before = cast(int, live.execute("SELECT COUNT(*) FROM trials").fetchone()[0])
        _ = shutil.copyfile(root / "snapshot.db", root / "restore.tmp")
        os.replace(root / "restore.tmp", db)
        sampler = (root / "sampler.pkl").read_bytes()
        if mode == "N":
            sampler = pickle_sampler(optuna.samplers.TPESampler(seed=42))
        study = open_study_from_snapshot(db, "roundtrip", sampler)
        expected_count = 13 if mode == "E" else 12
        assert len(study.trials) == expected_count
        assert before > expected_count
        assert "stale" not in study.user_attrs
        assert not any(t.user_attrs.get("stale") for t in study.trials)
        print(f"STALE_DISCARDED {before}->{expected_count}")
        if mode == "E":
            frozen = study.trials[-1]
            count = len(study.trials)
            # FrozenTrial._trial_id is the id accepted by the public Trial constructor.
            active = reconstruct_running_trial(study, frozen._trial_id)
            assert len(study.trials) == count
            assert active.number == 12 and active.params == frozen.params
            print(f"NO_PHANTOM {count}->{len(study.trials)}")
        restore_rng_state((root / "rng.pkl").read_bytes())
        start = 12
    end = 12 if mode == "B" else 30
    for number in range(start, end):
        trial = active if active is not None else study.ask()
        assert trial.number == number
        x = trial.suggest_float("x", -3, 3)
        y = trial.suggest_int("y", 1, 9)
        category = trial.suggest_categorical("category", ["a", "b", "c"])
        first_fold = 2 if active is not None else 0
        active = None
        prune = False
        value = 0.0
        for fold in range(first_fold, 5):
            py, np_value, tensor = _draw()
            value = x * x + y / 20 + ["a", "b", "c"].index(category) / 10
            value += (py + np_value + sum(tensor)) / 100
            value += 100 if number == 5 else 0
            trial.report(value, fold)
            prune = trial.should_prune()
            if mode == "D" and number == 12 and fold == 1:
                _snapshot(root, study, db)
                _dump(out, _trace(study))
                _contaminate(study)
                print("D SNAPSHOT trial=12 reports=2")
                return
        # All five reports are persisted even for PRUNED trials in this oracle.
        if prune:
            _ = study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        else:
            _ = study.tell(trial, value)
    _dump(out, _trace(study))
    if mode == "B":
        _snapshot(root, study, db)
        _contaminate(study)
    print(f"{mode} TRACE trials={len(cast(list[TrialTrace], json.loads(out.read_text())))}")


def run_probe(name: str, root: Path) -> None:
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    if name == "rng":
        state = capture_rng_state()
        expected = _draw()
        _ = _draw()
        restore_rng_state(state)
        assert _draw() == expected
        assert set(cast(dict[str, object], pickle.loads(state))) == {
            "python", "numpy", "torch_cpu", "torch_cuda", "cuda_device_count",
        }
    elif name == "cuda_streams":
        states = [torch.tensor([1, 2], dtype=torch.uint8), torch.tensor([3], dtype=torch.uint8)]
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "device_count", return_value=2), \
             patch.object(torch.cuda, "get_rng_state_all", return_value=states), \
             patch.object(torch.cuda, "set_rng_state_all") as setter:
            blob = capture_rng_state()
            restore_rng_state(blob)
            assert setter.call_args is not None
            restored = cast(list[torch.Tensor], setter.call_args.args[0])
            assert all(torch.equal(a, b) for a, b in zip(states, restored, strict=True))
    elif name == "cuda_mismatch":
        saved = cast(dict[str, object], pickle.loads(capture_rng_state()))
        saved["cuda_device_count"] = cast(int, saved["cuda_device_count"]) + 1
        with patch.object(random, "setstate") as setter:
            with pytest.raises(Stage1ClaimError) as caught:
                restore_rng_state(pickle.dumps(saved))
            assert caught.value.code == "rng_device_mismatch"
            setter.assert_not_called()
    elif name.startswith("version_"):
        sampler = optuna.samplers.TPESampler(seed=42)
        blob = pickle_sampler(sampler)
        with patch.object(optuna, "__version__", "0.0.0"):
            with pytest.raises(Stage1ClaimError) as caught:
                if name == "version_pickle":
                    _ = pickle_sampler(sampler)
                else:
                    _ = unpickle_sampler(blob)
            assert caught.value.code == "sampler_state"
    elif name.startswith("sampler_") or name == "pickle_wrong_type":
        blobs = {"sampler_random_bytes": b"\x91not-a-pickle\xff", "sampler_empty": b"",
                 "sampler_wrong_type": pickle.dumps(optuna.samplers.RandomSampler(seed=42))}
        with pytest.raises(Stage1ClaimError) as caught:
            if name == "pickle_wrong_type":
                _ = pickle_sampler(optuna.samplers.RandomSampler(seed=42))
            else:
                _ = unpickle_sampler(blobs[name])
        assert caught.value.code == "sampler_state"
    elif name.startswith("rng_"):
        blob = capture_rng_state()[:20] if name == "rng_truncated" else pickle.dumps({})
        with pytest.raises(Stage1ClaimError) as caught:
            restore_rng_state(blob)
        assert caught.value.code == "rng_state"
    elif name == "reconstruction":
        study = _new_study(root / "trials.db")
        trial = study.ask()
        _ = trial.suggest_float("x", 0, 1)
        trial.report(0.5, 0)
        trial.set_user_attr("kept", [1, 2])
        frozen = study.trials[0]
        # FrozenTrial._trial_id is the id accepted by the public Trial constructor.
        trial_id = frozen._trial_id
        sampler_before = pickle_sampler(study.sampler)
        rng_before = capture_rng_state()
        continuation = _draw()
        restore_rng_state(rng_before)
        rebuilt = reconstruct_running_trial(study, trial_id)
        assert _draw() == continuation
        assert pickle_sampler(study.sampler) == sampler_before
        assert len(study.trials) == 1
        assert rebuilt.params == trial.params and rebuilt.user_attrs == trial.user_attrs
        foreign = optuna.create_study(storage=f"sqlite:///{root / 'trials.db'}", study_name="foreign")
        for target, ident in ((foreign, trial_id), (study, trial_id + 999)):
            with pytest.raises(Stage1ClaimError) as caught:
                _ = reconstruct_running_trial(target, ident)
            assert caught.value.code == "foreign_trial"
        _ = study.tell(trial, 0.5)
        with pytest.raises(Stage1ClaimError) as caught:
            _ = reconstruct_running_trial(study, trial_id)
        assert caught.value.code == "transient_trial"
    elif name == "stale_observations":
        db = root / "observations.db"
        study = _new_study(db)
        for i in range(12):
            trial = study.ask()
            _ = trial.suggest_float("x", -3, 3)
            _ = study.tell(trial, float(i))
        sampler_before_tell = pickle_sampler(study.sampler)
        trial = study.ask()
        _ = trial.suggest_float("x", -3, 3)
        _ = study.tell(trial, -999)
        expected = _trace(study)
        restored = open_study_from_snapshot(db, "roundtrip", sampler_before_tell)
        assert _trace(restored) == expected
        assert restored.best_trial.number == 12
        assert restored.ask().number == 13
        print("OBSERVATIONS_FROM_DB newest_best_trial=12 next_trial=13")
    else:
        raise AssertionError(name)
    print(f"PASS {name}")


def _child(*args: str | Path) -> str:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True, text=True, timeout=90, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize("probe", PROBES)
def test_state_probe_in_fresh_process(probe: str, tmp_path: Path) -> None:
    assert f"PASS {probe}" in _child("--probe", probe, "--root", tmp_path)


@pytest.fixture(scope="module")
def traces(tmp_path_factory: pytest.TempPathFactory) -> TraceResults:
    root = tmp_path_factory.mktemp("stage1-rng-traces")
    outputs: dict[str, str] = {}
    for mode, lane in (("A", "plain"), ("B", "trial"), ("C", "trial"),
                       ("D", "fold"), ("E", "fold"), ("N", "trial")):
        outputs[mode] = _child("--mode", mode, "--root", root / lane,
                               "--out", root / f"{mode}.json")
    return {
        mode: cast(list[TrialTrace], json.loads((root / f"{mode}.json").read_text()))
        for mode in outputs
    }, outputs


def test_trial_boundary_bit_identical(traces: TraceResults) -> None:
    data, output = traces
    assert data["A"] == data["C"]
    assert data["B"] == data["A"][:12]
    assert [row["number"] for row in data["A"]] == list(range(30))
    assert all(len(row["intermediate_values"]) == 5 for row in data["A"])
    assert data["A"][5]["state"] == "PRUNED"
    assert "STALE_DISCARDED 14->12" in output["C"]


def test_fold_boundary_bit_identical_without_phantom_trial(traces: TraceResults) -> None:
    data, output = traces
    assert data["A"] == data["E"]
    assert data["D"][:12] == data["A"][:12]
    assert data["D"][12]["state"] == "RUNNING"
    assert len(data["D"][12]["intermediate_values"]) == 2
    assert "NO_PHANTOM 13->13" in output["E"]
    assert "STALE_DISCARDED 15->13" in output["E"]


def test_fresh_sampler_negative_control_diverges_after_startup(traces: TraceResults) -> None:
    data, _ = traces
    assert data["A"][:12] == data["N"][:12]
    assert data["A"][10:] != data["N"][10:]
    assert data["A"][12]["params"] != data["N"][12]["params"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--mode", choices=("A", "B", "C", "D", "E", "N"))
    _ = parser.add_argument("--probe", choices=PROBES)
    _ = parser.add_argument("--root", type=Path, required=True)
    _ = parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = cast(Path, args.root)
    probe = cast(str | None, args.probe)
    mode = cast(str | None, args.mode)
    out = cast(Path | None, args.out)
    root.mkdir(parents=True, exist_ok=True)
    if probe:
        run_probe(probe, root)
    else:
        assert mode and out
        run_trace(mode, root, out)
