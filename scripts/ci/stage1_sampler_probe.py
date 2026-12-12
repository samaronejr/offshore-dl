from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import logging
import os
import platform
import sqlite3
import sys
from contextlib import redirect_stdout
from importlib import import_module, metadata
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import optuna
import torch

from scripts.ci._stage1_sampler_observation import ObservationRecorder, observed_sampler

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / "tests/stage1_fixture/sampler_history.json"
EXPECTED_INTERPRETER_VERSION = (3, 11)
REQUIRED_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "OFFSHORE_DL_TEST_EXECUTION_POLICY": "synthetic-cpu",
}
SAMPLER_SOURCE_PATHS = (
    "samplers/_tpe/sampler.py",
    "samplers/_tpe/parzen_estimator.py",
    "samplers/_tpe/probability_distributions.py",
    "samplers/_tpe/_truncnorm.py",
    "samplers/_tpe/_erf.py",
    "samplers/_random.py",
    "study/_optimize.py",
    "trial/_trial.py",
)


class ProbeContractError(ValueError):
    pass


class DistributionDefinition(TypedDict):
    type: str
    low: float
    high: float
    log: NotRequired[bool]


class TrialRecord(TypedDict):
    number: int
    params: dict[str, float | int]
    state: str
    intermediate_values: dict[str, float]
    value: float | None


class ParameterRecord(TypedDict):
    number: int
    params: dict[str, float | int]


class HistoryInput(TypedDict):
    format_version: int
    suggestion_order: list[str]
    search_space: dict[str, DistributionDefinition]
    fixture_source_sha256: str
    trials: list[TrialRecord]
    hosted_parameter_sequence: list[ParameterRecord]
    direction: str


class ReplayResult(TypedDict):
    trials: list[TrialRecord]
    best_trial: int
    parameter_bits: list[dict[str, str | int]]
    events: list[dict[str, object]]
    rng_snapshots: list[dict[str, object]]
    sqlite_reopen_bits_equal: bool
    json_roundtrip_bits_equal: bool


def canonical_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameter_bits(params: dict[str, float | int]) -> dict[str, str | int]:
    return {name: value.hex() if isinstance(value, float) else value for name, value in params.items()}


def rng_state(sampler: optuna.samplers.TPESampler) -> dict[str, object]:
    def describe(rng: np.random.RandomState) -> dict[str, object]:
        algorithm, keys, position, has_gaussian, cached_gaussian = rng.get_state()
        if not isinstance(keys, np.ndarray) or not isinstance(cached_gaussian, float):
            raise ProbeContractError("unexpected MT19937 state representation")
        state = {
            "algorithm": algorithm,
            "keys": keys.tolist(),
            "position": position,
            "has_gaussian": has_gaussian,
            "cached_gaussian_hex": cached_gaussian.hex(),
        }
        return {"sha256": hashlib.sha256(canonical_bytes(state)).hexdigest(), **state}
    return {
        "tpe": describe(sampler._rng.rng),
        "startup": describe(sampler._random_sampler._rng.rng),
    }


def validate_environment() -> None:
    for name, expected in REQUIRED_ENVIRONMENT.items():
        if os.environ.get(name) != expected:
            raise ProbeContractError(f"required execution setting {name}={expected!r}")
    if sys.version_info[:2] != EXPECTED_INTERPRETER_VERSION:
        raise ProbeContractError("diagnostic requires the approved CPython 3.11 runtime")
    if os.environ.get("PYTHONPATH") != os.pathsep.join((str(ROOT / "src"), str(ROOT))):
        raise ProbeContractError("diagnostic requires explicit candidate source/import roots")
    if sys.flags.optimize:
        raise ProbeContractError("diagnostic requires assertions enabled")
    if optuna.__version__ != "4.9.0" or np.__version__ != "2.3.5":
        raise ProbeContractError("diagnostic requires unchanged Optuna 4.9.0 and NumPy 2.3.5")
    if str(torch.__version__) != "2.5.1+cpu" or torch.cuda.is_available():
        raise ProbeContractError("diagnostic requires the unchanged CPU-only Torch backend")
    if any(name.startswith("STAGE1_FIXTURE_") for name in os.environ):
        raise ProbeContractError("inherited Stage-1 fixture fault injection is unauthorized")


def load_history(path: Path = HISTORY) -> HistoryInput:
    value: HistoryInput = json.loads(path.read_bytes())
    if value["format_version"] != 1 or value["suggestion_order"] != ["lr", "hidden", "dropout"]:
        raise ProbeContractError("unexpected diagnostic transcript schema or suggestion order")
    if len(value["trials"]) != 30:
        raise ProbeContractError("diagnostic transcript must contain exactly thirty trials")
    fixture = ROOT / "tests/stage1_fixture/fixture.py"
    if file_digest(fixture) != value["fixture_source_sha256"]:
        raise ProbeContractError("frozen fixture source identity differs from the reviewed transcript")
    space = next(
        ast.literal_eval(node.value)
        for node in ast.parse(fixture.read_text()).body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "SEARCH_SPACE"
        and node.value is not None
    )
    if space != value["search_space"] or list(space) != value["suggestion_order"]:
        raise ProbeContractError("diagnostic distribution definitions differ from the real fixture")
    for number, trial in enumerate(value["trials"]):
        if trial["number"] != number or trial["state"] not in {"COMPLETE", "PRUNED"}:
            raise ProbeContractError(f"unsupported recorded trial identity/state at {number}")
    return value


def suggest(trial: optuna.Trial, name: str, definition: DistributionDefinition) -> float | int:
    if definition["type"] == "float":
        return trial.suggest_float(
            name, definition["low"], definition["high"], log=definition.get("log", False),
        )
    if definition["type"] == "int":
        return trial.suggest_int(name, int(definition["low"]), int(definition["high"]))
    raise ProbeContractError(f"unsupported fixture distribution for {name}")


def replay(
    history: HistoryInput, sampler: optuna.samplers.TPESampler, database: Path,
) -> ReplayResult:
    if database.exists():
        raise ProbeContractError(f"owned probe database already exists: {database}")
    study = optuna.create_study(
        study_name="stage1-sampler-observation-replay",
        storage=f"sqlite:///{database}",
        sampler=sampler,
        pruner=optuna.pruners.MedianPruner(),
        direction=history["direction"],
    )
    events: list[dict[str, object]] = []
    snapshots: list[dict[str, object]] = [{"boundary": "initial", "state": rng_state(sampler)}]

    def recorded_observations(trial: optuna.Trial) -> float:
        record = history["trials"][trial.number]
        events.append({"event": "objective_enter", "trial": trial.number})
        for name in history["suggestion_order"]:
            before = rng_state(sampler)
            value = suggest(trial, name, history["search_space"][name])
            persisted = study._storage.get_trial(trial._trial_id).params[name]
            bits = parameter_bits({name: value})
            if bits != parameter_bits({name: persisted}):
                raise ProbeContractError("suggestion changed during Optuna persistence")
            if bits != parameter_bits(json.loads(json.dumps({name: value}, allow_nan=False))):
                raise ProbeContractError("suggestion changed during JSON round trip")
            events.append({
                "event": "suggestion", "trial": trial.number, "parameter": name,
                "distribution": optuna.distributions.distribution_to_json(
                    trial.distributions[name]),
                "returned": value, "returned_bits": bits[name],
                "persisted_bits": parameter_bits({name: persisted})[name],
                "json_roundtrip_bits": bits[name],
                "rng_before": before, "rng_after": rng_state(sampler),
            })
        observations = sorted((int(step), value)
                              for step, value in record["intermediate_values"].items())
        for index, (step, value) in enumerate(observations):
            trial.report(value, step)
            prune = trial.should_prune()
            events.append({"event": "report_then_should_prune", "trial": trial.number,
                           "step": step, "value": value, "prune": bool(prune)})
            expected_prune = record["state"] == "PRUNED" and index == len(observations) - 1
            if prune != expected_prune:
                raise ProbeContractError(f"replayed native pruning differs at trial {trial.number}, step {step}")
            if prune:
                raise optuna.TrialPruned("recorded-observation diagnostic replay")
        if record["state"] != "COMPLETE":
            raise ProbeContractError("recorded terminal state was not reached by native pruning")
        if record["value"] is None:
            raise ProbeContractError("COMPLETE transcript trial is missing its value")
        return record["value"]

    def after_persistence(_study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        snapshots.append({"boundary": f"after_trial_{trial.number}",
                          "state": rng_state(sampler)})
        events.append({"event": "terminal_persisted_observer", "trial": trial.number,
                       "state": trial.state.name, "value": trial.value})

    study.optimize(recorded_observations, n_trials=30, callbacks=[after_persistence])
    trials: list[TrialRecord] = [{
        "number": t.number, "params": t.params, "state": t.state.name,
        "intermediate_values": {str(k): v for k, v in t.intermediate_values.items()},
        "value": t.value,
    } for t in study.trials]
    for actual, expected in zip(trials, history["trials"], strict=True):
        if any(actual[k] != expected[k] for k in ("number", "state", "intermediate_values", "value")):
            raise ProbeContractError("replayed observed history/terminal state differs")
    reopened = optuna.load_study(
        study_name=study.study_name, storage=f"sqlite:///{database}",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    if [parameter_bits(t.params) for t in reopened.trials] != [parameter_bits(t["params"]) for t in trials]:
        raise ProbeContractError("reopened SQLite parameter bits differ")
    with sqlite3.connect(database) as connection:
        if connection.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ProbeContractError("owned SQLite probe failed integrity check")
    return {
        "trials": trials, "best_trial": study.best_trial.number,
        "parameter_bits": [parameter_bits(t["params"]) for t in trials],
        "events": events, "rng_snapshots": snapshots,
        "sqlite_reopen_bits_equal": True, "json_roundtrip_bits_equal": True,
    }


def runtime_identity() -> dict[str, object]:
    native = import_module("numpy._core._multiarray_umath")
    assert native.__file__ is not None

    captured = io.StringIO()
    with redirect_stdout(captured):
        np.show_runtime()
        np.show_config()
    cpuinfo = Path("/proc/cpuinfo")
    optuna_root = Path(optuna.__file__).parent
    return {
        "observation": "actual sampler-only process; not the historical failing training child",
        "pid": os.getpid(), "executable": sys.executable,
        "interpreter_sha256": file_digest(Path(sys.executable)),
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "cpu_models": sorted({line.partition(":")[2].strip()
                              for line in cpuinfo.read_text().splitlines()
                              if line.startswith("model name")}) if cpuinfo.exists() else [],
        "packages": {name: metadata.version(name) for name in ("optuna", "numpy", "scipy", "torch")},
        "module_paths": {"optuna": optuna.__file__, "numpy": np.__file__, "torch": torch.__file__},
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_build_configuration": torch.__config__.show(),
        "torch_threads": torch.get_num_threads(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "torch_configuration_altered_by_probe": False,
        "numpy_native_module": str(native.__file__),
        "numpy_native_sha256": file_digest(Path(native.__file__)),
        "numpy_cpu_features": native.__cpu_features__,
        "numpy_cpu_baseline": native.__cpu_baseline__,
        "numpy_cpu_dispatch": native.__cpu_dispatch__,
        "numpy_runtime_and_build": captured.getvalue(),
        "optuna_module_sha256": {name: file_digest(optuna_root / name)
                                 for name in SAMPLER_SOURCE_PATHS},
        "fixture_sha256": file_digest(ROOT / "tests/stage1_fixture/fixture.py"),
        "production_study_factory_sha256": file_digest(ROOT / "src/offshore_dl/training/optuna_utils.py"),
        "production_objective_sha256": file_digest(ROOT / "src/offshore_dl/training/optuna_objective.py"),
        "production_stage1_optimization_sha256": file_digest(ROOT / "src/offshore_dl/training/stage1_trial_accounting.py"),
        "environment": {name: os.environ.get(name) for name in REQUIRED_ENVIRONMENT},
    }


def run_probe(destination: Path) -> dict[str, object]:
    validate_environment()
    history = load_history()
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "input.json").write_bytes(HISTORY.read_bytes())
    identity = runtime_identity()
    (destination / "runtime.json").write_bytes(canonical_bytes(identity))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    result = replay(history, optuna.samplers.TPESampler(seed=42), destination / "unobserved.sqlite3")
    recorder = ObservationRecorder()
    observed = replay(history, observed_sampler(recorder), destination / "observed.sqlite3")
    if result != observed:
        (destination / "observation-mismatch.json").write_bytes(canonical_bytes({
            "unobserved": result, "observed": observed,
        }))
        raise ProbeContractError("observational instrumentation changed replay outputs or RNG state")
    observation_bytes = b"".join(canonical_bytes(event) for event in recorder.events)
    if len(observation_bytes) > 64 * 1024 * 1024:
        raise ProbeContractError("bounded sampler observation byte budget exhausted")
    with (
        (destination / "observations.jsonl.gz").open("xb") as output,
        gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed,
    ):
        compressed.write(observation_bytes)
    reference = [parameter_bits(t["params"]) for t in history["trials"]]
    hosted = [parameter_bits(t["params"]) for t in history["hosted_parameter_sequence"]]
    report: dict[str, object] = {
        "kind": "stage1_sampler_only_diagnostic",
        "historical_acceptance": False, "scientific_acceptance": False,
        "rng_provenance": "reconstructed by seeded sequential replay; not restored from historical evidence",
        "sampler": "ordinary TPESampler(seed=42), all other configuration defaults",
        "suggestion_order": history["suggestion_order"],
        "local_recorded_sequence_equal": result["parameter_bits"] == reference,
        "hosted_recorded_sequence_equal": result["parameter_bits"] == hosted,
        "native_pruning_and_recorded_history_equal": True,
        "observed_and_unobserved_outputs_and_rng_equal": True,
        "observation_count": len(recorder.events),
        "observation_bytes": len(observation_bytes),
        "observation_sha256": hashlib.sha256(observation_bytes).hexdigest(),
        "deep_numerical_windows": sorted([list(pair) for pair in recorder.deep_pairs]),
        "private_numerical_copies_only": True,
        "source_sha256": {"probe": file_digest(Path(__file__)),
                          "observer": file_digest(ROOT / "scripts/ci/_stage1_sampler_observation.py"),
                          "input": file_digest(HISTORY)},
        "runtime": identity, "unobserved": result,
    }
    (destination / "report.json").write_bytes(canonical_bytes(report))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run_probe(args.destination)
    except (ProbeContractError, OSError):
        logging.getLogger(__name__).exception("sampler-only diagnostic refused or failed")
        return 1
    print(json.dumps({key: report[key] for key in (
        "kind", "rng_provenance", "local_recorded_sequence_equal",
        "hosted_recorded_sequence_equal", "native_pruning_and_recorded_history_equal")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
