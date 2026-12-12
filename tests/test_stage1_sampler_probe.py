from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import optuna
import pytest
from optuna.samplers._tpe import _truncnorm, probability_distributions

from scripts.ci import stage1_sampler_probe as probe
from scripts.ci._stage1_sampler_observation import (
    ObservationRecorder,
    encoded,
    observed_sampler,
)


@pytest.fixture(autouse=True)
def policy(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in probe.REQUIRED_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PYTHONPATH", f"{probe.ROOT}/src:{probe.ROOT}")
    for name in list(probe.os.environ):
        if name.startswith("STAGE1_FIXTURE_"):
            monkeypatch.delenv(name)


def test_complete_replay_observation_is_transparent(tmp_path: Path) -> None:
    history = probe.load_history()
    numpy_functions = (np.exp, np.log, np.log1p, np.expm1)
    optuna_functions = (_truncnorm.rvs, _truncnorm.ppf,
                        probability_distributions._MixtureOfProductDistribution.sample)
    global_rng = encoded(np.random.get_state())
    unobserved = probe.replay(history, optuna.samplers.TPESampler(seed=42), tmp_path / "unobserved.db")
    recorder = ObservationRecorder()
    observed = probe.replay(history, observed_sampler(recorder), tmp_path / "observed.db")
    assert observed == unobserved
    assert numpy_functions == (np.exp, np.log, np.log1p, np.expm1)
    assert optuna_functions == (_truncnorm.rvs, _truncnorm.ppf,
                               probability_distributions._MixtureOfProductDistribution.sample)
    assert global_rng == encoded(np.random.get_state())
    draws = [e for e in recorder.events if e["event"] == "rng_draw"]
    assert len(draws) == 150
    assert sum(e["method"] == "uniform" for e in draws) == 90
    assert sum(e["method"] == "choice" for e in draws) == 60
    selection = [e for e in recorder.events if e["event"] == "candidate_selection"]
    assert len(selection) == 60
    assert [e["parameter"] for e in observed["events"]
            if e["event"] == "suggestion"] == ["lr", "hidden", "dropout"] * 30
    decisions = [e for e in observed["events"] if e["event"] == "report_then_should_prune"]
    assert sum(e["prune"] is True for e in decisions) == 7
    assert all(type(e["prune"]) is bool for e in decisions)
    json.loads(probe.canonical_bytes(observed))


def test_cli_report_keeps_observation_and_acceptance_separate(tmp_path: Path) -> None:
    destination = tmp_path / "diagnostic"
    report = probe.run_probe(destination)
    assert report["historical_acceptance"] is False
    assert report["scientific_acceptance"] is False
    assert report["observed_and_unobserved_outputs_and_rng_equal"] is True
    assert report["native_pruning_and_recorded_history_equal"] is True
    observations = gzip.decompress((destination / "observations.jsonl.gz").read_bytes())
    assert probe.hashlib.sha256(observations).hexdigest() == report["observation_sha256"]
    assert len(observations.splitlines()) == report["observation_count"]
    saved = json.loads((destination / "report.json").read_bytes())
    assert saved["unobserved"]["sqlite_reopen_bits_equal"] is True
    assert saved["unobserved"]["json_roundtrip_bits_equal"] is True


@pytest.mark.parametrize("name,value", [
    ("HF_HUB_OFFLINE", "0"), ("TRANSFORMERS_OFFLINE", "0"),
    ("CUDA_VISIBLE_DEVICES", "0"), ("OFFSHORE_DL_TEST_EXECUTION_POLICY", "weights"),
    ("PYTHONPATH", "/unapproved/source"), ("STAGE1_FIXTURE_NAN_TRIAL", "3"),
])
def test_unsafe_control_refuses_before_any_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str,
) -> None:
    monkeypatch.setenv(name, value)
    calls = []

    def forbidden_study(*_args: object, **_kwargs: object) -> None:
        calls.append("study")
        raise AssertionError("unauthorized study constructed")

    monkeypatch.setattr(optuna, "create_study", forbidden_study)
    destination = tmp_path / "diagnostic"
    with pytest.raises(probe.ProbeContractError):
        probe.run_probe(destination)
    assert calls == [] and not destination.exists()


def test_wrong_package_identity_refuses_before_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(optuna, "__version__", "4.8.0")
    destination = tmp_path / "diagnostic"
    with pytest.raises(probe.ProbeContractError, match="unchanged Optuna"):
        probe.run_probe(destination)
    assert not destination.exists()


def test_occupied_destination_is_preserved(tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_bytes(b"owned prior output")
    with pytest.raises(FileExistsError):
        probe.run_probe(tmp_path)
    assert (tmp_path / "keep.txt").read_bytes() == b"owned prior output"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep.txt"]


def test_wrong_history_and_fixture_identities_refuse(tmp_path: Path) -> None:
    original = json.loads(probe.HISTORY.read_bytes())
    for key, altered, match in [
        ("suggestion_order", ["dropout", "hidden", "lr"], "suggestion order"),
        ("fixture_source_sha256", "0" * 64, "source identity"),
    ]:
        candidate = {**original, key: altered}
        path = tmp_path / f"{key}.json"
        path.write_bytes(probe.canonical_bytes(candidate))
        with pytest.raises(probe.ProbeContractError, match=match):
            probe.load_history(path)


def test_observer_drift_is_refused_and_partial_outputs_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def wrong_sampler(_recorder: ObservationRecorder) -> optuna.samplers.TPESampler:
        return optuna.samplers.TPESampler(seed=43)
    monkeypatch.setattr(probe, "observed_sampler", wrong_sampler)
    destination = tmp_path / "diagnostic"
    with pytest.raises(probe.ProbeContractError, match="instrumentation changed"):
        probe.run_probe(destination)
    partial = json.loads((destination / "observation-mismatch.json").read_bytes())
    assert partial["unobserved"]["parameter_bits"] != partial["observed"]["parameter_bits"]
    assert (destination / "unobserved.sqlite3").is_file()
    assert (destination / "observed.sqlite3").is_file()
    assert not (destination / "report.json").exists()
