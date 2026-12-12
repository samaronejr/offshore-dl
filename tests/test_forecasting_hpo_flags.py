"""Forecasting trial/final fold isolation and non-claim CLI publication."""
from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from offshore_dl.training import experiment, optuna_utils
from offshore_dl.training.hpo_artifact_writer import claim_grade_payload
from offshore_dl.training.hpo_result_schema import ResultContractError, ValidationStatus
from offshore_dl.training.hpo_source_state import assess_current_hpo_source
from offshore_dl.training.optuna_invocation import (
    InvocationId,
    TrialStateAccounting,
    TrialStateCounts,
)
from offshore_dl.training.trial_metric_provenance import build_cv_metric_provenance
from scripts import run_optuna_hpo
from tests.fkmad_canonical_fixtures import canonical_cv

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("ganymede", "volve", "spe_berg")


class _Dataset:
    input_window = 4
    gap = 0
    _target_col_idx = 0

    def __init__(self, _config: str, *, horizon: int, **_kwargs: Any) -> None:
        self.horizon = horizon
        self._samples = [(well, start) for well in range(2) for start in range(100)]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int):
        well, start = self._samples[index]
        return (
            np.zeros((self.input_window, 1), dtype=np.float32),
            np.zeros(self.horizon, dtype=np.float32),
            {"well_idx": well, "target_start": start + self.input_window},
        )


def _install_spies(monkeypatch: pytest.MonkeyPatch, dataset_name: str) -> dict[str, list[dict[str, Any]]]:
    """Replace data loading/training only; retain real splits, config and publication."""
    calls: dict[str, list[dict[str, Any]]] = {"hpo": [], "runner": [], "nested": [], "dispatch": []}
    dataset_attr = {
        "ganymede": "GanymedeDataset", "volve": "VolveDataset", "spe_berg": "SPEBergDataset",
    }[dataset_name]
    monkeypatch.setattr(run_optuna_hpo, dataset_attr, _Dataset)
    monkeypatch.setattr(run_optuna_hpo, f"_get_{dataset_name}_models", lambda: {
        "lstm": {"class": object, "config": "configs/models/lstm.yaml",
                 "kwargs": {"task": "forecasting"}},
    })

    def run_hpo(**kwargs: Any) -> dict[str, Any]:
        calls["hpo"].append(kwargs)
        cv = kwargs["cv_strategy"]
        splits = cv.get_splits(len(kwargs["dataset"]))
        assert len(splits) == cv.n_splits
        aggregate = canonical_cv({"mae": [1.0] * len(splits)})
        params = {"lr": 0.001}
        counts = TrialStateCounts(total=1, complete=1, pruned=0, failed=0, running=0, waiting=0)
        accounting = TrialStateAccounting(
            InvocationId("flag-test"), frozenset(), frozenset({0}), frozenset(), counts, counts,
        ).serialized_fields()
        return {
            "best_trial": 0, "best_params": params, "best_value": 1.0,
            **accounting,
            "trials": [{
                "number": 0, "state": "COMPLETE", "value": 1.0, "params": params,
                "cv_aggregate": aggregate, "cv_metric_names": ["mae"],
                "cv_metric_provenance": build_cv_metric_provenance(
                    [{"metrics": {"mae": 1.0}} for _ in splits], "mae",
                ),
                "planned_fold_count": len(splits), "observed_fold_count": len(splits),
                "aggregate_stage": "complete",
            }],
        }

    class Runner:
        def __init__(self, **kwargs: Any) -> None:
            calls["runner"].append(kwargs)
            self.cv = kwargs["cv_strategy"]

        def run_nested(self, **kwargs: Any) -> dict[str, Any]:
            calls["nested"].append(kwargs)
            assert self.cv.n_splits == 3
            return {
                "test_metrics": {"mae": 1.0},
                "cv_aggregate": canonical_cv({"mae": [1.0] * 3}),
                "n_cv_folds": 3,
            }

    monkeypatch.setattr(optuna_utils, "run_hpo", run_hpo)
    monkeypatch.setattr(experiment, "ExperimentRunner", Runner)
    return calls


@pytest.mark.parametrize("dataset_name", DATASETS)
@pytest.mark.parametrize("trial_folds", [None, 2])
@pytest.mark.parametrize("final_eval", [False, True])
def test_forecasting_folds_and_final_eval(
    monkeypatch: pytest.MonkeyPatch, dataset_name: str,
    trial_folds: int | None, final_eval: bool,
) -> None:
    calls = _install_spies(monkeypatch, dataset_name)
    flow = getattr(run_optuna_hpo, f"run_{dataset_name}_hpo")
    signature = inspect.signature(flow)
    assert signature.parameters["final_eval"].default is True
    assert signature.parameters["trial_folds"].default is None
    assert signature.parameters["final_eval"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["trial_folds"].kind is inspect.Parameter.KEYWORD_ONLY
    payload = flow("lstm", "h7", 1, "cpu", final_eval=final_eval, trial_folds=trial_folds)
    effective = trial_folds or 3
    assert calls["hpo"][0]["cv_strategy"].n_splits == effective
    assert payload["split_metadata"]["n_trial_folds"] == effective
    assert payload["hpo"]["n_trials_total"] == 1
    assert payload["final_eval"] is final_eval
    if final_eval:
        assert len(calls["nested"]) == 1
        assert calls["runner"][0]["cv_strategy"].n_splits == 3
        assert payload["split_metadata"]["n_cv_folds"] == 3
        assert payload["test_metrics"] == {"mae": 1.0}
        assert claim_grade_payload(payload, dataset_name)["claim_grade"] is True
    else:
        assert calls["runner"] == calls["nested"] == []
        assert payload["test_metrics"] == payload["cv_aggregate"] == {}
        assert payload["split_metadata"]["n_cv_folds"] == 0
        with pytest.raises(ResultContractError):
            claim_grade_payload(payload, dataset_name)


def _cli_args(dataset_name: str, output_dir: Path) -> list[str]:
    return [
        "--dataset", dataset_name, "--models", "lstm", "--horizon", "h7",
        "--n-trials", "1", "--trial-folds", "2", "--device", "cpu",
        "--output-dir", str(output_dir),
    ]


@pytest.mark.parametrize("dataset_name", DATASETS)
@pytest.mark.parametrize("final_eval", [False, True])
def test_dispatch_and_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dataset_name: str, final_eval: bool,
) -> None:
    calls = _install_spies(monkeypatch, dataset_name)
    flow_name = f"run_{dataset_name}_hpo"
    flow = getattr(run_optuna_hpo, flow_name)

    def dispatch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls["dispatch"].append(kwargs)
        return flow(*args, **kwargs)

    monkeypatch.setattr(run_optuna_hpo, flow_name, dispatch)
    monkeypatch.setattr(sys, "argv", ["run_optuna_hpo.py", *_cli_args(dataset_name, tmp_path),
                                     "--final-eval" if final_eval else "--no-final-eval"])
    run_optuna_hpo.main()
    assert calls["dispatch"][0]["final_eval"] is final_eval
    assert calls["dispatch"][0]["trial_folds"] == 2
    artifact = tmp_path / dataset_name / "lstm_h7.json"
    payload = json.loads(artifact.read_text())
    assert payload["artifact_kind"] == "hpo_model_result"
    assert payload["validation_status"] == ("complete" if final_eval else "incomplete")
    assert payload["claim_grade"] is final_eval
    assert payload["final_eval"] is final_eval
    assert "error" not in payload
    summary = json.loads((tmp_path / f"summary_{dataset_name}.json").read_text())
    assert summary["lstm"]["claim_grade"] is final_eval
    assert summary["lstm"]["validation_status"] == payload["validation_status"]
    if not final_eval:
        assert payload["test_metrics"] == payload["cv_aggregate"] == {}
        assert calls["runner"] == calls["nested"] == []
        assert all(json.loads(path.read_text()).get("claim_grade") is not True
                   for path in tmp_path.rglob("*.json"))
        assert assess_current_hpo_source(artifact, dataset_name).status is ValidationStatus.INCOMPLETE
        with pytest.raises(ResultContractError):
            claim_grade_payload(payload, dataset_name)


def test_cli_no_final_eval_exits_zero_with_diagnostic_artifact(tmp_path: Path) -> None:
    # A fresh interpreter executes the real parser, dispatch and disk publication.
    # Only external dataset loading and expensive training use deterministic spies.
    bootstrap = (
        "import pytest; from tests.test_forecasting_hpo_flags import _install_spies; "
        "from scripts import run_optuna_hpo; "
        "patch = pytest.MonkeyPatch(); calls = _install_spies(patch, 'volve'); "
        "run_optuna_hpo.main(); "
        "assert calls['runner'] == calls['nested'] == []; "
        "assert calls['hpo'][0]['cv_strategy'].n_splits == 2"
    )
    completed = subprocess.run(
        [sys.executable, "-c", bootstrap, *_cli_args("volve", tmp_path),
         "--no-final-eval", "--no-summary"],
        cwd=ROOT, capture_output=True, text=True, timeout=60, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    artifact = tmp_path / "volve" / "lstm_h7.json"
    assert list(tmp_path.rglob("*.json")) == [artifact]
    payload = json.loads(artifact.read_text())
    assert payload["artifact_kind"] == "hpo_model_result"
    assert payload["validation_status"] == "incomplete"
    assert payload["claim_grade"] is False
    assert payload["final_eval"] is False
    assert payload["test_metrics"] == payload["cv_aggregate"] == {}
    assert payload["split_metadata"]["n_trial_folds"] == 2
    assert "error" not in payload


def test_cli_rejects_one_trial_fold(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/run_optuna_hpo.py", "--dataset", "volve",
         "--models", "lstm", "--trial-folds", "1", "--output-dir", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, timeout=60, check=False,
    )
    assert completed.returncode == 2
    # Parser diagnostics are not pinned: assert the rejected machine-consumed option.
    assert "--trial-folds" in completed.stderr
    assert list(tmp_path.iterdir()) == []
