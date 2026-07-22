from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from scripts import run_optuna_hpo
from offshore_dl.evaluation.scalar_metric import (
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.trial_metric_provenance import (
    build_cv_metric_provenance,
)
from tests.fkmad_canonical_fixtures import canonical_cv

ROOT = Path(__file__).resolve().parents[1]


def _run_main() -> None:
    run_optuna_hpo.main()


class _Unserializable:
    pass


def test_cli_dispatch_imports_the_canonical_script_module() -> None:
    assert run_optuna_hpo.__name__ == "scripts.run_optuna_hpo"


def test_main_routes_3w_preprocessing_profile_to_non_rf_hpo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = "a2_dual_branch_raw_plus_preprocessed"
    captured: dict[str, str | None] = {}

    def fake_run_3w_hpo(
        model_name: str,
        n_trials: int,
        device: str,
        *,
        campaign_id: str | None = None,
        storage_dir: str | Path | None = None,
        resume: bool = False,
        force: bool = False,
        trial_folds: int | None = None,
        final_eval: bool = True,
        preprocessing_profile: str | None = None,
    ):
        del n_trials, device, campaign_id, storage_dir
        del resume, force, trial_folds, final_eval
        captured["model_name"] = model_name
        captured["preprocessing_profile"] = preprocessing_profile
        aggregate = canonical_cv({"f1_macro": [1.0, 1.0]})
        canonical_folds = [
            {"metrics": {"f1_macro": 1.0}},
            {"metrics": {"f1_macro": 1.0}},
        ]
        best_params = {"branch_mode": preprocessing_profile}
        return {
            "hpo": {
                "best_params": best_params,
                "best_value": 1.0,
                "n_trials": 1,
                "trials": [
                    {
                        "number": 0,
                        "state": "COMPLETE",
                        "value": 1.0,
                        "params": best_params,
                        "cv_aggregate": aggregate,
                        "cv_metric_names": ["f1_macro"],
                        "cv_metric_provenance": build_cv_metric_provenance(
                            canonical_folds,
                            "f1_macro",
                        ),
                        "planned_fold_count": 2,
                        "observed_fold_count": 2,
                        "aggregate_stage": "complete",
                    }
                ],
            },
            "selection_metric": "f1_macro",
            "test_metrics": {"accuracy": 1.0, "f1_macro": 1.0},
            "cv_aggregate": aggregate,
            "split_metadata": {"n_train": 8, "n_test": 2, "n_cv_folds": 2},
            "baseline_kwargs": {},
            "best_kwargs": {"branch_mode": preprocessing_profile},
        }

    monkeypatch.setattr(run_optuna_hpo, "run_3w_hpo", fake_run_3w_hpo)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "fkmad",
            "--n-trials",
            "2",
            "--device",
            "cpu",
            "--campaign-id",
            "a2-dispatch-test",
            "--output-dir",
            str(tmp_path),
            "--preprocessing-profile",
            profile,
            "--no-summary",
        ],
    )

    _run_main()

    assert captured == {
        "model_name": "fkmad",
        "preprocessing_profile": profile,
    }
    artifact = tmp_path / "3w" / "a2-dispatch-test" / profile / "fkmad.json"
    payload = parse_json_value(artifact.read_text())
    assert is_json_object(payload)
    assert payload["artifact_kind"] == "hpo_model_result"
    assert payload["validation_status"] == "complete"
    assert payload["claim_grade"] is True


def test_summary_only_rejects_legacy_artifact_without_writing_summary(
    tmp_path: Path,
) -> None:
    # Given: a legacy per-model artifact at the real producer summary path.
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    _ = artifact.write_text('{"hpo":{"n_trials":0}}\n')
    original = artifact.read_bytes()

    # When: summary-only runs through the producer CLI.
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "fkmad",
            "--campaign-id",
            "campaign",
            "--output-dir",
            str(tmp_path),
            "--summary-only",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    # Then: no canonical summary is written and source bytes remain unchanged.
    assert completed.returncode != 0
    assert not (artifact.parent / "summary.json").exists()
    assert artifact.read_bytes() == original


def test_final_serialization_failure_writes_typed_error_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a producer result containing a value outside strict JSON input.
    def unserializable_result(
        *_args: str | int | bool | Path | None,
        **_kwargs: str | int | bool | Path | None,
    ) -> dict[str, _Unserializable]:
        return {"unsupported": _Unserializable()}

    monkeypatch.setattr(run_optuna_hpo, "run_3w_hpo", unserializable_result)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "fkmad",
            "--n-trials",
            "1",
            "--device",
            "cpu",
            "--campaign-id",
            "campaign",
            "--output-dir",
            str(tmp_path),
        ],
    )

    # When: the real main-loop serialization boundary executes.
    with pytest.raises(SystemExit) as raised:
        _run_main()

    # Then: only a typed error artifact is visible and no summary is emitted.
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    payload = parse_json_value(artifact.read_text())
    assert is_json_object(payload)
    assert raised.value.code == 1
    assert payload["artifact_kind"] == "hpo_error"
    assert payload["validation_status"] == "invalid"
    assert payload["claim_grade"] is False
    assert payload["status"] == "error"
    assert not (artifact.parent / "summary.json").exists()
