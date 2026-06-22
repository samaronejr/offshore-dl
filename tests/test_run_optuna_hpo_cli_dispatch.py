from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_optuna_hpo  # noqa: E402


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
        captured["model_name"] = model_name
        captured["preprocessing_profile"] = preprocessing_profile
        return {
            "hpo": {
                "best_params": {"branch_mode": preprocessing_profile},
                "best_value": 1.0,
                "n_trials": n_trials,
            },
            "test_metrics": {"accuracy": 1.0, "f1_macro": 1.0},
            "cv_aggregate": {},
            "split_metadata": {},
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

    run_optuna_hpo.main()

    assert captured == {
        "model_name": "fkmad",
        "preprocessing_profile": profile,
    }
