from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from offshore_dl.evaluation.scalar_metric import JsonObject
from tests.fkmad_canonical_fixtures import canonical_hpo_result

ROOT = Path(__file__).resolve().parents[1]


def _claim(primary_metric: str, d_model: int) -> JsonObject:
    return canonical_hpo_result(
        primary_metric,
        trial_values=(0.7, 0.8),
        final_cv_values=(0.72, 0.82),
        best_params={"d_model": d_model, "lr": 0.003},
        test_metrics={primary_metric: 0.75},
        n_train=80,
        n_test=20,
    )


def _legacy_incomplete() -> JsonObject:
    return {
        "artifact_kind": "legacy_partial",
        "hpo_schema_version": 2,
        "validation_status": "incomplete",
        "claim_grade": False,
        "hpo": {
            "best_params": {"d_model": 999, "lr": 0.1},
            "best_value": 0.99,
            "n_trials": 1,
            "trials": [{"number": 0, "state": "PRUNED"}],
        },
    }


def _invalid_forecasting_artifact(case: str) -> JsonObject:
    if case == "legacy_incomplete":
        return _legacy_incomplete()
    payload = _claim("mae", 64)
    if case == "wrong_version":
        payload["hpo_schema_version"] = 999
        return payload
    hpo = payload["hpo"]
    assert isinstance(hpo, dict)
    trials = hpo["trials"]
    assert isinstance(trials, list)
    trial = trials[0]
    assert isinstance(trial, dict)
    trial["state"] = "PRUNED"
    trial["aggregate_stage"] = "pruned"
    trial["observed_fold_count"] = 1
    return payload


def _write_fake_hpo_entrypoint(root: Path) -> Path:
    marker = root / "hpo-invocations.log"
    script = root / "scripts" / "run_optuna_hpo.py"
    script.parent.mkdir(parents=True)
    source = "\n".join(
        (
            "from pathlib import Path",
            "import os",
            "path = Path(os.environ['HPO_INVOCATIONS'])",
            "with path.open('a', encoding='utf-8') as stream:",
            "    _ = stream.write('invoked\\n')",
            "raise SystemExit(1)",
        )
    )
    _ = script.write_text(f"{source}\n")
    return marker


def _run_wrapper(
    tmp_path: Path,
    script_name: str,
    dataset: str,
    invalid_case: str | None,
    *,
    all_invalid: bool,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    result_dir = tmp_path / "results" / "hpo" / dataset
    result_dir.mkdir(parents=True)
    models = ("lstm", "deeponet", "patchtst", "tcn")
    horizons = ("h7", "h14", "h30", "h90")
    for index, (model, horizon) in enumerate(
        (model, horizon) for model in models for horizon in horizons
    ):
        payload = _claim("mae", 64)
        if invalid_case is not None and (all_invalid or index == 0):
            payload = _invalid_forecasting_artifact(invalid_case)
        _ = (result_dir / f"{model}_{horizon}.json").write_text(
            json.dumps(payload, allow_nan=False)
        )
    marker = _write_fake_hpo_entrypoint(tmp_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT)))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HPO_INVOCATIONS"] = str(marker)
    completed = subprocess.run(
        ["bash", str(ROOT / "scripts" / script_name), str(tmp_path / "wrapper.log")],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    invocations = marker.read_text().splitlines() if marker.exists() else []
    return completed, invocations


@pytest.mark.parametrize(
    ("script_name", "dataset"),
    [
        ("run_spe_berg_hpo_all.sh", "spe_berg"),
        ("run_volve_hpo_all.sh", "volve"),
    ],
)
@pytest.mark.parametrize(
    ("invalid_case", "all_invalid", "expected_starts"),
    [
        ("legacy_incomplete", True, 16),
        ("wrong_version", False, 1),
        ("all_pruned", False, 1),
    ],
)
def test_active_forecasting_wrapper_never_skips_nonclaim_artifacts(
    tmp_path: Path,
    script_name: str,
    dataset: str,
    invalid_case: str,
    all_invalid: bool,
    expected_starts: int,
) -> None:
    completed, invocations = _run_wrapper(
        tmp_path,
        script_name,
        dataset,
        invalid_case,
        all_invalid=all_invalid,
    )

    assert completed.returncode == 1
    assert completed.stdout.count("[START]") == expected_starts
    assert completed.stdout.count("[SKIP]") == 16 - expected_starts
    assert len(invocations) == expected_starts
    assert "PASS:" not in completed.stdout


@pytest.mark.parametrize(
    ("script_name", "dataset"),
    [
        ("run_spe_berg_hpo_all.sh", "spe_berg"),
        ("run_volve_hpo_all.sh", "volve"),
    ],
)
def test_active_forecasting_wrapper_skips_only_claim_grade_artifacts(
    tmp_path: Path,
    script_name: str,
    dataset: str,
) -> None:
    completed, invocations = _run_wrapper(
        tmp_path,
        script_name,
        dataset,
        None,
        all_invalid=False,
    )

    assert completed.returncode == 0
    assert completed.stdout.count("[SKIP]") == 16
    assert "done=16 failed=0" in completed.stdout
    assert "PASS:" in completed.stdout
    assert invocations == []
