from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest
from scripts import run_optuna_hpo
from offshore_dl.evaluation.scalar_metric import (
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.trial_metric_provenance import (
    build_cv_metric_provenance,
)
from offshore_dl.training.hpo_result_schema import ResultContractError
from tests.fkmad_canonical_fixtures import (
    canonical_cv,
    merged_summary_row,
    trial_metrics_reference,
    validate_summary_source,
    write_summary_integrity_result,
)

ROOT = Path(__file__).resolve().parents[1]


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
        prediction_plan: object | None = None,
    ):
        del (
            n_trials,
            device,
            campaign_id,
            storage_dir,
            resume,
            force,
            trial_folds,
            final_eval,
            prediction_plan,
        )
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
                "best_trial": 0,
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
    monkeypatch.setattr(run_optuna_hpo, "REQUIRED_MEMBER_NAMES", ())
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
        ],
    )

    run_optuna_hpo.main()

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
    summary_path = artifact.parent / "summary.json"
    summary = parse_json_value(summary_path.read_text())
    assert is_json_object(summary)
    summary_row = summary.get("fkmad")
    assert is_json_object(summary_row)
    trial_metrics = summary_row.get("trial_metrics")
    assert is_json_object(trial_metrics)
    assert "trials" not in trial_metrics
    assert validate_summary_source(summary_path, summary_row, artifact) == payload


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
    monkeypatch.setattr(run_optuna_hpo, "REQUIRED_MEMBER_NAMES", ())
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
        run_optuna_hpo.main()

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


def test_one_byte_source_tamper_invalidates_summary_reference(
    tmp_path: Path,
) -> None:
    # Given: a valid summary reference to exact final source bytes.
    source, summary_path = write_summary_integrity_result(tmp_path)
    row = merged_summary_row(tmp_path)
    original = source.read_bytes()

    # When: one byte is appended without changing the parsed JSON value.
    _ = source.write_bytes(original + b" ")

    # Then: exact-byte digest recomputation rejects the summary.
    with pytest.raises(ResultContractError) as raised:
        _ = validate_summary_source(summary_path, row)
    assert raised.value.code == "source_digest_mismatch"
    assert raised.value.field == "trial_metrics.sha256"


@pytest.mark.parametrize("move_source", [False, True], ids=["missing", "moved"])
def test_missing_or_moved_source_invalidates_summary_reference(
    tmp_path: Path,
    move_source: bool,
) -> None:
    # Given: a valid compact reference whose source initially exists.
    source, summary_path = write_summary_integrity_result(tmp_path)
    row = merged_summary_row(tmp_path)

    # When: the referenced source is removed or moved away from its bound path.
    if move_source:
        _ = source.replace(source.with_name("moved.json"))
    else:
        source.unlink()

    # Then: independent validation fails closed.
    with pytest.raises(ResultContractError) as raised:
        _ = validate_summary_source(summary_path, row)
    assert raised.value.code == "source_missing"
    assert raised.value.field == "trial_metrics.artifact_path"


@pytest.mark.parametrize(
    ("field", "forged_value", "expected_code"),
    [
        ("complete_trial_count", 99, "summary_reference_mismatch"),
        ("state_counts", {"COMPLETE": 99}, "invalid_fields"),
        ("coverage", 0.5, "summary_reference_mismatch"),
    ],
    ids=["complete_count", "state_counts", "coverage"],
)
def test_forged_summary_counts_or_coverage_are_rejected(
    tmp_path: Path,
    field: str,
    forged_value: JsonValue,
    expected_code: str,
) -> None:
    # Given: valid source bytes and a compact row copied for adversarial mutation.
    source, summary_path = write_summary_integrity_result(tmp_path)
    row = copy.deepcopy(merged_summary_row(tmp_path))
    reference = trial_metrics_reference(row)
    original = source.read_bytes()
    reference[field] = forged_value

    # When: the shared validator recomputes evidence from the source.
    with pytest.raises(ResultContractError) as raised:
        _ = validate_summary_source(summary_path, row)

    # Then: self-reported values cannot override recomputed truth or mutate source.
    assert raised.value.code == expected_code
    assert raised.value.field == f"trial_metrics.{field}"
    assert source.read_bytes() == original
