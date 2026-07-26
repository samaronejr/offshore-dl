from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import scripts.run_optuna_hpo as producer
import offshore_dl.training.hpo_summary_publication as summary_publication
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.hpo_artifact_writer import atomic_write_json
from offshore_dl.training.hpo_result_schema import ResultContractError
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_summary_publication import validate_complete_summary_row
from tests.fkmad_canonical_fixtures import (
    canonical_hpo_result,
    hpo_section,
    summary_integrity_result,
    trial_metrics_reference,
)


def _write_source(
    tmp_path: Path,
    payload: JsonObject | None = None,
) -> tuple[Path, Path]:
    source = tmp_path / "3w" / "campaign" / "fkmad.json"
    summary_path = source.parent / "summary.json"
    atomic_write_json(source, payload or summary_integrity_result())
    return source, summary_path


def _merged_row(tmp_path: Path) -> JsonObject:
    summary, _ = producer.merge_summary(
        output_dir=tmp_path,
        dataset="3w",
        campaign_id="campaign",
        models=["fkmad"],
        horizon="h7",
    )
    row = summary.get("fkmad")
    assert is_json_object(row)
    return row


def _validated_source(summary_path: Path, row: JsonObject) -> JsonObject:
    artifact = SummaryArtifact(
        "fkmad",
        "3w",
        summary_path,
        summary_path.with_name("fkmad.json"),
    )
    return validate_complete_summary_row(artifact, row)


def test_merge_summary_characterizes_claim_source_without_mutation(
    tmp_path: Path,
) -> None:
    # Given: one canonical claim-grade artifact at the producer's campaign path.
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    payload = canonical_hpo_result(
        "f1_macro",
        trial_values=(0.71, 0.73),
        final_cv_values=(0.72, 0.74),
        best_params={"learning_rate": 0.001},
        test_metrics={"f1_macro": 0.74, "accuracy": 0.81},
        n_train=80,
        n_test=20,
    )
    _ = artifact.write_text(json.dumps(payload, allow_nan=False))
    original = artifact.read_bytes()

    # When: the externally used summary-only merger reads that artifact.
    summary, _ = producer.merge_summary(
        output_dir=tmp_path,
        dataset="3w",
        campaign_id="campaign",
        models=["fkmad"],
        horizon="h7",
    )

    # Then: it selects the canonical source and leaves its evidence immutable.
    row = summary.get("fkmad")
    assert is_json_object(row)
    assert row["status"] == "ok"
    assert row["path"] == str(artifact)
    assert row["best_params"] == {"learning_rate": 0.001}
    assert artifact.read_bytes() == original


def test_valid_v2_model_artifact_produces_compact_reference(
    tmp_path: Path,
) -> None:
    # Given: a current v2 model artifact containing complete and pruned trials.
    source, _ = _write_source(tmp_path)

    # When: the real campaign merger summarizes the model artifact.
    row = _merged_row(tmp_path)
    reference = trial_metrics_reference(row)

    # Then: the summary is strict JSON and carries only recomputed compact evidence.
    _ = json.dumps(row, allow_nan=False)
    assert row["status"] == "ok"
    assert row["validation_status"] == "complete"
    assert row["claim_grade"] is True
    assert "hpo" not in row
    assert "trials" not in reference
    assert reference["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert reference["trial_count"] == 3
    assert reference["complete_trial_count"] == 2
    assert reference["state_counts"] == {
        "COMPLETE": 2,
        "PRUNED": 1,
        "FAIL": 0,
        "RUNNING": 0,
        "WAITING": 0,
    }
    assert reference["coverage"] == 1.0


def test_reference_resolves_relative_path_and_trials_pointer(
    tmp_path: Path,
) -> None:
    # Given: a summary row built beside its immutable model source.
    source, summary_path = _write_source(tmp_path)
    row = _merged_row(tmp_path)
    reference = trial_metrics_reference(row)

    # When: the shared row validator reopens and resolves the compact reference.
    resolved = _validated_source(summary_path, row)

    # Then: resolution is summary-relative and targets exactly /hpo/trials.
    assert reference["artifact_path"] == "fkmad.json"
    assert reference["json_pointer"] == "/hpo/trials"
    assert resolved == parse_json_value(source.read_text())


def test_best_trial_aggregate_is_selected_by_trial_number(
    tmp_path: Path,
) -> None:
    # Given: the selected trial is last in list order and has number 17.
    source, summary_path = _write_source(tmp_path)
    payload = parse_json_value(source.read_text())
    assert is_json_object(payload)
    trials = hpo_section(payload).get("trials")
    assert isinstance(trials, list)
    first_trial = trials[0]
    selected_trial = trials[2]
    assert is_json_object(first_trial)
    assert is_json_object(selected_trial)
    assert first_trial["number"] == 4
    assert selected_trial["number"] == 17

    # When: the merger records and the validator proves the selected best trial.
    row = _merged_row(tmp_path)
    reference = trial_metrics_reference(row)
    _ = _validated_source(summary_path, row)

    # Then: aggregate and provenance come from trial 17, never list position zero.
    assert reference["best_trial_number"] == 17
    assert reference["best_trial_cv_aggregate"] == selected_trial["cv_aggregate"]
    assert (
        reference["best_trial_cv_metric_provenance"]
        == selected_trial["cv_metric_provenance"]
    )
    assert reference["best_trial_cv_aggregate"] != first_trial["cv_aggregate"]


def test_noncomplete_selected_best_trial_cannot_produce_ok_summary(
    tmp_path: Path,
) -> None:
    # Given: an otherwise claim-grade source that points best_trial at PRUNED trial 11.
    payload = summary_integrity_result()
    hpo_section(payload)["best_trial"] = 11
    _, _ = _write_source(tmp_path, payload)

    # When: the campaign merger independently resolves the selected trial number.
    row = _merged_row(tmp_path)

    # Then: the row fails closed instead of inheriting the source's claim flag.
    assert row["status"] != "ok"
    assert row["validation_status"] == "incomplete"
    assert row["claim_grade"] is False
    assert "hpo" not in row
    assert "trials" not in trial_metrics_reference(row)


def test_summary_publication_failure_leaves_prior_summary_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a valid published summary and a new versioned model result to publish.
    source, summary_path = _write_source(tmp_path)
    old_summary, _ = producer.merge_summary(
        output_dir=tmp_path,
        dataset="3w",
        campaign_id="campaign",
        models=["fkmad"],
        horizon="h7",
    )
    atomic_write_json(summary_path, old_summary)
    old_summary_bytes = summary_path.read_bytes()
    replacement = summary_integrity_result({"learning_rate": 0.0005})

    def replacement_result(*_args: JsonValue, **_kwargs: JsonValue) -> JsonObject:
        return replacement

    def fail_summary_publication(
        path: Path,
        payload: JsonObject,
    ) -> None:
        if path == summary_path:
            raise OSError("summary publication interrupted")
        atomic_write_json(path, payload)

    monkeypatch.setattr(producer, "run_3w_hpo", replacement_result)
    monkeypatch.setattr(producer, "REQUIRED_MEMBER_NAMES", ())
    monkeypatch.setattr(
        summary_publication,
        "atomic_write_json",
        fail_summary_publication,
    )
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

    # When: the new model is atomic but final summary publication fails.
    with pytest.raises(OSError, match="summary publication interrupted"):
        producer.main()

    # Then: the prior summary is unchanged but cannot validate as current evidence.
    assert summary_path.read_bytes() == old_summary_bytes
    assert source.with_name("fkmad.hpo-v2.json").exists()
    stored = parse_json_value(summary_path.read_text())
    assert is_json_object(stored)
    stale_row = stored.get("fkmad")
    assert is_json_object(stale_row)
    with pytest.raises(ResultContractError) as raised:
        _ = _validated_source(summary_path, stale_row)
    assert raised.value.code == "stale_source"
