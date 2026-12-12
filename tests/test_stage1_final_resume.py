from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import optuna
import pytest
import torch

from offshore_dl.evaluation.scalar_metric import is_json_object
from offshore_dl.training.experiment import FinalFitState
from offshore_dl.training.stage1_final_phase import (
    FinalPhaseHooks,
    FinalPhaseResume,
    run_stage1_final_phase,
)
from offshore_dl.training.stage1_rng_state import capture_rng_state, restore_rng_state
from offshore_dl.training.trainer import Trainer
from tests.fkmad_canonical_fixtures import hpo_section
from tests.stage1_final_resume_support import final_input, runner, seed


class Pause(Exception):
    pass


def test_final_fit_restore_skips_fit_and_imputer_and_preserves_prediction(monkeypatch):
    seed()
    fits, predictions = [], []
    plain = runner().run_nested(
        np.arange(50),
        np.arange(50, 60),
        after_final_fit=fits.append,
        after_prediction=predictions.append,
    )
    assert isinstance(fits[0], FinalFitState)
    assert plain["test_probabilities"] is not None
    assert predictions[0]["test_probabilities"] == plain["test_probabilities"].tolist()
    restored = runner()
    monkeypatch.setattr(
        Trainer, "fit_fixed_epochs", lambda *a, **k: pytest.fail("refit")
    )
    monkeypatch.setattr(
        restored.dataset,
        "fit_input_imputer_for_samples",
        lambda *a: pytest.fail("imputer refit"),
    )
    actual = restored.run_nested(
        np.arange(50),
        np.arange(50, 60),
        completed_final_fold_results=plain["cv_fold_results"],
        restore_final_fit=fits[0],
    )
    np.testing.assert_array_equal(
        actual["test_probabilities"], plain["test_probabilities"]
    )
    assert actual["test_metrics"] == plain["test_metrics"]
    assert actual["preprocessing_metadata"] == plain["preprocessing_metadata"]


def test_prediction_hook_does_not_serialize_typed_fold_evidence(monkeypatch):
    from offshore_dl.evaluation.classification_scores import (
        ClassificationScoreArtifact,
        ClassificationScoreKind,
    )

    seed()
    run = runner()
    run_fold = run._run_fold

    def retain_evidence(*args, **kwargs):
        result = run_fold(*args, **kwargs)
        result["validation_score_matrix"] = ClassificationScoreArtifact.from_values(
            np.zeros((10, 2)), (0, 1), ClassificationScoreKind.LOGITS
        )
        return result

    monkeypatch.setattr(run, "_run_fold", retain_evidence)
    predicted = []
    result = run.run_nested(
        np.arange(50), np.arange(50, 60), after_prediction=predicted.append
    )
    assert predicted[0]["test_metrics"] == result["test_metrics"]
    assert result["test_probabilities"] is not None
    assert predicted[0]["test_probabilities"] == result["test_probabilities"].tolist()


def test_final_fold_pause_resume_keeps_prefix_and_rng():
    seed()
    plain = runner().run_nested(np.arange(50), np.arange(50, 60))
    seed()
    checkpoint = {}

    def stop(index, results, best_epochs):
        if index == 1:
            checkpoint.update(
                folds=copy.deepcopy(results),
                epochs=best_epochs,
                rng=capture_rng_state(),
            )
            raise Pause()

    with pytest.raises(Pause):
        runner().run_nested(
            np.arange(50), np.arange(50, 60), final_fold_checkpoint=stop
        )
    resumed = runner()
    restore_rng_state(checkpoint["rng"])
    seen = []
    actual = resumed.run_nested(
        np.arange(50),
        np.arange(50, 60),
        completed_final_fold_results=checkpoint["folds"],
        final_fold_checkpoint=lambda i, r, e: seen.append(i),
    )
    assert seen == [2, 3, 4]
    assert checkpoint["epochs"] == [
        f["history"]["best_epoch"] for f in checkpoint["folds"]
    ]
    np.testing.assert_array_equal(
        actual["test_probabilities"], plain["test_probabilities"]
    )


@pytest.mark.parametrize("corruption", ["keys", "nonfinite"])
def test_corrupt_fit_state_refused_without_retraining(monkeypatch, corruption):
    seed()
    fits = []
    plain = runner().run_nested(
        np.arange(50), np.arange(50, 60), after_final_fit=fits.append
    )
    monkeypatch.setattr(
        Trainer, "fit_fixed_epochs", lambda *a, **k: pytest.fail("refit")
    )
    state_dict = (
        {"wrong": torch.zeros(1)}
        if corruption == "keys"
        else {
            key: torch.full_like(value, float("nan"))
            for key, value in fits[0].model_state_dict.items()
        }
    )
    bad = replace(fits[0], model_state_dict=state_dict)
    with pytest.raises((ValueError, RuntimeError), match="state_dict|state dict"):
        runner().run_nested(
            np.arange(50),
            np.arange(50, 60),
            completed_final_fold_results=plain["cv_fold_results"],
            restore_final_fit=bad,
        )


def test_cursor_winner_overrides_monkeypatched_study_best_trial(tmp_path, monkeypatch):
    seed()
    study = optuna.create_study(direction="maximize")
    different = optuna.trial.create_trial(
        value=0.99,
        params={"lr": 0.9},
        distributions={"lr": optuna.distributions.FloatDistribution(0.0, 1.0)},
    )
    monkeypatch.setattr(
        optuna.study.Study, "best_trial", property(lambda self: different)
    )
    assert study.best_trial.params == {"lr": 0.9}
    inputs = final_input(tmp_path, publish=False)
    assert inputs.evaluation is not None
    hpo_result = dict(inputs.evaluation.hpo_result)
    hpo_result["study"] = study
    hpo_result.update(
        best_trial=99, best_params={"lr": 0.9}, best_value=0.99
    )
    inputs = replace(inputs, evaluation=replace(inputs.evaluation, hpo_result=hpo_result))
    actual = run_stage1_final_phase(
        inputs,
        resume=FinalPhaseResume(
            best_trial=7, best_params={"lr": 0.001}, best_value=0.7
        ),
    )
    actual_hpo = actual.result["hpo"]
    actual_kwargs = actual.result["best_kwargs"]
    assert isinstance(actual_hpo, dict)
    assert isinstance(actual_kwargs, dict)
    assert actual_hpo["best_trial"] == 7
    assert actual_hpo["best_params"] == {"lr": 0.001}
    assert actual_hpo["best_value"] == 0.7
    assert actual_kwargs["lr"] == 0.001


@pytest.mark.parametrize("boundary", ["fold", "fit", "prediction"])
def test_paused_final_phase_does_not_publish(tmp_path, boundary):
    seed()

    def pause(*args):
        raise Pause()

    hooks = FinalPhaseHooks(
        **{
            "fold": {"final_fold_checkpoint": pause},
            "fit": {"after_final_fit": pause},
            "prediction": {"after_prediction": pause},
        }[boundary]
    )
    with pytest.raises(Pause):
        run_stage1_final_phase(final_input(tmp_path), hooks=hooks)
    assert not (tmp_path / "result.json").exists()


def test_predicted_resume_idempotent_and_repairs_partial_result(tmp_path, monkeypatch):
    seed()
    predicted = []
    actual = run_stage1_final_phase(
        final_input(tmp_path), hooks=FinalPhaseHooks(after_prediction=predicted.append)
    )
    path = tmp_path / "result.json"
    content = path.read_bytes()
    before = (path.stat().st_mtime_ns, hashlib.sha256(content).hexdigest())
    selected = actual.result["hpo"]
    assert isinstance(selected, dict)
    assert isinstance(selected["best_trial"], int)
    assert is_json_object(selected["best_params"])
    assert isinstance(selected["best_value"], float)
    resume = FinalPhaseResume(
        best_trial=selected["best_trial"],
        best_params=selected["best_params"],
        best_value=selected["best_value"],
        predicted=predicted[0],
    )
    monkeypatch.setattr(
        Trainer, "fit_fixed_epochs", lambda *a, **k: pytest.fail("refit")
    )
    run_stage1_final_phase(final_input(tmp_path), resume=resume)
    assert (
        path.stat().st_mtime_ns,
        hashlib.sha256(path.read_bytes()).hexdigest(),
    ) == before
    path.write_text('{"partial":')
    published = []
    run_stage1_final_phase(
        final_input(tmp_path),
        resume=resume,
        hooks=FinalPhaseHooks(after_published=published.append),
    )
    assert path.read_bytes() == content
    assert published[0]["artifacts"][str(path)] == before[1]


def test_crash_after_result_write_replays_publication(tmp_path):
    seed()
    predicted = []

    def crash(_):
        raise Pause()

    with pytest.raises(Pause):
        run_stage1_final_phase(
            final_input(tmp_path),
            hooks=FinalPhaseHooks(
                after_prediction=predicted.append, after_published=crash
            ),
        )
    path = tmp_path / "result.json"
    before = path.stat().st_mtime_ns
    saved = predicted[0]
    run_stage1_final_phase(
        final_input(tmp_path),
        resume=FinalPhaseResume(
            best_trial=saved.result["hpo"]["best_trial"],
            best_params=saved.result["hpo"]["best_params"],
            best_value=saved.result["hpo"]["best_value"],
            predicted=saved,
        ),
    )
    assert path.stat().st_mtime_ns == before


@pytest.mark.parametrize("boundary", ["fold", "fit", "predicted", "published"])
def test_subprocess_boundary_replay_matches_plain(tmp_path, boundary):
    def run(root, *args):
        command = [
            sys.executable,
            "-m",
            "tests.stage1_final_resume_qa",
            "--root",
            str(root),
            *args,
        ]
        result = subprocess.run(command, check=False, text=True, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    plain, split = tmp_path / "plain", tmp_path / "split"
    run(plain)
    run(split, "--stop", boundary)
    assert (split / "result.json").exists() is (boundary == "published")
    mode = "predicted" if boundary == "published" else boundary
    run(split, "--mode", mode, "--compare", str(plain / "trace.json"))
    assert json.loads((split / "trace.json").read_text()) == json.loads(
        (plain / "trace.json").read_text()
    )
    before = (split / "result.json").stat().st_mtime_ns
    run(split, "--mode", "published", "--compare", str(plain / "trace.json"))
    assert (split / "result.json").stat().st_mtime_ns == before


def test_predicted_resume_repairs_sidecars_but_keeps_matching_artifacts(
    tmp_path, monkeypatch
):
    from offshore_dl.evaluation.three_w_campaign_registry import load_three_w_protocol
    from offshore_dl.evaluation.three_w_hpo_publication import RepositoryIdentity
    from offshore_dl.training import stage1_final_phase as phase
    from tests.test_3w_prediction_producers import (
        _arbitrary_claim_source,
        _golden_material,
        _golden_plan,
    )

    # Only repository cleanliness is external to this publication integration.
    # All source/selection/evidence bindings and actual atomic writers run.
    monkeypatch.setattr(phase, "require_repository_identity", lambda *args: None)
    root = tmp_path / "3w" / "resume"
    source = _arbitrary_claim_source()
    selected = hpo_section(source)
    best_trial = selected["best_trial"]
    best_params = selected["best_params"]
    best_value = selected["best_value"]
    assert isinstance(best_trial, int)
    assert isinstance(best_params, dict)
    assert isinstance(best_value, float)
    inputs = phase.FinalPhaseInput(
        result=dict(source),
        prediction_material=_golden_material(),
        publication=phase.FinalPhasePublication(
            output_path=root / "random_forest.json",
            model_name="random_forest",
            dataset="3w",
            campaign_summary_path=root / "summary.json",
            campaign_metadata={},
            campaign_id="resume",
            prediction_plan=_golden_plan(),
            prediction_protocol=load_three_w_protocol(),
            repository_root=Path.cwd(),
            repository_identity=RepositoryIdentity("1" * 40, "2" * 64),
        ),
    )
    predicted = []
    actual = phase.run_stage1_final_phase(
        inputs, hooks=phase.FinalPhaseHooks(after_prediction=predicted.append)
    )
    assert actual.publication_ref is not None
    artifacts = actual.publication_ref["artifacts"]
    assert isinstance(artifacts, dict)
    saved = {
        Path(path): (Path(path).read_bytes(), Path(path).stat().st_mtime_ns)
        for path in artifacts
    }
    assert len(saved) == 3
    resume = phase.FinalPhaseResume(
        best_trial=best_trial,
        best_params=best_params,
        best_value=best_value,
        predicted=predicted[0],
    )
    phase.run_stage1_final_phase(inputs, resume=resume)
    assert all(path.stat().st_mtime_ns == mtime for path, (_, mtime) in saved.items())
    sidecars = [path for path in saved if path != root / "random_forest.json"]
    sidecars[0].write_text('{"partial":')
    sidecars[1].write_text('{"wrong":true}')
    phase.run_stage1_final_phase(inputs, resume=resume)
    assert all(path.read_bytes() == content for path, (content, _) in saved.items())
    assert (root / "random_forest.json").stat().st_mtime_ns == saved[
        root / "random_forest.json"
    ][1]


@pytest.mark.parametrize(
    "route",
    ["ordinary", "predicted_missing", "predicted_matching", "predicted_mismatched"],
)
def test_sidecar_failure_rolls_back_result_on_both_publication_paths(
    tmp_path, monkeypatch, route
):
    from offshore_dl.evaluation.three_w_campaign_registry import load_three_w_protocol
    from offshore_dl.evaluation.three_w_hpo_publication import RepositoryIdentity
    from offshore_dl.training import stage1_final_phase as phase
    from tests.test_3w_prediction_producers import (
        _arbitrary_claim_source,
        _golden_material,
        _golden_plan,
    )

    monkeypatch.setattr(phase, "require_repository_identity", lambda *args: None)
    root = tmp_path / "3w" / "resume"
    path = root / "random_forest.json"
    source = _arbitrary_claim_source()
    selected = hpo_section(source)
    best_trial = selected["best_trial"]
    best_params = selected["best_params"]
    best_value = selected["best_value"]
    assert isinstance(best_trial, int)
    assert isinstance(best_params, dict)
    assert isinstance(best_value, float)
    protocol = load_three_w_protocol()
    publication = phase.FinalPhasePublication(
        output_path=path,
        model_name="random_forest",
        dataset="3w",
        campaign_summary_path=root / "summary.json",
        campaign_metadata={},
        campaign_id="resume",
        prediction_plan=_golden_plan(),
        prediction_protocol=protocol,
        repository_root=Path.cwd(),
        repository_identity=RepositoryIdentity("1" * 40, "2" * 64),
    )
    inputs = phase.FinalPhaseInput(
        result=dict(source), prediction_material=_golden_material()
    )
    predicted = phase.run_stage1_final_phase(inputs)
    if route in ("predicted_matching", "predicted_mismatched"):
        phase.run_stage1_final_phase(replace(inputs, publication=publication))
        member = next(
            member for member in protocol.members if member.name == "random_forest"
        )
        (root / member.artifact_path).unlink()
        if route == "predicted_mismatched":
            path.write_text('{"partial":')
    calls = []

    def fail_sidecar(*args):
        # Exercise the real publication sequence, after the result and witness.
        assert path.exists()
        calls.append("sidecar")
        raise OSError("injected sidecar failure")

    inputs = replace(
        inputs,
        publication=replace(
            publication, prediction_writer=fail_sidecar, new_prediction_paths=[]
        ),
    )
    resume = (
        None
        if route == "ordinary"
        else phase.FinalPhaseResume(
            best_trial=best_trial,
            best_params=best_params,
            best_value=best_value,
            predicted=predicted,
        )
    )
    with pytest.raises(OSError, match="injected sidecar failure"):
        phase.run_stage1_final_phase(inputs, resume=resume)
    assert calls == ["sidecar"]
    assert not path.exists()


@pytest.mark.parametrize(
    "value",
    [{"unsupported": object()}, {"nonfinite": float("nan")}],
    ids=["type_error", "value_error"],
)
def test_metadata_parser_preserves_prediction_contract_error(value):
    from offshore_dl.evaluation.three_w_prediction_contract import (
        PredictionContractError,
    )
    from offshore_dl.training.stage1_final_phase import _strict_json_object

    with pytest.raises((TypeError, ValueError)) as serialization_error:
        json.dumps(value, allow_nan=False)
    field = "effective_execution.model_shape_metadata"
    with pytest.raises(PredictionContractError) as raised:
        _strict_json_object(value, field)
    assert raised.value.code == "type"
    assert raised.value.field == field
    assert raised.value.detail == str(serialization_error.value)
    assert type(raised.value.__cause__) is type(serialization_error.value)
