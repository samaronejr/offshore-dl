from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal, assert_never

import pytest

from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.evaluation.three_w_effective_execution import (
    create_effective_execution_snapshot,
    effective_execution_payload,
)
from offshore_dl.evaluation.three_w_prediction_contract import ConfigSourceIdentity
from offshore_dl.training.hpo_artifact_writer import claim_grade_payload
from offshore_dl.training.hpo_result_schema import (
    ClaimGradeHpoResult,
    assess_hpo_model_result,
)
from tests.fkmad_canonical_fixtures import canonical_hpo_result

ROOT = Path(__file__).resolve().parents[1]


def _claim(model: str, d_model: int = 111, defect: str = "") -> JsonObject:
    params: JsonObject = {"d_model": d_model, "lr": 0.003}
    config: JsonObject = {
        "model": {"name": model},
        "data": {"name": "3w", "task": "classification"},
    }
    kwargs: JsonObject = {
        **params, "task": "classification", "window_size": 14, "n_classes": 10,
        "n_vars": 81,
    }
    if defect == "model":
        config["model"] = {"name": "other"}
    elif defect == "missing_model":
        config["model"] = {}
    elif defect == "dataset":
        config["data"] = {"name": "volve", "task": "classification"}
    elif defect == "missing_dataset":
        config["data"] = {"task": "classification"}
    elif defect == "task":
        config["data"] = {"name": "3w", "task": "forecasting"}
    elif defect == "window":
        kwargs["window_size"] = 720
    elif defect == "branch":
        kwargs["branch_mode"] = "raw_plus_preprocessed"
    elif defect == "unsupported_param":
        params["unrouted_parameter"] = 1
        kwargs["unrouted_parameter"] = 1
    elif defect in ("input_norm_mode", "invalid_norm"):
        norm = "gated" if defect == "input_norm_mode" else "unknown"
        params["input_norm_mode"] = norm
        kwargs["input_norm_mode"] = norm
    elif defect == "effective_param":
        kwargs["d_model"] = 222
    elif defect == "missing_effective_param":
        del kwargs["d_model"]
    elif defect == "effective_lr":
        kwargs["lr"] = 0.02
    elif defect == "fractional_param":
        params["d_model"] = 111.5
        kwargs["d_model"] = 111.5
    sources = tuple(
        ConfigSourceIdentity(path, "a" * 64)
        for path in ("configs/base.yaml", "configs/data/3w.yaml", f"configs/models/{model}.yaml")
    )
    snapshot = create_effective_execution_snapshot(sources, config, params, kwargs)
    payload = canonical_hpo_result(
        "f1_macro", trial_values=(0.7, 0.8), final_cv_values=(0.72,) * 5,
        best_params=params, test_metrics={"f1_macro": 0.75}, n_train=80, n_test=20,
    )
    payload.update({
        "checkpoint_metric": "f1_macro",
        "preprocessing_profile": "A0_current_baseline",
        "effective_execution": effective_execution_payload(snapshot),
    })
    # Use the real runtime writer's benchmark-purpose envelope, not repaired input bytes.
    payload = claim_grade_payload(payload, "3w")
    if defect == "missing_identity":
        del payload["effective_execution"]
    elif defect == "profile":
        payload["preprocessing_profile"] = "A2_dual_branch"
    elif defect == "missing_profile":
        del payload["preprocessing_profile"]
    elif defect == "track":
        payload["evaluation_track"] = "productive_filtered"
    elif defect == "nested_profile":
        payload["campaign"] = {"preprocessing_profile": "A2_dual_branch"}
    elif defect == "top_model":
        payload["model"] = "other"
    elif defect == "top_dataset":
        payload["dataset"] = "volve"
    elif defect == "claim":
        payload["claim_grade"] = False
    elif defect == "digest":
        broken = effective_execution_payload(snapshot)
        broken["snapshot_sha256"] = "b" * 64
        payload["effective_execution"] = broken
    elif defect == "selected_params":
        payload["effective_execution"] = effective_execution_payload(
            create_effective_execution_snapshot(sources, config, {"d_model": 222}, kwargs)
        )
    return payload


@pytest.mark.parametrize("model", ["fkmad", "mambasl"])
@pytest.mark.parametrize("defect", [
    "smoke_purpose", "smoke_campaign", "smoke_suffix", "smoke_directory",
    "smoke_marker", "invalid_campaign", "absent_purpose", "absent_purpose_outside",
])
def test_exact_cli_rejects_non_claim_purpose_and_provenance(
    tmp_path: Path, model: str, defect: str,
) -> None:
    chosen = _setup(tmp_path, model)
    payload = _claim(model)
    if defect == "smoke_purpose":
        payload["artifact_purpose"] = "functional_smoke_test_only"
    elif defect == "smoke_campaign":
        payload["campaign_id"] = "rrv1-smoke_test"
    elif defect == "smoke_suffix":
        chosen = chosen.with_name(f"{model}.smoke.json")
    elif defect == "smoke_directory":
        chosen = chosen.parent / "task-f-smoke" / chosen.name
    elif defect == "smoke_marker":
        payload["diagnostics"] = {"rows_consumed": 80}
    elif defect == "invalid_campaign":
        payload["campaign_id"] = 42
    elif defect in ("absent_purpose", "absent_purpose_outside"):
        del payload["artifact_purpose"]
        if defect == "absent_purpose_outside":
            chosen = tmp_path / "scratch" / chosen.name
    else:
        raise AssertionError(defect)
    # Every rejection must be purpose/provenance-specific, not invalid HPO fields.
    assert isinstance(assess_hpo_model_result(payload, dataset="3w"), ClaimGradeHpoResult)
    chosen.parent.mkdir(parents=True, exist_ok=True)
    _ = chosen.write_text(json.dumps(payload))
    before = _snapshot(tmp_path)
    membership = set(tmp_path.rglob("*"))

    completed = _run(tmp_path, model, chosen)

    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert _snapshot(tmp_path) == before
    assert set(tmp_path.rglob("*")) == membership


@pytest.mark.parametrize("model", ["fkmad", "mambasl"])
def test_exact_cli_accepts_benchmark_purpose_outside_legacy_roots(
    tmp_path: Path, model: str,
) -> None:
    source = _setup(tmp_path, model)
    chosen = tmp_path / "named.json"
    _ = chosen.write_bytes(source.read_bytes())
    before = chosen.read_bytes(), chosen.stat().st_mtime_ns

    completed = _run(tmp_path, model, chosen)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (chosen.read_bytes(), chosen.stat().st_mtime_ns) == before
    assert json.loads((tmp_path / "launched.json").read_text())[model]["overrides"] == {"d_model": 111}


@pytest.mark.parametrize("model", ["fkmad", "mambasl"])
@pytest.mark.parametrize("target_kind", ["smoke_directory", "smoke_suffix", "benchmark"])
def test_exact_cli_checks_symlink_provenance(
    tmp_path: Path, model: str, target_kind: str,
) -> None:
    source = _setup(tmp_path, model)
    payload = _claim(model)
    assert isinstance(assess_hpo_model_result(payload, dataset="3w"), ClaimGradeHpoResult)
    if target_kind == "smoke_directory":
        target = source.parent / "task-f-smoke" / "result.json"
    elif target_kind == "smoke_suffix":
        target = source.parent / "result.smoke.json"
    elif target_kind == "benchmark":
        target = source.parent / "result.json"
    else:
        raise AssertionError(target_kind)
    target.parent.mkdir(parents=True, exist_ok=True)
    _ = target.write_text(json.dumps(payload))
    chosen = source.parent / "innocent.json"
    chosen.symlink_to(target.relative_to(chosen.parent))
    link_before = chosen.readlink()
    link_stat_before = chosen.lstat()
    before = _snapshot(tmp_path)
    artifacts_before = _snapshot(source.parent)
    membership = set(tmp_path.rglob("*"))

    completed = _run(tmp_path, model, chosen)

    if target_kind == "benchmark":
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert json.loads((tmp_path / "launched.json").read_text())[model]["overrides"] == {"d_model": 111}
    else:
        assert completed.returncode == 1, completed.stdout + completed.stderr
        assert "non_claim_artifact" in completed.stderr
        assert _snapshot(tmp_path) == before
        assert set(tmp_path.rglob("*")) == membership
    assert _snapshot(source.parent) == artifacts_before
    assert chosen.readlink() == link_before
    link_stat_after = chosen.lstat()
    assert (link_stat_after.st_ino, link_stat_after.st_mode, link_stat_after.st_mtime_ns) == (
        link_stat_before.st_ino, link_stat_before.st_mode, link_stat_before.st_mtime_ns,
    )
    assert not (tmp_path / "forbidden-call").exists()


@pytest.mark.parametrize("model", ["fkmad", "mambasl"])
@pytest.mark.parametrize("top_level", [None, "benchmark"])
@pytest.mark.parametrize("nested_id", ["rrv1-smoke_test", "benchmark", 42])
def test_exact_cli_checks_nested_campaign_provenance(
    tmp_path: Path, model: str, top_level: str | None, nested_id: str | int,
) -> None:
    chosen = _setup(tmp_path, model)
    payload = _claim(model)
    if top_level is not None:
        payload["campaign_id"] = top_level
    payload["campaign"] = {"campaign_id": nested_id}
    assert isinstance(assess_hpo_model_result(payload, dataset="3w"), ClaimGradeHpoResult)
    _ = chosen.write_text(json.dumps(payload))
    before = _snapshot(tmp_path)
    artifacts_before = _snapshot(chosen.parent)
    membership = set(tmp_path.rglob("*"))

    completed = _run(tmp_path, model, chosen)

    if nested_id == "benchmark":
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert json.loads((tmp_path / "launched.json").read_text())[model]["overrides"] == {"d_model": 111}
    else:
        assert completed.returncode == 1, completed.stdout + completed.stderr
        code = "invalid_exact_provenance" if nested_id == 42 else "non_claim_artifact"
        assert code in completed.stderr
        assert _snapshot(tmp_path) == before
        assert set(tmp_path.rglob("*")) == membership
    assert _snapshot(chosen.parent) == artifacts_before
    assert not (tmp_path / "forbidden-call").exists()


def _snapshot(root: Path) -> dict[str, tuple[bytes, int, int]]:
    return {
        str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mode, path.stat().st_mtime_ns)
        for path in root.rglob("*") if path.is_file()
    }


def _setup(root: Path, model: str, defect: str = "") -> Path:
    artifacts = root / "results/hpo/3w"
    artifacts.mkdir(parents=True)
    chosen = artifacts / f"{model}.hpo-v2.json"
    chosen.write_text(json.dumps(_claim(model, defect=defect)))
    (artifacts / f"{model}.hpo-v2-2.json").write_text(json.dumps(_claim(model, 222)))
    (artifacts / f"{model}.hpo-authority.json").write_bytes(b"{}")
    (artifacts / f"{model}.json").write_text(json.dumps(_claim(model, 333)))
    yaml = root / f"configs/models/{model}.yaml"
    yaml.parent.mkdir(parents=True)
    norm = "    input_norm_mode: instance\n" if model == "fkmad" else ""
    yaml.write_text(
        "model:\n  architecture:\n    d_model: 32\n" + norm + "  training:\n    lr: 0.01\n"
    )
    script = root / "scripts/run_production_3w_features.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        'import json\nfrom pathlib import Path\nMODELS = {}\n'
        f'MODELS["{model}"] = {{"overrides": {{}}}}\n'
        'Path("launched.json").write_text(json.dumps(MODELS))\n'
    )
    # Tripwires only replace forbidden authority/discovery entry points;
    # the real CLI parser, byte loader, contract parser, and apply code run.
    (root / "sitecustomize.py").write_text(
        'from pathlib import Path\n'
        'from offshore_dl.training import hpo_artifact_writer as writer\n'
        'from offshore_dl.training import hpo_artifact_authority as authority\n'
        'from offshore_dl.training import hpo_artifact_history as history\n'
        'def forbidden(*args, **kwargs):\n'
        '    Path("forbidden-call").write_text("called")\n'
        '    raise AssertionError("explicit input called authority/discovery")\n'
        'writer.existing_claim_grade_path = forbidden\n'
        'writer.current_artifact_path = forbidden\n'
        'authority.current_artifact_path = forbidden\n'
        'authority._discovered = forbidden\n'
        'history.discovered_artifact_paths = forbidden\n'
    )
    return chosen


def _run(root: Path, model: str, chosen: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / f"scripts/_apply_{model}_hpo_and_rerun.py"),
         "--hpo-artifact", str(chosen)],
        cwd=root, capture_output=True, text=True, check=False, timeout=30,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(root), str(ROOT / "src"))),
             "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
             "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )


@pytest.mark.parametrize("model", ["fkmad", "mambasl"])
@pytest.mark.parametrize("sibling", ["valid", "malformed"])
def test_exact_cli_uses_named_older_bytes(tmp_path: Path, model: str, sibling: str) -> None:
    chosen = _setup(tmp_path, model)
    if sibling == "malformed":
        chosen.with_name(f"{model}.hpo-v2-2.json").write_bytes(b"{")
    before = _snapshot(chosen.parent)
    completed = _run(tmp_path, model, chosen)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert _snapshot(chosen.parent) == before
    assert not (tmp_path / "forbidden-call").exists()
    assert json.loads((tmp_path / "launched.json").read_text())[model]["overrides"] == {"d_model": 111}
    norm = "    input_norm_mode: instance\n" if model == "fkmad" else ""
    assert (tmp_path / f"configs/models/{model}.yaml").read_text() == (
        "model:\n  architecture:\n    d_model: 111\n" + norm + "  training:\n    lr: 0.003\n"
    )


def test_exact_fkmad_routes_recorded_input_norm_mode(tmp_path: Path) -> None:
    chosen = _setup(tmp_path, "fkmad", "input_norm_mode")
    before = _snapshot(chosen.parent)
    completed = _run(tmp_path, "fkmad", chosen)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert _snapshot(chosen.parent) == before
    assert json.loads((tmp_path / "launched.json").read_text())["fkmad"]["overrides"] == {
        "d_model": 111, "input_norm_mode": "gated",
    }
    assert '    input_norm_mode: "gated"\n' in (
        tmp_path / "configs/models/fkmad.yaml"
    ).read_text()


@pytest.mark.parametrize("model", ["fkmad", "mambasl"])
@pytest.mark.parametrize("defect", [
    "model", "missing_model", "dataset", "missing_dataset", "task", "window",
    "branch", "missing_identity", "profile", "missing_profile", "track",
    "nested_profile", "top_model", "top_dataset", "claim", "digest",
    "selected_params", "malformed", "non_utf8", "missing_file", "directory",
    "unsupported_param", "invalid_norm", "effective_param", "missing_effective_param",
    "effective_lr", "fractional_param", "missing_target",
])
def test_exact_cli_rejects_without_any_write_or_launch(tmp_path: Path, model: str, defect: str) -> None:
    chosen = _setup(tmp_path, model, defect)
    if defect == "malformed":
        chosen.write_bytes(b"{")
    elif defect == "non_utf8":
        chosen.write_bytes(b"\xff")
    elif defect == "missing_file":
        chosen.unlink()
    elif defect == "directory":
        chosen.unlink()
        chosen.mkdir()
    elif defect == "missing_target":
        (tmp_path / f"configs/models/{model}.yaml").write_text("model:\n  architecture: {}\n")
    before = _snapshot(tmp_path)
    completed = _run(tmp_path, model, chosen)
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("model", ["fkmad", "mambasl"])
@pytest.mark.parametrize("defect", ["missing_override", "non_utf8", "missing_file"])
def test_exact_cli_rejects_invalid_production_target_before_either_write(
    tmp_path: Path,
    model: str,
    defect: Literal["missing_override", "non_utf8", "missing_file"],
) -> None:
    # Given valid exact evidence but a production target that cannot be prepared.
    chosen = _setup(tmp_path, model)
    target = tmp_path / "scripts/run_production_3w_features.py"
    match defect:
        case "missing_override":
            _ = target.write_text(
                target.read_text().replace('"overrides"', '"stale"')
                + '\nMODELS["other"] = {"overrides": {"d_model": 999}}\n'
            )
        case "non_utf8":
            _ = target.write_bytes(b"\xff")
        case "missing_file":
            target.unlink()
        case unreachable:
            assert_never(unreachable)
    before = _snapshot(tmp_path)
    membership = set(tmp_path.rglob("*"))

    # When the actual CLI attempts exact application.
    completed = _run(tmp_path, model, chosen)

    # Then neither edit, authority mutation nor production launch occurs.
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert _snapshot(tmp_path) == before
    assert set(tmp_path.rglob("*")) == membership


@pytest.mark.parametrize("model", ["fkmad", "mambasl"])
def test_exact_cli_updates_quoted_target_without_crossing_model_boundaries(
    tmp_path: Path, model: str,
) -> None:
    # Given a valid target with Unicode before its override and an unrelated model.
    chosen = _setup(tmp_path, model)
    target = tmp_path / "scripts/run_production_3w_features.py"
    _ = target.write_text(
        "import json\nfrom pathlib import Path\nMODELS = {}\n"
        f'if True:\n    MODELS[\'{model}\'] = {{"label": "{chr(231)}", "overrides": {{"d_model": 32}}}}\n'
        'MODELS["other"] = {"overrides": {"d_model": 999}}\n'
        'Path("launched.json").write_text(json.dumps(MODELS))\n'
    )

    # When the actual CLI applies the chosen artifact.
    completed = _run(tmp_path, model, chosen)

    # Then the intended model receives the selected parameters, not its neighbor.
    assert completed.returncode == 0, completed.stdout + completed.stderr
    launched = json.loads((tmp_path / "launched.json").read_text())
    assert launched[model]["overrides"] == {"d_model": 111}
    assert launched[model]["label"] == "\u00e7"
    assert launched["other"]["overrides"] == {"d_model": 999}
