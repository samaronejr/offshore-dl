from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from offshore_dl.evaluation.scalar_metric import JsonObject
from tests.fkmad_canonical_fixtures import canonical_hpo_result

ROOT = Path(__file__).resolve().parents[1]


def test_mambasl_apply_cli_is_directly_executable(tmp_path: Path) -> None:
    completed = subprocess.run(
        [str(ROOT / "scripts/_apply_mambasl_hpo_and_rerun.py"), "--help"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": os.pathsep.join(
                (str(Path(sys.executable).parent), os.environ["PATH"])
            ),
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _claim(d_model: int) -> JsonObject:
    return canonical_hpo_result(
        "f1_macro",
        trial_values=(0.7, 0.8),
        final_cv_values=(0.72, 0.82),
        best_params={"d_model": d_model, "lr": 0.003},
        test_metrics={"f1_macro": 0.75},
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


def _write_inputs(
    root: Path,
    model: str,
) -> tuple[Path, Path, Path, bytes, bytes]:
    artifact = root / "results" / "hpo" / "3w" / f"{model}.json"
    yaml_path = root / "configs" / "models" / f"{model}.yaml"
    production = root / "scripts" / "run_production_3w_features.py"
    artifact.parent.mkdir(parents=True)
    yaml_path.parent.mkdir(parents=True)
    production.parent.mkdir(parents=True)
    yaml_bytes = b"model:\n  architecture:\n    d_model: 32\ntraining:\n  lr: 0.01\n"
    production_bytes = f'MODELS["{model}"] = {{"overrides": {{}}}}\n'.encode()
    _ = yaml_path.write_bytes(yaml_bytes)
    _ = production.write_bytes(production_bytes)
    return artifact, yaml_path, production, yaml_bytes, production_bytes


@pytest.mark.parametrize(
    ("script_name", "model"),
    [
        ("_apply_fkmad_hpo_and_rerun.py", "fkmad"),
        ("_apply_mambasl_hpo_and_rerun.py", "mambasl"),
        ("_apply_convtimenet_hpo_and_rerun.py", "convtimenet"),
    ],
)
@pytest.mark.parametrize(
    ("layout", "expected_d_model", "expected_exit"),
    [
        ("basename", 111, 0),
        ("legacy_plus_versioned", 222, 0),
        ("multiple_with_malformed_middle", 333, 0),
        ("malformed_newer_rejects_prior_valid", None, 1),
        ("no_valid_claim", None, 1),
    ],
)
def test_apply_consumers_require_latest_claim_grade_artifact(
    tmp_path: Path,
    script_name: str,
    model: str,
    layout: str,
    expected_d_model: int | None,
    expected_exit: int,
) -> None:
    artifact, yaml_path, production, yaml_bytes, production_bytes = _write_inputs(
        tmp_path, model
    )
    if layout == "basename":
        _ = artifact.write_text(json.dumps(_claim(111), allow_nan=False))
    else:
        _ = artifact.write_text(json.dumps(_legacy_incomplete(), allow_nan=False))
        first = artifact.with_name(f"{model}.hpo-v2.json")
        if layout == "no_valid_claim":
            _ = first.write_text("{")
            wrong = _claim(444)
            wrong["hpo_schema_version"] = 999
            _ = artifact.with_name(f"{model}.hpo-v2-2.json").write_text(
                json.dumps(wrong, allow_nan=False)
            )
        else:
            _ = first.write_text(json.dumps(_claim(222), allow_nan=False))
            if layout in {
                "multiple_with_malformed_middle",
                "malformed_newer_rejects_prior_valid",
            }:
                _ = artifact.with_name(f"{model}.hpo-v2-2.json").write_text("{")
            if layout == "multiple_with_malformed_middle":
                _ = artifact.with_name(f"{model}.hpo-v2-3.json").write_text(
                    json.dumps(_claim(333), allow_nan=False)
                )

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / script_name),
            "--dry-run",
            "--skip-rerun",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == expected_exit
    assert yaml_path.read_bytes() == yaml_bytes
    assert production.read_bytes() == production_bytes
    if expected_d_model is not None:
        assert f'"d_model": {expected_d_model}' in completed.stdout
    else:
        assert "claim-grade" in completed.stderr


@pytest.mark.parametrize("model", ["fkmad", "mambasl"])
@pytest.mark.parametrize("layout", ["current", "repeated_names", "search_space_first"])
@pytest.mark.parametrize("params_kind", ["architecture", "lr_small", "lr_decimal"])
def test_apply_consumers_preserve_yaml_sections(
    tmp_path: Path,
    model: str,
    layout: str,
    params_kind: str,
) -> None:
    artifact, yaml_path, production, _, _ = _write_inputs(tmp_path, model)
    script_name = f"_apply_{model}_hpo_and_rerun.py"
    entry_point = tmp_path / "scripts" / script_name
    entry_point.write_bytes((ROOT / "scripts" / script_name).read_bytes())
    production.write_bytes(
        b'raise AssertionError("production must not run with --skip-rerun")\n'
        + production.read_bytes()
    )
    params: JsonObject
    if params_kind == "lr_small":
        params = {"lr": 0.0008}
    elif params_kind == "lr_decimal":
        params = {"lr": 0.002}
    elif model == "fkmad":
        params = {
            "d_model": 128, "d_state": 16, "n_fourier_freqs": 12,
            "fourier_rank": 64, "n_mamba_layers": 3, "dropout": 0.3,
            "gamma_z_init": 2.5,
        }
    else:
        params = {
            "d_model": 128, "d_state": 32, "d_ff": 512, "d_conv": 4,
            "expand": 2, "n_heads": 2, "dropout": 0.2,
        }
    claim = canonical_hpo_result(
        "f1_macro",
        trial_values=(0.7, 0.8),
        final_cv_values=(0.72, 0.82),
        best_params=params,
        test_metrics={"f1_macro": 0.75},
        n_train=80,
        n_test=20,
    )
    artifact_bytes = json.dumps(claim, allow_nan=False).encode()
    artifact.write_bytes(artifact_bytes)
    yaml_text = (ROOT / "configs" / "models" / f"{model}.yaml").read_text()
    prefix, marker, search_space = yaml_text.partition("  optuna_search_space:")
    assert marker
    search_space_text = marker + search_space
    if layout == "search_space_first":
        architecture, training_marker, training = prefix.partition("  training:")
        assert training_marker
        yaml_text = architecture + search_space_text + "\n" + training_marker + training
    elif layout == "repeated_names":
        repeated = "".join(f"    {name}: 999\n" for name in params)
        yaml_text = yaml_text.replace(
            "  architecture:\n", "  audit:\n" + repeated + "\n  architecture:\n", 1
        )
        yaml_text += "\nother:\n  architecture:\n" + repeated + "  training:\n    lr: 999\n"
    before = OmegaConf.create(yaml_text)
    expected_yaml = yaml_text
    for name, value in params.items():
        assert isinstance(value, (int, float))
        section = "training" if name == "lr" else "architecture"
        old_value = OmegaConf.select(before, f"model.{section}.{name}")
        old_line = f"    {name}: {old_value}\n"
        assert expected_yaml.count(old_line) == 1
        rendered = (
            f"{float(value):.10e}" if name == "lr" and value < 0.001 else str(value)
        )
        expected_yaml = expected_yaml.replace(old_line, f"    {name}: {rendered}\n", 1)
    yaml_path.write_text(yaml_text)

    completed = subprocess.run(
        [sys.executable, str(entry_point), "--skip-rerun"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    updated_yaml = yaml_path.read_text()
    assert search_space_text in updated_yaml
    assert updated_yaml == expected_yaml
    assert OmegaConf.load(yaml_path) == OmegaConf.create(expected_yaml)
    assert artifact.read_bytes() == artifact_bytes
    compile(production.read_text(), str(production), "exec")
