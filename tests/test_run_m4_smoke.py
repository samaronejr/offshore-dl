# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportIndexIssue=false, reportOptionalSubscript=false, reportReturnType=false
from __future__ import annotations

import ast
import builtins
import hashlib
import importlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from offshore_dl.campaigns import CampaignManifest
from offshore_dl.campaigns.execution_identity import EXECUTION_IDENTITY_FIELDS
from offshore_dl.campaigns.receipt_v3 import build_v3_identity_sections
from offshore_dl.data.smoke_slice import SmokeExample, SmokeSliceResult
from tests.test_campaign_manifest_schema_dispatch import synthetic_v3_header
from tests.test_campaign_manifest_v2_golden import golden_v2_job

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_m4_smoke.py"
DATASET_FINGERPRINT = "7" * 64
SLICE_FINGERPRINT = f"sha256:{'8' * 64}"


def _canonical_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_m4_smoke_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _smoke_budget(model: str) -> dict[str, object]:
    common: dict[str, object] = {
        "sample_cap": 4,
        "slice_fingerprint": SLICE_FINGERPRINT,
    }
    if model == "random_forest":
        common.update(
            {
                "estimator_cap": 20,
                "estimator_max_depth": 8,
                "estimator_n_jobs": 1,
            }
        )
    else:
        common.update({"max_epochs": 2, "max_batches_per_epoch": 2})
    return common


def _cdf_authority(tmp_path: Path) -> tuple[CampaignManifest, dict[str, object]]:
    results_root = (tmp_path / "rrv1-artifacts").resolve()
    header = synthetic_v3_header(
        campaign_id="rrv1-smoke_cdf-20260822T120000Z",
        family="smoke_cdf",
        source_commit=_git("rev-parse", "HEAD"),
        repository_tree_hash=_git("rev-parse", "HEAD^{tree}"),
        results_root=str(results_root),
        dataset_fingerprints={"cdf": DATASET_FINGERPRINT},
        smoke_policy={
            "functional_smoke_test_only": True,
            "claim_grade": False,
            "timeout_seconds": 10,
            "max_attempts": 1,
        },
        effective=False,
        m4_authorized=False,
        promotion_allowed=False,
    )
    authority = CampaignManifest.create(
        tmp_path / "campaign",
        header,
        [
            golden_v2_job(
                dataset="cdf",
                dataset_fingerprint=DATASET_FINGERPRINT,
                model="lstm",
                task="anomaly",
                horizon=None,
                well_mode="na",
                seed=42,
                artifact_relpath="lstm.json",
                smoke_budget=_smoke_budget("lstm"),
            )
        ],
    )
    attempt = authority.state()["attempts"][0]
    assert isinstance(attempt, dict)
    return authority, attempt


def _three_w_authority(
    tmp_path: Path,
) -> tuple[CampaignManifest, dict[str, dict[str, object]]]:
    results_root = (tmp_path / "rrv1-three-w-artifacts").resolve()
    header = synthetic_v3_header(
        campaign_id="rrv1-smoke_3w-20260822T120000Z",
        family="smoke_3w",
        source_commit=_git("rev-parse", "HEAD"),
        repository_tree_hash=_git("rev-parse", "HEAD^{tree}"),
        results_root=str(results_root),
        dataset_fingerprints={"3w": DATASET_FINGERPRINT},
        smoke_policy={
            "functional_smoke_test_only": True,
            "claim_grade": False,
            "timeout_seconds": 10,
            "max_attempts": 1,
        },
        effective=False,
        m4_authorized=False,
        promotion_allowed=False,
    )
    jobs = [
        golden_v2_job(
            dataset="3w",
            dataset_fingerprint=DATASET_FINGERPRINT,
            model=model,
            task="classification",
            horizon=None,
            well_mode="na",
            seed=index,
            artifact_relpath=f"{model}.json",
            smoke_budget=_smoke_budget(model),
        )
        for index, model in enumerate(("convtimenet", "random_forest"), start=1)
    ]
    authority = CampaignManifest.create(tmp_path / "campaign", header, jobs)
    attempts = authority.state()["attempts"]
    assert isinstance(attempts, list)
    by_model = {
        str(attempt["model"]): attempt
        for attempt in attempts
        if isinstance(attempt, dict)
    }
    return authority, by_model


def _write_accepted_receipt(
    authority: CampaignManifest, attempt: dict[str, object]
) -> None:
    header = authority.manifest()["header"]
    assert isinstance(header, dict)
    execution_contract = header["execution_contract"]
    environment_contract = header["environment_contract"]
    assert isinstance(execution_contract, dict)
    assert isinstance(environment_contract, dict)
    observed_identity = {
        field: execution_contract[field] for field in EXECUTION_IDENTITY_FIELDS
    }
    signed_identity = {
        "identity_token_sha256": f"sha256:{'9' * 64}",
        "identity_token_audience": "synthetic-smoke-acceptance",
        "identity_token_verified_issuer": "https://accounts.google.com",
        "identity_token_verified_claims": {
            field: observed_identity[field]
            for field in ("project_id", "zone", "instance_id", "instance_name")
        },
        "identity_token_verification_utc": "2026-08-22T12:00:00Z",
        "identity_token_verification_status": "verified",
    }
    sections = build_v3_identity_sections(
        execution_contract=execution_contract,
        observed_identity=observed_identity,
        signed_identity=signed_identity,
        expected_environment=environment_contract,
        observed_environment=environment_contract,
    )
    authority.worker(
        str(attempt["attempt_id"]), results_root=authority.results_root
    ).write_execution_receipt(
        {
            "receipt_schema_version": 3,
            "manifest_hash": authority.content_hash,
            "cell_id": attempt["cell_id"],
            "attempt_id": attempt["attempt_id"],
            "attempt_number": attempt["attempt_number"],
            "results_root": str(authority.results_root),
            "source_commit": header["source_commit"],
            "repository_tree_hash": header["repository_tree_hash"],
            "worktree_status_clean": True,
            "venue": "gcp",
            "slurm_job_id": None,
            "slurm_partition": None,
            "slurm_array_task_id": None,
            **environment_contract,
            "environment_contract_sha256": header["environment_contract_sha256"],
            "finished_utc": None,
            "exit_code": None,
            **sections,
        }
    )


def _dataset_root(tmp_path: Path, fingerprint: str = DATASET_FINGERPRINT) -> Path:
    root = tmp_path / "dataset"
    root.mkdir(parents=True)
    (root / "processed_dataset_fingerprint.txt").write_text(
        f"{fingerprint}\n", encoding="utf-8"
    )
    return root


def _authority_args(
    authority: CampaignManifest,
    attempt: dict[str, object],
    dataset_root: Path,
    *,
    model_factory: str,
) -> list[str]:
    return [
        "--campaign-dir",
        str(authority.campaign_dir),
        "--cell-id",
        str(attempt["cell_id"]),
        "--attempt-id",
        str(attempt["attempt_id"]),
        "--results-root",
        str(authority.results_root),
        "--dataset-root",
        str(dataset_root),
        "--model-factory",
        model_factory,
    ]


def _write_test_spec(
    tmp_path: Path,
    *,
    dataset: str = "cdf",
    model: str = "lstm",
    task: str = "anomaly",
    artifact_relpath: str | None = None,
    smoke_budget: dict[str, object] | None = None,
) -> Path:
    spec = {
        "header": {
            "smoke_policy": {
                "functional_smoke_test_only": True,
                "claim_grade": False,
                "timeout_seconds": 10,
                "max_attempts": 1,
            }
        },
        "cell": {
            "cell_id": f"smoke-test/{dataset}/{model}",
            "dataset": dataset,
            "dataset_fingerprint": DATASET_FINGERPRINT,
            "model": model,
            "task": task,
            "horizon": None,
            "well_mode": "na",
            "selected_well": None,
            "artifact_relpath": artifact_relpath or f"{model}.json",
            "smoke_budget": smoke_budget or _smoke_budget(model),
        },
    }
    path = tmp_path / "spec.json"
    path.write_text(f"{json.dumps(spec)}\n", encoding="utf-8")
    return path


def _test_args(
    spec: Path,
    out: Path,
    dataset_root: Path,
    *,
    model_factory: str = "fake",
) -> list[str]:
    return [
        "--spec",
        str(spec),
        "--out",
        str(out),
        "--dataset-root",
        str(dataset_root),
        "--model-factory",
        model_factory,
    ]


def _fake_slice(
    count: int = 4,
    *,
    task: str = "anomaly",
) -> SmokeSliceResult:
    examples: list[SmokeExample] = []
    for index in range(count):
        inputs = np.full((48, 3), index + 1, dtype=np.float32)
        examples.append(
            SmokeExample(
                inputs=inputs,
                targets=inputs.copy() if task != "classification" else None,
                label=index % 2 if task == "classification" else None,
                well=None,
                logical_path="synthetic.parquet",
                input_row_range=(index * 48, (index + 1) * 48),
                target_row_range=(index * 48, (index + 1) * 48),
            )
        )
    return SmokeSliceResult(
        examples=tuple(examples),
        slice_fingerprint=SLICE_FINGERPRINT,
        dataset_fingerprint=DATASET_FINGERPRINT,
        adapter_rule_id="synthetic-test-v1",
        sample_cap=count,
        fingerprint_input={"synthetic": True},
    )


def _spawn_grandchild(marker: Path) -> None:
    grandchild = subprocess.Popen(["sh", "-c", "sleep 60 & wait"])
    marker.write_text(f"{os.getpgrp()} {grandchild.pid}\n", encoding="utf-8")
    grandchild.wait()


def test_dataset_root_is_required_in_test_mode(tmp_path: Path) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text("{}\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--spec",
            str(spec),
            "--out",
            str(tmp_path / "out"),
            "--model-factory",
            "fake",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "--dataset-root" in completed.stderr
    assert "required" in completed.stderr


def test_default_factory_refused_without_gcp_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_module()
    authority, attempt = _cdf_authority(tmp_path)
    monkeypatch.setattr(module, "_slice_cell", lambda *_args, **_kwargs: _fake_slice())
    monkeypatch.setattr(
        module, "_resolve_model", lambda _name: module._CountingFakeNeural
    )
    imported: list[str] = []
    real_import = builtins.__import__

    def import_spy(name: str, *args: object, **kwargs: object) -> object:
        imported.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_spy)
    exit_code = module.main(
        _authority_args(
            authority,
            attempt,
            _dataset_root(tmp_path),
            model_factory="default",
        )
    )

    assert exit_code != 0
    assert "smoke_gate_refused" in capsys.readouterr().err
    assert not [name for name in imported if name.startswith("offshore_dl.models")]


@pytest.mark.parametrize(
    "receipt_defect",
    ["v2", "local", "environment_contract", "execution_contract", "source_identity"],
)
def test_runtime_gate_refuses_invalid_receipt_before_model_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    receipt_defect: str,
) -> None:
    module = _load_module()
    authority, attempt = _cdf_authority(tmp_path)
    _write_accepted_receipt(authority, attempt)
    receipt_path = authority.results_root / str(attempt["execution_receipt_path"])
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt_defect == "v2":
        receipt["receipt_schema_version"] = 2
    elif receipt_defect == "local":
        receipt["venue"] = "local"
    elif receipt_defect == "environment_contract":
        receipt["environment_contract_sha256"] = f"sha256:{'0' * 64}"
    elif receipt_defect == "execution_contract":
        receipt["expected_execution_identity"]["project_id"] = "wrong-project"
    else:
        receipt["source_commit"] = "0" * 40
    receipt_path.write_text(f"{json.dumps(receipt)}\n", encoding="utf-8")
    monkeypatch.setattr(module, "_slice_cell", lambda *_args, **_kwargs: _fake_slice())
    monkeypatch.setattr(
        module, "_resolve_model", lambda _name: module._CountingFakeNeural
    )
    imported: list[str] = []
    real_import = builtins.__import__

    def import_spy(name: str, *args: object, **kwargs: object) -> object:
        imported.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_spy)

    exit_code = module.main(
        _authority_args(
            authority,
            attempt,
            _dataset_root(tmp_path),
            model_factory="default",
        )
    )

    assert exit_code != 0
    assert "smoke_gate_refused" in capsys.readouterr().err
    assert not [name for name in imported if name.startswith("offshore_dl.models")]


def test_runtime_gate_refuses_default_factory_in_test_mode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_module()
    exit_code = module.main(
        _test_args(
            _write_test_spec(tmp_path),
            tmp_path / "out",
            _dataset_root(tmp_path),
            model_factory="default",
        )
    )

    assert exit_code != 0
    assert "smoke_gate_refused" in capsys.readouterr().err


@pytest.mark.parametrize("sidecar_state", ["mismatch", "missing"])
def test_dataset_root_fingerprint_mismatch_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sidecar_state: str,
) -> None:
    module = _load_module()
    dataset_root = _dataset_root(tmp_path, fingerprint="9" * 64)
    if sidecar_state == "missing":
        (dataset_root / "processed_dataset_fingerprint.txt").unlink()

    exit_code = module.main(
        _test_args(_write_test_spec(tmp_path), tmp_path / "out", dataset_root)
    )

    assert exit_code != 0
    assert "smoke_dataset_root_refused" in capsys.readouterr().err


def test_fake_neural_executes_exact_bounded_steps_and_writes_purpose_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()
    monkeypatch.setattr(module, "_slice_cell", lambda *_args, **_kwargs: _fake_slice())
    out = tmp_path / "out"

    exit_code = module.main(
        _test_args(
            _write_test_spec(tmp_path),
            out,
            _dataset_root(tmp_path),
        )
    )

    assert exit_code == 0
    result_path = out / "artifacts" / "lstm.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["rows_consumed"] == 2
    assert payload["optimizer_steps"] == 4
    assert payload["epochs"] == 2
    assert payload["batches"] == 4
    assert payload["artifact_purpose"] == "functional_smoke_test_only"
    assert payload["claim_eligible"] is False
    assert payload["claim_grade"] is False
    assert (out / "artifacts" / "model.pt").is_file()


def test_fake_estimator_uses_exact_caps_and_checks_prediction_shapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()
    monkeypatch.setattr(
        module,
        "_slice_cell",
        lambda *_args, **_kwargs: _fake_slice(task="classification"),
    )
    out = tmp_path / "out"
    spec = _write_test_spec(
        tmp_path,
        dataset="3w",
        model="random_forest",
        task="classification",
    )

    exit_code = module.main(_test_args(spec, out, _dataset_root(tmp_path)))

    assert exit_code == 0
    payload = json.loads(
        (out / "artifacts" / "random_forest.json").read_text(encoding="utf-8")
    )
    assert payload["rows_consumed"] == 4
    assert payload["rf_kwargs"] == {
        "n_estimators": 20,
        "max_depth": 8,
        "n_jobs": 1,
        "random_state": 42,
    }
    assert payload["predict_shape"] == [4]
    assert payload["predict_proba_shape"] == [4, 2]
    assert (out / "artifacts" / "model.joblib").is_file()


def test_fake_slice_above_sample_cap_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_module()
    monkeypatch.setattr(
        module, "_slice_cell", lambda *_args, **_kwargs: _fake_slice(count=101)
    )
    budget = _smoke_budget("lstm")
    budget["sample_cap"] = 100
    out = tmp_path / "out"

    exit_code = module.main(
        _test_args(
            _write_test_spec(tmp_path, smoke_budget=budget),
            out,
            _dataset_root(tmp_path),
        )
    )

    assert exit_code != 0
    assert "failed_execution" in capsys.readouterr().err
    assert not (out / "artifacts" / "lstm.json").exists()


def test_injected_execution_exception_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_module()

    def fail_slice(*_args: object, **_kwargs: object) -> SmokeSliceResult:
        raise RuntimeError("injected smoke failure")

    monkeypatch.setattr(module, "_slice_cell", fail_slice)
    out = tmp_path / "out"

    exit_code = module.main(
        _test_args(
            _write_test_spec(tmp_path),
            out,
            _dataset_root(tmp_path),
        )
    )

    assert exit_code != 0
    assert "failed_execution" in capsys.readouterr().err
    assert not (out / "artifacts" / "lstm.json").exists()


def test_accepted_gate_dispatches_exact_ctor_kwargs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()
    resolver = getattr(module, "_resolve_model", None)
    assert callable(resolver)
    cdf_authority, cdf_attempt = _cdf_authority(tmp_path / "cdf")
    three_w_authority, three_w_attempts = _three_w_authority(tmp_path / "three-w")
    attempts = {
        "lstm": (cdf_authority, cdf_attempt, _dataset_root(tmp_path / "cdf-data")),
        "convtimenet": (
            three_w_authority,
            three_w_attempts["convtimenet"],
            _dataset_root(tmp_path / "three-w-data"),
        ),
        "random_forest": (
            three_w_authority,
            three_w_attempts["random_forest"],
            _dataset_root(tmp_path / "rf-data"),
        ),
    }
    for authority, attempt, _root in attempts.values():
        _write_accepted_receipt(authority, attempt)

    lstm_module = importlib.import_module("offshore_dl.models.lstm")
    conv_module = importlib.import_module("offshore_dl.models.convtimenet")
    sklearn_ensemble = importlib.import_module("sklearn.ensemble")
    monkeypatch.setattr(lstm_module, "LSTMModel", module._CountingFakeNeural)
    monkeypatch.setattr(conv_module, "ConvTimeNetModel", module._CountingFakeNeural)
    monkeypatch.setattr(
        sklearn_ensemble, "RandomForestClassifier", module._CountingFakeEstimator
    )
    monkeypatch.setattr(
        module,
        "_slice_cell",
        lambda _root, cell: _fake_slice(
            task="classification" if cell["task"] == "classification" else "anomaly"
        ),
    )

    resolver_observations = tmp_path / "resolver-observations.txt"
    import_observations = tmp_path / "import-observations.txt"
    expected_symbols = {
        "lstm": lstm_module.LSTMModel,
        "convtimenet": conv_module.ConvTimeNetModel,
        "random_forest": sklearn_ensemble.RandomForestClassifier,
    }

    def resolver_spy(name: str) -> object:
        symbol = resolver(name)
        descriptor = os.open(
            resolver_observations,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        try:
            os.write(
                descriptor,
                f"{name}:{int(symbol is expected_symbols[name])}\n".encode(),
            )
        finally:
            os.close(descriptor)
        return symbol

    monkeypatch.setattr(module, "_resolve_model", resolver_spy)
    real_import = builtins.__import__

    def import_spy(name: str, *args: object, **kwargs: object) -> object:
        descriptor = os.open(
            import_observations,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        try:
            os.write(descriptor, f"{name}\n".encode())
        finally:
            os.close(descriptor)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_spy)
    payloads: dict[str, dict[str, object]] = {}
    for model, (authority, attempt, dataset_root) in attempts.items():
        assert module.main(
            _authority_args(
                authority,
                attempt,
                dataset_root,
                model_factory="default",
            )
        ) == 0
        result_path = authority.results_root / str(attempt["artifact_path"])
        assert result_path.relative_to(
            authority.results_root / str(attempt["attempt_root"])
        ) == Path("artifacts") / str(attempt["artifact_relpath"])
        payloads[model] = json.loads(result_path.read_text(encoding="utf-8"))
        assert payloads[model]["artifact_purpose"] == "functional_smoke_test_only"
        assert payloads[model]["claim_eligible"] is False
        assert payloads[model]["claim_grade"] is False

    assert set(resolver_observations.read_text(encoding="utf-8").splitlines()) == {
        "lstm:1",
        "convtimenet:1",
        "random_forest:1",
    }
    assert payloads["random_forest"]["rf_kwargs"] == {
        "n_estimators": 20,
        "max_depth": 8,
        "n_jobs": 1,
        "random_state": 42,
    }
    assert payloads["lstm"]["constructor_kwargs"] == {
        "task": "anomaly",
        "n_vars": 3,
        "n_classes": 10,
        "lr": 0.001,
        "weight_decay": 0.0,
        "hidden_size": 8,
        "num_layers": 1,
        "dropout": 0.0,
        "bidirectional": False,
        "horizon": 7,
        "window_size": 48,
    }
    assert payloads["convtimenet"]["constructor_kwargs"] == {
        "task": "classification",
        "n_vars": 3,
        "n_classes": 10,
        "lr": 0.001,
        "weight_decay": 0.0,
        "d_model": 8,
        "d_ff": 16,
        "patch_size": 8,
        "patch_stride": 4,
        "dw_ks": [7],
        "dropout": 0.0,
        "pooling_tp": "mean",
        "fc_dropout": 0.0,
        "window_size": 48,
    }
    imported = import_observations.read_text(encoding="utf-8").splitlines()
    assert "offshore_dl.run_experiment" not in imported
    assert "offshore_dl.training.experiment" not in imported


def test_timeout_kills_grandchild_process_group(tmp_path: Path) -> None:
    module = _load_module()
    supervisor = getattr(module, "_supervise", None)
    assert callable(supervisor)
    marker = tmp_path / "grandchild.txt"
    result = supervisor(_spawn_grandchild, (marker,), timeout_seconds=0.25)
    assert result.timed_out is True
    assert marker.is_file()
    pgid = int(marker.read_text(encoding="utf-8").split()[0])
    assert pgid == result.pgid

    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
    finally:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_authority_mode_runs_only_selected_cell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()
    authority, attempts = _three_w_authority(tmp_path)
    selected = attempts["convtimenet"]
    monkeypatch.setattr(
        module,
        "_slice_cell",
        lambda *_args, **_kwargs: _fake_slice(task="classification"),
    )

    assert module.main(
        _authority_args(
            authority,
            selected,
            _dataset_root(tmp_path),
            model_factory="fake",
        )
    ) == 0

    assert (authority.results_root / str(selected["artifact_path"])).is_file()
    assert not (
        authority.results_root / str(attempts["random_forest"]["artifact_path"])
    ).exists()


def test_missing_worker_output_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_module()
    monkeypatch.setattr(module, "_run_child_cell", lambda *_args: None)

    exit_code = module.main(
        _test_args(
            _write_test_spec(tmp_path),
            tmp_path / "out",
            _dataset_root(tmp_path),
        )
    )

    assert exit_code != 0
    assert "failed_execution" in capsys.readouterr().err


def _imported_module_names() -> set[str]:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"), filename=str(SCRIPT))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_entrypoint_ast_forbids_production_orchestration_imports() -> None:
    imported = _imported_module_names()
    assert "offshore_dl.run_experiment" not in imported
    assert "offshore_dl.evaluation.cv" not in imported
    assert not [name for name in imported if "run_production_" in name]

    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"), filename=str(SCRIPT))
    referenced = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
    } | {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert "MODEL_REGISTRY" not in referenced
    assert "ExperimentRunner" not in referenced


def test_bundle_helpers_are_one_dependency_light_shared_implementation() -> None:
    source = """
import builtins
import sys

blocked = {"joblib", "numpy", "torch"}
real_import = builtins.__import__

def reject_ml(name, *args, **kwargs):
    if name.partition(".")[0] in blocked:
        raise AssertionError(f"ML dependency imported: {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = reject_ml
from offshore_dl.campaigns import m4_smoke_bundle

assert callable(m4_smoke_bundle.finalize_smoke_bundle)
assert blocked.isdisjoint(sys.modules)
"""
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
    }
    completed = subprocess.run(
        [sys.executable, "-c", source],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr

    entrypoint = _load_module()
    bundle = importlib.import_module("offshore_dl.campaigns.m4_smoke_bundle")
    for name in (
        "SmokeEntrypointError",
        "smoke_bundle_layout",
        "write_smoke_bundle_records",
        "write_core_hash_manifest",
        "finalize_smoke_bundle",
    ):
        assert getattr(entrypoint, name) is getattr(bundle, name)


@pytest.mark.parametrize("_bundle_case", [None], ids=["bundle"])
def test_core_manifest_hashes_final_receipt_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _bundle_case: None,
) -> None:
    module = _load_module()
    attempt_root = tmp_path / "attempt-1"
    bundle_files = {
        "artifacts/lstm.json": _canonical_bytes({"result": "selected-cell"}),
        "artifacts/model.pt": b"checkpoint-bytes",
        "logs/execution.jsonl": _canonical_bytes({"event": "outputs_complete"}),
        "metadata/environment.json": _canonical_bytes({"python": "3.11"}),
    }
    for relpath, content in bundle_files.items():
        path = attempt_root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    receipt_path = attempt_root / "receipts" / "execution.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    pre_finish_bytes = _canonical_bytes(
        {"receipt_schema_version": 3, "finished_utc": None, "exit_code": None}
    )
    final_receipt_bytes = _canonical_bytes(
        {
            "receipt_schema_version": 3,
            "finished_utc": "2026-08-22T12:05:00Z",
            "exit_code": 0,
        }
    )
    receipt_path.write_bytes(pre_finish_bytes)

    order: list[str] = []

    def fake_finish_and_validate() -> None:
        order.append("receipt_finish")
        receipt_path.write_bytes(final_receipt_bytes)

    bundle = importlib.import_module("offshore_dl.campaigns.m4_smoke_bundle")
    real_manifest_writer = bundle.write_core_hash_manifest

    def ordered_manifest_writer(*args: object, **kwargs: object) -> Path:
        order.append("core_manifest")
        return real_manifest_writer(*args, **kwargs)

    monkeypatch.setattr(bundle, "write_core_hash_manifest", ordered_manifest_writer)
    manifest_path = module.finalize_smoke_bundle(
        attempt_root,
        artifact_relpath="lstm.json",
        checkpoint_name="model.pt",
        finish_and_validate_receipt=fake_finish_and_validate,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    receipt_entry = manifest["files"]["receipts/execution.json"]
    assert order == ["receipt_finish", "core_manifest"]
    assert receipt_entry == {
        "sha256": "sha256:" + hashlib.sha256(final_receipt_bytes).hexdigest(),
        "byte_count": len(final_receipt_bytes),
    }
    assert receipt_entry["sha256"] != (
        "sha256:" + hashlib.sha256(pre_finish_bytes).hexdigest()
    )


def test_bundle_entrypoint_writes_selected_outputs_and_canonical_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()
    monkeypatch.setattr(module, "_slice_cell", lambda *_args, **_kwargs: _fake_slice())
    attempt_root = tmp_path / "attempt-1"
    artifact_relpath = "selected/lstm.json"
    exit_code = module.main(
        _test_args(
            _write_test_spec(tmp_path, artifact_relpath=artifact_relpath),
            attempt_root,
            _dataset_root(tmp_path),
        )
    )

    assert exit_code == 0
    layout = module.smoke_bundle_layout(artifact_relpath, "model.pt")
    assert layout == {
        "result": "artifacts/selected/lstm.json",
        "checkpoint": "artifacts/model.pt",
        "execution_log": "logs/execution.jsonl",
        "environment": "metadata/environment.json",
        "execution_receipt": "receipts/execution.json",
        "validator_receipt": "receipts/validator.json",
        "attestation": "receipts/attestation.json",
        "core_manifest": "core-hash-manifest.json",
    }
    assert (attempt_root / layout["result"]).is_file()
    assert (attempt_root / layout["checkpoint"]).is_file()

    log_path = attempt_root / layout["execution_log"]
    environment_path = attempt_root / layout["environment"]
    log_lines = log_path.read_bytes().splitlines(keepends=True)
    assert log_lines
    assert all(_canonical_bytes(json.loads(line)) == line for line in log_lines)
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    assert environment
    assert environment_path.read_bytes() == _canonical_bytes(environment)
    assert not (attempt_root / layout["validator_receipt"]).exists()
    assert not (attempt_root / layout["attestation"]).exists()


def test_bundle_core_manifest_exact_file_set_recomputes_all_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()
    monkeypatch.setattr(module, "_slice_cell", lambda *_args, **_kwargs: _fake_slice())
    attempt_root = tmp_path / "attempt-1"
    artifact_relpath = "selected/lstm.json"
    assert module.main(
        _test_args(
            _write_test_spec(tmp_path, artifact_relpath=artifact_relpath),
            attempt_root,
            _dataset_root(tmp_path),
        )
    ) == 0
    layout = module.smoke_bundle_layout(artifact_relpath, "model.pt")
    receipt_path = attempt_root / layout["execution_receipt"]
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_bytes(
        _canonical_bytes(
            {"receipt_schema_version": 3, "finished_utc": None, "exit_code": None}
        )
    )
    for excluded_relpath in (
        layout["validator_receipt"],
        "receipts/smoke-validator-detail.json",
        layout["attestation"],
    ):
        excluded_path = attempt_root / excluded_relpath
        excluded_path.write_bytes(_canonical_bytes({"later_todo_fixture": True}))

    final_receipt = _canonical_bytes(
        {
            "receipt_schema_version": 3,
            "finished_utc": "2026-08-22T12:05:00Z",
            "exit_code": 0,
        }
    )

    def fake_finish_and_validate() -> None:
        receipt_path.write_bytes(final_receipt)

    manifest_path = module.finalize_smoke_bundle(
        attempt_root,
        artifact_relpath=artifact_relpath,
        checkpoint_name="model.pt",
        finish_and_validate_receipt=fake_finish_and_validate,
    )
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    expected_core_paths = {
        layout["result"],
        layout["checkpoint"],
        layout["execution_log"],
        layout["environment"],
        layout["execution_receipt"],
    }

    assert manifest_bytes == _canonical_bytes(manifest)
    assert manifest == {
        "schema": "offshore_dl.functional_smoke_core_hash_manifest",
        "schema_version": 1,
        "artifact_purpose": "functional_smoke_test_only",
        "claim_eligible": False,
        "claim_grade": False,
        "files": manifest["files"],
    }
    assert set(manifest["files"]) == expected_core_paths
    assert {
        layout["core_manifest"],
        layout["validator_receipt"],
        "receipts/smoke-validator-detail.json",
        layout["attestation"],
    }.isdisjoint(manifest["files"])
    for relpath, entry in manifest["files"].items():
        content = (attempt_root / relpath).read_bytes()
        assert entry == {
            "sha256": "sha256:" + hashlib.sha256(content).hexdigest(),
            "byte_count": len(content),
        }


@pytest.mark.parametrize(
    "defect",
    ["absent", "empty", "non_contained", "duplicate", "unsupported"],
)
def test_bundle_core_paths_fail_closed(tmp_path: Path, defect: str) -> None:
    module = _load_module()
    attempt_root = tmp_path / "attempt-1"
    layout = module.smoke_bundle_layout("lstm.json", "model.pt")
    core_paths: list[object] = [
        layout["result"],
        layout["checkpoint"],
        layout["execution_log"],
        layout["environment"],
        layout["execution_receipt"],
    ]
    for relpath in core_paths:
        assert isinstance(relpath, str)
        path = attempt_root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"nonempty")

    if defect == "absent":
        (attempt_root / str(core_paths[0])).unlink()
    elif defect == "empty":
        (attempt_root / str(core_paths[0])).write_bytes(b"")
    elif defect == "non_contained":
        outside = tmp_path / "outside-receipt.json"
        outside.write_bytes(b"outside")
        receipt_path = attempt_root / str(core_paths[-1])
        receipt_path.unlink()
        receipt_path.symlink_to(outside)
    elif defect == "duplicate":
        core_paths.append(core_paths[0])
    else:
        core_paths[0] = "artifacts/unsupported.bin"

    with pytest.raises(module.SmokeEntrypointError):
        module.write_core_hash_manifest(attempt_root, core_paths)
