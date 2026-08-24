from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

import scripts.rrv1.taskf_smoke_orchestrator as taskf_orchestrator
from offshore_dl.campaigns import CampaignManifest
from offshore_dl.campaigns.bundle_attestation import BundleAttestationError
from offshore_dl.evaluation import m4_smoke_validation as smoke_validation
from scripts.rrv1.taskf_smoke_orchestrator import (
    CommandResult,
    OrchestratorDependencies,
    TaskFConfig,
    build_manifest_inputs,
    build_parser,
    orchestrate,
    production_dependencies,
    receipt_finish_argv,
    receipt_start_argv,
)

ROOT = Path(__file__).resolve().parents[1]
CLOSURE_PATH = (
    ROOT
    / "reports"
    / "rrv1"
    / "schema-v3-task-f-measurement-closure-20260820T235023Z.json"
)
CANARY_PATH = (
    ROOT / "reports" / "rrv1" / "m4-final-manifest-canary-cdf-e4b03de0.json"
)
THREE_W_INTENT_PATH = (
    ROOT / "reports" / "rrv1" / "m4-smoke-manifest-3w-9f4ecde6605a.json"
)
THREE_W_DATASET_ROOT = Path(
    "/home/samarone/rrv1/datasets/3w/84204f0ca85d3ec305889855119171da9989a69857170ff41005a666f39b0418"
)
CDF_DATASET_ROOT = Path(
    "/home/samarone/rrv1/datasets/cdf/247cee06fd67543cbc1f35258409290b0ac7cf4ac7c09a2d73eabe6d5e941136"
)
CDF_DATASET_FINGERPRINT = (
    "7fa2433888051a6461421ccf9a8270d06fb86281033461b17c80d078d5343028"
)
THREE_W_DATASET_FINGERPRINT = (
    "ee6062d1bfab678bccb5c4af789096a0376822b7fce3b17717eed5e8bf3e82c3"
)
CANARY_CORRESPONDENCE_FIELDS = (
    "dataset",
    "dataset_fingerprint",
    "model",
    "task",
    "horizon",
    "well_mode",
    "selected_well",
    "selected_well_token",
    "seed",
    "preprocessing_profile",
    "config_hash",
)


@pytest.fixture(autouse=True)
def preserve_pythonpath(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))


def test_clean_host_import_and_manifest_creation_need_no_ml_dependencies() -> None:
    source = f"""
import builtins
import json
import sys
import tempfile
from pathlib import Path

blocked = {{"google", "joblib", "numpy", "torch"}}
real_import = builtins.__import__

def reject_ml(name, *args, **kwargs):
    if name.partition(".")[0] in blocked:
        raise AssertionError(f"ML dependency imported: {{name}}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = reject_ml
import scripts.rrv1.taskf_smoke_orchestrator as orchestrator
import scripts.ci.emit_receipt as receipt_emitter

root = Path({str(ROOT)!r})
closure = json.loads((root / {str(CLOSURE_PATH.relative_to(ROOT))!r}).read_text())
canary = json.loads((root / {str(CANARY_PATH.relative_to(ROOT))!r}).read_text())
with tempfile.TemporaryDirectory() as directory:
    temp = Path(directory)
    header, jobs = orchestrator.build_manifest_inputs(
        campaign_id="rrv1-smoke_cdf-20260822T120000Z",
        source_commit="1" * 40,
        repository_tree_hash="2" * 40,
        created_utc="2026-08-22T12:00:00Z",
        results_root=temp / "rrv1-results",
        slice_fingerprint="sha256:" + "3" * 64,
        closure=closure,
        intent_manifest=canary,
    )
    authority = orchestrator.CampaignManifest.create(temp / "campaign", header, jobs)
    assert len(authority.manifest()["cells"]) == 1

    receipt_argv = orchestrator.receipt_start_argv(
        python_executable="/usr/bin/python3",
        checkout=root,
        authority_dir=temp / "campaign",
        attempt_id="cell/attempt-1",
        results_root=temp / "rrv1-results",
    )
    assert "--verify-identity-token-in-sif" in receipt_argv

    verifier = receipt_emitter.sif_token_verifier_factory(
        Path("/usr/bin/apptainer"),
        Path("/opt/rrv1/sif/offshore-dl_train.sif"),
    )
    assert type(verifier).__name__ == "SifGoogleTokenVerifier"

assert "scripts.run_m4_smoke" not in sys.modules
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


def test_production_validator_reopens_neural_checkpoint_in_measured_sif(
    tmp_path: Path,
    monkeypatch,
) -> None:
    attempt_root = tmp_path / "attempt-1"
    results_root = tmp_path / "results"
    observed: dict[str, object] = {}

    def fake_validate(
        authority: object,
        attempt_id: str,
        *,
        python_executable: str | Path,
        neural_reopen_command_prefix: tuple[str, ...],
        random_forest_reopen_command_prefix: tuple[str, ...],
    ) -> SimpleNamespace:
        observed.update(
            authority=authority,
            attempt_id=attempt_id,
            python_executable=python_executable,
            prefix=neural_reopen_command_prefix,
            random_forest_prefix=random_forest_reopen_command_prefix,
        )
        return SimpleNamespace(verdict="complete")

    class Authority:
        def __init__(self) -> None:
            self.results_root = results_root

        def attempt(self, attempt_id: str) -> dict[str, str]:
            assert attempt_id == "cell/attempt-1"
            return {"model": "convtimenet"}

        def worker(self, attempt_id: str, *, results_root: Path) -> SimpleNamespace:
            assert attempt_id == "cell/attempt-1"
            assert results_root == self.results_root
            return SimpleNamespace(attempt_root=attempt_root)

    monkeypatch.setattr(taskf_orchestrator, "validate_smoke_bundle", fake_validate)
    authority = Authority()

    outcome = production_dependencies().validate_bundle(
        authority,
        "cell/attempt-1",
        python_executable="/usr/bin/python3",
    )

    assert outcome.verdict == "complete"
    assert observed["prefix"] == (
        "/usr/bin/apptainer",
        "exec",
        "--bind",
        f"{attempt_root}/artifacts/model.pt:{attempt_root}/artifacts/model.pt:ro",
        "/opt/rrv1/sif/offshore-dl_train.sif",
        "python",
    )
    assert observed["random_forest_prefix"] == observed["prefix"]


def test_production_validator_routes_random_forest_reopen_in_measured_sif(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a Random Forest attempt and the clean-host Python executable.
    attempt_root = tmp_path / "attempt-1"
    results_root = tmp_path / "results"
    observed: dict[str, object] = {}

    def fake_validate(
        authority: object,
        attempt_id: str,
        *,
        python_executable: str | Path,
        neural_reopen_command_prefix: tuple[str, ...],
        random_forest_reopen_command_prefix: tuple[str, ...],
    ) -> SimpleNamespace:
        observed.update(
            authority=authority,
            attempt_id=attempt_id,
            python_executable=python_executable,
            neural_prefix=neural_reopen_command_prefix,
            random_forest_prefix=random_forest_reopen_command_prefix,
        )
        return SimpleNamespace(verdict="complete")

    class Authority:
        def __init__(self) -> None:
            self.results_root = results_root

        def attempt(self, attempt_id: str) -> dict[str, str]:
            assert attempt_id == "cell/attempt-1"
            return {"model": "random_forest"}

        def worker(self, attempt_id: str, *, results_root: Path) -> SimpleNamespace:
            assert attempt_id == "cell/attempt-1"
            assert results_root == self.results_root
            return SimpleNamespace(attempt_root=attempt_root)

    monkeypatch.setattr(taskf_orchestrator, "validate_smoke_bundle", fake_validate)

    # When: production dependencies validate the Random Forest bundle.
    outcome = production_dependencies().validate_bundle(
        Authority(),
        "cell/attempt-1",
        python_executable="/usr/bin/python3",
    )

    # Then: both reopen paths are pinned to the measured SIF, never host Python.
    expected_prefix = (
        "/usr/bin/apptainer",
        "exec",
        "--bind",
        f"{attempt_root}/artifacts/model.joblib:{attempt_root}/artifacts/model.joblib:ro",
        "/opt/rrv1/sif/offshore-dl_train.sif",
        "python",
    )
    assert outcome.verdict == "complete"
    assert observed["random_forest_prefix"] == expected_prefix
    assert observed["neural_prefix"] == expected_prefix
    assert observed["python_executable"] == "/usr/bin/python3"


def test_random_forest_reopen_uses_measured_sif_argv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a Random Forest checkpoint and the measured-SIF command prefix.
    checkpoint_path = tmp_path / "model.joblib"
    command_prefix = (
        "/usr/bin/apptainer",
        "exec",
        "--bind",
        f"{checkpoint_path}:{checkpoint_path}:ro",
        "/opt/rrv1/sif/offshore-dl_train.sif",
        "python",
    )
    observed: dict[str, object] = {}

    def fake_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        observed["argv"] = argv
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout='{"estimator_count":1}',
            stderr="",
        )

    monkeypatch.setattr(smoke_validation.subprocess, "run", fake_run)

    # When: the validator reopens the Random Forest checkpoint.
    result = smoke_validation._reopen_random_forest(
        checkpoint_path,
        command_prefix=command_prefix,
    )

    # Then: the actual subprocess argv enters the SIF before importing joblib.
    argv = observed["argv"]
    assert isinstance(argv, list)
    assert argv[:6] == list(command_prefix)
    assert argv[6] == "-c"
    assert argv[-1] == str(checkpoint_path)
    assert argv[0] != "/usr/bin/python3"
    assert result["estimator_count"] == 1


def _load_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return cast(dict[str, object], payload)


def test_literal_todo12_mapping_creates_real_manifest(tmp_path: Path) -> None:
    results_root = tmp_path / "taskf-results"
    header, jobs = build_manifest_inputs(
        campaign_id="rrv1-smoke_cdf-20260822T120000Z",
        source_commit="1" * 40,
        repository_tree_hash="2" * 40,
        created_utc="2026-08-22T12:00:00Z",
        results_root=results_root,
        slice_fingerprint=f"sha256:{'3' * 64}",
        closure=_load_object(CLOSURE_PATH),
        intent_manifest=_load_object(CANARY_PATH),
    )

    authority = CampaignManifest.create(tmp_path / "authority", header, jobs)
    manifest = authority.manifest()
    cells = manifest["cells"]
    canary_cells = _load_object(CANARY_PATH)["cells"]

    assert manifest.keys() == {"header", "cells", "content_hash"}
    assert manifest["header"] == header
    assert isinstance(cells, list)
    assert len(cells) == 1
    assert isinstance(canary_cells, list)
    assert len(canary_cells) == 1
    cell = cells[0]
    canary_cell = canary_cells[0]
    assert isinstance(cell, dict)
    assert isinstance(canary_cell, dict)
    assert {field: cell[field] for field in CANARY_CORRESPONDENCE_FIELDS} == {
        field: canary_cell[field] for field in CANARY_CORRESPONDENCE_FIELDS
    }
    assert cell["artifact_relpath"] == "cdf_lstm.smoke.json"
    assert cell["validator"] == (
        "offshore_dl.evaluation.m4_smoke_validation:validate_smoke_artifact"
    )
    assert cell["smoke_budget"] == {
        "sample_cap": 100,
        "slice_fingerprint": f"sha256:{'3' * 64}",
        "max_epochs": 3,
        "max_batches_per_epoch": 2,
    }


def test_smoke_3w_mapping_creates_two_cell_manifest(tmp_path: Path) -> None:
    source_commit = "1" * 40
    repository_tree_hash = "2" * 40
    slice_fingerprint = f"sha256:{'3' * 64}"
    intent = _load_object(THREE_W_INTENT_PATH)

    header, jobs = build_manifest_inputs(
        campaign_id="rrv1-smoke_3w-20260824T120000Z",
        campaign_family="smoke_3w",
        dataset="3w",
        dataset_fingerprint=(
            "ee6062d1bfab678bccb5c4af789096a0376822b7fce3b17717eed5e8bf3e82c3"
        ),
        source_commit=source_commit,
        repository_tree_hash=repository_tree_hash,
        created_utc="2026-08-24T12:00:00Z",
        results_root=tmp_path / "taskf-results",
        slice_fingerprint=slice_fingerprint,
        closure=_load_object(CLOSURE_PATH),
        intent_manifest=intent,
    )

    assert [job["model"] for job in jobs] == ["random_forest", "convtimenet"]
    authority = CampaignManifest.create(tmp_path / "authority", header, jobs)
    manifest = authority.manifest()
    cells = manifest["cells"]
    intent_cells = intent["cells"]

    assert header["family"] == "smoke_3w"
    assert header["source_commit"] == source_commit
    assert header["repository_tree_hash"] == repository_tree_hash
    assert header["dataset_fingerprints"] == {
        "3w": "ee6062d1bfab678bccb5c4af789096a0376822b7fce3b17717eed5e8bf3e82c3"
    }
    assert isinstance(cells, list)
    assert isinstance(intent_cells, list)
    assert len(cells) == 2
    assert len(intent_cells) == 2
    cells_by_model = {cell["model"]: cell for cell in cells}
    intents_by_model = {cell["model"]: cell for cell in intent_cells}
    for model in ("random_forest", "convtimenet"):
        cell = cells_by_model[model]
        reference = intents_by_model[model]
        assert {
            field: cell[field] for field in CANARY_CORRESPONDENCE_FIELDS
        } == {field: reference[field] for field in CANARY_CORRESPONDENCE_FIELDS}
        assert cell["artifact_relpath"] == reference["artifact_relpath"]
        assert cell["validator"] == reference["validator"]
        assert cell["source_commit"] == source_commit
        assert cell["repository_tree_hash"] == repository_tree_hash
    assert cells_by_model["random_forest"]["smoke_budget"] == {
        "sample_cap": 100,
        "slice_fingerprint": slice_fingerprint,
        "estimator_cap": 20,
        "estimator_max_depth": 8,
        "estimator_n_jobs": 1,
    }
    assert cells_by_model["convtimenet"]["smoke_budget"] == {
        "sample_cap": 100,
        "slice_fingerprint": slice_fingerprint,
        "max_epochs": 3,
        "max_batches_per_epoch": 2,
    }


def test_literal_taskf_results_root_creates_real_manifest_and_worker(
    tmp_path: Path,
) -> None:
    campaign_id = "rrv1-smoke_cdf-20260822T120000Z"
    auth_root = tmp_path / "taskf-smoke"
    checkout = auth_root / campaign_id / "src"
    authority_dir, results_root, resolved_checkout = taskf_orchestrator._validated_config(
        TaskFConfig(
            campaign_id=campaign_id,
            checkout=checkout,
            auth_root=auth_root,
            expected_head="1" * 40,
        )
    )
    header, jobs = build_manifest_inputs(
        campaign_id=campaign_id,
        source_commit="1" * 40,
        repository_tree_hash="2" * 40,
        created_utc="2026-08-22T12:00:00Z",
        results_root=results_root,
        slice_fingerprint=f"sha256:{'3' * 64}",
        closure=_load_object(CLOSURE_PATH),
        intent_manifest=_load_object(CANARY_PATH),
    )

    authority = CampaignManifest.create(authority_dir, header, jobs)
    cells = authority.manifest()["cells"]
    assert isinstance(cells, list)
    assert len(cells) == 1
    cell = cells[0]
    assert isinstance(cell, dict)
    attempt_id = f"{cell['cell_id']}/attempt-1"
    worker = authority.worker(attempt_id, results_root=authority.results_root)

    assert resolved_checkout == checkout
    assert results_root == auth_root / campaign_id / "results"
    assert authority.results_root == results_root
    assert worker.results_root == results_root
    assert worker.attempt_root.is_relative_to(results_root)


def test_main_rejects_alternate_3w_snapshot(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    campaign_id = "rrv1-smoke_3w-20260824T120000Z"
    auth_root = tmp_path / "taskf-smoke"

    return_code = taskf_orchestrator.main(
        [
            "--campaign-id",
            campaign_id,
            "--campaign-family",
            "smoke_3w",
            "--dataset",
            "3w",
            "--dataset-root",
            "/home/samarone/rrv1/datasets/3w/alternate",
            "--dataset-fingerprint",
            "ee6062d1bfab678bccb5c4af789096a0376822b7fce3b17717eed5e8bf3e82c3",
            "--checkout",
            str(auth_root / campaign_id / "src"),
            "--auth-root",
            str(auth_root),
            "--expected-head",
            "1" * 40,
        ]
    )

    assert return_code == 1
    assert "exact frozen dataset root" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("campaign_family", "dataset", "dataset_root", "dataset_fingerprint"),
    (
        ("smoke_cdf", "cdf", CDF_DATASET_ROOT, CDF_DATASET_FINGERPRINT),
        ("smoke_3w", "3w", THREE_W_DATASET_ROOT, THREE_W_DATASET_FINGERPRINT),
    ),
)
def test_controller_accepts_family_fingerprint_before_gcloud(
    tmp_path: Path,
    campaign_family: str,
    dataset: str,
    dataset_root: Path,
    dataset_fingerprint: str,
) -> None:
    # Given: a fake gcloud boundary that stops immediately after accepted inputs.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    gcloud_calls = tmp_path / "gcloud-calls"
    fake_gcloud = fake_bin / "gcloud"
    _ = fake_gcloud.write_text(
        "\n".join(
            (
                "#!/usr/bin/env bash",
                f"printf '%s\\n' \"$*\" >> {gcloud_calls!s}",
                'if [[ "$*" == *"instances describe"* ]]; then',
                "    printf '%s\\n' TERMINATED",
                "    exit 0",
                "fi",
                'if [[ "$*" == *"instances stop"* ]]; then exit 0; fi',
                'if [[ "$*" == *"instances start"* ]]; then exit 73; fi',
                "exit 74",
                "",
            )
        ),
        encoding="utf-8",
    )
    fake_gcloud.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": os.pathsep.join((str(fake_bin), os.environ["PATH"])),
        "TASKF_EVID": str(tmp_path / "evidence"),
    }

    # When: the controller validates the selected family and dataset snapshot.
    completed = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/rrv1/taskf_smoke_controller.sh"),
            "--campaign-family",
            campaign_family,
            "--dataset",
            dataset,
            "--dataset-root",
            str(dataset_root),
            "--dataset-fingerprint",
            dataset_fingerprint,
            "--expected-head",
            "1" * 40,
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    # Then: validation reaches the fake cloud boundary for both families.
    assert completed.returncode == 73
    assert "instances start" in gcloud_calls.read_text(encoding="utf-8")


def test_cdf_fingerprint_builds_manifest_inputs() -> None:
    # Given: the CDF snapshot accepted by the controller contract.
    # When: the same value is bound into the checked-in CDF intent manifest.
    header, jobs = build_manifest_inputs(
        campaign_id="rrv1-smoke_cdf-20260824T120000Z",
        source_commit="1" * 40,
        repository_tree_hash="2" * 40,
        created_utc="2026-08-24T12:00:00Z",
        results_root="/tmp/taskf-results",
        slice_fingerprint=f"sha256:{'3' * 64}",
        closure=_load_object(CLOSURE_PATH),
        intent_manifest=_load_object(CANARY_PATH),
        campaign_family="smoke_cdf",
        dataset="cdf",
        dataset_fingerprint=CDF_DATASET_FINGERPRINT,
    )

    # Then: manifest generation preserves the canonical CDF fingerprint.
    assert header["dataset_fingerprints"] == {
        "cdf": CDF_DATASET_FINGERPRINT,
    }
    assert jobs[0]["dataset_fingerprint"] == CDF_DATASET_FINGERPRINT


@pytest.mark.parametrize(
    ("dataset_root", "dataset_fingerprint"),
    (
        (
            f"{THREE_W_DATASET_ROOT}'-injected",
            "ee6062d1bfab678bccb5c4af789096a0376822b7fce3b17717eed5e8bf3e82c3",
        ),
        (str(THREE_W_DATASET_ROOT), "0" * 64),
    ),
)
def test_controller_rejects_noncanonical_3w_inputs_before_gcloud(
    tmp_path: Path,
    dataset_root: str,
    dataset_fingerprint: str,
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    gcloud_marker = tmp_path / "gcloud-called"
    fake_gcloud = fake_bin / "gcloud"
    _ = fake_gcloud.write_text(
        "\n".join(
            (
                "#!/usr/bin/env bash",
                'if [[ "$*" == *"instances describe"* ]]; then',
                "    printf '%s\\n' TERMINATED",
                "    exit 0",
                "fi",
                'if [[ "$*" == *"instances stop"* ]]; then exit 0; fi',
                f"touch {gcloud_marker!s}",
                "exit 99",
                "",
            )
        ),
        encoding="utf-8",
    )
    fake_gcloud.chmod(0o755)
    controller = ROOT / "scripts/rrv1/taskf_smoke_controller.sh"
    environment = {
        **os.environ,
        "PATH": os.pathsep.join((str(fake_bin), os.environ["PATH"])),
        "TASKF_EVID": str(tmp_path / "evidence"),
    }

    completed = subprocess.run(
        [
            "bash",
            str(controller),
            "--campaign-family",
            "smoke_3w",
            "--dataset",
            "3w",
            "--dataset-root",
            dataset_root,
            "--dataset-fingerprint",
            dataset_fingerprint,
            "--expected-head",
            "1" * 40,
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 64
    assert "M4_SMOKE_TASK_F_FAIL_PARAMETERS" in completed.stderr
    assert not gcloud_marker.exists()


def test_schema3_receipt_vectors_use_required_paths_and_no_observed_digests(
    tmp_path: Path,
) -> None:
    checkout = tmp_path / "checkout"
    authority_dir = tmp_path / "authority"
    results_root = tmp_path / "taskf-results"
    start = receipt_start_argv(
        python_executable="/usr/bin/python3",
        checkout=checkout,
        authority_dir=authority_dir,
        attempt_id="cell/attempt-1",
        results_root=results_root,
    )
    finish = receipt_finish_argv(
        python_executable="/usr/bin/python3",
        checkout=checkout,
        authority_dir=authority_dir,
        attempt_id="cell/attempt-1",
        results_root=results_root,
        run_rc=17,
    )

    for argv in (start, finish):
        assert argv[0] == "/usr/bin/python3"
        assert argv[1] == str(checkout / "scripts" / "ci" / "emit_receipt.py")
        assert argv[argv.index("--sif-path") + 1] == (
            "/opt/rrv1/sif/offshore-dl_train.sif"
        )
        assert argv[argv.index("--repository-root") + 1] == str(checkout)
        assert "--sif-sha256" not in argv
        assert "--container-digest" not in argv
        assert "--verify-identity-token-in-sif" in argv
    assert "--start" in start
    assert "--finish" in finish
    assert finish[finish.index("--exit-code") + 1] == "17"


def test_receipt_finisher_binds_each_attempt_identity(tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def run_command(argv: list[str]) -> CommandResult:
        commands.append(argv)
        return CommandResult(0, "", "")

    dependencies = replace(
        production_dependencies(),
        run_command=run_command,
        emit=lambda _line: None,
    )
    authority_dir = tmp_path / "authority"
    results_root = tmp_path / "results"
    checkout = tmp_path / "checkout"
    attempts = (
        ("cell-rf/attempt-1", 7, tmp_path / "rf-execution.json"),
        ("cell-convtimenet/attempt-1", 0, tmp_path / "ctn-execution.json"),
    )

    for attempt_id, run_rc, receipt_path in attempts:
        taskf_orchestrator.finish_and_validate_receipt(
            attempt_id=attempt_id,
            run_rc=run_rc,
            receipt_path=receipt_path,
            authority_dir=authority_dir,
            results_root=results_root,
            checkout=checkout,
            python_executable="/usr/bin/python3",
            deps=dependencies,
        )

    finish_commands = [command for command in commands if "--finish" in command]
    assert [
        (
            command[command.index("--attempt-id") + 1],
            command[command.index("--exit-code") + 1],
        )
        for command in finish_commands
    ] == [("cell-rf/attempt-1", "7"), ("cell-convtimenet/attempt-1", "0")]


class _FakeAuthority:
    content_hash = f"sha256:{'4' * 64}"

    def __init__(
        self,
        header: dict[str, object],
        job: dict[str, object],
        events: list[object],
    ) -> None:
        self.events = events
        self.results_root = Path(str(header["results_root"]))
        self.cell_id = (
            f"{header['campaign_id']}/{job['dataset']}/{job['model']}/"
            f"{job['task']}/na/{job['well_mode']}/na/{job['seed']}"
        )
        self.attempt_id = f"{self.cell_id}/attempt-1"
        self.attempt_root = (
            self.results_root
            / "attempts"
            / str(job["dataset"])
            / str(job["model"])
            / "attempt-1"
        )
        self.artifact_path = (
            self.attempt_root / "artifacts" / str(job["artifact_relpath"])
        )
        self.receipt_path = self.attempt_root / "receipts/execution.json"
        self.cell = {
            **job,
            "cell_id": self.cell_id,
            "source_commit": header["source_commit"],
            "repository_tree_hash": header["repository_tree_hash"],
        }
        self._manifest: dict[str, object] = {
            "header": header,
            "cells": [self.cell],
            "content_hash": self.content_hash,
        }

    def manifest(self) -> dict[str, object]:
        return self._manifest

    def attempt(self, attempt_id: str) -> dict[str, object]:
        assert attempt_id == self.attempt_id
        return {
            **self.cell,
            "attempt_id": self.attempt_id,
            "attempt_number": 1,
            "attempt_root": str(self.attempt_root.relative_to(self.results_root)),
            "execution_state": "planned",
            "validation_state": "waiting",
        }

    def worker(self, attempt_id: str, *, results_root: Path) -> SimpleNamespace:
        assert attempt_id == self.attempt_id
        assert results_root == self.results_root
        return SimpleNamespace(
            attempt_root=self.attempt_root,
            artifact_path=self.artifact_path,
            execution_receipt_path=self.receipt_path,
        )

    @contextmanager
    def acquire_controller(self, controller_id: str) -> Any:
        assert controller_id == "taskf-smoke"
        self.events.append("lease_enter")
        yield "lease"
        self.events.append("lease_exit")

    def transition(self, attempt_id: str, target: str, **kwargs: object) -> None:
        assert attempt_id == self.attempt_id
        self.events.append(("transition", target, kwargs))

    def validator_verdict(self, attempt_id: str, **kwargs: object) -> None:
        assert attempt_id == self.attempt_id
        self.events.append(("validator_verdict", kwargs))


class _FakeTwoCellAuthority:
    content_hash = f"sha256:{'4' * 64}"

    def __init__(
        self,
        header: dict[str, object],
        jobs: list[dict[str, object]],
        events: list[object],
    ) -> None:
        self.events = events
        self.results_root = Path(str(header["results_root"]))
        self.children = [_FakeAuthority(header, job, events) for job in jobs]

    def manifest(self) -> dict[str, object]:
        cells = sorted(
            (child.cell for child in self.children), key=lambda cell: str(cell["cell_id"])
        )
        return {"header": {}, "cells": cells, "content_hash": self.content_hash}

    def worker(self, attempt_id: str, *, results_root: Path) -> SimpleNamespace:
        child = next(
            child for child in self.children if child.attempt_id == attempt_id
        )
        return child.worker(attempt_id, results_root=results_root)

    @contextmanager
    def acquire_controller(self, controller_id: str) -> Any:
        assert controller_id == "taskf-smoke"
        self.events.append("lease_enter")
        yield "lease"
        self.events.append("lease_exit")

    def transition(self, attempt_id: str, target: str, **kwargs: object) -> None:
        child = next(
            child for child in self.children if child.attempt_id == attempt_id
        )
        child.transition(attempt_id, target, **kwargs)

    def validator_verdict(self, attempt_id: str, **kwargs: object) -> None:
        child = next(
            child for child in self.children if child.attempt_id == attempt_id
        )
        child.validator_verdict(attempt_id, **kwargs)


def _copy_orchestrator_inputs(checkout: Path) -> None:
    for source in (CLOSURE_PATH, CANARY_PATH, THREE_W_INTENT_PATH):
        target = checkout / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())


def test_create_precedes_single_lease_and_transitions_are_complete(
    tmp_path: Path,
) -> None:
    campaign_id = "rrv1-smoke_cdf-20260822T120000Z"
    auth_root = tmp_path / "taskf-smoke"
    checkout = auth_root / campaign_id / "src"
    _copy_orchestrator_inputs(checkout)
    events: list[object] = []
    holder: dict[str, _FakeAuthority] = {}

    def create_manifest(
        _authority_dir: Path,
        header: dict[str, object],
        jobs: list[dict[str, object]],
    ) -> _FakeAuthority:
        events.append("create")
        authority = _FakeAuthority(header, jobs[0], events)
        holder["authority"] = authority
        return authority

    def run_command(argv: list[str]) -> CommandResult:
        if argv[:3] == ["git", "-C", str(checkout)]:
            if argv[3:] == ["rev-parse", "HEAD"]:
                return CommandResult(0, "1" * 40 + "\n", "")
            if argv[3:] == ["rev-parse", "HEAD^{tree}"]:
                return CommandResult(0, "2" * 40 + "\n", "")
            if argv[3:] == ["status", "--porcelain=v1"]:
                return CommandResult(0, "", "")
        events.append(("process", tuple(argv)))
        if "--finish" in argv:
            authority = holder["authority"]
            authority.receipt_path.parent.mkdir(parents=True, exist_ok=True)
            authority.receipt_path.write_text("finished receipt\n", encoding="utf-8")
        return CommandResult(0, "", "")

    def finalize_bundle(
        attempt_root: Path,
        *,
        artifact_relpath: str,
        checkpoint_name: str,
        finish_and_validate_receipt: Any,
    ) -> Path:
        assert artifact_relpath == "cdf_lstm.smoke.json"
        assert checkpoint_name == "model.pt"
        finish_and_validate_receipt()
        authority = holder["authority"]
        authority.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        authority.artifact_path.write_text("result\n", encoding="utf-8")
        core = attempt_root / "core-hash-manifest.json"
        core.write_text("core\n", encoding="utf-8")
        events.append("core_manifest")
        return core

    def validate_bundle(
        authority: _FakeAuthority,
        attempt_id: str,
        *,
        python_executable: str | Path,
    ) -> SimpleNamespace:
        assert attempt_id == authority.attempt_id
        assert python_executable == "/usr/bin/python3"
        detail = authority.attempt_root / "receipts/smoke-validator-detail.json"
        receipt = authority.attempt_root / "receipts/validator.json"
        detail.parent.mkdir(parents=True, exist_ok=True)
        detail.write_text("detail\n", encoding="utf-8")
        receipt.write_text("validator\n", encoding="utf-8")
        events.append("validate_bundle")
        return SimpleNamespace(
            verdict="complete",
            detail_path=detail,
            validator_receipt_path=receipt,
        )

    def write_attestation(attempt_root: Path, current_campaign_id: str) -> Path:
        assert current_campaign_id == campaign_id
        path = attempt_root / "receipts/attestation.json"
        path.write_text("attestation\n", encoding="utf-8")
        events.append("write_attestation")
        return path

    dependencies = OrchestratorDependencies(
        create_manifest=create_manifest,
        run_command=run_command,
        measure_slice_fingerprint=lambda _checkout, _dataset, _dataset_root: (
            f"sha256:{'3' * 64}"
        ),
        finalize_bundle=finalize_bundle,
        validate_bundle=validate_bundle,
        write_attestation=write_attestation,
        verify_attestation=lambda _bundle, _anchor: events.append(
            "verify_attestation"
        ),
        utc_now=lambda: "2026-08-22T12:00:00Z",
        emit=lambda line: events.append(("emit", line)),
    )
    config = TaskFConfig(
        campaign_id=campaign_id,
        checkout=checkout,
        auth_root=auth_root,
        expected_head="1" * 40,
        python_executable="/usr/bin/python3",
    )

    assert orchestrate(config, dependencies) == 0

    assert events.index("create") < events.index("lease_enter")
    start_index = next(
        index
        for index, event in enumerate(events)
        if isinstance(event, tuple)
        and event[0] == "process"
        and "--start" in event[1]
    )
    assert start_index < events.index("lease_enter")
    transitions = [
        event for event in events if isinstance(event, tuple) and event[0] == "transition"
    ]
    assert [event[1] for event in transitions] == [
        "submitted",
        "running",
        "completed_unvalidated",
    ]
    for _, _, kwargs in transitions:
        assert kwargs["reason"]
        assert kwargs["ts"] == "2026-08-22T12:00:00Z"
    assert events.index("verify_attestation") < next(
        index
        for index, event in enumerate(events)
        if isinstance(event, tuple) and event[0] == "validator_verdict"
    )
    emitted = {
        event[1].split("=", 1)[0]
        for event in events
        if isinstance(event, tuple) and event[0] == "emit" and "=" in event[1]
    }
    assert {
        "CAMPAIGN_ID",
        "AUTH_DIR",
        "RESULTS_ROOT",
        "CHECKOUT",
        "CELL_ID",
        "ATTEMPT_ID",
        "ATTEMPT_ROOT",
        "RECEIPT_PATH",
        "run_rc",
    } <= emitted


def test_smoke_3w_executes_random_forest_then_convtimenet_under_one_authority(
    tmp_path: Path,
) -> None:
    campaign_id = "rrv1-smoke_3w-20260824T120000Z"
    auth_root = tmp_path / "taskf-smoke"
    checkout = auth_root / campaign_id / "src"
    _copy_orchestrator_inputs(checkout)
    events: list[object] = []
    holder: dict[str, _FakeTwoCellAuthority] = {}

    def create_manifest(
        _authority_dir: Path,
        header: dict[str, object],
        jobs: list[dict[str, object]],
    ) -> _FakeTwoCellAuthority:
        events.append("create")
        authority = _FakeTwoCellAuthority(header, jobs, events)
        holder["authority"] = authority
        return authority

    def run_command(argv: list[str]) -> CommandResult:
        if argv[:3] == ["git", "-C", str(checkout)]:
            if argv[3:] == ["rev-parse", "HEAD"]:
                return CommandResult(0, "1" * 40 + "\n", "")
            if argv[3:] == ["rev-parse", "HEAD^{tree}"]:
                return CommandResult(0, "2" * 40 + "\n", "")
            if argv[3:] == ["status", "--porcelain=v1"]:
                return CommandResult(0, "", "")
        events.append(("process", tuple(argv)))
        if "--finish" in argv:
            attempt_id = argv[argv.index("--attempt-id") + 1]
            authority = holder["authority"]
            writer = authority.worker(attempt_id, results_root=authority.results_root)
            writer.execution_receipt_path.parent.mkdir(parents=True, exist_ok=True)
            writer.execution_receipt_path.write_text(
                "finished receipt\n", encoding="utf-8"
            )
        return CommandResult(0, "", "")

    def finalize_bundle(
        attempt_root: Path,
        *,
        artifact_relpath: str,
        checkpoint_name: str,
        finish_and_validate_receipt: Any,
    ) -> Path:
        authority = holder["authority"]
        child = next(
            child for child in authority.children if child.attempt_root == attempt_root
        )
        expected_checkpoint = (
            "model.joblib" if child.cell["model"] == "random_forest" else "model.pt"
        )
        assert artifact_relpath == child.cell["artifact_relpath"]
        assert checkpoint_name == expected_checkpoint
        finish_and_validate_receipt()
        child.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        child.artifact_path.write_text("result\n", encoding="utf-8")
        core = attempt_root / "core-hash-manifest.json"
        core.write_text("core\n", encoding="utf-8")
        events.append(("core_manifest", child.cell["model"]))
        return core

    def validate_bundle(
        authority: _FakeTwoCellAuthority,
        attempt_id: str,
        *,
        python_executable: str | Path,
    ) -> SimpleNamespace:
        assert python_executable == "/usr/bin/python3"
        writer = authority.worker(attempt_id, results_root=authority.results_root)
        detail = writer.attempt_root / "receipts/smoke-validator-detail.json"
        receipt = writer.attempt_root / "receipts/validator.json"
        detail.parent.mkdir(parents=True, exist_ok=True)
        detail.write_text("detail\n", encoding="utf-8")
        receipt.write_text("validator\n", encoding="utf-8")
        return SimpleNamespace(
            verdict="complete",
            detail_path=detail,
            validator_receipt_path=receipt,
        )

    def write_attestation(attempt_root: Path, current_campaign_id: str) -> Path:
        assert current_campaign_id == campaign_id
        path = attempt_root / "receipts/attestation.json"
        path.write_text("attestation\n", encoding="utf-8")
        return path

    dependencies = OrchestratorDependencies(
        create_manifest=create_manifest,
        run_command=run_command,
        measure_slice_fingerprint=lambda _checkout, _dataset, _dataset_root: (
            f"sha256:{'3' * 64}"
        ),
        finalize_bundle=finalize_bundle,
        validate_bundle=validate_bundle,
        write_attestation=write_attestation,
        verify_attestation=lambda _bundle, _anchor: None,
        utc_now=lambda: "2026-08-24T12:00:00Z",
        emit=lambda line: events.append(("emit", line)),
    )
    config = TaskFConfig(
        campaign_id=campaign_id,
        campaign_family="smoke_3w",
        dataset="3w",
        dataset_root=THREE_W_DATASET_ROOT,
        dataset_fingerprint=(
            "ee6062d1bfab678bccb5c4af789096a0376822b7fce3b17717eed5e8bf3e82c3"
        ),
        checkout=checkout,
        auth_root=auth_root,
        expected_head="1" * 40,
        python_executable="/usr/bin/python3",
    )

    assert orchestrate(config, dependencies) == 0

    launcher_cells = [
        event[1][event[1].index("--cell-id") + 1]
        for event in events
        if isinstance(event, tuple)
        and event[0] == "process"
        and any(value.endswith("scripts/run_m4_smoke.py") for value in event[1])
    ]
    assert [cell_id.split("/")[2] for cell_id in launcher_cells] == [
        "random_forest",
        "convtimenet",
    ]
    transitions = [
        event[1] for event in events if isinstance(event, tuple) and event[0] == "transition"
    ]
    assert transitions == [
        "submitted",
        "running",
        "completed_unvalidated",
        "submitted",
        "running",
        "completed_unvalidated",
    ]
    assert sum(
        isinstance(event, tuple) and event[0] == "validator_verdict"
        for event in events
    ) == 2
    assert sum(event == "create" for event in events) == 1


def _fake_orchestration(
    tmp_path: Path,
    *,
    launcher_rc: int,
    verification_error: Exception | None = None,
) -> tuple[TaskFConfig, OrchestratorDependencies, list[object]]:
    campaign_id = "rrv1-smoke_cdf-20260822T120000Z"
    auth_root = tmp_path / "taskf-smoke"
    checkout = auth_root / campaign_id / "src"
    _copy_orchestrator_inputs(checkout)
    events: list[object] = []
    holder: dict[str, _FakeAuthority] = {}

    def create_manifest(
        _authority_dir: Path,
        header: dict[str, object],
        jobs: list[dict[str, object]],
    ) -> _FakeAuthority:
        events.append("create")
        authority = _FakeAuthority(header, jobs[0], events)
        holder["authority"] = authority
        return authority

    def run_command(argv: list[str]) -> CommandResult:
        if argv[:3] == ["git", "-C", str(checkout)]:
            if argv[3:] == ["rev-parse", "HEAD"]:
                return CommandResult(0, "1" * 40 + "\n", "")
            if argv[3:] == ["rev-parse", "HEAD^{tree}"]:
                return CommandResult(0, "2" * 40 + "\n", "")
            if argv[3:] == ["status", "--porcelain=v1"]:
                return CommandResult(0, "", "")
        events.append(("process", tuple(argv)))
        if any(value.endswith("scripts/run_m4_smoke.py") for value in argv):
            return CommandResult(launcher_rc, "", "")
        if "--finish" in argv:
            authority = holder["authority"]
            authority.receipt_path.parent.mkdir(parents=True, exist_ok=True)
            authority.receipt_path.write_text("finished receipt\n", encoding="utf-8")
        return CommandResult(0, "", "")

    def finalize_bundle(
        attempt_root: Path,
        *,
        artifact_relpath: str,
        checkpoint_name: str,
        finish_and_validate_receipt: Any,
    ) -> Path:
        assert artifact_relpath == "cdf_lstm.smoke.json"
        assert checkpoint_name == "model.pt"
        finish_and_validate_receipt()
        authority = holder["authority"]
        authority.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        authority.artifact_path.write_text("result\n", encoding="utf-8")
        path = attempt_root / "core-hash-manifest.json"
        path.write_text("core\n", encoding="utf-8")
        events.append("core_manifest")
        return path

    def validate_bundle(
        authority: _FakeAuthority,
        attempt_id: str,
        *,
        python_executable: str | Path,
    ) -> SimpleNamespace:
        assert attempt_id == authority.attempt_id
        assert python_executable == "/usr/bin/python3"
        detail = authority.attempt_root / "receipts/smoke-validator-detail.json"
        receipt = authority.attempt_root / "receipts/validator.json"
        detail.parent.mkdir(parents=True, exist_ok=True)
        detail.write_text("detail\n", encoding="utf-8")
        receipt.write_text("validator\n", encoding="utf-8")
        events.append("validate_bundle")
        return SimpleNamespace(
            verdict="complete",
            detail_path=detail,
            validator_receipt_path=receipt,
        )

    def write_attestation(attempt_root: Path, _campaign_id: str) -> Path:
        path = attempt_root / "receipts/attestation.json"
        path.write_text("attestation\n", encoding="utf-8")
        events.append("write_attestation")
        return path

    def verify_attestation(_bundle: Path, _anchor: Path) -> None:
        events.append("verify_attestation")
        if verification_error is not None:
            raise verification_error

    dependencies = OrchestratorDependencies(
        create_manifest=create_manifest,
        run_command=run_command,
        measure_slice_fingerprint=lambda _checkout, _dataset, _dataset_root: (
            f"sha256:{'3' * 64}"
        ),
        finalize_bundle=finalize_bundle,
        validate_bundle=validate_bundle,
        write_attestation=write_attestation,
        verify_attestation=verify_attestation,
        utc_now=lambda: "2026-08-22T12:00:00Z",
        emit=lambda line: events.append(("emit", line)),
    )
    config = TaskFConfig(
        campaign_id=campaign_id,
        checkout=checkout,
        auth_root=auth_root,
        expected_head="1" * 40,
        python_executable="/usr/bin/python3",
    )
    return config, dependencies, events


def test_nonzero_launcher_finishes_receipt_then_fails_execution_without_closure(
    tmp_path: Path,
) -> None:
    config, dependencies, events = _fake_orchestration(tmp_path, launcher_rc=23)

    assert orchestrate(config, dependencies) == 23

    transitions = [
        event for event in events if isinstance(event, tuple) and event[0] == "transition"
    ]
    assert [event[1] for event in transitions] == [
        "submitted",
        "running",
        "failed_execution",
    ]
    failure = transitions[-1][2]
    assert failure["reason"] == {
        "code": "execution_error(smoke_run_rc=23)",
        "text": "smoke launcher nonzero",
    }
    finish_commands = [
        event[1]
        for event in events
        if isinstance(event, tuple)
        and event[0] == "process"
        and "--finish" in event[1]
    ]
    assert len(finish_commands) == 1
    assert finish_commands[0][finish_commands[0].index("--exit-code") + 1] == "23"
    assert "core_manifest" not in events
    assert "validate_bundle" not in events
    assert "write_attestation" not in events
    assert not any(
        isinstance(event, tuple) and event[0] == "validator_verdict"
        for event in events
    )


def test_attestation_before_complete_verification_failure_never_validates(
    tmp_path: Path,
) -> None:
    config, dependencies, events = _fake_orchestration(
        tmp_path,
        launcher_rc=0,
        verification_error=BundleAttestationError("offline verification rejected"),
    )

    assert orchestrate(config, dependencies) == 1

    transitions = [
        event for event in events if isinstance(event, tuple) and event[0] == "transition"
    ]
    assert [event[1] for event in transitions] == [
        "submitted",
        "running",
        "completed_unvalidated",
    ]
    assert "verify_attestation" in events
    terminal_verdicts = [
        event
        for event in events
        if isinstance(event, tuple) and event[0] == "validator_verdict"
    ]
    assert not terminal_verdicts, (
        "terminal validation happened despite attestation verification failure"
    )
    assert ("emit", "M4_SMOKE_TASK_F_FAIL_ATTESTATION") in events


def test_cli_requires_remote_and_campaign_contract_arguments(tmp_path: Path) -> None:
    parsed = build_parser().parse_args(
        [
            "--campaign-id",
            "rrv1-smoke_cdf-20260822T120000Z",
            "--campaign-family",
            "smoke_cdf",
            "--dataset",
            "cdf",
            "--dataset-root",
            "/home/samarone/rrv1/datasets/cdf/frozen-root",
            "--dataset-fingerprint",
            "7fa2433888051a6461421ccf9a8270d06fb86281033461b17c80d078d5343028",
            "--checkout",
            str(tmp_path / "src"),
            "--auth-root",
            str(tmp_path),
            "--expected-head",
            "1" * 40,
        ]
    )

    assert parsed.campaign_id == "rrv1-smoke_cdf-20260822T120000Z"
    assert parsed.campaign_family == "smoke_cdf"
    assert parsed.dataset == "cdf"
    assert parsed.dataset_root == Path(
        "/home/samarone/rrv1/datasets/cdf/frozen-root"
    )
    assert parsed.dataset_fingerprint == (
        "7fa2433888051a6461421ccf9a8270d06fb86281033461b17c80d078d5343028"
    )
    assert parsed.checkout == tmp_path / "src"
    assert parsed.auth_root == tmp_path
    assert parsed.expected_head == "1" * 40


def test_static_controller_and_orchestrator_responsibilities_are_split() -> None:
    orchestrator = (
        ROOT / "scripts" / "rrv1" / "taskf_smoke_orchestrator.py"
    ).read_text(encoding="utf-8")
    controller = (
        ROOT / "scripts" / "rrv1" / "taskf_smoke_controller.sh"
    ).read_text(encoding="utf-8")

    assert "gcloud" not in orchestrator
    assert "CampaignManifest" not in controller
    assert "authority-events.evidence.jsonl" in controller
    assert "reports/rrv1/task-f-smoke/events.jsonl" not in controller
