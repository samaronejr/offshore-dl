"""Real SQLite/process admission plus the production driver/submitter surface."""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
from copy import deepcopy
from pathlib import Path

import optuna
import pytest
from omegaconf import OmegaConf

from offshore_dl.training.optuna_utils import create_study
from scripts.forecasting_hpo_sd2_launch import hpo_batch as batch
from tests.test_fhpo_advance import LAUNCH, Bed, advance, digest, parse, put

# A real independent process using the production sampler, admission IPC and
# imputer persistence. Only GPU/training hardware is replaced by CPU data fits.
WORKER = r'''
import json, os, sys
from pathlib import Path
from omegaconf import OmegaConf
from offshore_dl.training.optuna_utils import create_study
from offshore_dl.training.optuna_sampler import TrialNumberTPESampler
from offshore_dl.training.hpo_batch_admission import admit_batch_trial
from offshore_dl.training.forecasting_hpo_subset import ForecastingTrainPoolSubset
from tests.test_forecasting_hpo_subset import _RecordingDataset
storage, sock, index, expected_executable, expected_root = sys.argv[1:]
assert sys.executable == expected_executable
paths = {}
for name in ("offshore_dl", "offshore_dl.training.optuna_utils",
             "offshore_dl.training.optuna_sampler", "offshore_dl.training.hpo_batch_admission",
             "offshore_dl.training.forecasting_hpo_subset", "tests.test_forecasting_hpo_subset"):
    location = sys.modules[name].__file__
    assert isinstance(location, str)
    resolved = Path(location).resolve()
    assert resolved.is_relative_to(Path(expected_root)), (name, str(resolved))
    paths[name] = str(resolved)
Path(sock).with_name(f"worker-{index}-runtime.json").write_text(json.dumps({
    "executable": sys.executable, "pid": os.getpid(), "paths": paths,
    "environment": {key: os.environ.get(key) for key in (
        "PATH", "PYTHON", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "CUDA_VISIBLE_DEVICES",
        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "OMP_NUM_THREADS",
        "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
}, sort_keys=True) + "\n")
os.environ.update(FHPO_BATCH_SOCKET=sock, FHPO_BATCH_WORKER=index,
                  FHPO_BATCH_GPU_UUID="GPU-00000000-0000-0000-0000-%012d" % int(index))
cfg = OmegaConf.create({"optuna": {"storage": storage, "pruner": "nop"}, "training": {"max_epochs":50}})
study = create_study(cfg, "wave", sampler=TrialNumberTPESampler(seed=42))
subset = ForecastingTrainPoolSubset(_RecordingDataset(), [10,20,30])
subset.begin_hpo_invocation(study)
def objective(trial):
    trial.set_user_attr("invocation_id", "worker-" + index)
    trial.suggest_float("x", 0, 1)
    trial.suggest_categorical("width", [32,64,128])
    subset.begin_hpo_trial(trial)
    admit_batch_trial(trial, cfg)
    # Training may start only once all RUNNING params have been committed.
    assert os.path.exists(sock + ".published")
    for _ in range(3):
        subset.fit_input_imputer_for_samples([0,1])
    return trial.params["x"]
study.optimize(objective, n_trials=1)
'''


def wave_fixture(tmp_path):
    live = tmp_path / "local.db"
    storage = "sqlite:///" + str(live)
    study = create_study(OmegaConf.create({"optuna": {"storage": storage, "pruner": "nop"}}), "wave")
    study.set_user_attr("batch_storage", True)
    study.set_user_attr("imputer_fit_legacy_baseline", 0)
    socket = tmp_path / "wave.sock"
    canonical = tmp_path / "optuna/wave.db"
    commands = [[sys.executable, "-c", WORKER, storage, str(socket), str(index),
                 sys.executable, str(Path(__file__).resolve().parents[1])] for index in range(3)]
    return live, study, socket, canonical, commands


def test_admission_snapshot_precedes_training_and_receipt_oracle(tmp_path):
    live, study, socket, canonical, commands = wave_fixture(tmp_path)
    snapshots = []
    def snapshot(phase):
        trials = study.trials
        assert len(trials) == 3
        assert all(t.state == optuna.trial.TrialState.RUNNING for t in trials)
        assert all(t.params and t.user_attrs["batch_params_admitted"] for t in trials)
        generation = batch.publish(live, canonical, phase=phase)
        snapshots.append(generation)
        Path(str(socket) + ".published").touch()
    workers = asyncio.run(batch.run_wave(commands, socket, snapshot, admission_timeout=60))
    assert snapshots[0]["phase"] == "admitted"
    assert len({json.dumps(w["params"], sort_keys=True) for w in workers}) == 3
    assert len({w["gpu_uuid"] for w in workers}) == 3
    assert [w["exit_code"] for w in workers] == [0, 0, 0]
    assert sum(t.user_attrs["imputer_fit_calls"] for t in study.trials) == 9
    generation = batch.publish(live, canonical, phase="final")
    receipt_generation = {**generation, "relative_path": str(Path(generation["path"]).relative_to(tmp_path))}
    artifact = tmp_path / "artifact.json"
    hpo = {"n_trials_requested": 0, "n_trials_total": 3, "n_trials_existing_before_run": 3,
           "n_trials_foreign_started_during_run": 0, "n_trials_complete": 3,
           "n_trials_pruned": 0, "n_trials_failed": 0, "n_trials_running": 0,
           "n_trials_waiting": 0, "imputer_fit_calls_cumulative": 9}
    put(artifact, {"artifact_kind": "hpo_model_result", "final_eval": False,
                   "validation_status": "incomplete", "hpo": hpo})
    receipt = dict(schema=batch.SCHEMA, workers=workers, db_generation=receipt_generation,
                   study_db_sha256=generation["sha256"], trials_at_chunk_start=0,
                   n_trials_total=3, n_trials_target=15, attempted_cumulative=3, chunk_role="trial", final_eval=False,
                   qualification=False, disposition="artifact_ready", study_name="wave",
                   artifact_relative_path="artifact.json", artifact_sha256=batch.sha256(artifact),
                   **{key: value for key, value in hpo.items() if key.startswith("n_trials_") and key != "n_trials_total"},
                   imputer_fit_calls_cumulative=9)
    batch.validate_receipt(receipt, tmp_path)
    advance.tools.check_batch_receipt(receipt, tmp_path)
    original_artifact = artifact.read_bytes()
    bad_artifact = json.loads(original_artifact)
    bad_artifact["hpo"]["n_trials_total"] = 4
    put(artifact, bad_artifact)
    bad = dict(receipt, artifact_sha256=batch.sha256(artifact))
    with pytest.raises(ValueError, match="post_pass"):
        batch.validate_receipt(bad, tmp_path)
    artifact.write_bytes(original_artifact)
    for key, value in [("seed", 42_000), ("gpu_uuid", "GPU-invalid"), ("exit_code", True),
                       ("trial_number", 99), ("params", {"x": -1})]:
        bad_workers = deepcopy(workers)
        bad_workers[0][key] = value
        bad = dict(receipt, workers=bad_workers)
        with pytest.raises(ValueError):
            batch.validate_receipt(bad, tmp_path)
    bad_workers = deepcopy(workers)
    bad_workers[1]["gpu_uuid"] = bad_workers[0]["gpu_uuid"]
    bad = dict(receipt, workers=bad_workers)
    with pytest.raises(ValueError, match="gpu_uuid"):
        batch.validate_receipt(bad, tmp_path)
    qualification_workers = deepcopy(workers)
    qualification = dict(receipt, qualification=True, workers=qualification_workers)
    batch.validate_receipt(qualification)
    qualification_workers[1]["params"] = qualification_workers[0]["params"]
    with pytest.raises(ValueError, match="qualification_duplicate_params"):
        batch.validate_receipt(qualification)
    # A later canonical replace cannot change the receipted generation.
    batch.publish(live, canonical, phase="periodic")
    batch.validate_receipt(receipt, tmp_path)


def test_admission_io_failure_terminates_workers_without_training(tmp_path):
    _live, study, socket, canonical, commands = wave_fixture(tmp_path)
    def fail(phase):
        raise OSError("backup failed")
    with pytest.raises(OSError, match="backup failed"):
        asyncio.run(batch.run_wave(commands, socket, fail, admission_timeout=60))
    assert not Path(str(socket) + ".published").exists()
    assert not canonical.exists()
    assert all("imputer_fit_calls" not in t.user_attrs for t in study.trials)


def batch_bed(tmp_path, target=15):
    bed = Bed(tmp_path)
    bed.campaign["batch"] = {"schema": "fhpo-batch-v1", "fresh_studies": True,
                             "qualification": False, "n_trials_target": target}
    bed.campaign["science"]["n_trials"] = target
    bed.save()
    staging = json.loads((bed.root / "staging-receipt.json").read_text())
    for name in ("hpo_batch.py", "hpo_batch_worker.py", "hpo_batch_worker.sh", "slurm_hpo_batch.sh", "fhpo_tools.py"):
        target_path = bed.root / "bin" / name
        shutil.copy2(LAUNCH / name, target_path)
        staging["bin"][name] = digest(target_path)
    put(bed.root / "staging-receipt.json", staging)
    bed.receipt(0, 1, 1, "chunk_exhausted", attempted=0, complete=0, plan_reason="NO_TRIAL_FITS")
    return bed


def test_batch_initial_admission_is_3_3_2_with_pending_gpu_cap(tmp_path):
    bed = batch_bed(tmp_path)
    for index, held, expected in [(1, 0, 3), (2, 3, 3), (3, 6, 2)]:
        config = bed.config()
        config["gres"] = f"gres/gpu:{held}\n" if held else ""
        bed.configure(**config)
        result = bed.run("s1", "--batch-mode")
        assert result.returncode == 0, result.stderr + result.stdout
        assert parse(result)["array"] == str(index)
        call = bed.sbatch_calls()[-1]
        assert f"--gres=gpu:{expected}" in call
        assert f"--ntasks={expected}" in call
        assert call[-1].endswith("slurm_hpo_batch.sh")
    assert parse(bed.run("s1", "--batch-mode"))["decision"] == "WAIT"
    assert len(bed.sbatch_calls()) == 3
    queries = [call for call in bed.calls() if call[0] == "squeue" and "-O" in call]
    assert queries and all("PENDING" in call[call.index("-t") + 1] for call in queries)


@pytest.mark.parametrize("held,expected", [(7, 1), (8, 0), (9, 0)])
def test_batch_cap_counts_all_user_jobs(tmp_path, held, expected):
    bed = batch_bed(tmp_path)
    bed.configure(gres=f"gres/gpu:{held}\n")
    result = bed.run("s1", "--batch-mode")
    assert result.returncode == 0, result.stderr
    assert len(bed.sbatch_calls()) == bool(expected)
    if expected:
        assert "--gres=gpu:1" in bed.sbatch_calls()[0]
    else:
        assert parse(result)["reason"] == "GPU_CAPACITY"


@pytest.mark.parametrize("attempted,expected_script,expected_gpus,role", [
    (13, "slurm_hpo_batch.sh", 2, "trial"),
    (14, "slurm_hpo_batch.sh", 1, "trial"),
    (15, "slurm_hpo_cell.sh", 1, "finalize"),
])
def test_fifteen_target_remaining_and_finalize(tmp_path, attempted, expected_script, expected_gpus, role):
    bed = batch_bed(tmp_path)
    for index in (2, 3):
        bed.receipt(index, 1, 1, "STUDY_STATE_LOST")
    bed.receipt(1, 5, 1, "artifact_ready", attempted=attempted, complete=attempted)
    db = bed.db(1, complete=attempted)
    batch.atomic_json(batch.manifest_path(db), {"fixture": "admission only"})
    result = bed.run("s1", "--batch-mode")
    assert result.returncode == 0, result.stderr + result.stdout
    assert bed.latest()["cells"]["1"]["predicted_role"] == role
    assert bed.sbatch_calls()[-1][-1].endswith(expected_script)
    assert f"--gres=gpu:{expected_gpus}" in bed.sbatch_calls()[-1]


def test_batch_prefers_most_remaining_work(tmp_path):
    bed = batch_bed(tmp_path)
    for index, attempted in [(1, 6), (2, 6), (3, 4)]:
        bed.receipt(index, 2, 1, "artifact_ready", attempted=attempted, complete=attempted)
        db = bed.db(index, complete=attempted)
        batch.atomic_json(batch.manifest_path(db), {"fixture": "admission only"})
    result = bed.run("s1", "--batch-mode")
    assert result.returncode == 0, result.stderr
    assert parse(result)["array"] == "3"


def test_batch_accounting_counts_gpu_seconds():
    row = advance.tools.AccountingRow("1", "1", 1, "COMPLETED", "0:0", 3600,
                                     None, None, None, None, "cpu=24,gres/gpu=3,gres/gpu:h100=3")
    assert advance.tools._sum_elapsed_seconds([row], "test") == 10800


def test_fifteen_target_science_oracle_and_closure(tmp_path):
    from tests.test_fhpo_tools import make_artifact
    bed = batch_bed(tmp_path)
    bundle = advance.tools.load_bundle(bed.root)
    cell = bundle.cell(1)
    artifact = make_artifact("deeponet", "volve", n_complete=15, imputer_cumulative=45)
    put(bundle.canonical_artifact(cell), artifact)
    bed.db(1, complete=15)
    assert advance.tools.cmd_validate(bundle, cell_index=1, preflight=False,
        artifact_override=None, db_override=None, campaign_id_override=None) == 0
    verdict = json.loads(bundle.validated(1).read_text())
    assert verdict["status"] == "validated", verdict
    assert verdict["details"]["n_trials_target"] == 15
    assert advance.tools.cell_closure_status(bundle, 1)["status"] == "accepted_with_artifact"


def test_fifteen_target_legacy_finalizer_planner():
    from tests.test_fhpo_cell_script import cost, plan_chunk
    plan = plan_chunk(attempted=15, target=15, is_resume=True, preflight=False,
                      measured_cost=cost(54000, 60000, 30), remaining_walltime_s=72000,
                      complete=15, pruned=0)
    assert plan["kind"] == "finalize" and plan["n_trials"] == 0


def test_qualify_flag_cannot_write_science_root(tmp_path):
    from tests.test_fhpo_independent import submit
    bed = batch_bed(tmp_path)
    result = submit(bed, "--batch-mode", "--qualify", "--array", "1")
    assert result.returncode == 76 and "QUALIFICATION_FLAG_REQUIRED" in result.stderr
    assert bed.sbatch_calls() == []


def test_new_target_is_explicit_and_consistent():
    assert batch.campaign_target({"batch": {"n_trials_target": 15}, "science": {"n_trials": 15}}) == 15
    with pytest.raises(ValueError, match="BATCH_TARGET_MISMATCH"):
        batch.campaign_target({"batch": {"n_trials_target": 15}, "science": {"n_trials": 30}})


@pytest.mark.parametrize("visible", [0, 1, 2])
def test_worker_asserts_gpu_visibility_and_records_uuid(tmp_path, monkeypatch, visible):
    from types import SimpleNamespace

    import torch

    from scripts.forecasting_hpo_sd2_launch import hpo_batch_worker as worker
    config = tmp_path / "worker.json"
    put(config, {"db": str(tmp_path / "study.db"), "worker_index": 0,
                 "qualify": False, "socket": str(tmp_path / "admission.sock"),
                 "argv": ["scripts/run_optuna_hpo.py", "--n-trials", "1", "--resume", "--no-summary"]})
    monkeypatch.setattr(worker.os, "environ", dict(worker.os.environ))
    monkeypatch.setattr(worker.sys, "argv", ["worker", "worker", str(config)])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    uuid = "GPU-00000000-0000-0000-0000-000000000001"
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name="NVIDIA H100", uuid=uuid))
    calls = []
    monkeypatch.setattr(worker.runpy, "run_path", lambda path, **kw: calls.append(path))
    if visible != 1:
        with pytest.raises(RuntimeError, match="EXACTLY_ONE_VISIBLE_GPU_REQUIRED"):
            worker.main()
        assert calls == []
    else:
        worker.main()
        assert worker.os.environ["FHPO_BATCH_GPU_UUID"] == uuid
        assert calls == ["scripts/run_optuna_hpo.py"]


def test_target_keeps_five_failed_attempt_allowance():
    assert advance.tools.science_trial_floor(15) == 10
    assert advance.tools.science_trial_floor(30) == 25
