from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import optuna
import pytest

from offshore_dl.training.stage1_claim_contract import (
    Stage1ClaimError,
    Stage1StudyContract,
)
from offshore_dl.training.stage1_trial_accounting import inspect_stage1_study

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIGEST = "sha256:" + "a" * 64
_KILLED_WRITER = f"""
import os
import signal
import sys
import optuna
from offshore_dl.training.stage1_claim_contract import (
    STAGE1_CONTRACT_ATTR,
    STAGE1_CONTRACT_SHA256_ATTR,
    STAGE1_TRIAL_CONTRACT_ATTR,
    Stage1StudyContract,
)

storage = sys.argv[1]
contract = Stage1StudyContract.create("killed-stage1", "{CONFIG_DIGEST}")
study = optuna.create_study(
    storage=storage,
    study_name="killed-stage1",
    direction="minimize",
)
study.set_user_attr(STAGE1_CONTRACT_ATTR, contract.payload())
study.set_user_attr(STAGE1_CONTRACT_SHA256_ATTR, contract.sha256)
trial = study.ask()
trial.set_user_attr(STAGE1_TRIAL_CONTRACT_ATTR, contract.sha256)
os.kill(os.getpid(), signal.SIGKILL)
"""


def test_killed_inflight_trial_rejects_before_next_suggestion(tmp_path: Path) -> None:
    # Given: a real subprocess killed after ask() persisted a RUNNING trial.
    storage = f"sqlite:///{tmp_path / 'killed.db'}"
    completed = subprocess.run(
        [sys.executable, "-c", _KILLED_WRITER, storage],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT)))},
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == -signal.SIGKILL
    study = optuna.load_study(storage=storage, study_name="killed-stage1")
    contract = Stage1StudyContract.create("killed-stage1", CONFIG_DIGEST)

    # When: the exact preallocation inspection runs after process death.
    with pytest.raises(Stage1ClaimError) as raised:
        _ = inspect_stage1_study(study, contract)

    # Then: the in-flight trial is never treated as a resumable boundary.
    assert raised.value.code == "transient_trial"
    assert len(study.trials) == 1
    assert study.trials[0].state is optuna.trial.TrialState.RUNNING
