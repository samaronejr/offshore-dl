from __future__ import annotations

import json
import os
import selectors
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from offshore_dl.evaluation.scalar_metric import is_json_object, parse_json_value
from tests.test_hpo_artifact_pipeline import valid_v2_artifact

ROOT = Path(__file__).resolve().parents[1]

_POST_PUBLICATION_CHILD = r"""
import os
import signal
import sys
from pathlib import Path

import scripts.run_optuna_hpo as producer
from tests.test_hpo_artifact_pipeline import valid_v2_artifact

output_dir = Path(sys.argv[1])
marker_descriptor = int(sys.argv[2])
original_atomic_write = producer.atomic_write_json

def successful_result(*_args, **_kwargs):
    return valid_v2_artifact()

def publish_then_pause(path, payload, **kwargs):
    original_atomic_write(path, payload, **kwargs)
    if payload.get("artifact_kind") == "hpo_model_result":
        _ = os.write(marker_descriptor, f"CLAIM_PUBLISHED:{path}\n".encode())
        os.close(marker_descriptor)
        signal.pause()

producer.run_3w_hpo = successful_result
producer.atomic_write_json = publish_then_pause
sys.argv = [
    "run_optuna_hpo.py",
    "--dataset", "3w",
    "--models", "fkmad",
    "--n-trials", "1",
    "--device", "cpu",
    "--campaign-id", "campaign",
    "--output-dir", str(output_dir),
]
producer.main()
"""


def _run_post_publication_sigint(output_dir: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT)))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    read_descriptor, write_descriptor = os.pipe()
    process: subprocess.Popen[str] = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _POST_PUBLICATION_CHILD,
            str(output_dir),
            str(write_descriptor),
        ],
        cwd=ROOT,
        env=env,
        pass_fds=(write_descriptor,),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    os.close(write_descriptor)
    selector = selectors.DefaultSelector()
    _ = selector.register(read_descriptor, selectors.EVENT_READ)
    marker = ""
    try:
        events = selector.select(timeout=15)
        assert events, "producer did not reach claim publication"
        marker = os.read(read_descriptor, 4096).decode()
        assert marker.startswith("CLAIM_PUBLISHED:")
        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=15)
    finally:
        selector.close()
        os.close(read_descriptor)
        if process.poll() is None:
            process.kill()
            _ = process.wait(timeout=5)
    return subprocess.CompletedProcess(
        args=process.args,
        returncode=process.returncode,
        stdout=marker + stdout,
        stderr=stderr,
    )


@pytest.mark.parametrize("attempts", [1, 2], ids=["single", "repeated"])
def test_real_sigint_after_claim_publication_rolls_back_each_new_claim(
    tmp_path: Path,
    attempts: int,
) -> None:
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    legacy = b'{"legacy":true,"hpo":{"n_trials":1}}\n'
    _ = artifact.write_bytes(legacy)

    completed: subprocess.CompletedProcess[str] | None = None
    for _attempt in range(attempts):
        completed = _run_post_publication_sigint(tmp_path)
        assert completed.returncode == 130

    assert completed is not None
    error_payload = parse_json_value(artifact.with_suffix(".error.json").read_text())
    assert is_json_object(error_payload)
    error = error_payload.get("error")
    assert is_json_object(error)
    assert error["code"] == "producer_interrupted"
    assert error_payload["claim_grade"] is False
    assert artifact.read_bytes() == legacy
    assert list(artifact.parent.glob("fkmad.hpo-v2*.json")) == []
    assert list(artifact.parent.glob(".*.tmp")) == []
    assert not (artifact.parent / "summary.json").exists()


def test_post_publication_sigint_preserves_preexisting_claim_bytes(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    legacy = b'{"legacy":true,"hpo":{"n_trials":1}}\n'
    _ = artifact.write_bytes(legacy)
    prior_claim = artifact.with_name("fkmad.hpo-v2.json")
    _ = prior_claim.write_text(json.dumps(valid_v2_artifact(), allow_nan=False))
    prior_bytes = prior_claim.read_bytes()

    completed = _run_post_publication_sigint(tmp_path)

    assert completed.returncode == 130
    assert artifact.read_bytes() == legacy
    assert prior_claim.read_bytes() == prior_bytes
    assert not artifact.with_name("fkmad.hpo-v2-2.json").exists()
    assert not (artifact.parent / "summary.json").exists()
