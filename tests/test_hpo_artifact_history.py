from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path
from types import TracebackType
from typing import Never, Self

import pytest
import scripts.run_optuna_hpo as producer

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.hpo_artifact_writer import atomic_write_json
from tests.test_hpo_artifact_pipeline import valid_v2_artifact


class _SyntheticObjectiveError(Exception):
    pass


@pytest.mark.parametrize(
    ("extra_args", "allow_incomplete"),
    [(["--skip-existing"], True), (["--force"], False)],
    ids=["diagnostic_environment", "force_argument"],
)
def test_failed_rerun_preserves_existing_legacy_bytes_and_uses_error_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    allow_incomplete: bool,
) -> None:
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    original = b'{"hpo":{"best_params":{"lr":0.1},"n_trials":1}}\n'
    _ = artifact.write_bytes(original)
    before_sha = hashlib.sha256(original).hexdigest()

    def failed_objective(*_args: JsonValue, **_kwargs: JsonValue) -> Never:
        raise _SyntheticObjectiveError("synthetic objective failure")

    monkeypatch.setattr(producer, "run_3w_hpo", failed_objective)
    if allow_incomplete:
        monkeypatch.setenv("ALLOW_INCOMPLETE", "1")
    else:
        monkeypatch.delenv("ALLOW_INCOMPLETE", raising=False)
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
            *extra_args,
        ],
    )

    with pytest.raises(SystemExit) as raised:
        producer.main()

    error_path = artifact.with_suffix(".error.json")
    error_payload = parse_json_value(error_path.read_text())
    assert is_json_object(error_payload)
    assert raised.value.code == 1
    assert artifact.read_bytes() == original
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == before_sha
    assert error_payload["artifact_kind"] == "hpo_error"
    assert error_payload["claim_grade"] is False
    assert not (artifact.parent / "summary.json").exists()


def test_nonfinite_failed_rerun_preserves_existing_legacy_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    original = b'{"legacy":true,"hpo":{"n_trials":1}}\n'
    _ = artifact.write_bytes(original)

    def nonfinite_result(*_args: JsonValue, **_kwargs: JsonValue) -> JsonObject:
        payload = valid_v2_artifact()
        hpo = payload["hpo"]
        assert isinstance(hpo, dict)
        hpo["best_value"] = float("nan")
        return payload

    monkeypatch.setattr(producer, "run_3w_hpo", nonfinite_result)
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

    with pytest.raises(SystemExit):
        producer.main()

    assert artifact.read_bytes() == original
    assert artifact.with_suffix(".error.json").exists()
    assert not (artifact.parent / "summary.json").exists()


class _InterruptedTemporaryFile:
    name: str

    def __init__(self, path: Path) -> None:
        self.name = str(path)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback

    def write(self, _value: str) -> Never:
        raise OSError("synthetic interrupted write")


def test_atomic_write_interruption_preserves_target_and_removes_temporary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "legacy.json"
    original = b'{"legacy":true}\n'
    _ = target.write_bytes(original)
    created = tmp_path / ".legacy.json.interrupted.tmp"

    def interrupted_tempfile(
        *,
        mode: str,
        encoding: str,
        dir: Path,
        prefix: str,
        suffix: str,
        delete: bool,
    ) -> _InterruptedTemporaryFile:
        del mode, encoding, prefix, suffix, delete
        assert dir == tmp_path
        _ = created.touch()
        return _InterruptedTemporaryFile(created)

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", interrupted_tempfile)

    with pytest.raises(OSError, match="interrupted write"):
        atomic_write_json(target, {"replacement": True})

    assert target.read_bytes() == original
    assert not created.exists()
