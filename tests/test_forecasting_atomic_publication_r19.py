from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import pytest

import offshore_dl.run_experiment as run_experiment
from offshore_dl.data.forecasting_cli_types import ExperimentDatasetOptions
from offshore_dl.utils.atomic_output import atomic_write_text
from offshore_dl.utils.serialization import JsonValue
from scripts import run_production_ganymede
from tests.forecasting_final_result_r15_support import (
    SyntheticRunner,
    synthetic_experiment_builder,
    synthetic_ganymede_dataset,
)


class _RunAndSave(Protocol):
    def __call__(
        self,
        model_name: str,
        dataset_name: str,
        *,
        use_mlflow: bool,
        output_dir: Path,
        dataset_kwargs: ExperimentDatasetOptions,
    ) -> dict[str, JsonValue]: ...


if TYPE_CHECKING:
    run_and_save: _RunAndSave
else:
    run_and_save = getattr(run_experiment, "run_and_save")


def test_generic_publication_replace_failure_rolls_back_absent_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    dataset = synthetic_ganymede_dataset(run_production_ganymede)
    runner = SyntheticRunner(dataset)
    output_root = tmp_path / "absent-root"

    def interrupt_replace(
        _source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        _target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        _ = (src_dir_fd, dst_dir_fd)
        raise OSError("synthetic replace interruption")

    monkeypatch.setattr(
        run_experiment,
        "build_experiment",
        synthetic_experiment_builder(runner, run_production_ganymede),
    )
    monkeypatch.setattr(os, "replace", interrupt_replace)

    # When / Then
    with pytest.raises(OSError, match="synthetic replace interruption"):
        _ = run_and_save(
            "lstm",
            "ganymede",
            use_mlflow=False,
            output_dir=output_root,
            dataset_kwargs={"horizon": 7, "mode": "multi_well"},
        )
    assert not output_root.exists()


@pytest.mark.parametrize("failure_kind", ("temp_fsync", "replace"))
@pytest.mark.parametrize("preexisting", (False, True))
def test_atomic_text_publication_preserves_lifecycle_on_interruption(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_kind: str,
    preexisting: bool,
) -> None:
    # Given
    root = tmp_path / "publication-root"
    target = root / "model" / "artifact.json"
    original = b"existing-artifact\n"
    if preexisting:
        target.parent.mkdir(parents=True)
        _ = target.write_bytes(original)

    def interrupt_fsync(_descriptor: int) -> None:
        raise OSError("synthetic temp_fsync interruption")

    def interrupt_replace(
        _source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        _target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        _ = (src_dir_fd, dst_dir_fd)
        raise OSError("synthetic replace interruption")

    if failure_kind == "temp_fsync":
        monkeypatch.setattr(os, "fsync", interrupt_fsync)
    else:
        monkeypatch.setattr(os, "replace", interrupt_replace)

    # When / Then
    with pytest.raises(OSError, match=f"synthetic {failure_kind} interruption"):
        atomic_write_text(target, '{"status":"ok"}')
    if preexisting:
        assert target.read_bytes() == original
        assert tuple(target.parent.glob(f".{target.name}.*.tmp")) == ()
    else:
        assert not root.exists()
