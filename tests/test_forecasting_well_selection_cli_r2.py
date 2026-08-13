from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Never

import pytest

from offshore_dl.data.forecasting_well_selection import (
    build_forecasting_artifact_contract,
    resolve_forecasting_well_selection,
)
from tests.forecasting_fixture_files import DatasetName
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.run_experiment import main as experiment_main
from tests.forecasting_well_selection_r2_support import (
    LAUNCHERS,
    config,
    invalid_requests,
    run_launcher,
    well_policy,
)


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
def test_launcher_dry_run_rejects_every_invalid_well_class_before_output(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
) -> None:
    # Given: every malformed launcher request class and an unused output root.
    cfg = config(dataset_name)
    eligible, _excluded = well_policy(cfg)

    # When: each request traverses the real launcher CLI in dry-run mode.
    for request in invalid_requests(cfg):
        result_dir = tmp_path / str(len(list(tmp_path.iterdir())))
        completed = run_launcher(script, result_dir, request, "--dry-run")

        # Then: the typed diagnostic lists eligible IDs and creates no output.
        combined = completed.stdout + completed.stderr
        assert completed.returncode != 0, combined
        assert "well_selection:" in combined
        assert all(well in combined for well in eligible)
        assert not result_dir.exists()


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
def test_skip_existing_rejects_stale_selection_payload(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
) -> None:
    # Given: an existing result at the exact path carries a stale fingerprint.
    cfg = config(dataset_name)
    eligible, _excluded = well_policy(cfg)
    selection = resolve_forecasting_well_selection(cfg, "per_well", eligible[0])
    contract = build_forecasting_artifact_contract(selection, 7)
    result_dir = tmp_path / dataset_name
    artifact_path = result_dir / "lstm" / contract.filename
    artifact_path.parent.mkdir(parents=True)
    _ = artifact_path.write_text(
        json.dumps({**contract.metadata(), "split_fingerprint": "0" * 64})
    )

    # When: the real launcher is asked to skip the existing result.
    completed = run_launcher(
        script,
        result_dir,
        (eligible[0],),
        "--skip-existing",
    )

    # Then: stale selection cannot masquerade as a successful skip.
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert "well_selection_mismatch:" in completed.stdout + completed.stderr
    assert json.loads(artifact_path.read_text())["split_fingerprint"] == "0" * 64


def test_generic_cli_passes_one_exact_well_to_public_producer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a valid exact Ganymede well and a captured producer call.
    captured_dataset_kwargs: list[object] = []

    def capture_producer(**kwargs: object) -> dict[str, object]:
        captured_dataset_kwargs.append(kwargs.get("dataset_kwargs"))
        return {}

    monkeypatch.setattr(
        "offshore_dl.run_experiment.run_and_save",
        capture_producer,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "offshore_dl.run_experiment",
            "--model",
            "random_forest",
            "--dataset",
            "ganymede",
            "--mode",
            "per_well",
            "--well",
            "49/22-Z01Z",
        ],
    )

    # When: the generic CLI validates and dispatches the request.
    experiment_main()

    # Then: the producer receives singular, unambiguous semantics.
    assert captured_dataset_kwargs == [{
        "mode": "per_well",
        "well_name": "49/22-Z01Z",
    }]


def test_generic_cli_rejects_well_with_multi_well_mode_before_producer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a contradictory generic forecasting request.
    def reject_producer(**_kwargs: object) -> Never:
        pytest.fail("producer must not run")

    monkeypatch.setattr(
        "offshore_dl.run_experiment.run_and_save", reject_producer
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "offshore_dl.run_experiment",
            "--model",
            "random_forest",
            "--dataset",
            "ganymede",
            "--mode",
            "multi_well",
            "--well",
            "49/22-Z01Z",
        ],
    )

    # When: the CLI validates before constructing the dataset or output.
    with pytest.raises(PreprocessingContractError) as raised:
        experiment_main()

    # Then: the contradictory selection fails at the typed boundary.
    assert raised.value.code == "well_selection"
