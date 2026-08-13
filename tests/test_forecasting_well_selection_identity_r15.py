from __future__ import annotations

import json
from pathlib import Path

import pytest

from offshore_dl.data.forecasting_well_selection import (
    SelectionMetadataValue,
    build_forecasting_artifact_contract,
    resolve_forecasting_well_selection,
    selected_well_paths,
)
from offshore_dl.data.preprocessing_schema import (
    PreprocessingContractError,
)
from offshore_dl.evaluation.scalar_metric import parse_json_value
from offshore_dl.utils.campaign import (
    CampaignPayloadValue,
    attach_campaign_metadata,
    build_campaign_metadata,
)
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_artifact_launcher_support_r15 import (
    increment_first_parquet_value,
)
from tests.forecasting_well_selection_r2_support import (
    DATASET_CASES,
    DatasetFactory,
    configured_fixture,
)


@pytest.mark.parametrize(
    ("dataset_name", "dataset_class", "eligible_wells"), DATASET_CASES
)
def test_artifact_contract_matches_exact_per_well_dataset(
    tmp_path: Path,
    dataset_name: DatasetName,
    dataset_class: DatasetFactory,
    eligible_wells: tuple[str, ...],
) -> None:
    # Given: a real exact per-well dataset and its intended result path.
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells)
    dataset = dataset_class(
        cfg,
        mode="per_well",
        well_name=eligible_wells[0],
        input_window=2,
        horizon=1,
    )
    contract = build_forecasting_artifact_contract(dataset.selection, 1)
    output_path = tmp_path / contract.filename

    # When: the producer validates dataset, metadata, filename, and fingerprint.
    metadata = contract.validate(
        dataset.get_metadata(), contract.metadata(dataset.get_metadata()), output_path
    )
    result: dict[str, CampaignPayloadValue] = {}
    _ = attach_campaign_metadata(
        result,
        build_campaign_metadata(campaign_id="selection-test"),
        output_path=output_path,
        selection_metadata=metadata,
    )

    # Then: every observable names the same exact selected population.
    assert metadata["well_mode"] == "per_well"
    assert metadata["selected_wells"] == [eligible_wells[0]]
    assert metadata["selection_fingerprint"] == dataset.selection.selection_fingerprint
    assert metadata["split_fingerprint"] == dataset.get_metadata()["split_fingerprint"]
    assert output_path.name == contract.filename
    campaign = result["campaign"]
    assert isinstance(campaign, dict)
    assert {key: campaign[key] for key in metadata} == metadata


@pytest.mark.parametrize(
    ("metadata_override", "filename"),
    (
        ({"well_mode": "multi_well"}, None),
        ({"selected_wells": ["stale-well"]}, None),
        ({"selection_fingerprint": "0" * 64}, None),
        ({"split_fingerprint": "0" * 64}, None),
        ({}, "mismatched-token.json"),
    ),
)
def test_artifact_contract_rejects_mismatch_before_output(
    tmp_path: Path,
    metadata_override: dict[str, SelectionMetadataValue],
    filename: str | None,
) -> None:
    # Given: a real selected dataset and one stale artifact observable.
    dataset_name, dataset_class, eligible_wells = DATASET_CASES[0]
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells)
    dataset = dataset_class(
        cfg,
        mode="per_well",
        well_name=eligible_wells[0],
        input_window=2,
        horizon=1,
    )
    contract = build_forecasting_artifact_contract(dataset.selection, 1)
    metadata = parse_json_value(
        json.dumps({**contract.metadata(dataset.get_metadata()), **metadata_override})
    )
    assert isinstance(metadata, dict)
    output_path = tmp_path / (filename or contract.filename)

    # When: the producer validates before creating the result artifact.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = contract.validate(dataset.get_metadata(), metadata, output_path)

    # Then: the typed mismatch is fail-closed and no output exists.
    assert raised.value.code == "well_selection_mismatch"
    assert not output_path.exists()


def test_truthful_split_fingerprint_changes_with_split_driving_inputs(
    tmp_path: Path,
) -> None:
    # Given: identical selected files with two different forecasting horizons.
    dataset_name, dataset_class, eligible_wells = DATASET_CASES[0]
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells)

    # When: two real datasets build distinct temporal split inputs.
    short = dataset_class(
        cfg, mode="per_well", well_name=eligible_wells[0], input_window=2, horizon=1
    )
    long = dataset_class(
        cfg, mode="per_well", well_name=eligible_wells[0], input_window=2, horizon=2
    )

    # Then: selection identity is stable while truthful split identity changes.
    assert (
        short.get_metadata()["selection_fingerprint"]
        == long.get_metadata()["selection_fingerprint"]
    )
    assert short.get_metadata()["split_fingerprint"] != long.get_metadata()[
        "split_fingerprint"
    ]


def test_truthful_split_fingerprint_changes_with_selected_content(
    tmp_path: Path,
) -> None:
    # Given: one exact selected well and its initial processed content.
    dataset_name, dataset_class, eligible_wells = DATASET_CASES[0]
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells)
    first = dataset_class(
        cfg, mode="per_well", well_name=eligible_wells[0], input_window=2, horizon=1
    )
    selection = resolve_forecasting_well_selection(
        cfg, "per_well", eligible_wells[0]
    )
    selected_path = selected_well_paths(tmp_path / "processed", selection)[0][1]
    increment_first_parquet_value(selected_path)

    # When: the same selection is reconstructed over changed immutable input bytes.
    second = dataset_class(
        cfg, mode="per_well", well_name=eligible_wells[0], input_window=2, horizon=1
    )

    # Then: selection labels stay equal and data-linked split identity changes.
    assert (
        first.get_metadata()["selection_fingerprint"]
        == second.get_metadata()["selection_fingerprint"]
    )
    assert first.get_metadata()["split_fingerprint"] != second.get_metadata()[
        "split_fingerprint"
    ]

def test_truthful_split_fingerprint_changes_with_preprocessing_manifest(
    tmp_path: Path,
) -> None:
    # Given: stable selected data linked to one preprocessing manifest revision.
    dataset_name, dataset_class, eligible_wells = DATASET_CASES[0]
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells)
    manifest_path = tmp_path / "processed" / "preprocessing_manifest.json"
    _ = manifest_path.write_text('{"revision":1}')
    first = dataset_class(
        cfg, mode="per_well", well_name=eligible_wells[0], input_window=2, horizon=1
    )

    # When: only the immutable preprocessing-manifest content changes.
    _ = manifest_path.write_text('{"revision":2}')
    second = dataset_class(
        cfg, mode="per_well", well_name=eligible_wells[0], input_window=2, horizon=1
    )

    # Then: the manifest-linked preprocessing and split identities both change.
    assert first.get_metadata()["preprocessing_fingerprint"] != second.get_metadata()[
        "preprocessing_fingerprint"
    ]
    assert first.get_metadata()["split_fingerprint"] != second.get_metadata()[
        "split_fingerprint"
    ]
