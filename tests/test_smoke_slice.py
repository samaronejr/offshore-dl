from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from offshore_dl.data.smoke_slice import (
    SmokeSliceError,
    cdf_examples,
    forecasting_examples,
    three_w_examples,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _write_manifest(root: Path, logical_paths: list[str]) -> None:
    entries = []
    for logical_path in sorted(logical_paths):
        path = root / logical_path
        entries.append(f"{_sha256(path)}  {path.stat().st_size}  {logical_path}\n")
    (root / "output_checksums.sha256").write_text("".join(entries), encoding="utf-8")


def _root_snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _cdf_root(tmp_path: Path) -> Path:
    root = tmp_path / "cdf"
    root.mkdir()
    frame = pd.DataFrame(
        {
            "sensor_a": np.arange(96, dtype=np.float64),
            "sensor_b": np.arange(96, dtype=np.float64) + 100.0,
        }
    )
    frame.to_parquet(root / "cdf_processed.parquet")
    _write_json(
        root / "configuration.json",
        {
            "dataset": "cdf",
            "resolved_configuration": {
                "data": {"preprocessing": {"mode": "reconstruction", "window_size": 48}}
            },
        },
    )
    schema_id = "a" * 64
    _write_json(
        root / "feature_schema.json",
        {
            "dataset": "cdf",
            "outputs": {"cdf_processed.parquet": schema_id},
            "variant_count": 1,
            "variants": {
                schema_id: {
                    "ordered_columns": ["sensor_a", "sensor_b"],
                    "ordered_dtypes": ["float64", "float64"],
                    "output_count": 1,
                    "row_count": 96,
                }
            },
        },
    )
    (root / "processed_dataset_fingerprint.txt").write_text(
        f"{'1' * 64}\n", encoding="utf-8"
    )
    _write_manifest(
        root,
        ["cdf_processed.parquet", "configuration.json", "feature_schema.json"],
    )
    return root


def _three_w_root(tmp_path: Path) -> Path:
    root = tmp_path / "3w"
    data_dir = root / "2"
    data_dir.mkdir(parents=True)
    logical_path = "2/instance.parquet"
    frame = pd.DataFrame(
        {
            "sensor_a": np.arange(1440, dtype=np.float64),
            "sensor_a__was_missing": np.zeros(1440, dtype=np.float32),
            "sensor_a__was_absent": np.zeros(1440, dtype=np.float32),
            "class": np.full(1440, 101, dtype=np.int16),
            "state": np.zeros(1440, dtype=np.int16),
        }
    )
    frame.to_parquet(root / logical_path)
    _write_json(
        root / "configuration.json",
        {
            "dataset": "3w",
            "resolved_configuration": {
                "data": {
                    "label_column": "class",
                    "n_classes": 10,
                    "preprocessing": {"window_size": 720},
                    "sensor_columns": ["sensor_a"],
                }
            },
        },
    )
    schema_id = "b" * 64
    ordered_columns = [
        "sensor_a",
        "sensor_a__was_missing",
        "sensor_a__was_absent",
        "class",
        "state",
    ]
    _write_json(
        root / "feature_schema.json",
        {
            "dataset": "3w",
            "outputs": {logical_path: schema_id},
            "variant_count": 1,
            "variants": {
                schema_id: {
                    "ordered_columns": ordered_columns,
                    "ordered_dtypes": ["float64", "float32", "float32", "int16", "int16"],
                    "output_count": 1,
                    "row_count": 1440,
                }
            },
        },
    )
    (root / "processed_dataset_fingerprint.txt").write_text(
        f"{'2' * 64}\n", encoding="utf-8"
    )
    _write_manifest(root, [logical_path, "configuration.json", "feature_schema.json"])
    return root


def _forecasting_root(tmp_path: Path) -> Path:
    root = tmp_path / "forecasting"
    root.mkdir()
    wells = ["alpha", "beta", "gamma"]
    logical_paths: list[str] = []
    schema_id = "c" * 64
    for well_index, well in enumerate(wells):
        logical_path = f"{well}.parquet"
        logical_paths.append(logical_path)
        offset = float(well_index * 1000)
        pd.DataFrame(
            {
                "feature": np.arange(98, dtype=np.float64) + offset,
                "target": np.arange(98, dtype=np.float64) + offset + 500.0,
            }
        ).to_parquet(root / logical_path)
    _write_json(
        root / "configuration.json",
        {
            "dataset": "ganymede",
            "resolved_configuration": {
                "data": {
                    "forecasting": {"input_window": 90, "horizons": [7]},
                    "name": "ganymede",
                    "preprocessing_contract": {
                        "well_policy": {
                            "eligible_wells": wells,
                            "selected_wells": wells,
                        }
                    },
                    "target_column": "target",
                    "wells": wells,
                }
            },
        },
    )
    _write_json(
        root / "feature_schema.json",
        {
            "dataset": "ganymede",
            "outputs": {logical_path: schema_id for logical_path in logical_paths},
            "variant_count": 1,
            "variants": {
                schema_id: {
                    "ordered_columns": ["feature", "target"],
                    "ordered_dtypes": ["float64", "float64"],
                    "output_count": 3,
                    "row_count": 294,
                }
            },
        },
    )
    (root / "processed_dataset_fingerprint.txt").write_text(
        f"{'3' * 64}\n", encoding="utf-8"
    )
    _write_manifest(
        root,
        [*logical_paths, "configuration.json", "feature_schema.json"],
    )
    return root


def test_cdf_examples_produce_nonoverlapping_48_row_reconstruction_windows(
    tmp_path: Path,
) -> None:
    result = cdf_examples(_cdf_root(tmp_path), 2)

    assert result.example_count == 2
    assert [example.inputs.shape for example in result.examples] == [(48, 2), (48, 2)]
    assert [example.input_row_range for example in result.examples] == [(0, 48), (48, 96)]
    for example in result.examples:
        assert example.targets is not None
        assert np.array_equal(example.inputs, example.targets)
    assert result.slice_fingerprint.startswith("sha256:")
    assert len(result.slice_fingerprint) == 71


def test_three_w_examples_use_720_row_model_features_and_folder_label(
    tmp_path: Path,
) -> None:
    result = three_w_examples(_three_w_root(tmp_path), 2)

    assert result.example_count == 2
    assert [example.inputs.shape for example in result.examples] == [(720, 3), (720, 3)]
    assert [example.input_row_range for example in result.examples] == [(0, 720), (720, 1440)]
    assert [example.label for example in result.examples] == [2, 2]
    assert result.adapter_rule_id == "3w-720-nonoverlap-v1"


def test_forecasting_multi_well_round_robins_all_sorted_wells(tmp_path: Path) -> None:
    result = forecasting_examples(_forecasting_root(tmp_path), 6, "multi_well", None)

    assert result.well_order == ("alpha", "beta", "gamma")
    assert result.fingerprint_input["well_order"] == ["alpha", "beta", "gamma"]
    assert result.adapter_rule_id == "forecasting-90-h7-roundrobin-v1"
    assert [example.well for example in result.examples] == [
        "alpha",
        "beta",
        "gamma",
        "alpha",
        "beta",
        "gamma",
    ]
    assert all(example.inputs.shape == (90, 2) for example in result.examples)
    assert all(example.targets is not None and example.targets.shape == (7,) for example in result.examples)


def test_forecasting_per_well_draws_only_selected_well(tmp_path: Path) -> None:
    result = forecasting_examples(_forecasting_root(tmp_path), 2, "per_well", "beta")

    assert result.well_order == ("beta",)
    assert result.adapter_rule_id == "forecasting-90-h7-per-well-v1"
    assert [example.well for example in result.examples] == ["beta", "beta"]
    assert [example.input_row_range for example in result.examples] == [(0, 90), (1, 91)]
    assert [example.target_row_range for example in result.examples] == [(90, 97), (91, 98)]


def test_slice_build_is_deterministic_and_does_not_mutate_root(tmp_path: Path) -> None:
    root = _cdf_root(tmp_path)
    before = _root_snapshot(root)

    first = cdf_examples(root, 1)
    second = cdf_examples(root, 1)

    assert first.slice_fingerprint == second.slice_fingerprint
    assert np.array_equal(first.examples[0].inputs, second.examples[0].inputs)
    assert _root_snapshot(root) == before


def test_unlisted_planted_file_is_ignored_by_construction(tmp_path: Path) -> None:
    root = _cdf_root(tmp_path)
    expected = cdf_examples(root, 2)
    pd.DataFrame({"sensor_a": [-1.0], "sensor_b": [-1.0]}).to_parquet(
        root / "000_planted.parquet"
    )

    actual = cdf_examples(root, 2)

    assert actual.slice_fingerprint == expected.slice_fingerprint
    assert [example.logical_path for example in actual.examples] == [
        "cdf_processed.parquet",
        "cdf_processed.parquet",
    ]


def test_listed_file_byte_mutation_rejected(tmp_path: Path) -> None:
    root = _cdf_root(tmp_path)
    configuration = root / "configuration.json"
    original = configuration.read_bytes()
    mutated = original.replace(b'  "', b'\t "', 1)
    assert len(mutated) == len(original)
    configuration.write_bytes(mutated)

    with pytest.raises(SmokeSliceError, match="SHA-256 mismatch"):
        cdf_examples(root, 1)


def test_listed_file_truncation_rejected_on_byte_count(tmp_path: Path) -> None:
    root = _cdf_root(tmp_path)
    parquet = root / "cdf_processed.parquet"
    parquet.write_bytes(parquet.read_bytes()[:-1])

    with pytest.raises(SmokeSliceError, match="byte-count mismatch"):
        cdf_examples(root, 1)


def test_malformed_manifest_line_rejected(tmp_path: Path) -> None:
    root = _cdf_root(tmp_path)
    manifest = root / "output_checksums.sha256"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace("  ", " ", 1)
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(SmokeSliceError, match="malformed checksum manifest line"):
        cdf_examples(root, 1)


def test_manifest_rejects_more_than_two_field_separator_spaces(tmp_path: Path) -> None:
    root = _cdf_root(tmp_path)
    manifest = root / "output_checksums.sha256"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    digest, byte_count, logical_path = lines[0].split("  ", 2)
    lines[0] = f"{digest}  {byte_count}   {logical_path}"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(SmokeSliceError, match="malformed checksum manifest line"):
        cdf_examples(root, 1)


def test_duplicate_manifest_path_rejected(tmp_path: Path) -> None:
    root = _cdf_root(tmp_path)
    manifest = root / "output_checksums.sha256"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    manifest.write_text("\n".join([lines[0], lines[0], *lines[1:]]) + "\n", encoding="utf-8")

    with pytest.raises(SmokeSliceError, match="duplicate checksum manifest path"):
        cdf_examples(root, 1)


@pytest.mark.parametrize("logical_path", ["../escape.parquet", "/tmp/escape.parquet"])
def test_noncontained_manifest_path_rejected(tmp_path: Path, logical_path: str) -> None:
    root = _cdf_root(tmp_path)
    manifest = root / "output_checksums.sha256"
    first = manifest.read_text(encoding="utf-8").splitlines()[0]
    digest, byte_count, _ = first.split("  ", 2)
    manifest.write_text(
        f"{digest}  {byte_count}  {logical_path}\n", encoding="utf-8"
    )

    with pytest.raises(SmokeSliceError, match="not contained by the root"):
        cdf_examples(root, 1)


def test_expected_fingerprint_mismatch_rejected(tmp_path: Path) -> None:
    root = _cdf_root(tmp_path)
    actual = cdf_examples(root, 1).slice_fingerprint
    replacement = "0" if actual[-1] != "0" else "1"
    altered = f"{actual[:-1]}{replacement}"

    with pytest.raises(SmokeSliceError, match="slice fingerprint mismatch"):
        cdf_examples(root, 1, expected_fingerprint=altered)


def test_slice_fingerprint_is_canonical_json_sha256(tmp_path: Path) -> None:
    result = cdf_examples(_cdf_root(tmp_path), 2)
    canonical = json.dumps(
        result.fingerprint_input,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    assert result.slice_fingerprint == f"sha256:{hashlib.sha256(canonical.encode()).hexdigest()}"
    assert result.adapter_rule_id == "cdf-48-reconstruction-nonoverlap-v1"
