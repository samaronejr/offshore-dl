from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

_MANIFEST_LINE = re.compile(
    r"(?P<sha256>[0-9a-f]{64})  (?P<byte_count>0|[1-9][0-9]*)  (?P<logical_path>.+)"
)
_DATASET_FINGERPRINT = re.compile(r"[0-9a-f]{64}")
_MAX_SAMPLE_CAP = 100


class SmokeSliceError(ValueError):
    pass


@dataclass(frozen=True)
class ManifestRecord:
    logical_path: str
    sha256: str
    byte_count: int
    path: Path


@dataclass(frozen=True)
class SmokeExample:
    inputs: NDArray[np.float32]
    targets: NDArray[np.float32] | None
    label: int | None
    well: str | None
    logical_path: str
    input_row_range: tuple[int, int]
    target_row_range: tuple[int, int] | None


@dataclass(frozen=True)
class SmokeSliceResult:
    examples: tuple[SmokeExample, ...]
    slice_fingerprint: str
    dataset_fingerprint: str
    adapter_rule_id: str
    sample_cap: int
    fingerprint_input: Mapping[str, object]
    well_order: tuple[str, ...] = ()

    @property
    def example_count(self) -> int:
        return len(self.examples)


@dataclass(frozen=True)
class _RootContract:
    root: Path
    records: tuple[ManifestRecord, ...]
    record_by_path: Mapping[str, ManifestRecord]
    configuration: Mapping[str, Any]
    feature_schema: Mapping[str, Any]
    dataset_fingerprint: str
    configuration_sha256: str
    feature_schema_sha256: str


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _digest_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _validated_cap(cap: int) -> int:
    if isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= _MAX_SAMPLE_CAP:
        raise SmokeSliceError(f"sample cap must be an integer in [1, {_MAX_SAMPLE_CAP}]")
    return cap


def _contained_path(root: Path, logical_path: str) -> Path:
    posix = PurePosixPath(logical_path)
    windows = PureWindowsPath(logical_path)
    if (
        logical_path != posix.as_posix()
        or "\\" in logical_path
        or posix.is_absolute()
        or windows.is_absolute()
        or bool(windows.drive)
        or any(part in {"", ".", ".."} for part in posix.parts)
    ):
        raise SmokeSliceError(f"manifest path is not contained by the root: {logical_path!r}")
    candidate = root / logical_path
    try:
        candidate.resolve(strict=False).relative_to(root)
    except ValueError as error:
        raise SmokeSliceError(
            f"manifest path is not contained by the root: {logical_path!r}"
        ) from error
    return candidate


def _parse_manifest(root: Path) -> tuple[ManifestRecord, ...]:
    manifest_path = root / "output_checksums.sha256"
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise SmokeSliceError(f"cannot read checksum manifest: {manifest_path}") from error
    if not lines:
        raise SmokeSliceError("checksum manifest is empty")

    records: list[ManifestRecord] = []
    seen: set[str] = set()
    for line_number, line in enumerate(lines, start=1):
        match = _MANIFEST_LINE.fullmatch(line)
        if match is None:
            raise SmokeSliceError(f"malformed checksum manifest line {line_number}")
        logical_path = match.group("logical_path")
        if logical_path != logical_path.strip():
            raise SmokeSliceError(f"malformed checksum manifest line {line_number}")
        if logical_path in seen:
            raise SmokeSliceError(f"duplicate checksum manifest path: {logical_path}")
        seen.add(logical_path)
        records.append(
            ManifestRecord(
                logical_path=logical_path,
                sha256=match.group("sha256"),
                byte_count=int(match.group("byte_count")),
                path=_contained_path(root, logical_path),
            )
        )

    logical_paths = [record.logical_path for record in records]
    if logical_paths != sorted(logical_paths):
        raise SmokeSliceError("checksum manifest paths are not sorted")
    return tuple(records)


def _verify_file(record: ManifestRecord) -> None:
    try:
        actual_bytes = record.path.stat().st_size
    except OSError as error:
        raise SmokeSliceError(f"manifest-listed file is unavailable: {record.logical_path}") from error
    if actual_bytes != record.byte_count:
        raise SmokeSliceError(
            "byte-count mismatch for "
            f"{record.logical_path}: expected={record.byte_count} actual={actual_bytes}"
        )
    actual_sha256 = _digest_path(record.path)
    if actual_sha256 != record.sha256:
        raise SmokeSliceError(
            "SHA-256 mismatch for "
            f"{record.logical_path}: expected={record.sha256} actual={actual_sha256}"
        )


def _verified_json(record: ManifestRecord) -> Mapping[str, Any]:
    _verify_file(record)
    try:
        value = json.loads(record.path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SmokeSliceError(f"invalid JSON in {record.logical_path}") from error
    if not isinstance(value, dict):
        raise SmokeSliceError(f"expected JSON object in {record.logical_path}")
    return value


def _load_root_contract(root: str | Path) -> _RootContract:
    resolved_root = Path(root).resolve()
    if not resolved_root.is_dir():
        raise SmokeSliceError(f"frozen dataset root is not a directory: {resolved_root}")
    records = _parse_manifest(resolved_root)
    record_by_path = {record.logical_path: record for record in records}
    try:
        configuration_record = record_by_path["configuration.json"]
        feature_schema_record = record_by_path["feature_schema.json"]
    except KeyError as error:
        raise SmokeSliceError(f"required metadata is absent from checksum manifest: {error.args[0]}") from error

    configuration = _verified_json(configuration_record)
    feature_schema = _verified_json(feature_schema_record)
    fingerprint_path = resolved_root / "processed_dataset_fingerprint.txt"
    try:
        dataset_fingerprint = fingerprint_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise SmokeSliceError(f"cannot read dataset fingerprint: {fingerprint_path}") from error
    if _DATASET_FINGERPRINT.fullmatch(dataset_fingerprint) is None:
        raise SmokeSliceError("processed dataset fingerprint must be 64 lowercase hexadecimal digits")

    return _RootContract(
        root=resolved_root,
        records=records,
        record_by_path=record_by_path,
        configuration=configuration,
        feature_schema=feature_schema,
        dataset_fingerprint=dataset_fingerprint,
        configuration_sha256=configuration_record.sha256,
        feature_schema_sha256=feature_schema_record.sha256,
    )


def _parquet_columns(contract: _RootContract, logical_path: str) -> tuple[str, ...]:
    outputs = contract.feature_schema.get("outputs")
    variants = contract.feature_schema.get("variants")
    if not isinstance(outputs, dict) or not isinstance(variants, dict):
        raise SmokeSliceError("feature_schema.json must define outputs and variants objects")
    schema_id = outputs.get(logical_path)
    variant = variants.get(schema_id) if isinstance(schema_id, str) else None
    columns = variant.get("ordered_columns") if isinstance(variant, dict) else None
    if (
        not isinstance(columns, list)
        or not columns
        or any(not isinstance(column, str) or not column for column in columns)
    ):
        raise SmokeSliceError(f"feature schema is missing ordered columns for {logical_path}")
    return tuple(columns)


def _verified_parquet(
    contract: _RootContract, record: ManifestRecord
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    _verify_file(record)
    columns = _parquet_columns(contract, record.logical_path)
    try:
        frame = pd.read_parquet(record.path)
    except Exception as error:
        raise SmokeSliceError(f"cannot read verified parquet: {record.logical_path}") from error
    actual_columns = tuple(str(column) for column in frame.columns)
    if actual_columns != columns:
        raise SmokeSliceError(
            f"parquet columns do not match frozen feature schema: {record.logical_path}"
        )
    return frame, columns


def _window_size(contract: _RootContract, expected: int) -> None:
    try:
        value = contract.configuration["resolved_configuration"]["data"]["preprocessing"][
            "window_size"
        ]
    except (KeyError, TypeError) as error:
        raise SmokeSliceError("configuration.json is missing the window-size contract") from error
    if value != expected:
        raise SmokeSliceError(
            f"frozen window contract mismatch: expected={expected} actual={value!r}"
        )


def _three_w_model_columns(contract: _RootContract) -> tuple[str, ...]:
    try:
        sensors = contract.configuration["resolved_configuration"]["data"]["sensor_columns"]
    except (KeyError, TypeError) as error:
        raise SmokeSliceError("configuration.json is missing 3W sensor columns") from error
    if (
        not isinstance(sensors, list)
        or not sensors
        or any(not isinstance(sensor, str) or not sensor for sensor in sensors)
    ):
        raise SmokeSliceError("3W sensor columns must be a non-empty string list")
    base = tuple(sensors)
    return (
        *base,
        *(f"{sensor}__was_missing" for sensor in base),
        *(f"{sensor}__was_absent" for sensor in base),
    )


def _forecasting_contract(
    contract: _RootContract,
) -> tuple[str, str, tuple[str, ...]]:
    try:
        data = contract.configuration["resolved_configuration"]["data"]
        forecasting = data["forecasting"]
        input_window = forecasting["input_window"]
        horizons = forecasting["horizons"]
        target_column = data["target_column"]
    except (KeyError, TypeError) as error:
        raise SmokeSliceError("configuration.json is missing the forecasting contract") from error
    if input_window != 90 or not isinstance(horizons, list) or 7 not in horizons:
        raise SmokeSliceError(
            "frozen forecasting contract must declare a 90-row input and horizon 7"
        )
    if not isinstance(target_column, str) or not target_column:
        raise SmokeSliceError("forecasting target column must be a non-empty string")
    dataset = data.get("name", contract.configuration.get("dataset"))
    if not isinstance(dataset, str) or not dataset:
        raise SmokeSliceError("forecasting dataset name must be a non-empty string")

    declared: list[str] = []
    direct_wells = data.get("wells")
    if isinstance(direct_wells, list):
        declared.extend(well for well in direct_wells if isinstance(well, str))
    preprocessing_contract = data.get("preprocessing_contract")
    if isinstance(preprocessing_contract, dict):
        well_policy = preprocessing_contract.get("well_policy")
        if isinstance(well_policy, dict):
            for field in ("eligible_wells", "selected_wells"):
                values = well_policy.get(field)
                if isinstance(values, list):
                    declared.extend(well for well in values if isinstance(well, str))
    return dataset, target_column, tuple(dict.fromkeys(declared))


def _forecasting_well_records(
    contract: _RootContract,
    dataset: str,
    declared_wells: tuple[str, ...],
) -> Mapping[str, ManifestRecord]:
    projected = {
        (well.replace("/", "_") if dataset == "ganymede" else well): well
        for well in declared_wells
    }
    records: dict[str, ManifestRecord] = {}
    for record in contract.records:
        if not record.logical_path.endswith(".parquet"):
            continue
        stem = PurePosixPath(record.logical_path).stem
        well = projected.get(stem, stem)
        if well in records:
            raise SmokeSliceError(f"multiple manifest-listed parquets map to well {well!r}")
        records[well] = record
    if not records:
        raise SmokeSliceError("checksum manifest lists no forecasting parquet files")
    return records


def _finish_slice(
    *,
    contract: _RootContract,
    cap: int,
    adapter_rule_id: str,
    examples: list[SmokeExample],
    files: list[dict[str, object]],
    expected_fingerprint: str | None,
    well_order: tuple[str, ...] = (),
) -> SmokeSliceResult:
    fingerprint_input: dict[str, object] = {
        "dataset_fingerprint": contract.dataset_fingerprint,
        "adapter_rule_id": adapter_rule_id,
        "sample_cap": cap,
        "configuration_json_sha256": contract.configuration_sha256,
        "feature_schema_json_sha256": contract.feature_schema_sha256,
        "files": files,
        "example_count": len(examples),
    }
    if well_order:
        fingerprint_input["well_order"] = list(well_order)
    digest = hashlib.sha256(_canonical_bytes(fingerprint_input)).hexdigest()
    slice_fingerprint = f"sha256:{digest}"
    if expected_fingerprint is not None and expected_fingerprint != slice_fingerprint:
        raise SmokeSliceError(
            "slice fingerprint mismatch: "
            f"expected={expected_fingerprint} actual={slice_fingerprint}"
        )
    return SmokeSliceResult(
        examples=tuple(examples),
        slice_fingerprint=slice_fingerprint,
        dataset_fingerprint=contract.dataset_fingerprint,
        adapter_rule_id=adapter_rule_id,
        sample_cap=cap,
        fingerprint_input=fingerprint_input,
        well_order=well_order,
    )


def forecasting_examples(
    root: str | Path,
    cap: int,
    well_mode: str,
    selected_well: str | None,
    expected_fingerprint: str | None = None,
) -> SmokeSliceResult:
    cap = _validated_cap(cap)
    contract = _load_root_contract(root)
    dataset, target_column, declared_wells = _forecasting_contract(contract)
    well_records = _forecasting_well_records(contract, dataset, declared_wells)
    if well_mode == "multi_well":
        selected_wells = tuple(sorted(well_records))
        adapter_rule_id = "forecasting-90-h7-roundrobin-v1"
    elif well_mode == "per_well":
        if selected_well is None or selected_well not in well_records:
            raise SmokeSliceError(
                f"selected forecasting well is unavailable: {selected_well!r}"
            )
        selected_wells = (selected_well,)
        adapter_rule_id = "forecasting-90-h7-per-well-v1"
    else:
        raise SmokeSliceError(
            f"unsupported forecasting well_mode {well_mode!r}; expected multi_well or per_well"
        )

    loaded: dict[
        str, tuple[ManifestRecord, NDArray[np.float32], NDArray[np.float32]]
    ] = {}
    row_ranges_by_well: dict[str, list[dict[str, list[int]]]] = {}
    for well in selected_wells:
        record = well_records[well]
        frame, columns = _verified_parquet(contract, record)
        if target_column not in columns:
            raise SmokeSliceError(
                f"forecasting target is absent from frozen feature schema: {record.logical_path}"
            )
        values = frame.loc[:, columns].to_numpy(dtype=np.float32, copy=True)
        targets = frame.loc[:, target_column].to_numpy(dtype=np.float32, copy=True)
        loaded[well] = record, values, targets
        row_ranges_by_well[well] = []

    examples: list[SmokeExample] = []
    round_index = 0
    while len(examples) < cap:
        produced = False
        for well in selected_wells:
            record, values, targets = loaded[well]
            input_start = round_index
            input_end = input_start + 90
            target_start = input_end
            target_end = target_start + 7
            if target_end > len(values):
                continue
            examples.append(
                SmokeExample(
                    inputs=values[input_start:input_end].copy(),
                    targets=targets[target_start:target_end].copy(),
                    label=None,
                    well=well,
                    logical_path=record.logical_path,
                    input_row_range=(input_start, input_end),
                    target_row_range=(target_start, target_end),
                )
            )
            row_ranges_by_well[well].append(
                {
                    "input": [input_start, input_end],
                    "target": [target_start, target_end],
                }
            )
            produced = True
            if len(examples) == cap:
                break
        if not produced:
            break
        round_index += 1

    files: list[dict[str, object]] = [
        {
            "logical_path": loaded[well][0].logical_path,
            "sha256": loaded[well][0].sha256,
            "byte_count": loaded[well][0].byte_count,
            "row_ranges": row_ranges_by_well[well],
        }
        for well in selected_wells
    ]
    return _finish_slice(
        contract=contract,
        cap=cap,
        adapter_rule_id=adapter_rule_id,
        examples=examples,
        files=files,
        expected_fingerprint=expected_fingerprint,
        well_order=selected_wells,
    )


def three_w_examples(
    root: str | Path,
    cap: int,
    expected_fingerprint: str | None = None,
) -> SmokeSliceResult:
    cap = _validated_cap(cap)
    contract = _load_root_contract(root)
    _window_size(contract, 720)
    model_columns = _three_w_model_columns(contract)
    examples: list[SmokeExample] = []
    files: list[dict[str, object]] = []
    data_records = tuple(
        record for record in contract.records if record.logical_path.endswith(".parquet")
    )
    for record in data_records:
        if len(examples) == cap:
            break
        frame, frozen_columns = _verified_parquet(contract, record)
        if any(column not in frozen_columns for column in model_columns):
            raise SmokeSliceError(
                f"3W model columns do not match frozen feature schema: {record.logical_path}"
            )
        class_component = PurePosixPath(record.logical_path).parts[0]
        try:
            label = int(class_component)
        except ValueError as error:
            raise SmokeSliceError(
                f"3W logical path has no class directory: {record.logical_path}"
            ) from error
        values = frame.loc[:, model_columns].to_numpy(dtype=np.float32, copy=True)
        row_ranges: list[dict[str, list[int]]] = []
        for start in range(0, len(values) - 720 + 1, 720):
            end = start + 720
            examples.append(
                SmokeExample(
                    inputs=values[start:end].copy(),
                    targets=None,
                    label=label,
                    well=None,
                    logical_path=record.logical_path,
                    input_row_range=(start, end),
                    target_row_range=None,
                )
            )
            row_ranges.append({"input": [start, end]})
            if len(examples) == cap:
                break
        files.append(
            {
                "logical_path": record.logical_path,
                "sha256": record.sha256,
                "byte_count": record.byte_count,
                "row_ranges": row_ranges,
            }
        )
    return _finish_slice(
        contract=contract,
        cap=cap,
        adapter_rule_id="3w-720-nonoverlap-v1",
        examples=examples,
        files=files,
        expected_fingerprint=expected_fingerprint,
    )


def cdf_examples(
    root: str | Path,
    cap: int,
    expected_fingerprint: str | None = None,
) -> SmokeSliceResult:
    cap = _validated_cap(cap)
    contract = _load_root_contract(root)
    _window_size(contract, 48)
    examples: list[SmokeExample] = []
    files: list[dict[str, object]] = []
    data_records = tuple(
        record for record in contract.records if record.logical_path.endswith(".parquet")
    )
    for record in data_records:
        if len(examples) == cap:
            break
        frame, columns = _verified_parquet(contract, record)
        values = frame.loc[:, columns].to_numpy(dtype=np.float32, copy=True)
        row_ranges: list[dict[str, list[int]]] = []
        for start in range(0, len(values) - 48 + 1, 48):
            end = start + 48
            inputs = values[start:end].copy()
            examples.append(
                SmokeExample(
                    inputs=inputs,
                    targets=inputs.copy(),
                    label=None,
                    well=None,
                    logical_path=record.logical_path,
                    input_row_range=(start, end),
                    target_row_range=(start, end),
                )
            )
            row_ranges.append({"input": [start, end], "target": [start, end]})
            if len(examples) == cap:
                break
        files.append(
            {
                "logical_path": record.logical_path,
                "sha256": record.sha256,
                "byte_count": record.byte_count,
                "row_ranges": row_ranges,
            }
        )
    return _finish_slice(
        contract=contract,
        cap=cap,
        adapter_rule_id="cdf-48-reconstruction-nonoverlap-v1",
        examples=examples,
        files=files,
        expected_fingerprint=expected_fingerprint,
    )
