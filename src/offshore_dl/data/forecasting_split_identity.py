from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, TypeAlias

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.utils.serialization import JsonValue

ContractValue: TypeAlias = JsonValue
SelectionMetadataValue: TypeAlias = str | list[str]
SelectionMetadata: TypeAlias = dict[str, ContractValue]

FILE_HASH_CHUNK_BYTES: Final = 1024 * 1024


class ArtifactSelection(Protocol):
    @property
    def dataset_name(self) -> str: ...

    @property
    def well_mode(self) -> str: ...

    @property
    def selected_wells(self) -> tuple[str, ...]: ...

    @property
    def filename_token(self) -> str: ...

    @property
    def selection_fingerprint(self) -> str: ...

    def metadata(self) -> SelectionMetadata: ...


def digest_contract_payload(payload: Mapping[str, ContractValue]) -> str:
    canonical = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def file_sha256(path: Path, *, chunk_size: int = FILE_HASH_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ForecastingSplitIdentity:
    dataset_name: str
    selection_fingerprint: str
    well_mode: str
    selected_wells: tuple[str, ...]
    preprocessing_fingerprint: str
    data_fingerprint: str
    selected_inputs: tuple[tuple[str, str], ...]
    input_window: int
    horizon: int
    gap: int
    filter_shutdowns: bool

    def contract_payload(self) -> dict[str, ContractValue]:
        return {
            "schema_version": 1,
            "dataset_name": self.dataset_name,
            "selection_fingerprint": self.selection_fingerprint,
            "well_mode": self.well_mode,
            "selected_wells": list(self.selected_wells),
            "preprocessing_fingerprint": self.preprocessing_fingerprint,
            "data_fingerprint": self.data_fingerprint,
            "selected_inputs": [
                {"well": well, "sha256": digest}
                for well, digest in self.selected_inputs
            ],
            "input_window": self.input_window,
            "horizon": self.horizon,
            "gap": self.gap,
            "filter_shutdowns": self.filter_shutdowns,
        }

    @property
    def split_fingerprint(self) -> str:
        return digest_contract_payload(self.contract_payload())

    def metadata(self) -> SelectionMetadata:
        return {
            "data_fingerprint": self.data_fingerprint,
            "preprocessing_fingerprint": self.preprocessing_fingerprint,
            "split_contract": self.contract_payload(),
            "split_fingerprint": self.split_fingerprint,
        }


def build_forecasting_split_identity(
    selection: ArtifactSelection,
    config_contract_fingerprint: str,
    selected_paths: tuple[tuple[str, Path], ...],
    *,
    input_window: int,
    horizon: int,
    gap: int,
    filter_shutdowns: bool,
) -> ForecastingSplitIdentity:
    selected_inputs = tuple((well, file_sha256(path)) for well, path in selected_paths)
    manifest_path = selected_paths[0][1].parent / "preprocessing_manifest.json"
    manifest_fingerprint: ContractValue = (
        file_sha256(manifest_path) if manifest_path.is_file() else None
    )
    preprocessing_fingerprint = digest_contract_payload(
        {
            "config_contract_fingerprint": config_contract_fingerprint,
            "preprocessing_manifest_fingerprint": manifest_fingerprint,
        }
    )
    data_fingerprint = digest_contract_payload(
        {
            "dataset_name": selection.dataset_name,
            "selection_fingerprint": selection.selection_fingerprint,
            "selected_inputs": [
                {"well": well, "sha256": digest} for well, digest in selected_inputs
            ],
        }
    )
    return ForecastingSplitIdentity(
        selection.dataset_name,
        selection.selection_fingerprint,
        selection.well_mode,
        selection.selected_wells,
        preprocessing_fingerprint,
        data_fingerprint,
        selected_inputs,
        input_window,
        horizon,
        gap,
        filter_shutdowns,
    )


def _sha256_text(value: ContractValue) -> str | None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        return None
    return value


def parse_forecasting_split_identity(
    value: ContractValue,
) -> ForecastingSplitIdentity | None:
    if not isinstance(value, Mapping) or set(value) != {
        "schema_version",
        "dataset_name",
        "selection_fingerprint",
        "well_mode",
        "selected_wells",
        "preprocessing_fingerprint",
        "data_fingerprint",
        "selected_inputs",
        "input_window",
        "horizon",
        "gap",
        "filter_shutdowns",
    }:
        return None
    dataset_name = value.get("dataset_name")
    selection_fingerprint = _sha256_text(value.get("selection_fingerprint"))
    well_mode = value.get("well_mode")
    raw_wells = value.get("selected_wells")
    preprocessing_fingerprint = _sha256_text(value.get("preprocessing_fingerprint"))
    data_fingerprint = _sha256_text(value.get("data_fingerprint"))
    raw_inputs = value.get("selected_inputs")
    input_window = value.get("input_window")
    horizon = value.get("horizon")
    gap = value.get("gap")
    filter_shutdowns = value.get("filter_shutdowns")
    if (
        value.get("schema_version") != 1
        or isinstance(value.get("schema_version"), bool)
        or not isinstance(dataset_name, str)
        or not dataset_name
        or selection_fingerprint is None
        or well_mode not in {"multi_well", "per_well"}
        or not isinstance(raw_wells, Sequence)
        or isinstance(raw_wells, (str, bytes))
        or not raw_wells
        or not all(isinstance(well, str) and well for well in raw_wells)
        or preprocessing_fingerprint is None
        or data_fingerprint is None
        or not isinstance(raw_inputs, Sequence)
        or isinstance(raw_inputs, (str, bytes))
        or isinstance(input_window, bool)
        or not isinstance(input_window, int)
        or input_window < 1
        or isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or horizon < 1
        or isinstance(gap, bool)
        or not isinstance(gap, int)
        or gap < 0
        or not isinstance(filter_shutdowns, bool)
    ):
        return None
    selected_wells = tuple(well for well in raw_wells if isinstance(well, str))
    if len(set(selected_wells)) != len(selected_wells):
        return None
    if well_mode == "per_well" and len(selected_wells) != 1:
        return None
    if len(raw_inputs) != len(selected_wells):
        return None
    selected_inputs: list[tuple[str, str]] = []
    for expected_well, item in zip(selected_wells, raw_inputs, strict=True):
        if not isinstance(item, Mapping) or set(item) != {"well", "sha256"}:
            return None
        digest = _sha256_text(item.get("sha256"))
        if item.get("well") != expected_well or digest is None:
            return None
        selected_inputs.append((expected_well, digest))
    expected_selection_fingerprint = digest_contract_payload(
        {
            "dataset_name": dataset_name,
            "selected_wells": list(selected_wells),
            "well_mode": well_mode,
        }
    )
    if selection_fingerprint != expected_selection_fingerprint:
        return None
    return ForecastingSplitIdentity(
        dataset_name,
        selection_fingerprint,
        well_mode,
        selected_wells,
        preprocessing_fingerprint,
        data_fingerprint,
        tuple(selected_inputs),
        input_window,
        horizon,
        gap,
        filter_shutdowns,
    )


def require_current_forecasting_split_identity(
    payload: Mapping[str, ContractValue],
    current: ForecastingSplitIdentity,
    boundary: str,
) -> None:
    expected = current.metadata()
    mismatches = {
        key: payload.get(key)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise FeatureSchemaContractError(
            "well_selection_mismatch",
            boundary,
            f"expected current split identity; mismatches={mismatches!r}",
        )
