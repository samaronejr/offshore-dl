from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote, unquote

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_split_identity import (
    ContractValue,
    SelectionMetadata,
    digest_contract_payload,
)
from offshore_dl.data.forecasting_well_policy import (
    WELL_MODES,
    WellMode,
    has_noninjective_well_projection,
    is_safe_well_identifier,
    raise_well_selection_error,
)


def _filename_token(
    dataset_name: str,
    mode: str,
    selected_wells: tuple[str, ...],
) -> str:
    tokens = {
        "multi_well": "multi_well",
        "per_well": f"per_well_{quote(selected_wells[0], safe='')}",
    }
    try:
        return tokens[mode]
    except KeyError:
        raise_well_selection_error(dataset_name, selected_wells, ())


@dataclass(frozen=True, slots=True)
class ForecastingWellSelection:
    dataset_name: str
    well_mode: WellMode
    selected_wells: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            self.well_mode not in WELL_MODES
            or not self.selected_wells
            or len(set(self.selected_wells)) != len(self.selected_wells)
            or any(
                not is_safe_well_identifier(self.dataset_name, well)
                for well in self.selected_wells
            )
            or has_noninjective_well_projection(self.dataset_name, self.selected_wells)
            or (self.well_mode == "per_well" and len(self.selected_wells) != 1)
        ):
            raise_well_selection_error(self.dataset_name, self.selected_wells, ())

    @property
    def filename_token(self) -> str:
        return _filename_token(
            self.dataset_name, self.well_mode, self.selected_wells
        )

    @property
    def selection_fingerprint(self) -> str:
        payload: dict[str, ContractValue] = {
            "dataset_name": self.dataset_name,
            "selected_wells": list(self.selected_wells),
            "well_mode": self.well_mode,
        }
        return digest_contract_payload(payload)

    def metadata(self) -> SelectionMetadata:
        return {
            "well_mode": self.well_mode,
            "selected_wells": list(self.selected_wells),
            "selection_fingerprint": self.selection_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class ForecastingResultIdentity:
    selection: ForecastingWellSelection
    horizon: int

    @property
    def well(self) -> str:
        return (
            self.selection.selected_wells[0]
            if self.selection.well_mode == "per_well"
            else ""
        )


def decode_forecasting_well_filename_token(value: str) -> str:
    decoded = unquote(value)
    if quote(decoded, safe="") != value:
        raise FeatureSchemaContractError(
            "well_selection_mismatch",
            "result.filename_well",
            f"expected canonical percent encoding; actual={value!r}",
        )
    return decoded
