from __future__ import annotations

from collections.abc import Sequence
from pathlib import PurePosixPath, PureWindowsPath
from typing import Callable, Final, Literal, NamedTuple, Never, TypeAlias
from unicodedata import normalize

from offshore_dl.data.feature_schema import FeatureSchemaContractError

WellMode: TypeAlias = Literal["multi_well", "per_well"]
RequestedWells: TypeAlias = str | Sequence[str] | None
JsonPrimitive: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
WELL_MODES: Final[tuple[str, str]] = ("multi_well", "per_well")
_WINDOWS_ILLEGAL_FILENAME_CHARACTERS: Final = frozenset('<>:"/\\|?*')
_WINDOWS_RESERVED_BASENAMES: Final = frozenset(
    {
        "aux",
        "con",
        "nul",
        "prn",
        *(f"com{index}" for index in range(1, 10)),
        *(f"lpt{index}" for index in range(1, 10)),
    }
)


class ContractValidators(NamedTuple):
    fail: Callable[[str, str, str], Never]
    object: Callable[[JsonValue | None, str, frozenset[str]], JsonObject]
    text: Callable[[JsonValue | None, str], str]
    integer: Callable[[JsonValue | None, str], int]
    number: Callable[[JsonValue | None, str], float]
    strings: Callable[[JsonValue | None, str], tuple[str, ...]]


def raise_well_selection_error(
    dataset_name: str,
    requested: RequestedWells,
    available: tuple[str, ...],
) -> Never:
    raise FeatureSchemaContractError(
        "well_selection",
        f"{dataset_name}.selected_wells",
        f"requested={requested!r}; available={list(available)!r}",
    )


def _project_well_artifact_stem(dataset_name: str, well: str) -> str:
    return well.replace("/", "_") if dataset_name == "ganymede" else well


def _is_portable_artifact_component(stem: str) -> bool:
    filename = f"{stem}.parquet"
    posix_path = PurePosixPath(filename)
    windows_path = PureWindowsPath(filename)
    basename = stem.split(".", 1)[0].rstrip(" .")
    reserved_basename = normalize("NFKC", basename).casefold()
    return (
        bool(stem)
        and not stem.endswith((".", " "))
        and not any(
            ord(character) < 32 or ord(character) == 127 for character in filename
        )
        and not any(
            character in _WINDOWS_ILLEGAL_FILENAME_CHARACTERS for character in filename
        )
        and reserved_basename not in _WINDOWS_RESERVED_BASENAMES
        and posix_path.anchor == ""
        and posix_path.parts == (filename,)
        and windows_path.anchor == ""
        and windows_path.drive == ""
        and windows_path.root == ""
        and windows_path.parts == (filename,)
    )


def is_safe_well_identifier(dataset_name: str, well: str) -> bool:
    posix_path = PurePosixPath(well)
    windows_path = PureWindowsPath(well)
    parts = well.split("/")
    stem = _project_well_artifact_stem(dataset_name, well)
    return (
        bool(well)
        and well.strip() == well
        and not any(character.isspace() for character in well)
        and not any(ord(character) < 32 or ord(character) == 127 for character in well)
        and "\\" not in well
        and ":" not in well
        and posix_path.anchor == ""
        and not posix_path.is_absolute()
        and windows_path.anchor == ""
        and windows_path.drive == ""
        and windows_path.root == ""
        and not windows_path.is_absolute()
        and all(part not in {"", ".", ".."} for part in parts)
        and (dataset_name == "ganymede" or len(parts) == 1)
        and _is_portable_artifact_component(stem)
    )


def forecasting_well_artifact_stem(dataset_name: str, well: str) -> str:
    if not is_safe_well_identifier(dataset_name, well):
        raise_well_selection_error(dataset_name, (well,), ())
    stem = _project_well_artifact_stem(dataset_name, well)
    if not _is_portable_artifact_component(stem):
        raise_well_selection_error(dataset_name, (well,), ())
    return stem


def has_noninjective_well_projection(
    dataset_name: str,
    wells: tuple[str, ...],
) -> bool:
    collision_keys = tuple(
        normalize(
            "NFKC",
            f"{_project_well_artifact_stem(dataset_name, well)}.parquet",
        ).casefold()
        for well in wells
    )
    return len(set(collision_keys)) != len(collision_keys)


def _required_strings(
    value: JsonValue | None,
    field: str,
    validators: ContractValidators,
) -> tuple[str, ...]:
    result = validators.strings(value, field)
    if not result:
        validators.fail("empty", field, "expected at least one value")
    return result


def _well_identifiers(
    value: JsonValue | None,
    field: str,
    validators: ContractValidators,
    *,
    required: bool,
) -> tuple[str, ...]:
    if not isinstance(value, list):
        validators.fail("invalid_type", field, "expected string list")
    result_values: list[str] = []
    for item in value:
        if not isinstance(item, str):
            validators.fail("invalid_type", field, "expected string list")
        result_values.append(item)
    result = tuple(result_values)
    if (required and not result) or len(set(result)) != len(result):
        validators.fail(
            "well_selection",
            field,
            f"requested={list(result)!r}; available={list(result)!r}",
        )
    return result


def parse_forecasting_well_policy(
    dataset_name: str,
    node: JsonObject,
    validators: ContractValidators,
) -> tuple[tuple[str, ...], str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    wells = validators.object(
        node.get("well_policy"),
        "well_policy",
        frozenset(
            {
                "allowed_modes",
                "mode",
                "eligible_wells",
                "selected_wells",
                "excluded_wells",
            }
        ),
    )
    allowed = _required_strings(
        wells.get("allowed_modes"), "well_policy.allowed_modes", validators
    )
    if allowed != WELL_MODES:
        validators.fail(
            "allowed_modes",
            "well_policy.allowed_modes",
            "expected multi_well then per_well",
        )
    mode = validators.text(wells.get("mode"), "well_policy.mode")
    if mode not in allowed:
        validators.fail(
            "unknown_mode", "well_policy.mode", f"expected one of {list(allowed)}"
        )
    eligible = _well_identifiers(
        wells.get("eligible_wells"),
        "well_policy.eligible_wells",
        validators,
        required=True,
    )
    selected = _well_identifiers(
        wells.get("selected_wells"),
        "well_policy.selected_wells",
        validators,
        required=True,
    )
    excluded = _well_identifiers(
        wells.get("excluded_wells"),
        "well_policy.excluded_wells",
        validators,
        required=False,
    )
    configured = (*eligible, *selected, *excluded)
    unsafe = tuple(
        well for well in configured if not is_safe_well_identifier(dataset_name, well)
    )
    if unsafe:
        validators.fail(
            "well_selection",
            "well_policy",
            f"requested={list(unsafe)!r}; available={list(eligible)!r}",
        )
    if has_noninjective_well_projection(dataset_name, eligible):
        projected = [
            f"{_project_well_artifact_stem(dataset_name, well)}.parquet"
            for well in eligible
        ]
        validators.fail(
            "well_selection",
            "well_policy.eligible_wells",
            f"requested={list(eligible)!r}; available={list(eligible)!r}; projected={projected!r}",
        )
    unknown = sorted(set(selected) - set(eligible))
    if unknown:
        validators.fail(
            "unknown_well", "well_policy.selected_wells", f"unknown={unknown}"
        )
    if set(eligible) & set(excluded) or set(selected) & set(excluded):
        validators.fail(
            "excluded_well",
            "well_policy",
            "eligible and selected wells must not be excluded",
        )
    if mode == "per_well" and len(selected) != 1:
        validators.fail(
            "well_count",
            "well_policy.selected_wells",
            "per_well requires exactly one well",
        )
    if mode == "multi_well" and selected != eligible:
        validators.fail(
            "well_count",
            "well_policy.selected_wells",
            "multi_well selected_wells must exactly match eligible_wells in order",
        )
    return allowed, mode, eligible, selected, excluded
