"""Resolve the authoritative excluded-well set for the claim-grade matrix.

The set is the union of two independent authorities: the dissertation sparse
exclusion table (data-coverage dispositions) and the ``excluded_wells`` entry of
each dataset's ``configs/data/*.yaml`` well policy.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Final, Protocol

import yaml

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue

DATASETS: Final = ("ganymede", "volve", "spe_berg", "inner_mongolia")
WELL_POLICY_PATH: Final = ("data", "preprocessing_contract", "well_policy", "excluded_wells")
CONFIG_ROOT: Final = Path(__file__).parents[3] / "configs/data"


class _YamlLoader(Protocol):
    def __call__(self, document: str, /) -> JsonValue: ...


_yaml_loader: _YamlLoader = yaml.safe_load


class ClaimExclusionError(ValueError):
    """Raised when an exclusion authority cannot be parsed."""

    detail: str

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


def _object(value: JsonValue | None, field: str) -> JsonObject:
    if not isinstance(value, dict):
        raise ClaimExclusionError(f"{field}: expected object")
    return value


def _config_excluded(config_path: Path, dataset: str) -> frozenset[str]:
    """Read ``excluded_wells`` from one dataset config's well policy."""
    if not config_path.is_file():
        raise ClaimExclusionError(f"missing config: {config_path}")
    node: JsonValue = _yaml_loader(config_path.read_text(encoding="utf-8"))
    walked: list[str] = []
    for part in WELL_POLICY_PATH:
        walked.append(part)
        node = _object(node, f"{dataset}.{'.'.join(walked[:-1])}").get(part)
        if node is None:
            raise ClaimExclusionError(f"{dataset}: missing config field {'.'.join(walked)}")
    if not isinstance(node, list) or any(not isinstance(well, str) for well in node):
        raise ClaimExclusionError(f"{dataset}: excluded_wells must be a string array")
    return frozenset(well.strip() for well in node if isinstance(well, str) and well.strip())


def _sparse_excluded(sparse_path: Path) -> dict[str, set[str]]:
    """Read every well named by the sparse-exclusion table."""
    excluded: dict[str, set[str]] = defaultdict(set)
    with sparse_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if "dataset" not in (reader.fieldnames or ()) or "missing_scenarios" not in (reader.fieldnames or ()):
            raise ClaimExclusionError("sparse exclusion CSV missing dataset/missing_scenarios columns")
        for row in reader:
            dataset = row.get("dataset", "").strip()
            wells = (well.strip() for well in row.get("missing_scenarios", "").split(","))
            excluded[dataset].update(well for well in wells if well)
    return excluded


def load_excluded_wells(sparse_path: Path, config_root: Path = CONFIG_ROOT) -> dict[str, frozenset[str]]:
    """Return the union of sparse and config exclusions, keyed by dataset."""
    sparse = _sparse_excluded(sparse_path)
    return {
        dataset: frozenset(sparse.get(dataset, set()) | _config_excluded(config_root / f"{dataset}.yaml", dataset))
        for dataset in DATASETS
    }
