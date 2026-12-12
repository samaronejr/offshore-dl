from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

from omegaconf import DictConfig, OmegaConf

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.evaluation.three_w_identity import canonical_json_bytes
from offshore_dl.evaluation.three_w_prediction_contract import (
    ConfigSourceIdentity,
    ExecutedConfigIdentity,
    fail_contract,
)
from offshore_dl.utils.config import load_merged_config

_SNAPSHOT_FIELDS = frozenset(
    {
        "source_files",
        "effective_config",
        "selected_hpo_kwargs",
        "final_model_kwargs",
        "effective_config_sha256",
        "snapshot_sha256",
    }
)
_SOURCE_FIELDS = frozenset({"relative_path", "sha256"})


def config_source_identity(
    repository_root: Path,
    relative_path: str,
) -> ConfigSourceIdentity:
    path = repository_root.joinpath(*PurePosixPath(relative_path).parts)
    return ConfigSourceIdentity(
        relative_path,
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def canonical_json_object(value: object, field: str) -> JsonObject:
    try:
        parsed = parse_json_value(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        fail_contract("config", field, str(error))
    if not is_json_object(parsed):
        fail_contract("config", field, "expected object")
    return parsed


def _digest(value: JsonValue | None, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        fail_contract("digest", field, repr(value))
    return value


def _object(
    value: JsonValue | None,
    field: str,
    expected_fields: frozenset[str],
) -> JsonObject:
    if not is_json_object(value):
        fail_contract("config", field, "expected object")
    if value.keys() != expected_fields:
        fail_contract(
            "fields",
            field,
            (
                f"missing={sorted(expected_fields - value.keys())} "
                f"additional={sorted(value.keys() - expected_fields)}"
            ),
        )
    return value


def _relative_path(value: JsonValue | None, field: str) -> str:
    if not isinstance(value, str) or not value:
        fail_contract("path", field, repr(value))
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or path.as_posix() != value
    ):
        fail_contract("path", field, value)
    return value


def _snapshot_body(
    source_files: tuple[ConfigSourceIdentity, ...],
    effective_config: JsonObject,
    selected_hpo_kwargs: JsonObject,
    final_model_kwargs: JsonObject,
    effective_config_sha256: str,
) -> JsonObject:
    sources: list[JsonValue] = [
        {"relative_path": source.relative_path, "sha256": source.sha256}
        for source in source_files
    ]
    return {
        "source_files": sources,
        "effective_config": effective_config,
        "selected_hpo_kwargs": selected_hpo_kwargs,
        "final_model_kwargs": final_model_kwargs,
        "effective_config_sha256": effective_config_sha256,
    }


def create_effective_execution_snapshot(
    source_files: tuple[ConfigSourceIdentity, ...],
    effective_config: JsonObject,
    selected_hpo_kwargs: JsonObject,
    final_model_kwargs: JsonObject,
) -> ExecutedConfigIdentity:
    if not source_files:
        fail_contract("config", "source_files", "at least one source is required")
    config_sha256 = hashlib.sha256(
        canonical_json_bytes(effective_config)
    ).hexdigest()
    body = _snapshot_body(
        source_files,
        effective_config,
        selected_hpo_kwargs,
        final_model_kwargs,
        config_sha256,
    )
    return ExecutedConfigIdentity(
        source_files,
        effective_config,
        selected_hpo_kwargs,
        final_model_kwargs,
        config_sha256,
        hashlib.sha256(canonical_json_bytes(body)).hexdigest(),
    )


def build_registered_execution_snapshot(
    config_relative_path: str,
    effective_config: DictConfig,
    selected_hpo_kwargs: JsonObject,
    final_model_kwargs: JsonObject,
    repository_root: Path,
) -> ExecutedConfigIdentity:
    source_files = tuple(
        config_source_identity(repository_root, relative_path)
        for relative_path in (
            "configs/base.yaml",
            "configs/data/3w.yaml",
            config_relative_path,
        )
    )
    return create_effective_execution_snapshot(
        source_files,
        canonical_json_object(
            OmegaConf.to_container(effective_config, resolve=True),
            "effective_config",
        ),
        canonical_json_object(selected_hpo_kwargs, "selected_hpo_kwargs"),
        canonical_json_object(final_model_kwargs, "final_model_kwargs"),
    )


def registered_execution_identity(
    config_relative_path: str,
    repository_root: Path,
    *,
    selected_hpo_kwargs: JsonObject | None = None,
    final_model_kwargs: JsonObject | None = None,
) -> ExecutedConfigIdentity:
    merged = load_merged_config(
        repository_root / "configs/base.yaml",
        repository_root / "configs/data/3w.yaml",
        repository_root / config_relative_path,
    )
    return build_registered_execution_snapshot(
        config_relative_path,
        merged,
        selected_hpo_kwargs or {},
        final_model_kwargs or {},
        repository_root,
    )


def effective_execution_payload(
    snapshot: ExecutedConfigIdentity,
) -> JsonObject:
    payload = _snapshot_body(
        snapshot.source_files,
        snapshot.effective_config,
        snapshot.selected_hpo_kwargs,
        snapshot.final_model_kwargs,
        snapshot.effective_config_sha256,
    )
    payload["snapshot_sha256"] = snapshot.snapshot_sha256
    return payload


def parse_effective_execution(
    value: JsonValue | None,
) -> ExecutedConfigIdentity:
    # Operational lineage is additive and never enters the scientific digest.
    if is_json_object(value) and "segmentation" in value:
        from offshore_dl.training.hpo_result_schema import parse_segmentation

        # An authenticated finalization repair travels as a sibling of
        # segmentation. Both must be consumed here: dropping the repair rejects
        # the one authorized FAILED segment, and leaving it behind breaks the
        # exact-key snapshot whitelist below. A repair without segmentation is
        # malformed and still fails that whitelist.
        _ = parse_segmentation(
            value["segmentation"],
            finalization_repair=value.get("finalization_repair"),
        )
        value = {
            key: item
            for key, item in value.items()
            if key not in ("segmentation", "finalization_repair")
        }
    payload = _object(value, "effective_execution", _SNAPSHOT_FIELDS)
    raw_sources = payload.get("source_files")
    if not isinstance(raw_sources, list) or not raw_sources:
        fail_contract("config", "source_files", "nonempty array required")
    sources = tuple(
        ConfigSourceIdentity(
            _relative_path(
                _object(item, f"source_files[{index}]", _SOURCE_FIELDS).get(
                    "relative_path"
                ),
                f"source_files[{index}].relative_path",
            ),
            _digest(
                _object(item, f"source_files[{index}]", _SOURCE_FIELDS).get(
                    "sha256"
                ),
                f"source_files[{index}].sha256",
            ),
        )
        for index, item in enumerate(raw_sources)
    )
    paths = tuple(source.relative_path for source in sources)
    if len(paths) != len(set(paths)):
        fail_contract("config", "source_files", "duplicate relative path")
    effective_config = canonical_json_object(
        payload.get("effective_config"),
        "effective_config",
    )
    selected_kwargs = canonical_json_object(
        payload.get("selected_hpo_kwargs"),
        "selected_hpo_kwargs",
    )
    final_kwargs = canonical_json_object(
        payload.get("final_model_kwargs"),
        "final_model_kwargs",
    )
    expected = create_effective_execution_snapshot(
        sources,
        effective_config,
        selected_kwargs,
        final_kwargs,
    )
    if (
        _digest(
            payload.get("effective_config_sha256"),
            "effective_config_sha256",
        )
        != expected.effective_config_sha256
        or _digest(payload.get("snapshot_sha256"), "snapshot_sha256")
        != expected.snapshot_sha256
    ):
        fail_contract("config_digest", "effective_execution", "mismatch")
    return expected
