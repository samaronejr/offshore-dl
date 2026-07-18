from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, Literal, NamedTuple, Never, TypeAlias, assert_never, final

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from offshore_dl.evaluation.aggregation import JsonValue
from offshore_dl.training.hpo_result_schema import ArtifactKind
from offshore_dl.utils.serialization import make_serializable

PREDICTION_ARTIFACT_SCHEMA_VERSION: Final = 1
ENSEMBLE_MANIFEST_SCHEMA_VERSION: Final = 1
REQUIRED_MEMBER_NAMES: Final = ("random_forest", "convtimenet", "fkmad", "mambasl")
JsonObject: TypeAlias = dict[str, JsonValue]
Partition: TypeAlias = Literal["oof", "test"]


@final
class PredictionContractError(Exception):
    __slots__ = ("code", "field", "detail")

    def __init__(self, code: str, field: str, detail: str) -> None:
        super().__init__(f"{code}: {field}: {detail}")
        self.code, self.field, self.detail = code, field, detail


ContractFailure = NamedTuple("ContractFailure", [("code", str), ("field", str), ("detail", str)])


def _fail(code: str, field: str, detail: str) -> Never:
    raise PredictionContractError(code, field, detail)


def _require(condition: bool, failure: ContractFailure) -> None:
    if not condition:
        _fail(failure.code, failure.field, failure.detail)


@dataclass(frozen=True, slots=True)
class DatasetSplitContract:
    dataset_name: str
    dataset_version: str
    sample_identity: str
    split_name: str
    split_strategy: str
    split_seed: int

    def dataset_payload(self) -> JsonObject:
        return {"dataset_name": self.dataset_name, "dataset_version": self.dataset_version, "sample_identity": self.sample_identity}

    def split_payload(self) -> JsonObject:
        return {"split_name": self.split_name, "split_strategy": self.split_strategy, "split_seed": self.split_seed}


PredictionRows = NamedTuple("PredictionRows", [("indices", tuple[int, ...]), ("targets", tuple[int, ...]), ("probabilities", tuple[tuple[float, ...], ...])])
PredictionArtifactInput = NamedTuple("PredictionArtifactInput", [("dataset_split_contract", DatasetSplitContract), ("class_labels", tuple[int, ...]), ("label_to_probability_column", tuple[tuple[int, int], ...]), ("train_pool_indices", tuple[int, ...]), ("oof", PredictionRows), ("test", PredictionRows)])


@dataclass(frozen=True, slots=True)
class PredictionArtifact:
    dataset_split_contract: DatasetSplitContract
    class_labels: tuple[int, ...]
    label_to_probability_column: tuple[tuple[int, int], ...]
    train_pool_indices: tuple[int, ...]
    oof: PredictionRows
    test: PredictionRows

    @property
    def dataset_fingerprint(self) -> str:
        return compute_dataset_fingerprint(self.dataset_split_contract)

    @property
    def split_fingerprint(self) -> str:
        return compute_split_fingerprint(self.dataset_split_contract)

    def to_payload(self) -> JsonObject:
        contract = self.dataset_split_contract
        return {
            "artifact_kind": ArtifactKind.PREDICTION_MODEL_RESULT.value, "prediction_artifact_schema_version": PREDICTION_ARTIFACT_SCHEMA_VERSION,
            "dataset_contract": contract.dataset_payload(), "split_contract": contract.split_payload(),
            "dataset_fingerprint": self.dataset_fingerprint, "split_fingerprint": self.split_fingerprint,
            "class_labels": list(self.class_labels), "label_to_probability_column": _columns_payload(self.label_to_probability_column),
            "train_pool_indices": list(self.train_pool_indices), "oof": _block_payload(self, "oof"), "test": _block_payload(self, "test"),
        }


ManifestMember = NamedTuple("ManifestMember", [("name", str), ("artifact_path", PurePosixPath), ("resolved_path", Path), ("expected_artifact_kind", ArtifactKind), ("expected_schema_version", int)])
EnsembleManifest = NamedTuple("EnsembleManifest", [("result_root", Path), ("dataset_split_contract", DatasetSplitContract), ("class_labels", tuple[int, ...]), ("label_to_probability_column", tuple[tuple[int, int], ...]), ("members", tuple[ManifestMember, ...])])


def _canonical(payload: JsonObject) -> str:
    return json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _digest(payload: JsonObject) -> str:
    return hashlib.sha256(_canonical(payload).encode()).hexdigest()


def compute_dataset_fingerprint(contract: DatasetSplitContract) -> str:
    return _digest(contract.dataset_payload())


def compute_split_fingerprint(contract: DatasetSplitContract) -> str:
    return _digest({"dataset_fingerprint": compute_dataset_fingerprint(contract), **contract.split_payload()})


def _columns_payload(columns: tuple[tuple[int, int], ...]) -> list[JsonValue]:
    return [{"label": label, "column": column} for label, column in columns]


def _partition_rows(artifact: PredictionArtifact, partition: Partition) -> PredictionRows:
    match partition:
        case "oof":
            return artifact.oof
        case "test":
            return artifact.test
        case unreachable:
            assert_never(unreachable)


def compute_alignment_fingerprint(artifact: PredictionArtifact, partition: Partition) -> str:
    rows, contract = _partition_rows(artifact, partition), artifact.dataset_split_contract
    return _digest({
        "partition": partition, "indices": list(rows.indices), "targets": list(rows.targets),
        "class_labels": list(artifact.class_labels), "label_to_probability_column": _columns_payload(artifact.label_to_probability_column),
        "dataset_contract": contract.dataset_payload(), "split_contract": contract.split_payload(),
        "dataset_fingerprint": artifact.dataset_fingerprint, "split_fingerprint": artifact.split_fingerprint,
    })


def _block_payload(artifact: PredictionArtifact, partition: Partition) -> JsonObject:
    rows = _partition_rows(artifact, partition)
    planned = len(artifact.train_pool_indices) if partition == "oof" else len(rows.indices)
    observed = len(rows.indices)
    return {
        "indices": list(rows.indices), "targets": list(rows.targets), "probabilities": [list(row) for row in rows.probabilities],
        "planned_count": planned, "observed_count": observed, "duplicate_count": observed - len(set(rows.indices)),
        "coverage": observed / planned, "alignment_fingerprint": compute_alignment_fingerprint(artifact, partition),
    }


def _valid_contract(contract: DatasetSplitContract) -> DatasetSplitContract:
    texts = (contract.dataset_name, contract.dataset_version, contract.sample_identity, contract.split_name, contract.split_strategy)
    _require(not any(not value or value.strip() != value for value in texts), ContractFailure("invalid_text", "dataset_split_contract", "expected non-empty canonical text"))
    _require(type(contract.split_seed) is int and contract.split_seed >= 0, ContractFailure("invalid_integer", "split_seed", "expected non-negative integer"))
    return contract


def _valid_indices(values: tuple[int, ...], field: str) -> tuple[int, ...]:
    _require(bool(values) and all(type(value) is int for value in values), ContractFailure("invalid_integer", field, "expected explicit non-boolean integer identities"))
    _require(len(set(values)) == len(values), ContractFailure("duplicate_identity", field, "duplicate sample identity"))
    _require(tuple(sorted(values)) == values, ContractFailure("noncanonical_order", field, "identities must be ascending"))
    return values


def _valid_classes(labels: tuple[int, ...], columns: tuple[tuple[int, int], ...]) -> None:
    column_numbers = tuple(column for _, column in columns)
    valid_labels = labels and all(type(label) is int for label in labels) and tuple(sorted(set(labels))) == labels
    valid_columns = all(type(column) is int for column in column_numbers) and tuple(label for label, _ in columns) == labels and tuple(sorted(column_numbers)) == tuple(range(len(labels)))
    _require(bool(valid_labels and valid_columns), ContractFailure("class_mapping", "label_to_probability_column", "expected ascending labels with one explicit integer column each"))


def _valid_rows(rows: PredictionRows, field: str, labels: tuple[int, ...]) -> PredictionRows:
    indices = _valid_indices(rows.indices, f"{field}.indices")
    _require(len(rows.targets) == len(indices) == len(rows.probabilities), ContractFailure("row_count", field, "indices, targets, and probabilities must align"))
    _require(not any(type(target) is not int or target not in labels for target in rows.targets), ContractFailure("invalid_target", f"{field}.targets", "target must be a declared integer class"))
    _require(not any(len(row) != len(labels) or any(type(value) not in (int, float) or not math.isfinite(float(value)) for value in row) for row in rows.probabilities), ContractFailure("malformed_probability", f"{field}.probabilities", "expected declared finite numeric columns"))
    return rows


def build_prediction_artifact(spec: PredictionArtifactInput) -> PredictionArtifact:
    contract = _valid_contract(spec.dataset_split_contract)
    _valid_classes(spec.class_labels, spec.label_to_probability_column)
    train_pool = _valid_indices(spec.train_pool_indices, "train_pool_indices")
    oof, test = _valid_rows(spec.oof, "oof", spec.class_labels), _valid_rows(spec.test, "test", spec.class_labels)
    _require(oof.indices == train_pool, ContractFailure("oof_coverage", "oof.indices", "must exactly cover train_pool_indices"))
    _require(not set(oof.indices) & set(test.indices), ContractFailure("split_overlap", "test.indices", "OOF and test identities must be disjoint"))
    return PredictionArtifact(contract, spec.class_labels, spec.label_to_probability_column, train_pool, oof, test)


_ARTIFACT_FIELDS: Final = frozenset(("artifact_kind", "prediction_artifact_schema_version", "dataset_contract", "split_contract", "dataset_fingerprint", "split_fingerprint", "class_labels", "label_to_probability_column", "train_pool_indices", "oof", "test"))
_BLOCK_FIELDS: Final = frozenset(("indices", "targets", "probabilities", "planned_count", "observed_count", "duplicate_count", "coverage", "alignment_fingerprint"))
_MANIFEST_FIELDS: Final = frozenset(("manifest_schema_version", "prediction_artifact_schema_version", "dataset_contract", "split_contract", "dataset_fingerprint", "split_fingerprint", "class_labels", "label_to_probability_column", "members"))
_MEMBER_FIELDS: Final = frozenset(("name", "artifact_path", "expected_artifact_kind", "expected_schema_version"))


def _object(value: JsonValue, field: str, fields: frozenset[str]) -> JsonObject:
    if not isinstance(value, dict):
        _fail("invalid_type", field, "expected object")
    missing, additional = fields - value.keys(), value.keys() - fields
    _require(not missing and not additional, ContractFailure("fields", field, f"missing={sorted(missing)} additional={sorted(additional)}"))
    return value


def _array(value: JsonValue, field: str) -> list[JsonValue]:
    if not isinstance(value, list):
        _fail("invalid_type", field, "expected array")
    return value


def _integer(value: JsonValue, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("invalid_integer", field, "expected integer, not boolean")
    return value


def _number(value: JsonValue, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail("invalid_number", field, "expected finite numeric value")
    number = float(value)
    if not math.isfinite(number):
        _fail("invalid_number", field, "expected finite numeric value")
    return number


def _text(value: JsonValue, field: str) -> str:
    if not isinstance(value, str):
        _fail("invalid_type", field, "expected string")
    return value


def _parse_contract(dataset: JsonValue, split: JsonValue) -> DatasetSplitContract:
    dataset_value = _object(dataset, "dataset_contract", frozenset(("dataset_name", "dataset_version", "sample_identity")))
    split_value = _object(split, "split_contract", frozenset(("split_name", "split_strategy", "split_seed")))
    return _valid_contract(DatasetSplitContract(
        _text(dataset_value["dataset_name"], "dataset_name"), _text(dataset_value["dataset_version"], "dataset_version"),
        _text(dataset_value["sample_identity"], "sample_identity"), _text(split_value["split_name"], "split_name"),
        _text(split_value["split_strategy"], "split_strategy"), _integer(split_value["split_seed"], "split_seed"),
    ))


def _parse_columns(value: JsonValue) -> tuple[tuple[int, int], ...]:
    entries = (_object(item, "label_to_probability_column", frozenset(("label", "column"))) for item in _array(value, "label_to_probability_column"))
    return tuple((_integer(entry["label"], "label"), _integer(entry["column"], "column")) for entry in entries)


def _parse_block(value: JsonValue, field: Partition) -> PredictionRows:
    block = _object(value, field, _BLOCK_FIELDS)
    for key in ("planned_count", "observed_count", "duplicate_count"):
        _integer(block[key], f"{field}.{key}")
    _number(block["coverage"], f"{field}.coverage")
    _text(block["alignment_fingerprint"], f"{field}.alignment_fingerprint")
    indices = tuple(_integer(item, f"{field}.indices") for item in _array(block["indices"], f"{field}.indices"))
    targets = tuple(_integer(item, f"{field}.targets") for item in _array(block["targets"], f"{field}.targets"))
    probabilities = tuple(tuple(_number(item, f"{field}.probabilities") for item in _array(row, f"{field}.probabilities")) for row in _array(block["probabilities"], f"{field}.probabilities"))
    return PredictionRows(indices, targets, probabilities)


def _parse_artifact(value: JsonValue) -> PredictionArtifact:
    payload = _object(value, "artifact", _ARTIFACT_FIELDS)
    _require(_text(payload["artifact_kind"], "artifact_kind") == ArtifactKind.PREDICTION_MODEL_RESULT.value, ContractFailure("wrong_artifact_kind", "artifact_kind", "expected prediction_model_result"))
    _require(_integer(payload["prediction_artifact_schema_version"], "schema_version") == PREDICTION_ARTIFACT_SCHEMA_VERSION, ContractFailure("unsupported_schema_version", "schema_version", "expected 1"))
    contract = _parse_contract(payload["dataset_contract"], payload["split_contract"])
    labels = tuple(_integer(item, "class_labels") for item in _array(payload["class_labels"], "class_labels"))
    spec = PredictionArtifactInput(contract, labels, _parse_columns(payload["label_to_probability_column"]), tuple(_integer(item, "train_pool_indices") for item in _array(payload["train_pool_indices"], "train_pool_indices")), _parse_block(payload["oof"], "oof"), _parse_block(payload["test"], "test"))
    artifact = build_prediction_artifact(spec)
    _require(_canonical(payload) == _canonical(artifact.to_payload()), ContractFailure("stale_or_noncanonical", "artifact", "recomputed payload differs"))
    return artifact


def write_prediction_artifact(path: Path, artifact: PredictionArtifact) -> None:
    payload = make_serializable(artifact.to_payload())
    if not isinstance(payload, dict):
        _fail("serialization", "artifact", "expected JSON object")
    encoded = json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{encoded}\n", encoding="utf-8")


def load_prediction_artifact(path: Path) -> PredictionArtifact:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PredictionContractError("artifact_read", str(path), str(error)) from error
    return _parse_artifact(value)


def _member(value: JsonValue, root: Path) -> ManifestMember:
    entry = _object(value, "member", _MEMBER_FIELDS)
    name, raw_path = _text(entry["name"], "member.name"), _text(entry["artifact_path"], "member.artifact_path")
    relative = PurePosixPath(raw_path)
    safe = raw_path and "\\" not in raw_path and not relative.is_absolute() and ".." not in relative.parts and relative.as_posix() == raw_path
    _require(bool(safe), ContractFailure("unsafe_artifact_path", "member.artifact_path", raw_path))
    _require(_text(entry["expected_artifact_kind"], "member.expected_artifact_kind") == ArtifactKind.PREDICTION_MODEL_RESULT.value, ContractFailure("wrong_artifact_kind", "member.expected_artifact_kind", name))
    version = _integer(entry["expected_schema_version"], "member.expected_schema_version")
    _require(version == PREDICTION_ARTIFACT_SCHEMA_VERSION, ContractFailure("unsupported_schema_version", "member.expected_schema_version", str(version)))
    resolved = (root / Path(*relative.parts)).resolve()
    _require(resolved.is_relative_to(root), ContractFailure("unsafe_artifact_path", "member.artifact_path", raw_path))
    return ManifestMember(name, relative, resolved, ArtifactKind.PREDICTION_MODEL_RESULT, version)


def load_ensemble_manifest(path: Path, *, result_root: Path) -> EnsembleManifest:
    _require(result_root.is_absolute(), ContractFailure("result_root", "result_root", "explicit result root must be absolute"))
    root = result_root.resolve()
    try:
        raw = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
        value = json.loads(json.dumps(raw, allow_nan=False))
    except (OSError, OmegaConfBaseException, TypeError, ValueError) as error:
        raise PredictionContractError("manifest_read", str(path), str(error)) from error
    payload = _object(value, "manifest", _MANIFEST_FIELDS)
    _require(_integer(payload["manifest_schema_version"], "manifest_schema_version") == ENSEMBLE_MANIFEST_SCHEMA_VERSION, ContractFailure("unsupported_schema_version", "manifest_schema_version", "expected 1"))
    _require(_integer(payload["prediction_artifact_schema_version"], "prediction_schema_version") == PREDICTION_ARTIFACT_SCHEMA_VERSION, ContractFailure("unsupported_schema_version", "prediction_schema_version", "expected 1"))
    contract = _parse_contract(payload["dataset_contract"], payload["split_contract"])
    labels = tuple(_integer(item, "class_labels") for item in _array(payload["class_labels"], "class_labels"))
    columns = _parse_columns(payload["label_to_probability_column"])
    _valid_classes(labels, columns)
    members = tuple(_member(item, root) for item in _array(payload["members"], "members"))
    _require(tuple(member.name for member in members) == REQUIRED_MEMBER_NAMES, ContractFailure("member_order", "members", "exact four-member order is required"))
    _require(tuple(member.artifact_path.as_posix() for member in members) == tuple(f"3w/predictions/{name}.json" for name in REQUIRED_MEMBER_NAMES), ContractFailure("member_paths", "members", "exact relative member paths are required"))
    _require(_text(payload["dataset_fingerprint"], "dataset_fingerprint") == compute_dataset_fingerprint(contract), ContractFailure("dataset_fingerprint", "dataset_fingerprint", "recomputation mismatch"))
    _require(_text(payload["split_fingerprint"], "split_fingerprint") == compute_split_fingerprint(contract), ContractFailure("split_fingerprint", "split_fingerprint", "recomputation mismatch"))
    return EnsembleManifest(root, contract, labels, columns, members)


def validate_manifest_members(manifest: EnsembleManifest) -> tuple[tuple[str, PredictionArtifact], ...]:
    for member in manifest.members:
        _require(member.resolved_path.is_file(), ContractFailure("missing_member", member.name, str(member.resolved_path)))
    loaded = tuple((member.name, load_prediction_artifact(member.resolved_path)) for member in manifest.members)
    reference = loaded[0][1]
    expected = (manifest.dataset_split_contract, manifest.class_labels, manifest.label_to_probability_column)
    reference_alignment = (reference.oof.indices, reference.oof.targets, compute_alignment_fingerprint(reference, "oof"), reference.test.indices, reference.test.targets, compute_alignment_fingerprint(reference, "test"))
    for name, artifact in loaded:
        _require((artifact.dataset_split_contract, artifact.class_labels, artifact.label_to_probability_column) == expected, ContractFailure("manifest_contract_mismatch", name, "dataset, split, or class contract differs"))
        alignment = (artifact.oof.indices, artifact.oof.targets, compute_alignment_fingerprint(artifact, "oof"), artifact.test.indices, artifact.test.targets, compute_alignment_fingerprint(artifact, "test"))
        _require(alignment == reference_alignment, ContractFailure("member_alignment_mismatch", name, "identity, target, or alignment differs"))
    return loaded
