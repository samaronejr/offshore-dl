from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import final

from omegaconf import DictConfig, OmegaConf

from offshore_dl.evaluation.scalar_metric import (
    JsonObject, JsonValue, is_json_object, parse_json_value,
)
from offshore_dl.evaluation.three_w_effective_execution import (
    build_registered_execution_snapshot, config_source_identity,
    registered_execution_identity,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    ENSEMBLE_MANIFEST_SCHEMA_VERSION,
    ENSEMBLE_PROTOCOL_SCHEMA_VERSION,
    PREDICTION_ARTIFACT_SCHEMA_VERSION,
    REQUIRED_MEMBER_NAMES,
    ExecutedConfigIdentity,
    PredictionContractError,
    ProtocolMember,
    ThreeWEnsembleProtocol,
    fail_contract,
)
@final
class CampaignModelUnavailable(RuntimeError):
    __slots__ = ("member_name", "detail")

    def __init__(self, member_name: str, detail: str) -> None:
        self.member_name = member_name
        self.detail = detail
        super().__init__(f"{member_name} implementation unavailable: {detail}")


@dataclass(frozen=True, slots=True)
class CampaignMemberSpec:
    name: str
    model_identity: str
    source_identity: str
    config_relative_path: str
    producer_lane: str


def canonical_repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def campaign_member_specs() -> tuple[CampaignMemberSpec, ...]:
    return (
        CampaignMemberSpec(
            "random_forest",
            "sklearn.ensemble.RandomForestClassifier",
            "sklearn.ensemble._forest.RandomForestClassifier",
            "configs/models/random_forest.yaml",
            "random_forest_hpo",
        ),
        CampaignMemberSpec(
            "convtimenet",
            "offshore_dl.models.convtimenet.ConvTimeNetModel",
            "offshore_dl.models.convtimenet.ConvTimeNetModel",
            "configs/models/convtimenet.yaml",
            "ordinary_deep_hpo",
        ),
        CampaignMemberSpec(
            "fkmad",
            "offshore_dl.models.fkmad.FKMADModel",
            "offshore_dl.models.fkmad.FKMADModel",
            "configs/models/fkmad.yaml",
            "ordinary_deep_hpo",
        ),
        CampaignMemberSpec(
            "mambasl",
            "offshore_dl.models.mambasl.MambaSLModel",
            "offshore_dl.models.mambasl.MambaSLModel",
            "configs/models/mambasl.yaml",
            "ordinary_deep_hpo",
        ),
    )


def member_spec(name: str) -> CampaignMemberSpec:
    for spec in campaign_member_specs():
        if spec.name == name:
            return spec
    fail_contract("member", "member_name", name)


def load_registered_model_class(name: str) -> type[object]:
    spec = member_spec(name)
    try:
        from offshore_dl.run_experiment import MODEL_REGISTRY
    except (ImportError, ModuleNotFoundError, OSError, RuntimeError) as error:
        raise CampaignModelUnavailable(name, str(error)) from error
    candidate = MODEL_REGISTRY.get(name)
    if candidate is None or name not in REQUIRED_MEMBER_NAMES:
        raise CampaignModelUnavailable(name, spec.model_identity)
    if getattr(candidate, "runtime_available", True) is not True:
        raise CampaignModelUnavailable(name, "required optional runtime unavailable")
    observed = f"{candidate.__module__}.{candidate.__qualname__}"
    if observed != spec.source_identity:
        raise CampaignModelUnavailable(
            name,
            f"registry resolved {observed}, expected {spec.source_identity}",
        )
    return candidate


def dataset_config_sha256(repository_root: Path | None = None) -> str:
    root = (repository_root or canonical_repository_root()).resolve()
    return config_source_identity(root, "configs/data/3w.yaml").sha256


def build_effective_execution_snapshot(
    spec: CampaignMemberSpec,
    effective_config: DictConfig,
    selected_hpo_kwargs: JsonObject,
    final_model_kwargs: JsonObject,
    repository_root: Path | None = None,
) -> ExecutedConfigIdentity:
    root = (repository_root or canonical_repository_root()).resolve()
    return build_registered_execution_snapshot(
        spec.config_relative_path,
        effective_config,
        selected_hpo_kwargs,
        final_model_kwargs,
        root,
    )


def executed_config_identity(
    spec: CampaignMemberSpec,
    repository_root: Path | None = None,
    *,
    selected_hpo_kwargs: JsonObject | None = None,
    final_model_kwargs: JsonObject | None = None,
) -> ExecutedConfigIdentity:
    root = (repository_root or canonical_repository_root()).resolve()
    return registered_execution_identity(
        spec.config_relative_path,
        root,
        selected_hpo_kwargs=selected_hpo_kwargs,
        final_model_kwargs=final_model_kwargs,
    )


def _object(value: JsonValue, field: str) -> JsonObject:
    if not is_json_object(value):
        fail_contract("protocol", field, "expected object")
    return value


def _integer(value: JsonValue | None, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        fail_contract("protocol", field, "expected integer")
    return value


def _number(value: JsonValue | None, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail_contract("protocol", field, "expected number")
    return float(value)


def _text(value: JsonValue | None, field: str) -> str:
    if not isinstance(value, str) or not value:
        fail_contract("protocol", field, "expected non-empty string")
    return value


def _safe_relative(value: str, field: str) -> str:
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or path.as_posix() != value
    ):
        fail_contract("path", field, value)
    return value


def load_three_w_protocol(path: Path | None = None) -> ThreeWEnsembleProtocol:
    protocol_path = path or (
        canonical_repository_root() / "configs/ensembles/3w_stacking.yaml"
    )
    try:
        raw = OmegaConf.to_container(OmegaConf.load(protocol_path), resolve=True)
        value = parse_json_value(json.dumps(raw, allow_nan=False))
    except (OSError, TypeError, ValueError) as error:
        raise PredictionContractError("protocol_read", str(protocol_path), str(error)) from error
    payload = _object(value, "protocol")
    holdout = _object(payload.get("holdout"), "holdout")
    oof = _object(payload.get("oof"), "oof")
    raw_members = payload.get("members")
    if not isinstance(raw_members, list):
        fail_contract("protocol", "members", "expected array")
    members: list[ProtocolMember] = []
    for index, raw_member in enumerate(raw_members):
        member = _object(raw_member, f"members[{index}]")
        members.append(
            ProtocolMember(
                _text(member.get("name"), f"members[{index}].name"),
                _safe_relative(
                    _text(member.get("artifact_path"), f"members[{index}].artifact_path"),
                    f"members[{index}].artifact_path",
                ),
            )
        )
    labels = payload.get("class_labels")
    if not isinstance(labels, list):
        fail_contract("protocol", "class_labels", "expected array")
    class_labels = tuple(_integer(label, "class_labels") for label in labels)
    execution_kind = _text(payload.get("execution_kind"), "execution_kind")
    if execution_kind != "actual":
        fail_contract("protocol", "execution_kind", execution_kind)
    protocol = ThreeWEnsembleProtocol(
        _integer(payload.get("protocol_schema_version"), "protocol_schema_version"),
        _integer(payload.get("manifest_schema_version"), "manifest_schema_version"),
        _integer(
            payload.get("prediction_artifact_schema_version"),
            "prediction_artifact_schema_version",
        ),
        "actual",
        payload.get("claim_grade") is True,
        _integer(payload.get("seed"), "seed"),
        _number(holdout.get("fraction"), "holdout.fraction"),
        _text(holdout.get("mode"), "holdout.mode"),
        _integer(oof.get("folds"), "oof.folds"),
        _text(oof.get("mode"), "oof.mode"),
        class_labels,
        _text(payload.get("final_fit_policy"), "final_fit_policy"),
        _text(payload.get("selection_metric"), "selection_metric"),
        _safe_relative(_text(payload.get("receipt_path"), "receipt_path"), "receipt_path"),
        _safe_relative(_text(payload.get("witness_path"), "witness_path"), "witness_path"),
        tuple(members),
    )
    expected = (
        ENSEMBLE_PROTOCOL_SCHEMA_VERSION,
        ENSEMBLE_MANIFEST_SCHEMA_VERSION,
        PREDICTION_ARTIFACT_SCHEMA_VERSION,
        True,
        42,
        0.2,
        "stratified_group",
        5,
        "stratified_group",
        CLASS_LABELS,
        "full_pool_fixed_budget",
        "f1_macro",
        "summary.json",
        "prediction_artifacts/three_w_benchmark_witness.v1.json",
        REQUIRED_MEMBER_NAMES,
        tuple(
            f"prediction_artifacts/{name}.prediction.v4.json"
            for name in REQUIRED_MEMBER_NAMES
        ),
    )
    observed = (
        protocol.protocol_schema_version,
        protocol.manifest_schema_version,
        protocol.prediction_artifact_schema_version,
        protocol.claim_grade,
        protocol.seed,
        protocol.holdout_fraction,
        protocol.holdout_mode,
        protocol.oof_folds,
        protocol.oof_mode,
        protocol.class_labels,
        protocol.final_fit_policy,
        protocol.selection_metric,
        protocol.receipt_path,
        protocol.witness_path,
        tuple(member.name for member in protocol.members),
        tuple(member.artifact_path for member in protocol.members),
    )
    if observed != expected:
        fail_contract("protocol", "fixed_fields", repr(observed))
    return protocol
