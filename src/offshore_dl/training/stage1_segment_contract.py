"""Strict fresh segmented diagnostics; trusted caller input is not a launch grant."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Final

from offshore_dl.campaigns.pin_conventions import PinConventionError, canonical_digest
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue
from offshore_dl.training.stage1_contract_primitives import (
    Stage1ClaimError,
    stage1_contract_payload_sha256,
)


class SegmentModel(str, Enum):
    DEEPONET = "deeponet"
    PATCHTST = "patchtst"
    FKMAD = "fkmad"


class ScientificPin(str, Enum):
    CONFIG = "config_sha256"
    SEARCH = "search_space_sha256"
    MODEL = "model_sha256"
    TRAINING = "training_sha256"
    NUMERIC = "numeric_sha256"
    FINAL_EVALUATION = "final_evaluation_sha256"
    SIF = "sif_sha256"
    ENVIRONMENT = "environment_sha256"
    DATA = "data_sha256"
    SPLIT = "split_sha256"
    PREPROCESSING = "preprocessing_sha256"
    RNG = "rng_sha256"


_IDENTITY_NAMES: Final = (
    "logical_campaign_id", "study_name", "model", "source_commit", "source_tree",
)
_WRITER_NAMES: Final = ("segment_id", "scheduler_job_id")
_BUDGET_NAMES: Final = (
    "limit_seconds", "spent_seconds", "reserved_seconds", "segment_count", "max_segments",
)
_OPERATION_NAMES: Final = (
    "segment_walltime_seconds", "flush_reserve_seconds", "checkpoint_boundary",
)


def _protocol() -> JsonObject:
    return {
        "global_target": 30, "trial_folds": 5, "final_folds": 5,
        "seed": 42, "final_evaluation": True,
    }


def _shape(value: JsonValue, names: tuple[str, ...], label: str) -> JsonObject:
    if not isinstance(value, dict) or set(value) != set(names):
        raise Stage1ClaimError("segment_schema", f"{label}: missing, extra, or invalid fields")
    return value


def _encoded(value: JsonValue) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (RecursionError, TypeError, ValueError) as error:
        raise Stage1ClaimError("segment_schema", "invalid JSON value") from error


def _exact(value: JsonValue, expected: JsonValue, code: str) -> None:
    if _encoded(value) != _encoded(expected):
        raise Stage1ClaimError(code, "contract value differs")


def _text(value: JsonValue, label: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise Stage1ClaimError("segment_schema", f"{label}: expected nonempty trimmed string")
    try:
        _ = value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise Stage1ClaimError("segment_schema", f"{label}: expected UTF-8 string") from error
    return value


def _integer(value: JsonValue, label: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise Stage1ClaimError("segment_schema", f"{label}: expected integer >= {minimum}")
    return value


def _pin(value: JsonValue, label: str) -> str:
    try:
        return canonical_digest(value, field=label)
    except PinConventionError as error:
        raise Stage1ClaimError("segment_identity", str(error)) from error


def _git(value: JsonValue, label: str) -> str:
    text = _text(value, label)
    if re.fullmatch(r"[0-9a-f]{40}", text) is None:
        raise Stage1ClaimError("segment_identity", f"{label}: expected lowercase Git SHA-1")
    return text


@dataclass(frozen=True, slots=True)
class SegmentIdentity:
    logical_campaign_id: str
    study_name: str
    model: SegmentModel
    source_commit: str
    source_tree: str
    pins: tuple[tuple[ScientificPin, str], ...]

    def payload(self) -> JsonObject:
        return {
            **_protocol(), "logical_campaign_id": self.logical_campaign_id,
            "study_name": self.study_name, "model": self.model.value,
            "source_commit": self.source_commit, "source_tree": self.source_tree,
            **{pin.value: digest for pin, digest in self.pins},
        }


def _identity(value: JsonValue) -> SegmentIdentity:
    protocol = _protocol()
    raw = _shape(value, _IDENTITY_NAMES + tuple(protocol) + tuple(p.value for p in ScientificPin), "identity")
    _exact({name: raw[name] for name in protocol}, protocol, "segment_protocol")
    try:
        model = SegmentModel(_text(raw["model"], "model"))
    except ValueError as error:
        raise Stage1ClaimError("segment_model", "unsupported Stage-1 model") from error
    return SegmentIdentity(
        _text(raw["logical_campaign_id"], "logical_campaign_id"),
        _text(raw["study_name"], "study_name"), model,
        _git(raw["source_commit"], "source_commit"), _git(raw["source_tree"], "source_tree"),
        tuple((pin, _pin(raw[pin.value], pin.value)) for pin in ScientificPin),
    )


@dataclass(frozen=True, slots=True)
class SegmentWriter:
    segment_id: str
    scheduler_job_id: str

    def payload(self) -> JsonObject:
        return {
            "segment_id": self.segment_id,
            "scheduler_job_id": self.scheduler_job_id,
        }


def _writer(value: JsonValue) -> SegmentWriter:
    raw = _shape(value, _WRITER_NAMES, "writer")
    return SegmentWriter(
        _text(raw["segment_id"], "segment_id"),
        _text(raw["scheduler_job_id"], "scheduler_job_id"),
    )


@dataclass(frozen=True, slots=True)
class FreshPhysicalBudget:
    limit_seconds: int
    reserved_seconds: int
    max_segments: int

    def payload(self) -> JsonObject:
        return {
            "limit_seconds": self.limit_seconds, "spent_seconds": 0,
            "reserved_seconds": self.reserved_seconds, "segment_count": 1,
            "max_segments": self.max_segments,
        }


def _budget(value: JsonValue) -> FreshPhysicalBudget:
    raw = _shape(value, _BUDGET_NAMES, "physical_budget")
    _exact(raw["spent_seconds"], 0, "segment_fresh_required")
    _exact(raw["segment_count"], 1, "segment_fresh_required")
    budget = FreshPhysicalBudget(
        _integer(raw["limit_seconds"], "limit_seconds", 1),
        _integer(raw["reserved_seconds"], "reserved_seconds", 1),
        _integer(raw["max_segments"], "max_segments", 1),
    )
    if budget.reserved_seconds > budget.limit_seconds:
        raise Stage1ClaimError("segment_budget", "reservation exceeds physical limit")
    return budget


_CHECKPOINT_NAMES: Final = (
    "sequence", "phase", "cursor", "terminal_trial_numbers", "active_trial", "components",
)
_COMPONENT_NAMES: Final = ("name", "sha256", "size")


def _fresh_checkpoint() -> JsonObject:
    return {
        "sequence": 0,
        "phase": "READY_TO_SUGGEST",
        "cursor": None,
        "terminal_trial_numbers": [],
        "active_trial": None,
        "components": [],
    }


def _checkpoint(value: JsonValue) -> JsonObject:
    raw = _shape(value, _CHECKPOINT_NAMES, "checkpoint")
    _ = _integer(raw["sequence"], "sequence")
    _ = _text(raw["phase"], "phase")
    if raw["cursor"] is not None:
        if not isinstance(raw["cursor"], dict):
            raise Stage1ClaimError("segment_schema", "cursor: expected JSON object or null")
        _ = _encoded(raw["cursor"])
    terminal_trial_numbers = raw["terminal_trial_numbers"]
    if not isinstance(terminal_trial_numbers, list):
        raise Stage1ClaimError("segment_schema", "terminal_trial_numbers: expected list")
    for number in terminal_trial_numbers:
        _ = _integer(number, "terminal_trial_numbers")
    if raw["active_trial"] is not None:
        _ = _integer(raw["active_trial"], "active_trial")
    components = raw["components"]
    if not isinstance(components, list):
        raise Stage1ClaimError("segment_schema", "components: expected list")
    for component in components:
        component_raw = _shape(component, _COMPONENT_NAMES, "checkpoint component")
        _ = _text(component_raw["name"], "checkpoint component name")
        _ = _text(component_raw["sha256"], "checkpoint component sha256")
        _ = _integer(component_raw["size"], "checkpoint component size")
    return raw


def _checkpoint_boundary(value: JsonValue) -> str:
    if value not in ("fold", "trial"):
        raise Stage1ClaimError("segment_boundary", "checkpoint boundary must be fold or trial")
    return value


@dataclass(frozen=True, slots=True)
class FreshStage1SegmentContract:
    identity: SegmentIdentity
    identity_sha256: str
    writer: SegmentWriter
    physical_budget: FreshPhysicalBudget
    walltime_seconds: int
    flush_reserve_seconds: int
    checkpoint_boundary: str = "fold"
    terminal_global_count: int = field(default=0, init=False)
    active_count: int = field(default=0, init=False)
    remaining: int = field(default=30, init=False)
    initialized: bool = field(default=False, init=False)
    cluster_execution_granted: bool = field(default=False, init=False)

    def payload(self) -> JsonObject:
        return {
            "schema": "offshore_dl.stage1_segment_contract", "schema_version": 1,
            "execution_kind": "segmented", "identity": self.identity.payload(),
            "checkpoint": _fresh_checkpoint(), "physical_budget": self.physical_budget.payload(),
            "segment": {
                **self.writer.payload(), "disposition": "RUNNING",
                "checkpoint_boundary": self.checkpoint_boundary,
                "walltime_seconds": self.walltime_seconds, "flush_reserve_seconds": self.flush_reserve_seconds,
                "pause_reason": None, "failure": None,
            },
        }


def parse_stage1_segment_contract(
    payload: JsonObject, *, authority: JsonObject | None,
) -> FreshStage1SegmentContract:
    """Validate a fresh diagnostic record against separately trusted caller pins.

    The caller supplies authority out of band. This function authenticates no
    storage, scheduler, or lease and does not authorize cluster execution.
    Existing checkpoints and study adoption remain outside this fresh slice.
    """
    if authority is None:
        raise Stage1ClaimError("segment_authority_required", "independent segment authority is required")
    trusted = _shape(authority, (
        "schema", "schema_version", "identity", "study_origin", "validated_checkpoint",
        "validated_active_trial", "writer", "physical_budget", *_OPERATION_NAMES,
    ), "authority")
    _exact(trusted["schema"], "offshore_dl.stage1_segment_authority", "segment_schema")
    _exact(trusted["schema_version"], 1, "segment_schema")
    _exact(trusted["study_origin"], "new", "segment_fresh_required")
    _exact(trusted["validated_checkpoint"], None, "segment_fresh_required")
    _exact(trusted["validated_active_trial"], None, "segment_fresh_required")
    raw = _shape(payload, (
        "schema", "schema_version", "execution_kind", "identity", "checkpoint", "segment", "physical_budget",
    ), "payload")
    _exact(raw["schema"], "offshore_dl.stage1_segment_contract", "segment_schema")
    _exact(raw["schema_version"], 1, "segment_schema")
    _exact(raw["execution_kind"], "segmented", "segment_schema")
    identity = _identity(raw["identity"])
    if identity != _identity(trusted["identity"]):
        raise Stage1ClaimError("segment_identity", "independent identity pins differ")
    checkpoint = _checkpoint(raw["checkpoint"])
    _exact(checkpoint, _fresh_checkpoint(), "segment_fresh_required")
    segment = _shape(raw["segment"], _WRITER_NAMES + (
        "disposition", "checkpoint_boundary", "walltime_seconds", "flush_reserve_seconds", "pause_reason", "failure",
    ), "segment")
    writer = _writer({name: segment[name] for name in _WRITER_NAMES})
    if writer != _writer(trusted["writer"]):
        raise Stage1ClaimError("segment_fencing", "independent writer claim differs")
    _exact(segment["disposition"], "RUNNING", "segment_fresh_required")
    _exact(segment["pause_reason"], None, "segment_fresh_required")
    _exact(segment["failure"], None, "segment_fresh_required")
    checkpoint_boundary = _checkpoint_boundary(segment["checkpoint_boundary"])
    walltime = _integer(segment["walltime_seconds"], "walltime_seconds", 1)
    reserve = _integer(segment["flush_reserve_seconds"], "flush_reserve_seconds", 900)
    if walltime <= reserve:
        raise Stage1ClaimError("segment_budget", "walltime must exceed flush reserve")
    _exact({name: trusted[name] for name in _OPERATION_NAMES}, {
        "segment_walltime_seconds": walltime,
        "flush_reserve_seconds": reserve,
        "checkpoint_boundary": checkpoint_boundary,
    }, "segment_authority_mismatch")
    budget = _budget(raw["physical_budget"])
    if budget != _budget(trusted["physical_budget"]) or budget.reserved_seconds != walltime:
        raise Stage1ClaimError("segment_budget", "independent reservation or walltime differs")
    return FreshStage1SegmentContract(
        identity,
        stage1_contract_payload_sha256(identity.payload()),
        writer,
        budget,
        walltime,
        reserve,
        checkpoint_boundary,
    )
