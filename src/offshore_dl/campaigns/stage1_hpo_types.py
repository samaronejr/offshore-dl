"""Typed records for immutable Stage-1 HPO federation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Never, final

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object
from offshore_dl.training.hpo_result_schema import ClaimGradeHpoResult

STAGE1_MODELS: Final = (
    "lstm",
    "patchtst",
    "deeponet",
    "fkmad",
    "mambasl",
    "convtimenet",
    "random_forest",
)
ENSEMBLE_MODELS: Final = ("random_forest", "convtimenet", "fkmad", "mambasl")
IDENTITY_FIELDS: Final = frozenset(
    {"config", "preprocessing", "search_space", "split", "dataset", "environment"}
)
RECEIPT_FIELDS: Final = ("authority", "validator", "start", "finish")


@final
class Stage1AuthorityError(Exception):
    __slots__ = ("code", "detail", "field")

    def __init__(self, code: str, field: str, detail: str) -> None:
        self.code = code
        self.field = field
        self.detail = detail
        super().__init__(f"{code}: {field}: {detail}")


def fail(code: str, field: str, detail: str) -> Never:
    raise Stage1AuthorityError(code, field, detail)


def parse_object(value: JsonValue | None, field: str) -> JsonObject:
    if not is_json_object(value):
        fail("invalid_type", field, "expected object")
    return value


@dataclass(frozen=True, slots=True)
class ImmutableFileRef:
    path: Path
    sha256: str


@dataclass(frozen=True, slots=True)
class PredictionRefs:
    sidecar: ImmutableFileRef
    witness: ImmutableFileRef


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    commit: str
    tree: str


@dataclass(frozen=True, slots=True)
class ProtocolEvidence:
    trials: int
    trial_folds: int
    final_folds: int
    seed: int
    final_evaluation: bool


@dataclass(frozen=True, slots=True)
class ArtifactAuthority:
    model: str
    campaign_id: str
    attempt_id: str
    artifact: ImmutableFileRef
    source: SourceIdentity
    identities: tuple[tuple[str, str], ...]
    protocol: ProtocolEvidence


@dataclass(frozen=True, slots=True)
class ReceiptEvidence:
    reference: ImmutableFileRef
    receipt_kind: str
    status: str
    terminal: bool
    authority: ArtifactAuthority
    segmentation: JsonObject | None = None


@dataclass(frozen=True, slots=True)
class SourceEquivalenceEvidence:
    reference: ImmutableFileRef
    model: str
    from_source: SourceIdentity
    to_source: SourceIdentity
    paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CampaignAuthority:
    campaign_id: str
    identities: tuple[tuple[str, str], ...]
    protocol: ProtocolEvidence


@dataclass(frozen=True, slots=True)
class FederatedArtifactRef:
    model: str
    source_root: Path
    artifact: ImmutableFileRef
    receipts: tuple[ReceiptEvidence, ...]
    source: SourceIdentity
    identities: tuple[tuple[str, str], ...]
    source_equivalence: SourceEquivalenceEvidence | None
    prediction: PredictionRefs | None
    claim: ClaimGradeHpoResult


@dataclass(frozen=True, slots=True)
class ValidatedStage1Campaign:
    manifest_path: Path
    manifest_sha256: str
    campaign_id: str
    campaign_root: Path
    artifacts: tuple[FederatedArtifactRef, ...]
