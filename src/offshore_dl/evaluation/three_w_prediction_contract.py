from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, Never, TypeAlias, TypedDict, final

from offshore_dl.evaluation.scalar_metric import JsonObject

PREDICTION_ARTIFACT_SCHEMA_VERSION: Final = 3
BENCHMARK_WITNESS_SCHEMA_VERSION: Final = 1
ENSEMBLE_PROTOCOL_SCHEMA_VERSION: Final = 1
ENSEMBLE_MANIFEST_SCHEMA_VERSION: Final = 2
REQUIRED_MEMBER_NAMES: Final = ("random_forest", "convtimenet", "fkmad", "mambasl")
CLASS_LABELS: Final = tuple(range(10))

ExecutionKind: TypeAlias = Literal["actual", "synthetic_qa"]
SourceTreeKind: TypeAlias = Literal["processed", "raw_fallback"]
ProbabilityRows: TypeAlias = tuple[tuple[float, ...], ...]
Partition: TypeAlias = Literal["oof", "test"]
ConfusionMatrix: TypeAlias = tuple[tuple[int, ...], ...]


@final
class PredictionContractError(Exception):
    __slots__ = ("code", "field", "detail")

    def __init__(self, code: str, field: str, detail: str) -> None:
        self.code = code
        self.field = field
        self.detail = detail
        super().__init__(f"{code}: {field}: {detail}")


def fail_contract(code: str, field: str, detail: str) -> Never:
    raise PredictionContractError(code, field, detail)


@dataclass(frozen=True, slots=True)
class ThreeWSampleIdentity:
    sample_id: int


@dataclass(frozen=True, slots=True)
class ThreeWFoldWitness:
    fold_index: int
    training_ids: tuple[int, ...]
    validation_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ThreeWBenchmarkWitness:
    schema_version: int
    dataset_config_sha256: str
    dataset_fingerprint: str
    split_fingerprint: str
    seed: int
    holdout_fraction: float
    holdout_mode: str
    oof_folds: int
    oof_mode: str
    class_labels: tuple[int, ...]
    training_ids: tuple[int, ...]
    heldout_ids: tuple[int, ...]
    folds: tuple[ThreeWFoldWitness, ...]


@dataclass(frozen=True, slots=True)
class FoldValidationPrediction:
    fold_index: int
    identities: tuple[int, ...]
    targets: tuple[int, ...]
    probabilities: ProbabilityRows
    observed_class_columns: tuple[int, ...]
    instance_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HeldoutPrediction:
    identities: tuple[int, ...]
    probabilities: ProbabilityRows
    observed_class_columns: tuple[int, ...]
    instance_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ConfigSourceIdentity:
    relative_path: str
    sha256: str


class ThreeWPredictionMetadata(TypedDict):
    well_id: str
    class_id: int
    source_type: str
    instance_id: str
    window_start: int
    window_end: int
    source_tree_kind: SourceTreeKind
    source_relative_path: str


@dataclass(frozen=True, slots=True)
class ExecutedConfigIdentity:
    source_files: tuple[ConfigSourceIdentity, ...]
    effective_config: JsonObject
    selected_hpo_kwargs: JsonObject
    final_model_kwargs: JsonObject
    effective_config_sha256: str
    snapshot_sha256: str


@dataclass(frozen=True, slots=True)
class TrialStateCounts:
    complete: int
    pruned: int
    fail: int
    running: int
    waiting: int


@dataclass(frozen=True, slots=True)
class SelectionReceipt:
    source_hpo_relative_path: str
    source_hpo_sha256: str
    source_json_pointer: str
    selection_json_pointer: str
    result_kind: str
    result_schema_version: int
    trial_metric_schema_version: int
    source_commit: str
    repository_snapshot_sha256: str
    invocation_id: str
    campaign_id: str
    planned_trial_count: int
    observed_trial_count: int
    complete_trial_count: int
    state_counts: TrialStateCounts
    best_trial_number: int
    selection_metric: str
    best_value: float
    best_params: JsonObject
    planned_fold_count: int
    observed_fold_count: int
    effective_execution: ExecutedConfigIdentity


@dataclass(frozen=True, slots=True)
class SyntheticThreeWPredictionDraft:
    member_name: str
    model_identity: str
    witness: ThreeWBenchmarkWitness
    executed_config: ExecutedConfigIdentity
    folds: tuple[FoldValidationPrediction, ...]
    heldout: HeldoutPrediction
    heldout_targets: tuple[int, ...]
    targets_canonical_json: str


@dataclass(frozen=True, slots=True)
class ThreeWPredictionMaterial:
    folds: tuple[FoldValidationPrediction, ...]
    heldout: HeldoutPrediction
    heldout_targets: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class OrdinaryThreeWPredictionEvidence:
    member_name: str
    model_identity: str
    execution_kind: ExecutionKind
    claim_grade: bool
    promotable: bool
    source_commit: str
    witness_sha256: str
    dataset_fingerprint: str
    split_fingerprint: str
    class_labels: tuple[int, ...]
    executed_config: ExecutedConfigIdentity
    selection: SelectionReceipt
    folds: tuple[FoldValidationPrediction, ...]
    heldout: HeldoutPrediction
    targets_canonical_json: str
    targets_sha256: str
    oof_alignment_fingerprint: str
    test_alignment_fingerprint: str


@dataclass(frozen=True, slots=True)
class PredictionArtifactReceipt:
    relative_path: str
    artifact_kind: str
    schema_version: int
    sha256: str
    witness_relative_path: str
    witness_sha256: str
    source_hpo_relative_path: str
    source_hpo_sha256: str


@dataclass(frozen=True, slots=True)
class ProtocolMember:
    name: str
    artifact_path: str


@dataclass(frozen=True, slots=True)
class ThreeWEnsembleProtocol:
    protocol_schema_version: int
    manifest_schema_version: int
    prediction_artifact_schema_version: int
    execution_kind: ExecutionKind
    claim_grade: bool
    seed: int
    holdout_fraction: float
    holdout_mode: str
    oof_folds: int
    oof_mode: str
    class_labels: tuple[int, ...]
    final_fit_policy: str
    selection_metric: str
    receipt_path: str
    witness_path: str
    members: tuple[ProtocolMember, ...]


@dataclass(frozen=True, slots=True)
class MethodEvaluation:
    class_labels: tuple[int, ...]
    macro_f1: float
    confusion_matrix: ConfusionMatrix
    probabilities: ProbabilityRows


@dataclass(frozen=True, slots=True)
class EvaluationMemberReceipt:
    name: str
    artifact_relative_path: str
    artifact_sha256: str
    source_hpo_relative_path: str
    source_hpo_sha256: str


@dataclass(frozen=True, slots=True)
class EnsembleEvaluation:
    execution_kind: ExecutionKind
    claim_grade: bool
    promotable: bool
    witness_sha256: str
    fitted_state_sha256: str
    members: tuple[EvaluationMemberReceipt, ...]
    stacking: MethodEvaluation
    majority: MethodEvaluation
    soft: MethodEvaluation


@dataclass(frozen=True, slots=True)
class AlignedMemberProbabilities:
    name: str
    model_identity: str
    artifact_relative_path: str
    artifact_sha256: str
    source_hpo_relative_path: str
    source_hpo_sha256: str
    oof_probabilities: ProbabilityRows
    heldout_probabilities: ProbabilityRows


@dataclass(frozen=True, slots=True)
class EnsembleInputs:
    class_labels: tuple[int, ...]
    oof_ids: tuple[int, ...]
    oof_targets: tuple[int, ...]
    heldout_ids: tuple[int, ...]
    members: tuple[AlignedMemberProbabilities, ...]


@dataclass(frozen=True, slots=True)
class EncodedMemberTargets:
    member_name: str
    targets_canonical_json: str
    targets_sha256: str
    test_alignment_fingerprint: str


@dataclass(frozen=True, slots=True)
class DelayedTargets:
    dataset_fingerprint: str
    split_fingerprint: str
    class_labels: tuple[int, ...]
    heldout_ids: tuple[int, ...]
    members: tuple[EncodedMemberTargets, ...]


@dataclass(frozen=True, slots=True)
class LoadedEnsembleClaim:
    witness: ThreeWBenchmarkWitness
    witness_sha256: str
    inputs: EnsembleInputs
    delayed_targets: DelayedTargets


@dataclass(frozen=True, slots=True)
class EnsembleProbabilities:
    stacking: ProbabilityRows
    majority: ProbabilityRows
    soft: ProbabilityRows


@dataclass(frozen=True, slots=True)
class EnsemblePredictionRun:
    probabilities: EnsembleProbabilities
    fitted_state_sha256: str
