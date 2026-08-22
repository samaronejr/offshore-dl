from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import final

from offshore_dl.evaluation.artifact_purpose_guard import reject_non_claim_artifact
from offshore_dl.evaluation.prediction_artifact_io import (
    load_benchmark_witness,
    load_prediction_artifact,
    prediction_artifact_receipt,
    resolve_relative,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
)
from offshore_dl.evaluation.three_w_campaign_registry import (
    executed_config_identity,
    member_spec,
)
from offshore_dl.evaluation.three_w_identity import canonical_json_bytes
from offshore_dl.evaluation.three_w_prediction_contract import (
    OrdinaryThreeWPredictionEvidence,
    PredictionArtifactReceipt,
    SelectionReceipt,
    ThreeWBenchmarkWitness,
    ThreeWEnsembleProtocol,
    fail_contract,
)
from offshore_dl.evaluation.three_w_summary_receipt import (
    build_selection_receipt,
)
from offshore_dl.evaluation.three_w_wire_fields import digest
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact


@final
@dataclass(frozen=True, slots=True)
class RepositoryIdentity:
    source_commit: str
    snapshot_sha256: str


def capture_repository_identity(repository_root: Path) -> RepositoryIdentity:
    root = repository_root.resolve()
    status = subprocess.run(
        ("git", "status", "--porcelain=v1", "-z", "--untracked-files=normal"),
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    dirty_paths = tuple(
        record[3:]
        for record in status.stdout.split("\0")
        if record
        and not (
            record[3:] == ".omo"
            or record[3:].startswith(".omo/")
        )
    )
    if dirty_paths:
        fail_contract(
            "repository_dirty",
            "repository",
            ",".join(dirty_paths[:4]),
        )

    def git_object(specification: str, length: int) -> str:
        completed = subprocess.run(
            ("git", "rev-parse", specification),
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        return digest(completed.stdout.strip(), specification, length)

    commit = git_object("HEAD", 40)
    tree = git_object("HEAD^{tree}", 40)
    snapshot = hashlib.sha256(
        canonical_json_bytes({"source_commit": commit, "source_tree": tree})
    ).hexdigest()
    return RepositoryIdentity(commit, snapshot)


def require_repository_identity(
    repository_root: Path,
    expected: RepositoryIdentity,
) -> None:
    observed = capture_repository_identity(repository_root)
    if observed != expected:
        fail_contract(
            "repository_drift",
            "repository",
            (
                f"expected={expected.source_commit}:{expected.snapshot_sha256} "
                f"observed={observed.source_commit}:{observed.snapshot_sha256}"
            ),
        )


def bind_hpo_source_identity(
    payload: JsonObject,
    campaign_id: str,
    identity: RepositoryIdentity,
) -> JsonObject:
    if not campaign_id:
        fail_contract("campaign", "campaign_id", "nonempty campaign required")
    bound = dict(payload)
    bound["source_commit"] = identity.source_commit
    bound["repository_snapshot_sha256"] = identity.snapshot_sha256
    bound["campaign_id"] = campaign_id
    return bound


def _member_path(protocol: ThreeWEnsembleProtocol, member_name: str) -> str:
    for member in protocol.members:
        if member.name == member_name:
            return member.artifact_path
    fail_contract("member", "member_name", member_name)


def validate_prediction_evidence_binding(
    evidence: OrdinaryThreeWPredictionEvidence,
    member_name: str,
    witness: ThreeWBenchmarkWitness,
    witness_sha256: str,
    expected_selection: SelectionReceipt,
) -> None:
    spec = member_spec(member_name)
    if (
        evidence.execution_kind != "actual"
        or not evidence.claim_grade
        or not evidence.promotable
    ):
        fail_contract("synthetic", member_name, "claim publication forbidden")
    if (
        evidence.member_name != member_name
        or evidence.model_identity != spec.model_identity
    ):
        fail_contract("member", member_name, "actual registry identity required")
    if (
        evidence.witness_sha256 != witness_sha256
        or evidence.dataset_fingerprint != witness.dataset_fingerprint
        or evidence.split_fingerprint != witness.split_fingerprint
        or evidence.class_labels != witness.class_labels
        or evidence.heldout.identities != witness.heldout_ids
    ):
        fail_contract("witness", member_name, "artifact differs from witness")
    registered_config = executed_config_identity(spec)
    if evidence.executed_config.source_files != registered_config.source_files:
        fail_contract("config", member_name, "config source identity differs")
    if evidence.executed_config != expected_selection.effective_execution:
        fail_contract("config", member_name, "effective execution differs")
    if evidence.selection != expected_selection:
        fail_contract("selection", member_name, "HPO selection differs")
    if len(evidence.folds) != len(witness.folds):
        fail_contract("fold", member_name, "fold count differs")
    for fold, expected in zip(evidence.folds, witness.folds, strict=True):
        if fold.identities != expected.validation_ids:
            fail_contract("fold", member_name, "validation identities differ")

def recompute_prediction_receipt(
    result_root: Path,
    protocol: ThreeWEnsembleProtocol,
    member_name: str,
    source_path: Path,
) -> PredictionArtifactReceipt:
    source_payload = parse_json_value(source_path.read_text(encoding="utf-8"))
    if not is_json_object(source_payload):
        fail_contract("json_root", str(source_path), "expected HPO result object")
    reject_non_claim_artifact(
        source_payload,
        "three_w_publication",
        {"source_path": source_path, "campaign_id": None},
        legacy_pre_smoke=True,
    )
    summary_path = resolve_relative(result_root, protocol.receipt_path, "receipt_path")
    selection = build_selection_receipt(
        SummaryArtifact(member_name, "3w", summary_path, source_path)
    )
    witness_path = resolve_relative(result_root, protocol.witness_path, "witness_path")
    witness, witness_sha = load_benchmark_witness(witness_path)
    relative_path = _member_path(protocol, member_name)
    sidecar_path = resolve_relative(result_root, relative_path, "prediction_artifact")
    evidence, sidecar_sha = load_prediction_artifact(sidecar_path)
    validate_prediction_evidence_binding(
        evidence,
        member_name,
        witness,
        witness_sha,
        selection,
    )
    return prediction_artifact_receipt(
        relative_path,
        sidecar_sha,
        protocol.witness_path,
        evidence,
    )
