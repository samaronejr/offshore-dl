"""Final evaluation and publication, independently resumable from HPO.

No study is consulted here. A resume cursor supplies the selected trial explicitly.
Callbacks run synchronously at quiescent boundaries; their exceptions propagate.
The caller owns admission, checkpoint persistence and segment dispositions.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from offshore_dl.evaluation.cv import StratifiedGroupKFoldSKLearn
from offshore_dl.evaluation.prediction_artifact_io import (
    atomic_write_nofollow,
    prediction_artifact_receipt,
    resolve_relative,
    write_benchmark_witness,
    write_prediction_artifact,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
)
from offshore_dl.evaluation.three_w_campaign_registry import (
    build_effective_execution_snapshot,
    canonical_repository_root,
    member_spec,
)
from offshore_dl.evaluation.three_w_effective_execution import (
    effective_execution_payload,
    parse_effective_execution,
)
from offshore_dl.evaluation.three_w_hpo_publication import (
    RepositoryIdentity,
    bind_hpo_source_identity,
    require_repository_identity,
    validate_prediction_evidence_binding,
)
from offshore_dl.evaluation.three_w_identity import partition_alignment
from offshore_dl.evaluation.three_w_prediction_builder import (
    validate_prediction_material,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    OrdinaryThreeWPredictionEvidence,
    PredictionArtifactReceipt,
    PredictionContractError,
    ThreeWBenchmarkWitness,
    ThreeWEnsembleProtocol,
    ThreeWPredictionMaterial,
)
from offshore_dl.evaluation.three_w_split_authority import ThreeWProducerPlan
from offshore_dl.evaluation.three_w_summary_receipt import build_selection_receipt
from offshore_dl.evaluation.three_w_wire_payload import (
    canonical_file_bytes,
    prediction_evidence_payload,
    witness_payload,
)
from offshore_dl.training.experiment import FinalFitState, FoldResult, NestedRunResult
from offshore_dl.training.hpo_artifact_writer import (
    PendingJsonPublication,
    atomic_write_json,
    claim_grade_payload,
)
from offshore_dl.training.hpo_result_schema import ResultContractError
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_summary_publication import complete_summary_row
from offshore_dl.utils.campaign import (
    CampaignMetadata,
    CampaignPayloadValue,
    attach_campaign_metadata,
)
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.serialization import make_serializable

logger = logging.getLogger(__name__)


def apply_best_params_to_final_eval(
    *,
    best_params: JsonObject,
    base_kwargs: JsonObject,
    cfg: DictConfig,
) -> JsonObject:
    """Mirror trial-time optimizer/training routing in the final configuration."""
    from offshore_dl.training.optuna_objective import OptunaObjective

    final_kwargs = dict(base_kwargs)
    for param_name, value in best_params.items():
        if param_name in OptunaObjective.OPTIMIZER_PARAMS:
            final_kwargs[param_name] = value
            OmegaConf.update(cfg, f"training.{param_name}", value, merge=True)
            OmegaConf.update(cfg, f"model.training.{param_name}", value, merge=True)
        elif param_name in OptunaObjective.TRAINING_PARAMS:
            OmegaConf.update(cfg, f"training.{param_name}", value, merge=True)
            if param_name == "scheduler":
                OmegaConf.update(cfg, "model.training.scheduler", value, merge=True)
        else:
            final_kwargs[param_name] = value
    if "branch_width" in final_kwargs:
        width = final_kwargs.pop("branch_width")
        final_kwargs["branch_hidden"] = [width, width]
    input_norm_mode = OmegaConf.select(cfg, "model.architecture.input_norm_mode")
    if final_kwargs.get("input_norm_mode") in (None, "") and input_norm_mode not in (
        None,
        "",
    ):
        final_kwargs["input_norm_mode"] = input_norm_mode
    return final_kwargs


class ApplyBestParams(Protocol):
    def __call__(
        self, *, best_params: JsonObject, base_kwargs: JsonObject, cfg: DictConfig
    ) -> JsonObject: ...


class JsonWriter(Protocol):
    def __call__(
        self,
        path: Path,
        payload: JsonObject,
        *,
        publication: PendingJsonPublication | None = None,
    ) -> None: ...


@dataclass(frozen=True, kw_only=True)
class FinalEvaluationInput:
    model_name: str
    model_class: type[object]
    dataset: object
    config_paths: tuple[str, ...]
    base_model_kwargs: JsonObject
    hpo_result: Mapping[str, object]
    trial_state: Mapping[str, object]
    train_pool: NDArray[np.int64]
    test_indices: NDArray[np.int64]
    pool_labels: NDArray[np.generic]
    pool_groups: NDArray[np.generic]
    device: str
    n_trial_folds: int
    apply_best_params: ApplyBestParams = apply_best_params_to_final_eval
    required_result_params: tuple[str, ...] = ()
    branch_mode: str | None = None
    preprocessing_profile: str | None = None
    prediction_plan: ThreeWProducerPlan | None = None
    final_eval: bool = True
    use_mlflow: bool = True
    # Scientific identity of the selected 3W feature variant; recorded in the
    # result payload so the data-config pin is auditable per run.
    feature_variant: str | None = None
    data_config_sha256: str | None = None


@dataclass(frozen=True, kw_only=True)
class FinalPhasePublication:
    output_path: Path
    model_name: str
    dataset: str
    campaign_summary_path: Path
    campaign_metadata: CampaignMetadata | None
    campaign_id: str | None = None
    prediction_plan: ThreeWProducerPlan | None = None
    prediction_protocol: ThreeWEnsembleProtocol | None = None
    repository_identity: RepositoryIdentity | None = None
    repository_root: Path | None = None
    # Keep the CLI's existing instrumentation/fault-injection seams.
    publication: PendingJsonPublication | None = None
    new_prediction_paths: list[Path] = field(default_factory=list)
    json_writer: JsonWriter = atomic_write_json
    segmentation: Callable[[], JsonObject] | None = None
    finalization_repair: Callable[[], JsonObject] | None = None
    witness_writer: Callable[[Path, str, ThreeWBenchmarkWitness], str] = (
        write_benchmark_witness
    )
    prediction_writer: Callable[[Path, str, OrdinaryThreeWPredictionEvidence], str] = (
        write_prediction_artifact
    )


@dataclass(frozen=True, kw_only=True)
class FinalPhaseInput:
    evaluation: FinalEvaluationInput | None = None
    result: dict[str, object] | None = None
    prediction_material: ThreeWPredictionMaterial | None = None
    publication: FinalPhasePublication | None = None


@dataclass(frozen=True)
class FinalPhaseResult:
    result: dict[str, object]
    prediction_material: ThreeWPredictionMaterial | None = None
    nested_result: NestedRunResult | None = None
    claim_payload: JsonObject | None = None
    prediction_receipt: PredictionArtifactReceipt | None = None
    prepared_row: JsonObject | None = None
    publication_ref: JsonObject | None = None


@dataclass(frozen=True, kw_only=True)
class FinalPhaseResume:
    best_trial: int
    best_params: JsonObject
    best_value: float
    completed_final_fold_results: Sequence[FoldResult] | None = None
    restore_final_fit: FinalFitState | None = None
    predicted: FinalPhaseResult | None = None
    published: JsonObject | None = None


@dataclass(frozen=True, kw_only=True)
class FinalPhaseHooks:
    final_fold_checkpoint: Callable[[int, list[FoldResult], list[int]], None] | None = (
        None
    )
    after_final_fit: Callable[[FinalFitState], None] | None = None
    after_prediction: Callable[[FinalPhaseResult], None] | None = None
    after_published: Callable[[JsonObject], None] | None = None


def run_stage1_final_phase(
    final_input: FinalPhaseInput,
    *,
    resume: FinalPhaseResume | None = None,
    hooks: FinalPhaseHooks | None = None,
) -> FinalPhaseResult:
    """Evaluate, assemble, then publish. A PREDICTED resume does no model work.

    ``published`` is the durable publication reference, paired with ``predicted``.
    Matching files remain untouched on replay, including replay after PUBLISHED.
    A hook that pauses/raises before publication cannot write a result JSON.
    """
    if resume is not None and resume.predicted is not None:
        evaluated = resume.predicted
        hpo = evaluated.result.get("hpo")
        if not isinstance(hpo, dict) or (
            hpo.get("best_trial") != resume.best_trial
            or hpo.get("best_value") != resume.best_value
            or any(
                hpo.get("best_params", {}).get(k) != v
                for k, v in resume.best_params.items()
            )
        ):
            raise ValueError("predicted result differs from cursor winner")
    elif final_input.evaluation is not None:
        evaluated = _evaluate(final_input.evaluation, resume, hooks)
    elif final_input.result is not None:
        evaluated = FinalPhaseResult(
            final_input.result, final_input.prediction_material
        )
    else:
        raise ValueError("final phase requires evaluation input or a predicted result")
    if (
        hooks is not None
        and hooks.after_prediction is not None
        and not (resume is not None and resume.predicted is not None)
    ):
        hooks.after_prediction(evaluated)
    if final_input.publication is None:
        return evaluated
    publication_input = final_input.publication
    owns_publication = publication_input.publication is None
    if owns_publication:
        publication_input = replace(
            publication_input,
            publication=PendingJsonPublication(publication_input.output_path),
        )
    try:
        published = _publish(
            evaluated, publication_input, idempotent=resume is not None
        )
    except BaseException:
        if owns_publication:
            assert publication_input.publication is not None
            publication_input.publication.rollback()
            for path in reversed(publication_input.new_prediction_paths):
                path.unlink(missing_ok=True)
        raise
    if owns_publication:
        assert publication_input.publication is not None
        publication_input.publication.complete()
    if (
        hooks is not None
        and hooks.after_published is not None
        and not (resume and resume.published)
    ):
        assert published.publication_ref is not None
        hooks.after_published(published.publication_ref)
    return published


def _strict_json_object(value: object, field_name: str) -> JsonObject:
    try:
        parsed = parse_json_value(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise PredictionContractError("type", field_name, str(error)) from error
    if not is_json_object(parsed):
        raise PredictionContractError("type", field_name, "expected JSON object")
    return parsed


def _evaluate(
    inp: FinalEvaluationInput,
    resume: FinalPhaseResume | None,
    hooks: FinalPhaseHooks | None,
) -> FinalPhaseResult:
    from offshore_dl.training.experiment import ExperimentRunner

    hpo_result = dict(inp.hpo_result)
    if resume is not None:
        hpo_result.update(
            best_params=resume.best_params,
            best_value=resume.best_value,
            best_trial=resume.best_trial,
        )
    best_params = _strict_json_object(hpo_result["best_params"], "hpo.best_params")
    best_cfg = load_merged_config(*inp.config_paths)
    best_cfg.training.max_epochs = 50
    best_cfg.training.batch_size = 64
    best_cfg.device = inp.device
    best_cfg.training.scheduler = (
        best_cfg.model.training.scheduler
        if inp.prediction_plan is not None
        else "cosine"
    )
    best_cfg.training.checkpoint_metric = "f1_macro"
    best_cfg.training.checkpoint_mode = "max"
    best_kwargs = inp.apply_best_params(
        best_params=best_params, base_kwargs=dict(inp.base_model_kwargs), cfg=best_cfg
    )
    if inp.branch_mode is not None:
        best_kwargs.setdefault("branch_mode", inp.branch_mode)
    result_best_params = dict(best_params)
    for name in inp.required_result_params:
        if result_best_params.get(name) in (None, "") and best_kwargs.get(name) not in (
            None,
            "",
        ):
            result_best_params[name] = best_kwargs[name]
    split_metadata = {
        "n_train": len(inp.train_pool),
        "n_test": len(inp.test_indices),
        "n_cv_folds": 5,
        "n_trial_folds": inp.n_trial_folds,
    }
    nested_result = None
    if inp.final_eval:
        final_cv = StratifiedGroupKFoldSKLearn(
            n_folds=5, labels=inp.pool_labels, groups=inp.pool_groups, seed=42
        )
        runner = ExperimentRunner(
            model_class=inp.model_class,
            dataset=inp.dataset,
            cv_strategy=final_cv,
            cfg=best_cfg,
            model_kwargs=best_kwargs,
            classification_preprocessing_profile=inp.preprocessing_profile,
        )
        # Do not pass new keywords on the ordinary route: retain existing seams.
        if resume is None and hooks is None:
            if inp.prediction_plan is None:
                nested_result = runner.run_nested(
                    train_pool=inp.train_pool,
                    test_indices=inp.test_indices,
                    use_mlflow=inp.use_mlflow,
                )
            else:
                nested_result = runner.run_nested(
                    train_pool=inp.train_pool,
                    test_indices=inp.test_indices,
                    use_mlflow=inp.use_mlflow,
                    prediction_plan=inp.prediction_plan,
                )
        else:
            nested_result = runner.run_nested(
                train_pool=inp.train_pool,
                test_indices=inp.test_indices,
                use_mlflow=inp.use_mlflow,
                prediction_plan=inp.prediction_plan,
                completed_final_fold_results=resume.completed_final_fold_results
                if resume
                else None,
                restore_final_fit=resume.restore_final_fit if resume else None,
                final_fold_checkpoint=hooks.final_fold_checkpoint if hooks else None,
                after_final_fit=hooks.after_final_fit if hooks else None,
            )
        test_metrics = nested_result["test_metrics"]
        cv_aggregate = nested_result["cv_aggregate"]
        retrain_history = nested_result.get("retrain_history", {})
        preprocessing_metadata = nested_result.get("preprocessing_metadata")
        model_shape_metadata = nested_result.get("model_shape_metadata")
        if model_shape_metadata is not None:
            serialized_shape_metadata = _strict_json_object(
                model_shape_metadata, "effective_execution.model_shape_metadata"
            )
            for key in (
                "branch_mode",
                "n_vars",
                "raw_n_vars",
                "profile_n_vars",
                "profile_name",
            ):
                value = serialized_shape_metadata.get(key)
                if value is not None:
                    best_kwargs[key] = value
    else:
        logger.warning(
            "  Final evaluation disabled; artifact will not validate as complete"
        )
        test_metrics, cv_aggregate, retrain_history = {}, {}, {}
        preprocessing_metadata, model_shape_metadata = None, None
    if inp.model_name == "convtimenet":
        model_shape_metadata = {
            **(model_shape_metadata or {}),
            **convtimenet_geometry_metadata(best_kwargs),
        }
    serialized_trials = parse_json_value(
        json.dumps(hpo_result.get("trials", []), allow_nan=False)
    )
    serialized_best_params = _strict_json_object(result_best_params, "hpo.best_params")
    hpo_payload = _strict_json_object(dict(inp.trial_state), "hpo")
    hpo_payload["best_params"] = serialized_best_params
    hpo_payload["best_value"] = cast(float, hpo_result["best_value"])
    hpo_payload["trials"] = serialized_trials
    best_trial = hpo_result.get("best_trial")
    if best_trial is None:
        logger.warning("  HPO result has no best_trial; output remains diagnostic-only")
    else:
        hpo_payload["best_trial"] = cast(int, best_trial)
    result: dict[str, object] = {
        "hpo": hpo_payload,
        "selection_metric": "f1_macro",
        "checkpoint_metric": "f1_macro",
        "test_metrics": test_metrics,
        "cv_aggregate": cv_aggregate,
        "split_metadata": split_metadata,
        "retrain_history": retrain_history,
        "preprocessing_metadata": preprocessing_metadata,
        "model_shape_metadata": model_shape_metadata,
        "preprocessing_profile": inp.preprocessing_profile or "A0_current_baseline",
        "baseline_kwargs": inp.base_model_kwargs,
        "best_kwargs": best_kwargs,
    }
    if inp.feature_variant is not None:
        result["feature_variant"] = inp.feature_variant
    if inp.data_config_sha256 is not None:
        result["data_config_sha256"] = inp.data_config_sha256
    material = None
    if inp.prediction_plan is not None and inp.final_eval:
        if nested_result is None:
            raise PredictionContractError(
                "prediction_material", inp.model_name, "final evaluation did not run"
            )
        material = nested_result.get("prediction_material")
        if not isinstance(material, ThreeWPredictionMaterial):
            raise PredictionContractError(
                "prediction_material",
                inp.model_name,
                "ordinary final evaluation did not retain typed predictions",
            )
        snapshot = build_effective_execution_snapshot(
            member_spec(inp.model_name),
            best_cfg,
            serialized_best_params,
            _strict_json_object(best_kwargs, "effective_execution.final_model_kwargs"),
            repository_root=canonical_repository_root(),
        )
        result["effective_execution"] = effective_execution_payload(snapshot)
    return FinalPhaseResult(result, material, nested_result)


def convtimenet_geometry_metadata(model_kwargs: JsonObject) -> JsonObject:
    from offshore_dl.models.convtimenet import compute_patch_geometry

    def required_int(name: str) -> int:
        value = model_kwargs.get(name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ResultContractError(
                "invalid_convtimenet_geometry",
                name,
                "expected integer",
            )
        return value

    dw_ks = model_kwargs.get("dw_ks")
    if not isinstance(dw_ks, list) or not all(
        isinstance(value, int) and not isinstance(value, bool) for value in dw_ks
    ):
        raise ResultContractError(
            "invalid_convtimenet_geometry",
            "dw_ks",
            "expected integer list",
        )
    geometry = compute_patch_geometry(
        required_int("window_size"),
        required_int("patch_size"),
        required_int("patch_stride"),
    )
    return {
        "input_seq_len": geometry.input_seq_len,
        "patch_size": geometry.patch_size,
        "patch_stride": geometry.patch_stride,
        "pad_len": geometry.pad_len,
        "padded_len": geometry.padded_len,
        "patch_count": geometry.patch_count,
        "dw_ks": list(dw_ks),
    }


def _matching(path: Path, content: bytes) -> bool:
    return (
        path.exists()
        and hashlib.sha256(path.read_bytes()).digest()
        == hashlib.sha256(content).digest()
    )


def _publish(
    evaluated: FinalPhaseResult, inp: FinalPhasePublication, *, idempotent: bool
) -> FinalPhaseResult:
    # Work on a copy so the PREDICTED checkpoint remains the pre-publication input.
    result = dict(evaluated.result)
    if inp.segmentation is not None:
        execution = _strict_json_object(result.get("effective_execution", {}), "effective_execution")
        result["effective_execution"] = {**execution, "segmentation": inp.segmentation()}
    if inp.finalization_repair is not None:
        execution = _strict_json_object(result.get("effective_execution", {}), "effective_execution")
        result["effective_execution"] = {**execution, "finalization_repair": inp.finalization_repair()}
    prediction_material = evaluated.prediction_material
    prediction_plan, prediction_protocol = inp.prediction_plan, inp.prediction_protocol
    repository_identity, repository_root = inp.repository_identity, inp.repository_root
    model_name, out_path = inp.model_name, inp.output_path
    campaign_summary_path = inp.campaign_summary_path
    publication = inp.publication or PendingJsonPublication(out_path)
    attach_campaign_metadata(
        cast("Mapping[str, CampaignPayloadValue]", result),
        inp.campaign_metadata,
        output_path=out_path,
    )
    serialized_result = make_serializable(result)
    execution_snapshot = None
    targets_canonical_json = None
    if prediction_material is not None:
        if prediction_plan is None:
            raise PredictionContractError(
                "prediction_material",
                model_name,
                "ordinary route did not return typed final predictions",
            )
        if (
            not is_json_object(serialized_result)
            or inp.campaign_id is None
            or repository_identity is None
            or repository_root is None
        ):
            raise PredictionContractError(
                "publication", model_name, "missing campaign source identity"
            )
        execution_snapshot = parse_effective_execution(
            serialized_result.get("effective_execution")
        )
        targets_canonical_json = validate_prediction_material(
            prediction_plan.witness,
            prediction_material.folds,
            prediction_material.heldout,
            prediction_material.heldout_targets,
        )
        serialized_result = bind_hpo_source_identity(
            serialized_result, inp.campaign_id, repository_identity
        )
    claim_payload = claim_grade_payload(serialized_result, inp.dataset)
    if prediction_material is not None:
        if repository_root is None or repository_identity is None:
            raise PredictionContractError(
                "publication", model_name, "missing repository identity"
            )
        require_repository_identity(repository_root, repository_identity)
    expected_result_bytes = json.dumps(claim_payload, indent=2, allow_nan=False).encode(
        "utf-8"
    )
    if idempotent and _matching(out_path, expected_result_bytes):
        # Keep matching bytes and mtime, but enroll the result in the same
        # rollback as a newly written result until every sidecar is published.
        publication.own_temporary(out_path)
    else:
        if idempotent:
            logger.info("Repairing final result artifact: %s", out_path)
            # The pending publisher creates a new destination atomically. A
            # mismatched/partial result must not survive a failed replacement.
            out_path.unlink(missing_ok=True)
        inp.json_writer(out_path, claim_payload, publication=publication)
    artifact_hashes: JsonObject = {
        str(out_path): hashlib.sha256(expected_result_bytes).hexdigest()
    }
    prediction_receipt = None
    prepared_row = None
    if prediction_material is not None:
        if (
            prediction_protocol is None
            or prediction_plan is None
            or repository_identity is None
            or repository_root is None
            or execution_snapshot is None
            or targets_canonical_json is None
        ):
            raise PredictionContractError(
                "protocol", model_name, "prediction protocol unavailable"
            )
        artifact = SummaryArtifact(
            model_name, inp.dataset, campaign_summary_path, out_path
        )
        selection = build_selection_receipt(artifact)
        if selection.effective_execution != execution_snapshot:
            raise PredictionContractError(
                "config_binding", model_name, "HPO source execution snapshot differs"
            )
        witness = prediction_plan.witness
        witness_bytes = canonical_file_bytes(witness_payload(witness))
        witness_sha256 = hashlib.sha256(witness_bytes).hexdigest()
        oof_rows = sorted(
            (
                (identity, target)
                for fold in prediction_material.folds
                for identity, target in zip(fold.identities, fold.targets, strict=True)
            ),
            key=lambda row: row[0],
        )
        evidence = OrdinaryThreeWPredictionEvidence(
            member_name=model_name,
            model_identity=member_spec(model_name).model_identity,
            execution_kind="actual",
            claim_grade=True,
            promotable=True,
            source_commit=selection.source_commit,
            witness_sha256=witness_sha256,
            dataset_fingerprint=witness.dataset_fingerprint,
            split_fingerprint=witness.split_fingerprint,
            class_labels=witness.class_labels,
            executed_config=execution_snapshot,
            selection=selection,
            folds=prediction_material.folds,
            heldout=prediction_material.heldout,
            targets_canonical_json=targets_canonical_json,
            targets_sha256=hashlib.sha256(
                targets_canonical_json.encode("utf-8")
            ).hexdigest(),
            oof_alignment_fingerprint=partition_alignment(
                "oof",
                witness.dataset_fingerprint,
                witness.split_fingerprint,
                witness.class_labels,
                tuple(row[0] for row in oof_rows),
                tuple(row[1] for row in oof_rows),
            ),
            test_alignment_fingerprint=partition_alignment(
                "test",
                witness.dataset_fingerprint,
                witness.split_fingerprint,
                witness.class_labels,
                prediction_material.heldout.identities,
                prediction_material.heldout_targets,
            ),
        )
        validate_prediction_evidence_binding(
            evidence, model_name, witness, witness_sha256, selection
        )
        protocol_member = next(
            (
                member
                for member in prediction_protocol.members
                if member.name == model_name
            ),
            None,
        )
        if protocol_member is None:
            raise PredictionContractError(
                "member", model_name, "member missing from protocol"
            )
        sidecar_bytes = canonical_file_bytes(prediction_evidence_payload(evidence))
        sidecar_sha256 = hashlib.sha256(sidecar_bytes).hexdigest()
        prediction_receipt = prediction_artifact_receipt(
            protocol_member.artifact_path,
            sidecar_sha256,
            prediction_protocol.witness_path,
            evidence,
        )
        prepared_row = complete_summary_row(artifact, prediction_receipt)
        require_repository_identity(repository_root, repository_identity)
        witness_path = resolve_relative(
            campaign_summary_path.parent,
            prediction_protocol.witness_path,
            "witness_path",
        )
        if not witness_path.exists():
            inp.new_prediction_paths.append(witness_path)
        if idempotent and _matching(witness_path, witness_bytes):
            observed_witness_sha256 = witness_sha256
        elif idempotent:
            # Witness/sidecar contracts require canonical bytes, not the indented
            # result JSON encoding. Use their existing atomic byte publisher.
            logger.info("Repairing final witness artifact: %s", witness_path)
            observed_witness_sha256 = atomic_write_nofollow(witness_path, witness_bytes)
        else:
            observed_witness_sha256 = inp.witness_writer(
                campaign_summary_path.parent, prediction_protocol.witness_path, witness
            )
        if observed_witness_sha256 != witness_sha256:
            raise PredictionContractError(
                "witness", model_name, "published witness digest differs"
            )
        require_repository_identity(repository_root, repository_identity)
        sidecar_path = resolve_relative(
            campaign_summary_path.parent,
            protocol_member.artifact_path,
            "prediction_artifact",
        )
        if not sidecar_path.exists():
            inp.new_prediction_paths.append(sidecar_path)
        if idempotent and _matching(sidecar_path, sidecar_bytes):
            observed_sidecar_sha256 = sidecar_sha256
        else:
            observed_sidecar_sha256 = inp.prediction_writer(
                campaign_summary_path.parent, protocol_member.artifact_path, evidence
            )
        if observed_sidecar_sha256 != sidecar_sha256:
            raise PredictionContractError(
                "artifact_digest", model_name, "published sidecar digest differs"
            )
        require_repository_identity(repository_root, repository_identity)
        artifact_hashes[str(witness_path)] = witness_sha256
        artifact_hashes[str(sidecar_path)] = sidecar_sha256
        publication.complete()
    return FinalPhaseResult(
        result,
        prediction_material,
        evaluated.nested_result,
        claim_payload,
        prediction_receipt,
        prepared_row,
        {"artifacts": artifact_hashes},
    )
