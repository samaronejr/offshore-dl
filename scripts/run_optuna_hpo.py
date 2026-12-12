"""Optuna HPO for trained models on 3W, Ganymede, and SPE BERG.

Runs hyperparameter optimization using search spaces from YAML configs.
Each trial runs inner K-fold CV; the best params are then used for a
final nested evaluation (retrain on full pool → held-out test).

Usage::

    # 3W classification (all models, 30 trials each)
    python scripts/run_optuna_hpo.py --dataset 3w --n-trials 30 --device cuda

    # Ganymede forecasting (specific model, specific horizon)
    python scripts/run_optuna_hpo.py --dataset ganymede --models patchtst --horizon h7 --device cuda

    # Smoke test
    python scripts/run_optuna_hpo.py --dataset 3w --models lstm --n-trials 2 --device cpu
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import logging
import math
import os
import platform
import secrets
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
    assert_never,
    cast,
)
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import optuna
from omegaconf import DictConfig, OmegaConf

from offshore_dl.campaigns.pin_conventions import digest_of_text
from offshore_dl.data import datasets as _datasets_module
from offshore_dl.data.datasets import (
    GanymedeDataset,
    SPEBergDataset,
    ThreeWDataset,
    ThreeWFeatureDataset,
    VolveDataset,
)
from offshore_dl.evaluation.aggregation import (
    FoldResult,
    format_direct_metrics,
    format_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.classification_evaluation import (
    ClassificationObservations,
)
from offshore_dl.evaluation.cv import (
    GroupedExpandingWindowCV,
    GroupedTemporalHoldoutSplitter,
    HoldoutSplitter,
    StratifiedGroupKFoldSKLearn,
    resolve_cv_gap,
)
from offshore_dl.evaluation.event_detection import (
    canonical_class_label_array,
    canonical_instance_id_array,
)
from offshore_dl.evaluation.prediction_artifact_io import (
    prediction_artifact_receipt,
    resolve_relative,
    write_benchmark_witness,
    write_prediction_artifact,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
    parse_metric_json_object,
)
from offshore_dl.evaluation.three_w_campaign_registry import (
    build_effective_execution_snapshot,
    canonical_repository_root,
    dataset_config_sha256,
    load_registered_model_class,
    load_three_w_protocol,
    member_spec,
)
from offshore_dl.evaluation.three_w_effective_execution import (
    config_source_identity,
    effective_execution_payload,
    parse_effective_execution,
)
from offshore_dl.evaluation.three_w_hpo_publication import (
    bind_hpo_source_identity,
    capture_repository_identity,
    recompute_prediction_receipt,
    require_repository_identity,
    validate_prediction_evidence_binding,
)
from offshore_dl.evaluation.three_w_identity import partition_alignment
from offshore_dl.evaluation.three_w_prediction_builder import (
    preserve_probability_columns,
    sorted_fold_prediction,
    sorted_heldout_prediction_with_targets,
    validate_prediction_material,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    REQUIRED_MEMBER_NAMES,
    FoldValidationPrediction,
    OrdinaryThreeWPredictionEvidence,
    PredictionContractError,
    ProbabilityRows,
    ThreeWEnsembleProtocol,
    ThreeWPredictionMaterial,
)
from offshore_dl.evaluation.three_w_split_authority import (
    ThreeWProducerPlan,
    build_three_w_split_authority,
)
from offshore_dl.evaluation.three_w_summary_receipt import build_selection_receipt
from offshore_dl.evaluation.three_w_wire_payload import (
    canonical_file_bytes,
    prediction_evidence_payload,
    witness_payload,
)
from offshore_dl.models.tirex_classifier import (
    fit_evaluate_random_forest_classification,
)
from offshore_dl.training import forecasting_hpo_subset, optuna_objective_metric
from offshore_dl.training.forecasting_search_space import (
    forecasting_search_space,
    search_space_sha256,
)
from offshore_dl.training.hpo_artifact_writer import (
    PendingJsonPublication as _PendingJsonPublication,
)
from offshore_dl.training.hpo_artifact_writer import (
    artifact_authority_exists as _artifact_authority_exists,
)
from offshore_dl.training.hpo_artifact_writer import (
    atomic_write_json,
    should_skip_existing,
)
from offshore_dl.training.hpo_artifact_writer import (
    claim_grade_output_path as _claim_grade_output_path,
)
from offshore_dl.training.hpo_artifact_writer import (
    claim_grade_payload as _claim_grade_payload,
)
from offshore_dl.training.hpo_artifact_writer import (
    current_artifact_path as _current_artifact_path,
)
from offshore_dl.training.hpo_artifact_writer import (
    diagnostic_error_path as _diagnostic_error_path,
)
from offshore_dl.training.hpo_artifact_writer import (
    hpo_error_payload as _hpo_error_payload,
)
from offshore_dl.training.hpo_artifact_writer import (
    path_component as _path_component,
)
from offshore_dl.training.hpo_artifact_writer import (
    resolve_output_dir as _resolve_output_dir,
)
from offshore_dl.training.hpo_artifact_writer import (
    result_dir as _result_dir,
)
from offshore_dl.training.hpo_artifact_writer import (
    storage_safe as _storage_safe,
)
from offshore_dl.training.hpo_claim_parser import (
    HpoClaimContractError,
    parse_complete_trial_evidence,
)
from offshore_dl.training.hpo_random_forest_schema import (
    random_forest_kwargs as _random_forest_kwargs,
)
from offshore_dl.training.hpo_result_schema import (
    HPO_SCHEMA_VERSION,
    TRIAL_METRIC_SCHEMA_VERSION,
    ResultContractError,
    ValidationStatus,
    is_claim_grade_hpo_result,
)
from offshore_dl.training.hpo_runtime_helpers import (
    forecast_model_kwargs as _forecast_model_kwargs,
)
from offshore_dl.training.hpo_runtime_helpers import (
    load_pytorch_deps as _load_pytorch_deps,
)
from offshore_dl.training.hpo_summary_integrity import (
    SummaryArtifact as _SummaryArtifact,
)
from offshore_dl.training.hpo_summary_publication import (
    SummaryPublication as _SummaryPublication,
)
from offshore_dl.training.hpo_summary_publication import (
    complete_summary_row as _complete_summary_row,
)
from offshore_dl.training.hpo_summary_publication import (
    diagnostic_summary_row as _diagnostic_summary_row,
)
from offshore_dl.training.hpo_summary_publication import (
    publish_summary as _publish_summary,
)
from offshore_dl.training.hpo_summary_publication import (
    skipped_summary_row as _skipped_summary_row,
)
from offshore_dl.training.optuna_trial_metrics import (
    AggregateStage,
    TrialMetricContext,
    TrialWithCvAttrs,
    reset_trial_metric_attrs,
    set_trial_aggregate_stage,
    store_trial_metric_snapshot,
)
from offshore_dl.training.optuna_utils import copy_trial_state_fields
from offshore_dl.training.stage1_checkpoints import (
    CheckpointIdentity,
    CheckpointKind,
    read_latest,
)
from offshore_dl.training.stage1_claim_contract import (
    Stage1ClaimError,
    Stage1ProtocolRequest,
    Stage1StudyContract,
    require_stage1_protocol,
)
from offshore_dl.training.stage1_final_phase import (
    FinalEvaluationInput,
    FinalPhaseInput,
    FinalPhasePublication,
    run_stage1_final_phase,
)
from offshore_dl.training.stage1_segments import (
    SegmentOutcome,
    SegmentPause,
    SegmentRequest,
    SegmentResult,
    is_segment_rejection,
    run_segmented_stage1,
    segment_signal_handlers,
)
from offshore_dl.training.stage1_trial_accounting import (
    Stage1ClaimRun,
    Stage1OptimizationRequest,
    run_stage1_optimization,
    stage1_claim_run,
    stage1_writer_lease,
)
from offshore_dl.utils.campaign import (
    attach_campaign_metadata,
    build_campaign_metadata,
    track_filter_shutdowns,
)
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.serialization import make_serializable as _make_serializable
from scripts.lib.stage1_segment_evidence import (
    binding_matches,
    campaign_evidence,
    execution_ordinal,
    owner_cancelled,
    required_counter,
)

if TYPE_CHECKING:
    from offshore_dl.training.optuna_utils import HpoResult
    from offshore_dl.utils.campaign import CampaignPayloadValue

__all__ = ("_forecast_model_kwargs", "should_skip_existing")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_HPO_OUTPUT_DIR = Path("results/hpo")
STAGE1_3W_MANIFEST = Path("scripts/hpo_3w_models.txt")
A1_REQUIRED_RESULT_PARAMS: Final[dict[str, tuple[str, ...]]] = {
    "fkmad": ("input_norm_mode",),
}
A2_DUAL_BRANCH_PROFILE: Final = "a2_dual_branch_raw_plus_preprocessed"
A2_BRANCH_MODE: Final = "raw_plus_preprocessed"
A3_SINGLE_BRANCH_CAMPAIGN_PREFIX: Final = "fkmad-a3-single-branch"
A3_BRANCH_MODE: Final = "single"
ThreeWNeuralModelName: TypeAlias = Literal[
    "lstm",
    "deeponet",
    "patchtst",
    "convtimenet",
    "mambasl",
    "fkmad",
]
THREE_W_NEURAL_MODEL_NAMES: Final[tuple[ThreeWNeuralModelName, ...]] = (
    "lstm",
    "deeponet",
    "patchtst",
    "convtimenet",
    "mambasl",
    "fkmad",
)


class _RandomForestObjectiveTrial(TrialWithCvAttrs, Protocol):
    def report(self, value: float, step: int) -> None: ...

    def should_prune(self) -> bool: ...


_ModelEntry = TypedDict(
    "_ModelEntry",
    {"class": type[object], "config": str, "kwargs": JsonObject},
)




class _Stage1DispatchKwargs(TypedDict):
    stage1_claim: NotRequired[bool]


class _FeatureVariantKwargs(TypedDict):
    feature_variant: NotRequired[str]


class _Args(argparse.Namespace):
    dataset: str = ""
    models: list[str] | None = None
    horizon: str = "h7"
    n_trials: int = 30
    device: str = "cuda"
    campaign_id: str | None = None
    preprocessing_profile: str | None = None
    evaluation_track: str | None = None
    output_dir: str = str(DEFAULT_HPO_OUTPUT_DIR)
    storage_dir: str | None = None
    skip_existing: bool = False
    force: bool = False
    no_summary: bool = False
    summary_only: bool = False
    trial_folds: int | None = None
    convergence_stop: bool = True
    resume: bool = False
    final_eval: bool = True
    runtime_shape_preflight: bool = False
    stage1_claim: bool = False
    stage1_segmented: bool = False
    feature_variant: str = "standard"
    campaign_root: Path | None = None
    segment_walltime_seconds: int | None = None
    max_segments: int | None = None
    segment_reserve_seconds: int = 900
    first_unit_reserve_seconds: int = 10800
    checkpoint_boundary: Literal['fold', 'trial'] = 'fold'
    segment_id: str | None = None
    admission_factor: float = 1.25


def _utc_campaign_id(prefix: str = "hpo") -> str:
    """Return a filesystem-safe UTC campaign id."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}"


def _load_model_manifest(path: Path = STAGE1_3W_MANIFEST) -> list[str]:
    """Load model names from a manifest, ignoring blanks and comments."""
    if not path.exists():
        return []
    models = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            models.append(line)
    return models


def _build_three_w_prediction_plan(
    repository_root: Path,
    protocol: ThreeWEnsembleProtocol,
) -> ThreeWProducerPlan:
    authority_dataset = ThreeWDataset(
        repository_root / "configs/data/3w.yaml",
        base_config=repository_root / "configs/base.yaml",
        cache_in_memory=False,
    )
    return build_three_w_split_authority(
        authority_dataset,
        protocol,
        dataset_config_sha256(repository_root),
    ).producer


def _resolve_3w_feature_variant(
    feature_variant: str,
) -> tuple[type, str]:
    """Map a feature variant to its dataset class and data config path.

    The variant vocabulary is the feature-cache registry's, so the HPO driver
    and the cache can never disagree about which config a name selects. A
    variant whose data config is absent (a retired variant) refuses with a
    typed error before any dataset work.

    The import is lazy: fixture subprocesses bind ``offshore_dl`` to the
    installed package before this module's ``sys.path`` prepend runs, so a
    top-level import would make this driver unimportable there.
    """
    from offshore_dl.data.feature_cache import FeatureCacheError, variant_spec

    spec = variant_spec(feature_variant)
    config_path = canonical_repository_root() / spec.config
    if not config_path.is_file():
        raise FeatureCacheError(
            f"data config for feature variant {spec.name!r} not found: "
            f"{config_path}"
        )
    dataset_class = getattr(_datasets_module, spec.dataset, None)
    if dataset_class is None:
        raise FeatureCacheError(
            f"dataset class {spec.dataset!r} for feature variant "
            f"{spec.name!r} is not available"
        )
    return dataset_class, spec.config


def _load_3w_feature_dataset_for_hpo(
    *,
    prediction_only: bool = False,
    feature_variant: str = "standard",
) -> ThreeWFeatureDataset:
    """Load 3W statistical features with an HPO-safe memory profile.

    HPO disables raw DataFrame retention while the wrapper streams compact
    profiled windows into its descriptor cache. Lifecycle release verifies and
    preserves compact profiled state required by later fold-local imputer fits;
    it clears only wrapped DataFrames, which are normally already absent here.
    """
    dataset_class, config_relative = _resolve_3w_feature_variant(feature_variant)
    kwargs: dict[str, Any] = {}
    if prediction_only and issubclass(dataset_class, ThreeWFeatureDataset):
        kwargs["prediction_only"] = True
    if prediction_only:
        root = canonical_repository_root()
        dataset = dataset_class(
            root / config_relative,
            base_config=root / "configs/base.yaml",
            cache_in_memory=False,
            **kwargs,
        )
    else:
        dataset = dataset_class(
            config_relative,
            cache_in_memory=False,
            **kwargs,
        )
    release = getattr(dataset, "release_inner_cache", None)
    if release is not None:
        release()
    return dataset




def _result_path(
    output_dir: Path,
    dataset: str,
    campaign_id: str | None,
    model_name: str,
    horizon: str | None = None,
    preprocessing_profile: str | None = None,
    evaluation_track: str | None = None,
) -> Path:
    """Path to a per-model result JSON."""
    model = _path_component(model_name, "model")
    checked_horizon = (
        _path_component(horizon, "horizon") if horizon is not None else None
    )
    suffix = (
        f"_{checked_horizon}"
        if dataset in {"ganymede", "spe_berg", "volve"}
        else ""
    )
    return (
        _result_dir(
            output_dir,
            dataset,
            campaign_id,
            preprocessing_profile=preprocessing_profile,
            evaluation_track=evaluation_track,
        )
        / f"{model}{suffix}.json"
    )


def _summary_path(
    output_dir: Path,
    dataset: str,
    campaign_id: str | None,
    preprocessing_profile: str | None = None,
    evaluation_track: str | None = None,
) -> Path:
    """Path to a campaign or legacy summary JSON."""
    if preprocessing_profile:
        _ = _path_component(preprocessing_profile, "preprocessing_profile")
    if evaluation_track:
        _ = _path_component(evaluation_track, "evaluation_track")
    if campaign_id:
        return (
            _result_dir(
                output_dir,
                dataset,
                campaign_id,
                preprocessing_profile=preprocessing_profile,
                evaluation_track=evaluation_track,
            )
            / "summary.json"
        )
    return output_dir / f"summary_{dataset}.json"




def _campaign_study_name(
    dataset: str,
    model_name: str,
    horizon: str | None = None,
    *,
    campaign_id: str | None = None,
    preprocessing_profile: str | None = None,
    evaluation_track: str | None = None,
) -> str:
    """Build an Optuna study/storage key scoped to campaign/profile/track."""
    parts = [dataset, model_name]
    if horizon:
        parts.append(horizon)
    for value in (campaign_id, preprocessing_profile, evaluation_track):
        safe = _storage_safe(value)
        if safe:
            parts.append(safe)
    return "_".join(parts)


is_complete_hpo_result = (
    is_claim_grade_hpo_result
)




def _configure_optuna_storage(
    cfg,
    storage_dir: str | Path | None,
    storage_key: str,
    *,
    resume: bool,
    force: bool,
) -> str | None:
    """Set a campaign-scoped SQLite storage path on the config."""
    if storage_dir is None:
        return None
    storage_path = Path(storage_dir)
    storage_path.mkdir(parents=True, exist_ok=True)
    db_path = storage_path / f"{storage_key}.db"
    if db_path.exists() and not resume and force:
        sqlite_paths = (
            db_path,
            db_path.with_suffix(".db-wal"),
            db_path.with_suffix(".db-shm"),
        )
        for path in sqlite_paths:
            if path.exists():
                path.unlink()
    elif db_path.exists() and not resume:
        raise FileExistsError(
            f"Optuna storage exists for {storage_key}: {db_path}. "
            "Pass --resume to continue it or --force to replace it."
        )
    storage_uri = f"sqlite:///{db_path}"
    OmegaConf.update(cfg, "optuna.storage", storage_uri, merge=True)
    return storage_uri


def _split_metadata(
    *,
    n_train: int,
    n_test: int,
    n_cv_folds: int,
    n_trial_folds: int | None = None,
) -> dict[str, int | str]:
    """Build common split metadata for result artifacts."""
    meta: dict[str, int | str] = {
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_cv_folds": int(n_cv_folds),
    }
    if n_trial_folds is not None:
        meta["n_trial_folds"] = int(n_trial_folds)
    return meta


def _cfg_get(node, key: str, default=None):
    """Read a key from an OmegaConf/dict/object without assuming shape."""
    if node is None:
        return default
    if isinstance(node, dict):
        return node.get(key, default)
    try:
        if key in node:
            return node[key]
    except (TypeError, KeyError, AttributeError):
        pass
    return getattr(node, key, default)


def _cfg_architecture_default(cfg, param_name: str):
    model_cfg = _cfg_get(cfg, "model")
    architecture = _cfg_get(model_cfg, "architecture")
    return _cfg_get(architecture, param_name, None)


def _is_missing_required_result_param(value) -> bool:
    return value in (None, "")


def _is_a3_single_branch_campaign(campaign_id: str | None) -> bool:
    return bool(campaign_id) and str(campaign_id).startswith(
        A3_SINGLE_BRANCH_CAMPAIGN_PREFIX
    )


def _reject_forbidden_a3_preprocessing(
    *,
    campaign_id: str | None,
    preprocessing_profile: str | None,
) -> None:
    if (
        _is_a3_single_branch_campaign(campaign_id)
        and preprocessing_profile == A2_DUAL_BRANCH_PROFILE
    ):
        msg = (
            "A3 single-branch HPO forbids "
            f"PREPROCESSING_PROFILE={A2_DUAL_BRANCH_PROFILE}"
        )
        raise ValueError(msg)


def _best_params_for_result(
    *,
    best_params: JsonObject,
    best_kwargs: JsonObject,
    required_params: tuple[str, ...] = (),
) -> JsonObject:
    result_params: JsonObject = dict(best_params)
    for param_name in required_params:
        if not _is_missing_required_result_param(result_params.get(param_name)):
            continue
        value = best_kwargs.get(param_name)
        if not _is_missing_required_result_param(value):
            result_params[param_name] = value
    return result_params


def _required_result_params(
    model_name: str,
    *,
    campaign_id: str | None = None,
    preprocessing_profile: str | None = None,
) -> tuple[str, ...]:
    required = list(A1_REQUIRED_RESULT_PARAMS.get(model_name, ()))
    if model_name == "fkmad" and preprocessing_profile == A2_DUAL_BRANCH_PROFILE:
        required.append("branch_mode")
    elif model_name == "fkmad" and _is_a3_single_branch_campaign(campaign_id):
        required.append("branch_mode")
    return tuple(required)


def _required_best_trial(result: HpoResult) -> int:
    best_trial = result.get("best_trial")
    if best_trial is None:
        raise ResultContractError(
            "missing_best_trial",
            "hpo.best_trial",
            "complete producer result requires selected trial identity",
        )
    return best_trial


def _forecast_cv_gap(cfg, dataset) -> int:
    """Resolve forecasting HPO embargo from the active dataset horizon."""
    data_cfg = _cfg_get(cfg, "data")
    forecasting_cfg = _cfg_get(data_cfg, "forecasting")
    policy = _cfg_get(data_cfg, "cv_gap_policy", "causal_horizon")
    explicit_gap = _cfg_get(data_cfg, "cv_gap", None)
    return int(
        resolve_cv_gap(
            policy,
            task="forecasting",
            input_window=int(getattr(dataset, "input_window", dataset[0][0].shape[0])),
            horizon=int(
                getattr(
                    dataset, "horizon", _cfg_get(forecasting_cfg, "default_horizon", 1)
                )
            ),
            dataset_gap=int(
                getattr(dataset, "gap", _cfg_get(forecasting_cfg, "gap", 0))
            ),
            explicit_gap=explicit_gap,
        )
    )




def _forecast_target_channel(dataset) -> int | None:
    if hasattr(dataset, "_target_col_idx"):
        return int(dataset._target_col_idx)
    return None


def _forecast_split_metadata(
    cfg,
    dataset,
    *,
    n_train: int,
    n_test: int,
    n_cv_folds: int,
    n_trial_folds: int | None = None,
) -> dict[str, int | str]:
    """Build forecasting split metadata with active horizon/gap policy."""
    data_cfg = _cfg_get(cfg, "data")
    policy = _cfg_get(data_cfg, "cv_gap_policy", "causal_horizon")
    gap = _forecast_cv_gap(cfg, dataset)
    meta = _split_metadata(
        n_train=n_train,
        n_test=n_test,
        n_cv_folds=n_cv_folds,
        n_trial_folds=n_trial_folds,
    )
    meta.update(
        {
            "cv_gap_policy": str(policy),
            "cv_gap": int(gap),
            "outer_gap": int(gap),
            "inner_gap": int(gap),
            "raw_row_embargo_mode": "target_rows_only"
            if str(policy) == "causal_horizon"
            else str(policy),
            "input_window": int(
                getattr(dataset, "input_window", dataset[0][0].shape[0])
            ),
            "horizon": int(getattr(dataset, "horizon", 0) or 0),
            "dataset_gap": int(getattr(dataset, "gap", 0) or 0),
        }
    )
    return meta


def _apply_best_params_to_final_eval(
    *,
    best_params: JsonObject,
    base_kwargs: JsonObject,
    cfg: DictConfig,
) -> JsonObject:
    """Apply selected HPO params consistently for final retraining/eval.

    ``BaseModel.configure_optimizers`` reads optimizer settings from config
    before falling back to model attributes, so final evaluation must mirror
    the trial-time routing in ``OptunaObjective`` for ``lr`` and
    ``weight_decay``.
    """
    from offshore_dl.training.optuna_utils import OptunaObjective

    final_kwargs: JsonObject = dict(base_kwargs)
    for param_name, value in best_params.items():
        if param_name in OptunaObjective.OPTIMIZER_PARAMS:
            final_kwargs[param_name] = value
            OmegaConf.update(cfg, f"training.{param_name}", value, merge=True)
            OmegaConf.update(cfg, f"model.training.{param_name}", value, merge=True)
        elif param_name in OptunaObjective.TRAINING_PARAMS:
            OmegaConf.update(cfg, f"training.{param_name}", value, merge=True)
            if param_name == "scheduler":
                OmegaConf.update(
                    cfg,
                    "model.training.scheduler",
                    value,
                    merge=True,
                )
        else:
            final_kwargs[param_name] = value

    # Translate branch_width → branch_hidden (list of 2)
    if "branch_width" in final_kwargs:
        width = final_kwargs.pop("branch_width")
        final_kwargs["branch_hidden"] = [width, width]

    input_norm_mode = _cfg_architecture_default(cfg, "input_norm_mode")
    if _is_missing_required_result_param(final_kwargs.get("input_norm_mode")):
        if not _is_missing_required_result_param(input_norm_mode):
            final_kwargs["input_norm_mode"] = input_norm_mode

    return final_kwargs




def _get_3w_models() -> dict[str, _ModelEntry]:
    """Build 3W model registry (lazy, imports PyTorch models)."""
    from offshore_dl.models.convtran import ConvTranModel

    deps = _load_pytorch_deps()
    models: dict[str, _ModelEntry] = {
        "convtran": {
            "class": ConvTranModel,
            "config": "configs/models/convtran.yaml",
            "kwargs": {
                "task": "classification",
                "n_vars": 27,
                "window_size": 14,
                "n_classes": 10,
            },
        },
        "lstm": {
            "class": deps["LSTMModel"],
            "config": "configs/models/lstm.yaml",
            "kwargs": {
                "task": "classification",
                "n_vars": 27,
                "window_size": 14,
                "n_classes": 10,
                "hidden_size": 256,
                "num_layers": 2,
                "dropout": 0.3,
                "bidirectional": True,
            },
        },
        "deeponet": {
            "class": deps["DeepONetModel"],
            "config": "configs/models/deeponet.yaml",
            "kwargs": {
                "task": "classification",
                "n_vars": 27,
                "window_size": 14,
                "n_classes": 10,
                "rank": 128,
                "branch_hidden": [128, 128],
                "dropout": 0.2,
            },
        },
        "patchtst": {
            "class": deps["PatchTSTModel"],
            "config": "configs/models/patchtst.yaml",
            "kwargs": {
                "task": "classification",
                "n_vars": 27,
                "window_size": 14,
                "n_classes": 10,
                "pretrained": False,
                "d_model": 256,
                "d_ff": 512,
                "n_heads": 8,
                "n_layers": 3,
                "patch_len": 7,
                "stride": 4,
                "dropout": 0.15,
            },
        },
    }
    if deps["FKMADModel"] is not None:
        models["fkmad"] = {
            "class": deps["FKMADModel"],
            "config": "configs/models/fkmad.yaml",
            "kwargs": {
                "task": "classification",
                "n_vars": 27,
                "window_size": 14,
                "n_classes": 10,
                "d_model": 128,
                "n_mamba_layers": 2,
                "dropout": 0.2,
            },
        }
    if deps["MambaSLModel"] is not None:
        models["mambasl"] = {
            "class": deps["MambaSLModel"],
            "config": "configs/models/mambasl.yaml",
            "kwargs": {
                "task": "classification",
                "n_vars": 27,
                "window_size": 14,
                "n_classes": 10,
                "d_model": 128,
                "d_state": 16,
                "d_conv": 4,
                "expand": 2,
                "d_ff": 256,
                "n_heads": 4,
                "dropout": 0.1,
            },
        }
    if deps["ConvTimeNetModel"] is not None:
        models["convtimenet"] = {
            "class": deps["ConvTimeNetModel"],
            "config": "configs/models/convtimenet.yaml",
            "kwargs": {
                "task": "classification",
                "n_vars": 27,
                "window_size": 14,
                "n_classes": 10,
                "d_model": 128,
                "d_ff": 256,
                "patch_size": 8,
                "patch_stride": 4,
                "dw_ks": [7, 13, 19],
                "dropout": 0.1,
                "pooling_tp": "max",
            },
        }
    return models


def _get_ganymede_models() -> dict[str, _ModelEntry]:
    """Build Ganymede model registry (lazy, imports PyTorch models)."""
    deps = _load_pytorch_deps()
    return {
        "lstm": {
            "class": deps["LSTMModel"],
            "config": "configs/models/lstm.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 63,
                "window_size": 30,
                "hidden_size": 256,
                "num_layers": 2,
                "dropout": 0.3,
                "bidirectional": True,
            },
        },
        "deeponet": {
            "class": deps["DeepONetModel"],
            "config": "configs/models/deeponet.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 63,
                "window_size": 30,
                "rank": 128,
                "branch_hidden": [128, 128],
                "dropout": 0.2,
            },
        },
        "patchtst": {
            "class": deps["PatchTSTModel"],
            "config": "configs/models/patchtst.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 63,
                "window_size": 30,
                "pretrained": False,
                "d_model": 256,
                "d_ff": 512,
                "n_heads": 8,
                "n_layers": 3,
                "patch_len": 8,
                "stride": 4,
                "dropout": 0.15,
            },
        },
        "tcn": {
            "class": deps["TCNModel"],
            "config": "configs/models/tcn.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 63,
                "window_size": 90,
                "n_channels": 128,
                "n_layers": 6,
                "kernel_size": 3,
                "dropout": 0.2,
            },
        },
    }


def _get_spe_berg_models() -> dict[str, _ModelEntry]:
    """Build SPE BERG model registry (lazy, imports PyTorch models)."""
    deps = _load_pytorch_deps()
    return {
        "lstm": {
            "class": deps["LSTMModel"],
            "config": "configs/models/lstm.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 67,
                "window_size": 90,
                "hidden_size": 256,
                "num_layers": 2,
                "dropout": 0.3,
                "bidirectional": True,
            },
        },
        "deeponet": {
            "class": deps["DeepONetModel"],
            "config": "configs/models/deeponet.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 67,
                "window_size": 90,
                "rank": 128,
                "branch_hidden": [128, 128],
                "dropout": 0.2,
            },
        },
        "patchtst": {
            "class": deps["PatchTSTModel"],
            "config": "configs/models/patchtst.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 67,
                "window_size": 90,
                "pretrained": False,
                "d_model": 256,
                "d_ff": 512,
                "n_heads": 8,
                "n_layers": 3,
                "patch_len": 8,
                "stride": 4,
                "dropout": 0.15,
            },
        },
        "tcn": {
            "class": deps["TCNModel"],
            "config": "configs/models/tcn.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 67,
                "window_size": 90,
                "n_channels": 128,
                "n_layers": 6,
                "kernel_size": 3,
                "dropout": 0.2,
            },
        },
    }


def _get_volve_models() -> dict[str, _ModelEntry]:
    """Build Volve model registry (lazy, imports PyTorch models).

    n_vars=73 (Volve has 73 feature columns), window_size=90.
    PatchTST requires target_channel=48 because BORE_OIL_VOL is at column index 48.
    """
    deps = _load_pytorch_deps()
    return {
        "lstm": {
            "class": deps["LSTMModel"],
            "config": "configs/models/lstm.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 73,
                "window_size": 90,
                "hidden_size": 256,
                "num_layers": 2,
                "dropout": 0.3,
                "bidirectional": True,
            },
        },
        "deeponet": {
            "class": deps["DeepONetModel"],
            "config": "configs/models/deeponet.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 73,
                "window_size": 90,
                "rank": 128,
                "branch_hidden": [128, 128],
                "dropout": 0.2,
            },
        },
        "patchtst": {
            "class": deps["PatchTSTModel"],
            "config": "configs/models/patchtst.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 73,
                "window_size": 90,
                "pretrained": False,
                "d_model": 256,
                "d_ff": 512,
                "n_heads": 8,
                "n_layers": 3,
                "patch_len": 8,
                "stride": 4,
                "dropout": 0.15,
                "target_channel": 48,
            },
        },
        "tcn": {
            "class": deps["TCNModel"],
            "config": "configs/models/tcn.yaml",
            "kwargs": {
                "task": "forecasting",
                "n_vars": 73,
                "window_size": 90,
                "n_channels": 128,
                "n_layers": 6,
                "kernel_size": 3,
                "dropout": 0.2,
            },
        },
    }


def model_search_space(config_path: str) -> JsonObject:
    model_cfg = OmegaConf.load(config_path)
    raw = OmegaConf.to_container(
        model_cfg.model.optuna_search_space,
        resolve=True,
    )
    parsed = parse_json_value(json.dumps(raw, allow_nan=False))
    if not is_json_object(parsed):
        raise ResultContractError(
            "invalid_search_space",
            config_path,
            "expected JSON object",
        )
    if model_cfg.model.get("name") == "convtran":
        from inspect import Parameter, signature

        from offshore_dl.models.convtran import ConvTranModel
        from offshore_dl.training.optuna_objective import OptunaObjective

        # ConvTran accepts **kwargs for compatibility but does not consume them.
        # Reject dead dimensions before Optuna starts, without changing other spaces.
        constructor_params = {
            name for name, parameter in signature(ConvTranModel).parameters.items()
            if parameter.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
        }
        supported = constructor_params | OptunaObjective.TRAINING_PARAMS
        unknown = set(parsed) - supported
        if unknown:
            raise ValueError(f"Unknown ConvTran search parameters: {sorted(unknown)}")
    return parsed


def model_architecture(config_path: str) -> JsonObject:
    model_cfg = OmegaConf.load(config_path)
    raw = OmegaConf.to_container(
        model_cfg.model.architecture,
        resolve=True,
    )
    parsed = parse_json_value(json.dumps(raw, allow_nan=False))
    if not is_json_object(parsed):
        raise ResultContractError(
            "invalid_model_architecture",
            config_path,
            "expected JSON object",
        )
    return parsed


def claim_three_w_model_kwargs(
    config: DictConfig,
    *,
    n_vars: int,
    window_size: int,
) -> JsonObject:
    raw_architecture = OmegaConf.to_container(
        config.model.architecture,
        resolve=True,
    )
    architecture = parse_json_value(
        json.dumps(raw_architecture, allow_nan=False)
    )
    if not is_json_object(architecture):
        raise ResultContractError(
            "invalid_model_architecture",
            "model.architecture",
            "expected JSON object",
        )
    configured_classes = architecture.get("n_classes")
    if configured_classes not in (None, len(CLASS_LABELS)):
        raise PredictionContractError(
            "class",
            "model.architecture.n_classes",
            str(configured_classes),
        )
    kwargs: JsonObject = dict(architecture)
    kwargs.update(
        {
            "task": "classification",
            "n_vars": n_vars,
            "window_size": window_size,
            "n_classes": len(CLASS_LABELS),
            "lr": config.model.training.lr,
            "weight_decay": config.model.training.weight_decay,
        }
    )
    return kwargs


def bind_three_w_runtime_shape(
    model_kwargs: JsonObject,
    *,
    n_vars: int,
    window_size: int,
) -> JsonObject:
    bound_kwargs = dict(model_kwargs)
    bound_kwargs.update({"n_vars": n_vars, "window_size": window_size})
    return bound_kwargs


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


@contextmanager
def _three_w_shape_preflight_models() -> Iterator[dict[str, _ModelEntry]]:
    entries = _get_3w_models()
    if all(name in entries for name in THREE_W_NEURAL_MODEL_NAMES):
        yield entries
        return
    if "mamba_ssm" in sys.modules or find_spec("mamba_ssm") is not None:
        yield entries
        return

    import torch
    from torch import nn

    class _ShapeOnlyMamba(nn.Module):
        def __init__(self, **_kwargs: float | bool | str | None) -> None:
            super().__init__()

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value

    class _MambaModule(ModuleType):
        Mamba: type[nn.Module] = _ShapeOnlyMamba

    def _shape_only_scan(
        *,
        u: torch.Tensor,
        **_kwargs: torch.Tensor | bool | None,
    ) -> torch.Tensor:
        return u

    class _ScanModule(ModuleType):
        selective_scan_fn = staticmethod(_shape_only_scan)

    mamba = _MambaModule("mamba_ssm")
    mamba.__path__ = []
    ops = ModuleType("mamba_ssm.ops")
    ops.__path__ = []
    scan = _ScanModule("mamba_ssm.ops.selective_scan_interface")
    dependency_modules = {
        "mamba_ssm": mamba,
        "mamba_ssm.ops": ops,
        "mamba_ssm.ops.selective_scan_interface": scan,
    }
    sys.modules.update(dependency_modules)
    try:
        yield _get_3w_models()
    finally:
        for module_name in (
            *dependency_modules,
            "offshore_dl.models.fkmad",
            "offshore_dl.models.mambasl",
        ):
            sys.modules.pop(module_name, None)


def run_three_w_runtime_shape_preflight() -> JsonObject:
    import torch
    from torch import nn

    _ = torch.manual_seed(42)
    with _three_w_shape_preflight_models() as entries:
        entries = dict(entries)
    missing = [name for name in THREE_W_NEURAL_MODEL_NAMES if name not in entries]
    if missing:
        raise ResultContractError(
            "shape_preflight_model_unavailable",
            "models",
            ",".join(missing),
        )

    synthetic = torch.randn(2, 14, 81)
    model_results: JsonObject = {}
    for model_name in THREE_W_NEURAL_MODEL_NAMES:
        entry = entries[model_name]
        model_kwargs = bind_three_w_runtime_shape(
            entry["kwargs"],
            n_vars=81,
            window_size=14,
        )
        model = entry["class"](**model_kwargs)
        match model:
            case nn.Module() as typed_model:
                pass
            case invalid_model:
                raise ResultContractError(
                    "shape_preflight_invalid_model",
                    model_name,
                    type(invalid_model).__name__,
                )
        match model_name:
            case "fkmad":
                typed_model.add_module(
                    "mamba_layers",
                    nn.ModuleList([nn.Identity()]),
                )
            case "mambasl":
                typed_model.add_module("mamba", nn.Identity())
            case "lstm" | "deeponet" | "patchtst" | "convtimenet":
                pass
            case unreachable:
                assert_never(unreachable)
        typed_model.eval()
        with torch.no_grad():
            output = typed_model(synthetic)
        output_shape: list[JsonValue] = [
            int(dimension) for dimension in output.shape
        ]
        finite = bool(torch.isfinite(output).all())
        if output_shape != [2, 10] or not finite:
            raise ResultContractError(
                "shape_preflight_forward_failed",
                model_name,
                f"shape={output_shape},finite={finite}",
            )
        model_result: JsonObject = {
            "finite": finite,
            "output_shape": output_shape,
        }
        model_results[model_name] = model_result
    return {
        "status": "pass",
        "input_shape": [2, 14, 81],
        "models": model_results,
    }


def _probability_rows(value: object, field: str) -> ProbabilityRows:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2:
        raise PredictionContractError(
            "type",
            field,
            "expected probability matrix",
        )
    return tuple(
        tuple(
            float(matrix[row_index, column_index])
            for column_index in range(matrix.shape[1])
        )
        for row_index in range(matrix.shape[0])
    )


def _strict_json_object(value: object, field: str) -> JsonObject:
    try:
        parsed = parse_json_value(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise PredictionContractError("type", field, str(error)) from error
    if not is_json_object(parsed):
        raise PredictionContractError("type", field, "expected JSON object")
    return parsed




# ═══════════════════════════════════════════════════════════════════
# 3W CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════


def _load_3w_trial_config(paths: tuple[str, ...], device: str, *, governed: bool) -> DictConfig:
    """One scientific configuration recipe for ordinary and segmented routes."""
    cfg = load_merged_config(*paths)
    cfg.training.max_epochs = 50
    cfg.training.batch_size = 64
    cfg.device = device
    cfg.training.scheduler = cfg.model.training.scheduler if governed else 'cosine'
    cfg.training.checkpoint_metric = 'f1_macro'
    cfg.training.checkpoint_mode = 'max'
    return cfg


def run_3w_hpo(
    model_name: str,
    n_trials: int,
    device: str,
    *,
    campaign_id: str | None = None,
    storage_dir: str | Path | None = None,
    resume: bool = False,
    force: bool = False,
    trial_folds: int | None = None,
    final_eval: bool = True,
    preprocessing_profile: str | None = None,
    prediction_plan: ThreeWProducerPlan | None = None,
    stage1_claim: bool = False,
    segment: SegmentRequest | None = None,
    final_publication: FinalPhasePublication | None = None,
    feature_variant: str = "standard",
) -> dict[str, object] | tuple[dict[str, object], ThreeWPredictionMaterial] | SegmentResult:
    """Run HPO for a 3W model, optionally through durable final publication."""
    if prediction_plan is not None and feature_variant != "standard":
        raise PredictionContractError(
            "feature_variant",
            model_name,
            "the governed 3W split authority binds configs/data/3w.yaml; "
            "a non-standard feature variant would record a standard dataset "
            "fingerprint",
        )
    if stage1_claim or segment is not None:
        require_stage1_protocol(
            Stage1ProtocolRequest(
                n_trials,
                trial_folds,
                final_eval,
                resume,
                force,
            )
        )
    from offshore_dl.training.optuna_utils import run_hpo

    _reject_forbidden_a3_preprocessing(
        campaign_id=campaign_id,
        preprocessing_profile=preprocessing_profile,
    )
    set_global_seed(42)

    entry: _ModelEntry
    if prediction_plan is None:
        entry = _get_3w_models()[model_name]
        model_class = entry["class"]
    else:
        spec = member_spec(model_name)
        model_class = load_registered_model_class(model_name)
        entry = {
            "class": model_class,
            "config": spec.config_relative_path,
            "kwargs": {},
        }
    config_path = entry["config"]
    if prediction_plan is not None:
        config_path = str(canonical_repository_root() / config_path)
    base_config_path = (
        str(canonical_repository_root() / "configs/base.yaml")
        if prediction_plan is not None
        else "configs/base.yaml"
    )
    _dataset_class, data_config_relative = _resolve_3w_feature_variant(
        feature_variant
    )
    data_config_path = (
        str(canonical_repository_root() / data_config_relative)
        if prediction_plan is not None
        else data_config_relative
    )
    data_config_sha256 = config_source_identity(
        canonical_repository_root(), data_config_relative
    ).sha256
    search_space = model_search_space(config_path)
    logger.info("  Search space: %s", list(search_space.keys()))

    cfg = _load_3w_trial_config(
        (base_config_path, data_config_path, config_path), device,
        governed=prediction_plan is not None,
    )
    study_name = _campaign_study_name(
        "3w",
        model_name,
        campaign_id=campaign_id,
        preprocessing_profile=preprocessing_profile,
    )
    storage_uri = _configure_optuna_storage(
        cfg,
        storage_dir,
        study_name,
        resume=resume or segment is not None,
        force=force,
    )
    if stage1_claim and storage_uri is None:
        raise Stage1ClaimError(
            "sqlite_required",
            "Stage-1 claim mode requires persistent SQLite storage",
        )
    stage1_optimization = (
        Stage1OptimizationRequest(
            storage_uri,
            OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True),
            n_trials,
            resume,
        )
        if stage1_claim
        else None
    )

    dataset_kwargs: dict[str, Any] = (
        {} if feature_variant == "standard" else {"feature_variant": feature_variant}
    )
    dataset = (
        _load_3w_feature_dataset_for_hpo(prediction_only=True, **dataset_kwargs)
        if prediction_plan is not None
        else _load_3w_feature_dataset_for_hpo(**dataset_kwargs)
    )
    logger.info("  3W loaded: %d samples", len(dataset))
    base_model_kwargs = (
        claim_three_w_model_kwargs(
            cfg,
            n_vars=int(dataset.n_vars),
            window_size=int(dataset.window_size),
        )
        if prediction_plan is not None
        else entry["kwargs"]
    )
    base_model_kwargs = bind_three_w_runtime_shape(
        base_model_kwargs,
        n_vars=int(dataset.n_vars),
        window_size=int(dataset.window_size),
    )

    # Holdout split for final evaluation
    if prediction_plan is None:
        labels = canonical_class_label_array(
            [dataset[i][1] for i in range(len(dataset))],
            "targets",
        )
        groups = canonical_instance_id_array(
            [dataset[i][2]["instance_id"] for i in range(len(dataset))]
        )
        holdout = HoldoutSplitter(
            test_ratio=0.2,
            mode="stratified_group",
            labels=labels,
            groups=groups,
        )
        train_pool, test_indices = holdout.split(len(dataset))
        pool_labels = labels[train_pool]
        pool_groups = groups[train_pool]
    else:
        train_pool = np.asarray(prediction_plan.training_indices, dtype=np.int64)
        test_indices = np.asarray(prediction_plan.heldout_indices, dtype=np.int64)
        pool_labels = np.asarray(
            prediction_plan.training_targets,
            dtype=np.int64,
        )
        pool_groups = np.asarray(
            [
                dataset.prediction_item(index)[1]["instance_id"]
                for index in prediction_plan.training_indices
            ],
            dtype=object,
        )
    logger.info("  Holdout: train=%d, test=%d", len(train_pool), len(test_indices))

    # Inner CV for HPO trials — needs labels/groups for stratified split
    from torch.utils.data import Subset

    train_dataset = Subset(
        dataset,
        [int(train_pool[index]) for index in range(len(train_pool))],
    )

    n_trial_folds = trial_folds or 5
    cv = StratifiedGroupKFoldSKLearn(
        n_folds=n_trial_folds,
        labels=pool_labels,
        groups=pool_groups,
        seed=42,
    )

    branch_mode = None
    if model_name == "fkmad":
        if preprocessing_profile == A2_DUAL_BRANCH_PROFILE:
            branch_mode = A2_BRANCH_MODE
        elif _is_a3_single_branch_campaign(campaign_id):
            branch_mode = A3_BRANCH_MODE

    def final_inputs(hpo_result: Mapping[str, object], trial_state: Mapping[str, object]) -> FinalPhaseInput:
        return FinalPhaseInput(evaluation=FinalEvaluationInput(
            model_name=model_name, model_class=model_class, dataset=dataset,
            config_paths=(base_config_path, data_config_path, config_path),
            base_model_kwargs=base_model_kwargs, hpo_result=hpo_result,
            trial_state=trial_state,
            train_pool=train_pool, test_indices=test_indices,
            pool_labels=pool_labels, pool_groups=pool_groups, device=device,
            n_trial_folds=n_trial_folds, apply_best_params=_apply_best_params_to_final_eval,
            required_result_params=_required_result_params(
                model_name, campaign_id=campaign_id, preprocessing_profile=preprocessing_profile,
            ),
            branch_mode=branch_mode, preprocessing_profile=preprocessing_profile,
            prediction_plan=prediction_plan, final_eval=final_eval,
            feature_variant=feature_variant,
            data_config_sha256=data_config_sha256,
        ), publication=final_publication)

    if segment is not None:
        from offshore_dl.training.optuna_objective import OptunaObjective
        assert stage1_optimization is not None
        contract = Stage1StudyContract.create(study_name, digest_of_text(stage1_optimization.config_yaml))
        objective = OptunaObjective(
            model_class=model_class, dataset=train_dataset, cv_strategy=cv,
            base_cfg=cfg, model_kwargs=base_model_kwargs, primary_metric='f1_macro',
            search_space=search_space, classification_preprocessing_profile=preprocessing_profile,
        )
        run = Stage1ClaimRun.parse(stage1_optimization, contract)
        with stage1_writer_lease(run):
            return run_segmented_stage1(
                study_name, run.storage_path, cfg, objective, contract, segment,
                direction='maximize', final_input=lambda result: final_inputs(_segment_hpo_result(result), result.state_fields),
            )

    hpo_result = run_hpo(
        model_class=model_class,
        dataset=train_dataset,
        cv_strategy=cv,
        cfg=cfg,
        model_kwargs=base_model_kwargs,
        primary_metric="f1_macro",
        search_space=search_space,
        n_trials=n_trials,
        study_name=study_name,
        direction="maximize",
        resume=resume,
        stage1_claim=stage1_optimization,
        classification_preprocessing_profile=preprocessing_profile,
    )

    logger.info(
        "  Best params: %s (value=%.4f, trials=%d)",
        hpo_result["best_params"],
        hpo_result["best_value"],
        hpo_result["n_trials_started_this_run"],
    )

    final_result = run_stage1_final_phase(
        final_inputs(hpo_result, copy_trial_state_fields(hpo_result)), resume=None, hooks=None
    )
    if final_result.prediction_material is None:
        return final_result.result
    return final_result.result, final_result.prediction_material


# ═══════════════════════════════════════════════════════════════════
# 3W CLASSIFICATION — SKLEARN MODELS (Random Forest, etc.)
# ═══════════════════════════════════════════════════════════════════


def _suggest_param(trial, name: str, spec: JsonObject):
    """Sample a hyperparameter from its YAML spec (replicates OptunaObjective._suggest)."""
    suggest_type = spec.get("type", "float")
    if suggest_type == "float":
        return trial.suggest_float(
            name,
            spec.get("low", 0.0001),
            spec.get("high", 0.1),
            log=spec.get("log", False),
        )
    elif suggest_type == "int":
        return trial.suggest_int(name, spec.get("low", 1), spec.get("high", 100))
    elif suggest_type == "categorical":
        return trial.suggest_categorical(name, spec.get("choices", []))
    else:
        msg = f"Unknown suggest type: {suggest_type!r}"
        raise ValueError(msg)


def run_3w_rf_hpo(
    n_trials: int,
    device: str,
    *,
    campaign_id: str | None = None,
    storage_dir: str | Path | None = None,
    resume: bool = False,
    force: bool = False,
    trial_folds: int | None = None,
    final_eval: bool = True,
    preprocessing_profile: str | None = None,
    prediction_plan: ThreeWProducerPlan | None = None,
    stage1_claim: bool = False,
    feature_variant: str = "standard",
) -> dict[str, object] | tuple[dict[str, object], ThreeWPredictionMaterial]:
    """Run sklearn Random Forest HPO for 3W classification.

    Custom Optuna objective: each trial samples RF hyperparameters from
    the YAML search space, runs 5-fold StratifiedGroupKFoldSKLearn inner CV,
    and maximizes mean f1_macro.  After the study completes, the best params
    are used to retrain on the full training pool and evaluate on held-out test.
    """
    if prediction_plan is not None and feature_variant != "standard":
        raise PredictionContractError(
            "feature_variant",
            "random_forest",
            "the governed 3W split authority binds configs/data/3w.yaml; "
            "a non-standard feature variant would record a standard dataset "
            "fingerprint",
        )
    if stage1_claim:
        require_stage1_protocol(
            Stage1ProtocolRequest(
                n_trials,
                trial_folds,
                final_eval,
                resume,
                force,
            )
        )
    registered_model_class: type[object] | None = None
    if prediction_plan is not None:
        registered_model_class = load_registered_model_class("random_forest")
        if (
            registered_model_class.__module__,
            registered_model_class.__qualname__,
        ) != ("sklearn.ensemble._forest", "RandomForestClassifier"):
            raise PredictionContractError(
                "model_class",
                "random_forest",
                "registered class differs from executable classifier",
            )

    _reject_forbidden_a3_preprocessing(
        campaign_id=campaign_id,
        preprocessing_profile=preprocessing_profile,
    )
    set_global_seed(42)

    repository_root = canonical_repository_root()
    rf_config_path = (
        repository_root / "configs/models/random_forest.yaml"
        if prediction_plan is not None
        else Path("configs/models/random_forest.yaml")
    )
    base_config_path = (
        repository_root / "configs/base.yaml"
        if prediction_plan is not None
        else Path("configs/base.yaml")
    )
    _dataset_class, data_config_relative = _resolve_3w_feature_variant(
        feature_variant
    )
    data_config_path = (
        repository_root / data_config_relative
        if prediction_plan is not None
        else Path(data_config_relative)
    )
    data_config_sha256 = config_source_identity(
        repository_root, data_config_relative
    ).sha256
    search_space = model_search_space(str(rf_config_path))
    base_arch = model_architecture(str(rf_config_path))
    logger.info("  RF search space: %s", list(search_space.keys()))

    # Load dataset and extract numpy arrays
    dataset_kwargs: dict[str, Any] = (
        {} if feature_variant == "standard" else {"feature_variant": feature_variant}
    )
    dataset = (
        _load_3w_feature_dataset_for_hpo(prediction_only=True, **dataset_kwargs)
        if prediction_plan is not None
        else _load_3w_feature_dataset_for_hpo(**dataset_kwargs)
    )
    n = len(dataset)
    logger.info("  3W loaded: %d samples", n)

    first_features = (
        dataset.prediction_item(0)[0]
        if prediction_plan is not None
        else dataset[0][0]
    )
    n_features = first_features.shape[0]  # window_size (14)
    n_sensors = first_features.shape[1]  # 27
    flat_dim = n_features * n_sensors

    X_all = np.empty((n, flat_dim), dtype=np.float32)
    raw_event_instance_ids = np.empty(n, dtype=object)
    for i in range(n):
        if prediction_plan is not None:
            x, metadata = dataset.prediction_item(i)
        else:
            x, _target, metadata = dataset[i]
        X_all[i] = x.numpy().reshape(-1)
        raw_event_instance_ids[i] = metadata["instance_id"]

    event_instance_ids = canonical_instance_id_array(raw_event_instance_ids)

    if prediction_plan is not None:
        canonical_instance_ids = canonical_instance_id_array(
            prediction_plan.instance_ids_by_index
        )
        if not np.array_equal(event_instance_ids, canonical_instance_ids):
            raise ValueError("dataset instance IDs differ from prediction plan")
        event_instance_ids = canonical_instance_ids

    Y_test = None
    if prediction_plan is None:
        Y_all = canonical_class_label_array(
            [dataset[i][1] for i in range(n)],
            "targets",
        )
        labels = Y_all.copy()
        groups = event_instance_ids
        holdout = HoldoutSplitter(
            test_ratio=0.2,
            mode="stratified_group",
            labels=labels,
            groups=groups,
        )
        train_pool, test_indices = holdout.split(n)
        Y_train_pool = Y_all[train_pool]
        Y_test = Y_all[test_indices]
        pool_labels = labels[train_pool]
        pool_groups = groups[train_pool]
    else:
        train_pool = np.asarray(prediction_plan.training_indices, dtype=np.int64)
        test_indices = np.asarray(prediction_plan.heldout_indices, dtype=np.int64)
        Y_train_pool = np.asarray(
            prediction_plan.training_targets,
            dtype=np.int64,
        )
        pool_labels = Y_train_pool.copy()
        pool_groups = event_instance_ids[train_pool]
    logger.info("  Holdout: train=%d, test=%d", len(train_pool), len(test_indices))

    X_train_pool = X_all[train_pool]
    X_test = X_all[test_indices]

    # Inner CV for trials
    n_trial_folds = trial_folds or 5
    inner_cv = StratifiedGroupKFoldSKLearn(
        n_folds=n_trial_folds,
        labels=pool_labels,
        groups=pool_groups,
        seed=42,
    )
    inner_splits = inner_cv.get_splits(len(train_pool))
    if prediction_plan is None:
        final_cv = StratifiedGroupKFoldSKLearn(
            n_folds=5,
            labels=pool_labels,
            groups=pool_groups,
            seed=42,
        )
        final_splits = final_cv.get_splits(len(train_pool))
    else:
        local_offset = {
            global_index: offset
            for offset, global_index in enumerate(prediction_plan.training_indices)
        }
        final_splits = [
            (
                np.asarray(
                    [local_offset[index] for index in fold.training_indices],
                    dtype=np.int64,
                ),
                np.asarray(
                    [local_offset[index] for index in fold.validation_indices],
                    dtype=np.int64,
                ),
            )
            for fold in prediction_plan.folds
        ]

    # Optuna objective
    def objective(trial: _RandomForestObjectiveTrial) -> float:
        reset_trial_metric_attrs(trial)
        params: JsonObject = {}
        for name, spec in search_space.items():
            if not is_json_object(spec):
                raise ResultContractError(
                    "invalid_random_forest_search_space",
                    name,
                    "expected JSON object",
                )
            params[name] = _suggest_param(trial, name, spec)
        # Merge sampled params with base architecture defaults
        params_value = parse_json_value(json.dumps(params, allow_nan=False))
        if not is_json_object(params_value):
            raise ResultContractError(
                "invalid_random_forest_trial_params",
                "study.trial.params",
                "expected JSON object",
            )
        rf_payload: JsonObject = dict(base_arch)
        rf_payload.update(params_value)
        rf_kwargs = _random_forest_kwargs(rf_payload)

        fold_results: list[FoldResult] = []
        for local_train, local_val in inner_splits:
            X_tr, Y_tr = X_train_pool[local_train], Y_train_pool[local_train]
            X_va, Y_va = X_train_pool[local_val], Y_train_pool[local_val]

            fold_evaluation = fit_evaluate_random_forest_classification(
                rf_kwargs,
                X_tr,
                Y_tr,
                X_va,
                ClassificationObservations(
                    targets=Y_va,
                    class_labels=CLASS_LABELS,
                    instance_ids=pool_groups[local_val],
                ),
            )
            metrics: JsonObject = dict(fold_evaluation.metrics)
            fold_results.append({"metrics": metrics})

        canonical_folds = optuna_objective_metric.canonicalize_objective_folds(
            fold_results
        )
        coverage = optuna_objective_metric.complete_fold_coverage(
            n_trial_folds, None, len(canonical_folds)
        )
        aggregate_stage = (
            AggregateStage.COMPLETE
            if coverage.observed_fold_count == coverage.planned_fold_count
            else AggregateStage.PARTIAL
        )
        cv_agg = store_trial_metric_snapshot(
            trial,
            canonical_folds,
            TrialMetricContext(
                primary_metric="f1_macro",
                planned_fold_count=coverage.planned_fold_count,
                aggregate_stage=aggregate_stage,
            ),
        )

        try:
            value = optuna_objective_metric.declared_objective_value(
                "f1_macro", cv_agg, coverage
            )
        except optuna.TrialPruned as error:
            trial.set_user_attr("objective_unavailable_reason", str(error))
            if coverage.observed_fold_count == coverage.planned_fold_count:
                set_trial_aggregate_stage(trial, AggregateStage.PRUNED)
            raise

        trial.report(value, step=coverage.observed_fold_count - 1)
        if trial.should_prune():
            set_trial_aggregate_stage(trial, AggregateStage.PRUNED)
            raise optuna.TrialPruned(
                f"RF trial pruned after fold {coverage.observed_fold_count}"
            )
        return value

    # Create study and run optimization
    cfg = load_merged_config(
        base_config_path,
        data_config_path,
        rf_config_path,
    )
    study_name = (
        f"3w_random_forest_{campaign_id}" if campaign_id else "3w_random_forest"
    )
    storage_uri = _configure_optuna_storage(
        cfg,
        storage_dir,
        study_name,
        resume=resume,
        force=force,
    )
    stage1_optimization = (
        Stage1OptimizationRequest(
            storage_uri,
            OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True),
            n_trials,
            resume,
        )
        if stage1_claim
        else None
    )
    from offshore_dl.training.optuna_utils import (
        HpoTrialStateFields,
        aggregate_cv_fold_metrics,
        attribute_objective_to_invocation,
        create_study,
        start_optuna_invocation,
        trial_state_accounting,
        trial_metric_summaries,
    )

    study = create_study(
        cfg,
        study_name=study_name,
        direction="maximize",
        load_if_exists=resume or stage1_claim,
    )

    def run_attributed_optimization() -> HpoTrialStateFields:
        invocation = start_optuna_invocation(study)
        study.optimize(
            attribute_objective_to_invocation(objective, invocation),
            n_trials=n_trials,
        )
        return trial_state_accounting(study, invocation).serialized_fields()

    if stage1_optimization is not None:
        state_fields = run_stage1_optimization(
            study,
            objective,
            stage1_claim_run(study, stage1_optimization),
        )
    else:
        state_fields = run_attributed_optimization()
    trial_summaries = trial_metric_summaries(study)
    _ = parse_complete_trial_evidence(
        parse_json_value(json.dumps(trial_summaries, allow_nan=False)),
        "f1_macro",
    )
    best_trial = study.best_trial
    best_value = best_trial.value
    if best_value is None:
        raise HpoClaimContractError(
            "missing_best_trial_value",
            "study.best_trial.value",
            "claim-grade COMPLETE trial must have a finite value",
        )
    best_params_value = parse_json_value(
        json.dumps(best_trial.params, allow_nan=False)
    )
    if not is_json_object(best_params_value):
        raise HpoClaimContractError(
            "invalid_best_trial_params",
            "study.best_trial.params",
            "claim-grade COMPLETE trial params must be a JSON object",
        )
    best_params = best_params_value
    logger.info(
        "  Best params: %s (f1_macro=%.4f, trials=%d)",
        best_params,
        best_value,
        state_fields["n_trials_started_this_run"],
    )

    # ── Final evaluation with best params ──
    final_kwargs: JsonObject = dict(base_arch)
    final_kwargs.update(best_params)
    final_rf_kwargs = _random_forest_kwargs(final_kwargs)
    split_metadata = _split_metadata(
        n_train=len(train_pool),
        n_test=len(test_indices),
        n_cv_folds=len(final_splits),
        n_trial_folds=n_trial_folds,
    )
    if not final_eval:
        logger.warning(
            "  Final evaluation disabled; artifact will not validate as complete"
        )
        diagnostic_result: dict[str, object] = {
            "hpo": {
                "best_params": best_params,
                "best_value": best_value,
                **state_fields,
                "trials": trial_summaries,
            },
            "selection_metric": "f1_macro",
            "checkpoint_metric": "not_applicable_sklearn",
            "test_metrics": {},
            "cv_aggregate": {},
            "cv_fold_results": [],
            "split_metadata": split_metadata,
            "baseline_kwargs": base_arch,
            "best_kwargs": final_kwargs,
            "feature_variant": feature_variant,
            "data_config_sha256": data_config_sha256,
        }
        return diagnostic_result

    # Setup MLflow
    mlflow = None
    try:
        import mlflow as _mlflow

        _mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "mlruns"))
        _mlflow.set_experiment("3w-random-forest-hpo")
        mlflow = _mlflow
    except Exception as exc:
        logger.warning(
            "  MLflow unavailable for RF final eval (%s); continuing without tracking",
            exc,
        )

    if mlflow:
        mlflow.start_run(run_name="rf_hpo_best_retrain")
        mlflow.log_params({k: str(v) for k, v in best_params.items()})
        mlflow.log_metric("hpo_best_f1_macro", best_value)

    # Inner CV with best params for cv_aggregate
    cv_fold_results = []
    prediction_folds: list[FoldValidationPrediction] = []
    for fold_idx, (local_train, local_val) in enumerate(final_splits):
        X_tr, Y_tr = X_train_pool[local_train], Y_train_pool[local_train]
        X_va, Y_va = X_train_pool[local_val], Y_train_pool[local_val]

        fold_evaluation = fit_evaluate_random_forest_classification(
            final_rf_kwargs,
            X_tr,
            Y_tr,
            X_va,
            ClassificationObservations(
                targets=Y_va,
                class_labels=CLASS_LABELS,
                instance_ids=pool_groups[local_val],
            ),
        )
        fold_output = fold_evaluation.inference
        raw_probs = fold_output.scores.values
        if prediction_plan is not None:
            columns = fold_output.scores.column_labels
            probability_rows = preserve_probability_columns(
                _probability_rows(raw_probs, "validation_probabilities"),
                columns,
            )
            validation_indices = prediction_plan.folds[fold_idx].validation_indices
            prediction_folds.append(
                sorted_fold_prediction(
                    fold_idx,
                    tuple(
                        prediction_plan.sample_ids_by_index[index]
                        for index in validation_indices
                    ),
                    tuple(
                        int(Y_va[index])
                        for index in range(len(Y_va))
                    ),
                    probability_rows,
                    columns,
                    tuple(
                        prediction_plan.instance_ids_by_index[index]
                        for index in validation_indices
                    ),
                )
            )
        metrics = parse_metric_json_object(
            json.dumps(fold_evaluation.metrics, allow_nan=False)
        )
        cv_fold_results.append({"fold_idx": fold_idx, "metrics": metrics})
        if mlflow:
            metric_payload = parse_metric_json_object(
                json.dumps(metrics, allow_nan=False)
            )
            f1 = read_direct_metric(metric_payload, "f1_macro")
            if f1.available and f1.value is not None:
                mlflow.log_metric(f"cv_fold_{fold_idx}_f1_macro", f1.value)

    cv_agg = aggregate_cv_fold_metrics(cv_fold_results)

    # Retrain on full pool → held-out test
    if prediction_plan is None:
        if Y_test is None:
            raise PredictionContractError(
                "targets",
                "random_forest",
                "ordinary heldout targets are unavailable",
            )
        evaluation_targets = Y_test
    else:
        evaluation_targets = canonical_class_label_array(
            [
                dataset.target_item(index)
                for index in prediction_plan.heldout_indices
            ],
            "targets",
        )
    test_observations = ClassificationObservations(
        targets=evaluation_targets,
        class_labels=CLASS_LABELS,
        instance_ids=event_instance_ids[test_indices],
    )
    test_evaluation = fit_evaluate_random_forest_classification(
        final_rf_kwargs,
        X_train_pool,
        Y_train_pool,
        X_test,
        test_observations,
    )
    test_output = test_evaluation.inference
    raw_test_probs = test_output.scores.values
    test_probability_rows: ProbabilityRows | None = None
    if prediction_plan is not None:
        test_probability_rows = preserve_probability_columns(
            _probability_rows(raw_test_probs, "test_probabilities"),
            test_output.scores.column_labels,
        )
    test_metrics = parse_metric_json_object(
        json.dumps(test_evaluation.metrics, allow_nan=False)
    )
    test_metric_payload = parse_metric_json_object(
        json.dumps(test_metrics, allow_nan=False)
    )

    if mlflow:
        for name in ("accuracy", "f1_macro", "f1_weighted", "auc_pr", "edr"):
            metric = read_direct_metric(test_metric_payload, name)
            if metric.available and metric.value is not None:
                mlflow.log_metric(f"test_{name}", metric.value)
        mlflow.end_run()

    metric_str = format_direct_metrics(
        test_metric_payload,
        ("accuracy", "f1_macro", "f1_weighted", "auc_pr", "edr"),
        precision=4,
    )
    logger.info("  RF HPO final — TEST: %s", metric_str)

    result: dict[str, object] = {
        "hpo": {
            "best_trial": best_trial.number,
            "best_params": best_params,
            "best_value": best_value,
            **state_fields,
            "trials": trial_summaries,
        },
        "test_metrics": test_metrics,
        "test_instance_ids": event_instance_ids[test_indices].tolist(),
        "cv_aggregate": cv_agg,
        "cv_fold_results": cv_fold_results,
        "selection_metric": "f1_macro",
        "checkpoint_metric": "not_applicable_sklearn",
        "split_metadata": split_metadata,
        "baseline_kwargs": base_arch,
        "best_kwargs": final_kwargs,
        "feature_variant": feature_variant,
        "data_config_sha256": data_config_sha256,
    }
    if prediction_plan is None:
        return result
    if test_probability_rows is None or registered_model_class is None:
        raise PredictionContractError(
            "prediction_material",
            "random_forest",
            "claim prediction evidence was not retained",
        )
    heldout, heldout_targets = sorted_heldout_prediction_with_targets(
        tuple(
            prediction_plan.sample_ids_by_index[index]
            for index in prediction_plan.heldout_indices
        ),
        tuple(
            int(evaluation_targets[index])
            for index in range(len(evaluation_targets))
        ),
        test_probability_rows,
        test_output.scores.column_labels,
        tuple(
            prediction_plan.instance_ids_by_index[index]
            for index in prediction_plan.heldout_indices
        ),
    )
    material = ThreeWPredictionMaterial(
        tuple(prediction_folds),
        heldout,
        heldout_targets,
    )
    snapshot = build_effective_execution_snapshot(
        member_spec("random_forest"),
        cfg,
        best_params,
        final_kwargs,
        repository_root=repository_root,
    )
    result["effective_execution"] = effective_execution_payload(snapshot)
    return result, material


# ═══════════════════════════════════════════════════════════════════
# GANYMEDE FORECASTING (PyTorch models)
# ═══════════════════════════════════════════════════════════════════


def run_ganymede_hpo(
    model_name: str,
    horizon: str,
    n_trials: int,
    device: str,
    *,
    campaign_id: str | None = None,
    storage_dir: str | Path | None = None,
    resume: bool = False,
    force: bool = False,
    preprocessing_profile: str | None = None,
    evaluation_track: str | None = None,
    final_eval: bool = True,
    trial_folds: int | None = None,
    convergence_stop: bool = True,
) -> dict[str, object]:
    """Run HPO for a Ganymede model at a specific horizon."""
    from offshore_dl.training.experiment import ExperimentRunner
    from offshore_dl.training.optuna_utils import run_hpo

    started = time.perf_counter()
    set_global_seed(42)

    GANYMEDE_MODELS = _get_ganymede_models()
    entry = GANYMEDE_MODELS[model_name]

    cfg = load_merged_config(
        "configs/base.yaml", "configs/data/ganymede.yaml", entry["config"]
    )
    search_space = forecasting_search_space(
        entry["config"],
        model_name,
        window_size=int(cfg.data.forecasting.input_window),
    )
    cfg.training.max_epochs = 50
    cfg.training.batch_size = 32
    cfg.device = device
    cfg.training.scheduler = "cosine"
    study_name = _campaign_study_name(
        "ganymede",
        model_name,
        horizon,
        campaign_id=campaign_id,
        preprocessing_profile=preprocessing_profile,
        evaluation_track=evaluation_track,
    )
    _ = _configure_optuna_storage(
        cfg,
        storage_dir,
        study_name,
        resume=resume,
        force=force,
    )

    dataset_started = time.perf_counter()
    horizon_days = int(horizon.replace("h", ""))
    dataset = GanymedeDataset(
        "configs/data/ganymede.yaml",
        horizon=horizon_days,
        filter_shutdowns=track_filter_shutdowns(evaluation_track),
    )
    logger.info("  Ganymede %s loaded: %d samples", horizon, len(dataset))
    dataset_build_s = time.perf_counter() - dataset_started
    groups = np.array([well_idx for well_idx, _ in dataset._samples], dtype=np.int32)
    cv_gap = _forecast_cv_gap(cfg, dataset)
    model_kwargs = _forecast_model_kwargs(
        entry["kwargs"],
        dataset[0][0].shape,
        horizon_days,
        target_channel=_forecast_target_channel(dataset),
    )

    # Temporal holdout
    holdout = GroupedTemporalHoldoutSplitter(test_ratio=0.2, groups=groups, gap=cv_gap)
    train_pool, test_indices = holdout.split(len(dataset))

    # Inner CV for HPO
    n_trial_folds = trial_folds or 3
    cv = GroupedExpandingWindowCV(
        groups=groups[train_pool], n_splits=n_trial_folds, gap=cv_gap
    )

    train_dataset = forecasting_hpo_subset.ForecastingTrainPoolSubset(
        dataset, train_pool.tolist()
    )

    setup_s = time.perf_counter() - started - dataset_build_s
    hpo_result = run_hpo(
        model_class=entry["class"],
        dataset=train_dataset,
        cv_strategy=cv,
        cfg=cfg,
        model_kwargs=model_kwargs,
        primary_metric="mae",
        search_space=search_space,
        n_trials=n_trials,
        study_name=study_name,
        resume=resume,
        forecasting_preprocessing_profile=preprocessing_profile,
        convergence_stop=convergence_stop,
    )

    logger.info(
        "  Best params: %s (value=%.4f)",
        hpo_result["best_params"],
        hpo_result["best_value"],
    )

    final_eval_started = time.perf_counter()
    # Final evaluation with best params
    best_kwargs = dict(model_kwargs)
    best_cfg = load_merged_config(
        "configs/base.yaml", "configs/data/ganymede.yaml", entry["config"]
    )
    best_cfg.training.max_epochs = 50  # same as HPO trials — lr schedule must match
    best_cfg.training.batch_size = 32
    best_cfg.device = device
    best_cfg.training.scheduler = "cosine"

    best_kwargs = _apply_best_params_to_final_eval(
        best_params=hpo_result["best_params"],
        base_kwargs=best_kwargs,
        cfg=best_cfg,
    )

    nested_result = None
    if final_eval:
        final_cv = GroupedExpandingWindowCV(groups=groups, n_splits=3, gap=cv_gap)
        runner = ExperimentRunner(
            model_class=entry["class"],
            dataset=dataset,
            cv_strategy=final_cv,
            cfg=best_cfg,
            model_kwargs=best_kwargs,
            forecasting_preprocessing_profile=preprocessing_profile,
        )
        nested_result = runner.run_nested(
            train_pool=train_pool,
            test_indices=test_indices,
            use_mlflow=True,
        )

    final_eval_s = time.perf_counter() - final_eval_started if final_eval else 0.0
    hpo_timing = hpo_result.get("timing", {})
    return {
        "timing": {
            "setup_s": setup_s + hpo_timing.get("setup_s", 0.0),
            "dataset_build_s": dataset_build_s,
            "trial_fit_s": hpo_timing.get("trial_fit_s", []),
            "final_eval_s": final_eval_s,
            "total_s": time.perf_counter() - started,
        },
        "hpo": {
            "best_trial": _required_best_trial(hpo_result),
            "best_params": hpo_result["best_params"],
            "best_value": hpo_result["best_value"],
            **copy_trial_state_fields(hpo_result),
            **{key: hpo_result[key] for key in ("n_trials_requested", "converged_early")
               if key in hpo_result},
            "trials": hpo_result.get("trials", []),
            "search_space": search_space,
            "search_space_sha256": search_space_sha256(search_space),
            **train_dataset.imputer_fit_metadata(),
        },
        "selection_metric": "mae",
        "checkpoint_metric": str(
            _cfg_get(best_cfg.training, "checkpoint_metric", "val_loss")
        ),
        "final_eval": final_eval,
        "test_metrics": nested_result["test_metrics"] if nested_result is not None else {},
        "cv_aggregate": nested_result["cv_aggregate"] if nested_result is not None else {},
        "split_metadata": _forecast_split_metadata(
            cfg,
            dataset,
            n_train=len(train_pool),
            n_test=len(test_indices),
            n_cv_folds=(
                nested_result.get("n_cv_folds", 0) if nested_result is not None else 0
            ),
            n_trial_folds=n_trial_folds,
        ),
        "baseline_kwargs": model_kwargs,
        "best_kwargs": best_kwargs,
    }


# ═══════════════════════════════════════════════════════════════════
# SPE BERG FORECASTING (PyTorch models)
# ═══════════════════════════════════════════════════════════════════


def run_spe_berg_hpo(
    model_name: str,
    horizon: str,
    n_trials: int,
    device: str,
    *,
    campaign_id: str | None = None,
    storage_dir: str | Path | None = None,
    resume: bool = False,
    force: bool = False,
    preprocessing_profile: str | None = None,
    evaluation_track: str | None = None,
    final_eval: bool = True,
    trial_folds: int | None = None,
    convergence_stop: bool = True,
) -> dict[str, object]:
    """Run HPO for a SPE BERG model at a specific horizon."""
    from offshore_dl.training.experiment import ExperimentRunner
    from offshore_dl.training.optuna_utils import run_hpo

    started = time.perf_counter()
    set_global_seed(42)

    SPE_BERG_MODELS = _get_spe_berg_models()
    entry = SPE_BERG_MODELS[model_name]

    cfg = load_merged_config(
        "configs/base.yaml", "configs/data/spe_berg.yaml", entry["config"]
    )
    search_space = forecasting_search_space(
        entry["config"],
        model_name,
        window_size=int(cfg.data.forecasting.input_window),
    )
    cfg.training.max_epochs = 50
    cfg.training.batch_size = 32
    cfg.device = device
    cfg.training.scheduler = "cosine"
    study_name = _campaign_study_name(
        "spe_berg",
        model_name,
        horizon,
        campaign_id=campaign_id,
        preprocessing_profile=preprocessing_profile,
        evaluation_track=evaluation_track,
    )
    _ = _configure_optuna_storage(
        cfg,
        storage_dir,
        study_name,
        resume=resume,
        force=force,
    )

    dataset_started = time.perf_counter()
    horizon_days = int(horizon.replace("h", ""))
    dataset = SPEBergDataset(
        "configs/data/spe_berg.yaml",
        horizon=horizon_days,
        filter_shutdowns=track_filter_shutdowns(evaluation_track),
    )
    logger.info("  SPE BERG %s loaded: %d samples", horizon, len(dataset))
    dataset_build_s = time.perf_counter() - dataset_started
    groups = np.array([well_idx for well_idx, _ in dataset._samples], dtype=np.int32)
    cv_gap = _forecast_cv_gap(cfg, dataset)
    model_kwargs = _forecast_model_kwargs(
        entry["kwargs"],
        dataset[0][0].shape,
        horizon_days,
        target_channel=_forecast_target_channel(dataset),
    )

    # Temporal holdout
    holdout = GroupedTemporalHoldoutSplitter(test_ratio=0.2, groups=groups, gap=cv_gap)
    train_pool, test_indices = holdout.split(len(dataset))

    # Inner CV for HPO
    n_trial_folds = trial_folds or 3
    cv = GroupedExpandingWindowCV(
        groups=groups[train_pool], n_splits=n_trial_folds, gap=cv_gap
    )

    train_dataset = forecasting_hpo_subset.ForecastingTrainPoolSubset(
        dataset, train_pool.tolist()
    )

    setup_s = time.perf_counter() - started - dataset_build_s
    hpo_result = run_hpo(
        model_class=entry["class"],
        dataset=train_dataset,
        cv_strategy=cv,
        cfg=cfg,
        model_kwargs=model_kwargs,
        primary_metric="mae",
        search_space=search_space,
        n_trials=n_trials,
        study_name=study_name,
        resume=resume,
        forecasting_preprocessing_profile=preprocessing_profile,
        convergence_stop=convergence_stop,
    )

    logger.info(
        "  Best params: %s (value=%.4f)",
        hpo_result["best_params"],
        hpo_result["best_value"],
    )

    final_eval_started = time.perf_counter()
    # Final evaluation with best params
    best_kwargs = dict(model_kwargs)
    best_cfg = load_merged_config(
        "configs/base.yaml", "configs/data/spe_berg.yaml", entry["config"]
    )
    best_cfg.training.max_epochs = 50  # same as HPO trials — lr schedule must match
    best_cfg.training.batch_size = 32
    best_cfg.device = device
    best_cfg.training.scheduler = "cosine"

    best_kwargs = _apply_best_params_to_final_eval(
        best_params=hpo_result["best_params"],
        base_kwargs=best_kwargs,
        cfg=best_cfg,
    )

    nested_result = None
    if final_eval:
        final_cv = GroupedExpandingWindowCV(groups=groups, n_splits=3, gap=cv_gap)
        runner = ExperimentRunner(
            model_class=entry["class"],
            dataset=dataset,
            cv_strategy=final_cv,
            cfg=best_cfg,
            model_kwargs=best_kwargs,
            forecasting_preprocessing_profile=preprocessing_profile,
        )
        nested_result = runner.run_nested(
            train_pool=train_pool,
            test_indices=test_indices,
            use_mlflow=True,
        )

    final_eval_s = time.perf_counter() - final_eval_started if final_eval else 0.0
    hpo_timing = hpo_result.get("timing", {})
    return {
        "timing": {
            "setup_s": setup_s + hpo_timing.get("setup_s", 0.0),
            "dataset_build_s": dataset_build_s,
            "trial_fit_s": hpo_timing.get("trial_fit_s", []),
            "final_eval_s": final_eval_s,
            "total_s": time.perf_counter() - started,
        },
        "hpo": {
            "best_trial": _required_best_trial(hpo_result),
            "best_params": hpo_result["best_params"],
            "best_value": hpo_result["best_value"],
            **copy_trial_state_fields(hpo_result),
            **{key: hpo_result[key] for key in ("n_trials_requested", "converged_early")
               if key in hpo_result},
            "trials": hpo_result.get("trials", []),
            "search_space": search_space,
            "search_space_sha256": search_space_sha256(search_space),
            **train_dataset.imputer_fit_metadata(),
        },
        "selection_metric": "mae",
        "checkpoint_metric": str(
            _cfg_get(best_cfg.training, "checkpoint_metric", "val_loss")
        ),
        "final_eval": final_eval,
        "test_metrics": nested_result["test_metrics"] if nested_result is not None else {},
        "cv_aggregate": nested_result["cv_aggregate"] if nested_result is not None else {},
        "split_metadata": _forecast_split_metadata(
            cfg,
            dataset,
            n_train=len(train_pool),
            n_test=len(test_indices),
            n_cv_folds=(
                nested_result.get("n_cv_folds", 0) if nested_result is not None else 0
            ),
            n_trial_folds=n_trial_folds,
        ),
        "baseline_kwargs": model_kwargs,
        "best_kwargs": best_kwargs,
    }


# ═══════════════════════════════════════════════════════════════════
# VOLVE FORECASTING (PyTorch models)
# ═══════════════════════════════════════════════════════════════════


def run_volve_hpo(
    model_name: str,
    horizon: str,
    n_trials: int,
    device: str,
    *,
    campaign_id: str | None = None,
    storage_dir: str | Path | None = None,
    resume: bool = False,
    force: bool = False,
    preprocessing_profile: str | None = None,
    evaluation_track: str | None = None,
    final_eval: bool = True,
    trial_folds: int | None = None,
    convergence_stop: bool = True,
) -> dict[str, object]:
    """Run HPO for a Volve model at a specific horizon."""
    from offshore_dl.training.experiment import ExperimentRunner
    from offshore_dl.training.optuna_utils import run_hpo

    started = time.perf_counter()
    set_global_seed(42)

    VOLVE_MODELS = _get_volve_models()
    entry = VOLVE_MODELS[model_name]

    cfg = load_merged_config(
        "configs/base.yaml", "configs/data/volve.yaml", entry["config"]
    )
    search_space = forecasting_search_space(
        entry["config"],
        model_name,
        window_size=int(cfg.data.forecasting.input_window),
    )
    cfg.training.max_epochs = 50
    cfg.training.batch_size = 32
    cfg.device = device
    cfg.training.scheduler = "cosine"
    study_name = _campaign_study_name(
        "volve",
        model_name,
        horizon,
        campaign_id=campaign_id,
        preprocessing_profile=preprocessing_profile,
        evaluation_track=evaluation_track,
    )
    _ = _configure_optuna_storage(
        cfg,
        storage_dir,
        study_name,
        resume=resume,
        force=force,
    )

    dataset_started = time.perf_counter()
    horizon_days = int(horizon.replace("h", ""))
    dataset = VolveDataset(
        "configs/data/volve.yaml",
        horizon=horizon_days,
        filter_shutdowns=track_filter_shutdowns(evaluation_track),
    )
    logger.info("  Volve %s loaded: %d samples", horizon, len(dataset))
    dataset_build_s = time.perf_counter() - dataset_started
    groups = np.array([well_idx for well_idx, _ in dataset._samples], dtype=np.int32)
    cv_gap = _forecast_cv_gap(cfg, dataset)
    model_kwargs = _forecast_model_kwargs(
        entry["kwargs"],
        dataset[0][0].shape,
        horizon_days,
        target_channel=_forecast_target_channel(dataset),
    )

    # Temporal holdout
    holdout = GroupedTemporalHoldoutSplitter(test_ratio=0.2, groups=groups, gap=cv_gap)
    train_pool, test_indices = holdout.split(len(dataset))

    # Inner CV for HPO
    n_trial_folds = trial_folds or 3
    cv = GroupedExpandingWindowCV(
        groups=groups[train_pool], n_splits=n_trial_folds, gap=cv_gap
    )

    train_dataset = forecasting_hpo_subset.ForecastingTrainPoolSubset(
        dataset, train_pool.tolist()
    )

    setup_s = time.perf_counter() - started - dataset_build_s
    hpo_result = run_hpo(
        model_class=entry["class"],
        dataset=train_dataset,
        cv_strategy=cv,
        cfg=cfg,
        model_kwargs=model_kwargs,
        primary_metric="mae",
        search_space=search_space,
        n_trials=n_trials,
        study_name=study_name,
        resume=resume,
        forecasting_preprocessing_profile=preprocessing_profile,
        convergence_stop=convergence_stop,
    )

    logger.info(
        "  Best params: %s (value=%.4f)",
        hpo_result["best_params"],
        hpo_result["best_value"],
    )

    final_eval_started = time.perf_counter()
    # Final evaluation with best params
    best_kwargs = dict(model_kwargs)
    best_cfg = load_merged_config(
        "configs/base.yaml", "configs/data/volve.yaml", entry["config"]
    )
    best_cfg.training.max_epochs = 50  # same as HPO trials — lr schedule must match
    best_cfg.training.batch_size = 32
    best_cfg.device = device
    best_cfg.training.scheduler = "cosine"

    best_kwargs = _apply_best_params_to_final_eval(
        best_params=hpo_result["best_params"],
        base_kwargs=best_kwargs,
        cfg=best_cfg,
    )

    nested_result = None
    if final_eval:
        final_cv = GroupedExpandingWindowCV(groups=groups, n_splits=3, gap=cv_gap)
        runner = ExperimentRunner(
            model_class=entry["class"],
            dataset=dataset,
            cv_strategy=final_cv,
            cfg=best_cfg,
            model_kwargs=best_kwargs,
            forecasting_preprocessing_profile=preprocessing_profile,
        )
        nested_result = runner.run_nested(
            train_pool=train_pool,
            test_indices=test_indices,
            use_mlflow=True,
        )

    final_eval_s = time.perf_counter() - final_eval_started if final_eval else 0.0
    hpo_timing = hpo_result.get("timing", {})
    return {
        "timing": {
            "setup_s": setup_s + hpo_timing.get("setup_s", 0.0),
            "dataset_build_s": dataset_build_s,
            "trial_fit_s": hpo_timing.get("trial_fit_s", []),
            "final_eval_s": final_eval_s,
            "total_s": time.perf_counter() - started,
        },
        "hpo": {
            "best_trial": _required_best_trial(hpo_result),
            "best_params": hpo_result["best_params"],
            "best_value": hpo_result["best_value"],
            **copy_trial_state_fields(hpo_result),
            **{key: hpo_result[key] for key in ("n_trials_requested", "converged_early")
               if key in hpo_result},
            "trials": hpo_result.get("trials", []),
            "search_space": search_space,
            "search_space_sha256": search_space_sha256(search_space),
            **train_dataset.imputer_fit_metadata(),
        },
        "selection_metric": "mae",
        "checkpoint_metric": str(
            _cfg_get(best_cfg.training, "checkpoint_metric", "val_loss")
        ),
        "final_eval": final_eval,
        "test_metrics": nested_result["test_metrics"] if nested_result is not None else {},
        "cv_aggregate": nested_result["cv_aggregate"] if nested_result is not None else {},
        "split_metadata": _forecast_split_metadata(
            cfg,
            dataset,
            n_train=len(train_pool),
            n_test=len(test_indices),
            n_cv_folds=(
                nested_result.get("n_cv_folds", 0) if nested_result is not None else 0
            ),
            n_trial_folds=n_trial_folds,
        ),
        "baseline_kwargs": model_kwargs,
        "best_kwargs": best_kwargs,
    }


def merge_summary(
    *,
    output_dir: Path,
    dataset: str,
    campaign_id: str | None,
    models: list[str],
    horizon: str,
    preprocessing_profile: str | None = None,
    evaluation_track: str | None = None,
) -> tuple[JsonObject, dict[str, Path]]:
    """Merge per-model result JSONs into a compact status summary."""
    summary_path = _summary_path(
        output_dir,
        dataset,
        campaign_id,
        preprocessing_profile=preprocessing_profile,
        evaluation_track=evaluation_track,
    )
    summary: JsonObject = {}
    expected_sources: dict[str, Path] = {}
    for model_name in models:
        path = _result_path(
            output_dir,
            dataset,
            campaign_id,
            model_name,
            horizon=horizon,
            preprocessing_profile=preprocessing_profile,
            evaluation_track=evaluation_track,
        )
        path = _current_artifact_path(path)
        artifact = _SummaryArtifact(model_name, dataset, summary_path, path)
        expected_sources[model_name] = path
        try:
            prediction_receipt = None
            if (
                dataset == "3w"
                and model_name in REQUIRED_MEMBER_NAMES
                and path.is_file()
            ):
                try:
                    source_value = parse_json_value(path.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, json.JSONDecodeError):
                    source_value = None
                if (
                    is_json_object(source_value)
                    and isinstance(source_value.get("source_commit"), str)
                    and isinstance(
                        source_value.get("repository_snapshot_sha256"),
                        str,
                    )
                ):
                    prediction_receipt = recompute_prediction_receipt(
                        summary_path.parent,
                        load_three_w_protocol(),
                        model_name,
                        path,
                    )
            summary[model_name] = _complete_summary_row(
                artifact,
                prediction_receipt,
            )
        except (ResultContractError, PredictionContractError) as error:
            if error.code == "source_missing":
                status = (
                    ValidationStatus.INVALID
                    if _artifact_authority_exists(path)
                    else ValidationStatus.WAITING
                )
            else:
                status = ValidationStatus.INCOMPLETE
            row = _diagnostic_summary_row(artifact, status)
            row["error"] = "incomplete_hpo_result"
            row["reasons"] = [f"{error.code}:{error.field}"]
            summary[model_name] = row
    return summary, expected_sources


def _latch_segment_cli_failure(root: Path, error: BaseException) -> None:
    # The driver normally owns the richer phase/trial latch. Cover failures in
    # CLI setup/composition too, without overwriting an existing durable failure.
    if isinstance(error, SegmentPause):
        raise error
    if not (root / 'FAILED.json').exists():
        try:
            atomic_write_json(root / 'FAILED.json', {
                'trial_number': None, 'phase': 'cli', 'sequence': None,
                'exception_type': type(error).__name__, 'message': str(error),
                'failed_utc': datetime.now(timezone(timedelta(0))).isoformat(),
            })
        except OSError:
            # Preallocated before action(), under the campaign lease. Rename
            # needs no new data blocks, unlike retrying the failed atomic write.
            # The reserved record intentionally does not invent failure details.
            logger.exception('Failure detail persistence failed; promoting reserved latch')
            os.replace(root / f'.failure-reserve-{os.getpid()}.json', root / 'FAILED.json')
            directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)

def _segment_startup_error(error: BaseException) -> BaseException:
    """Classify storage availability only at an unadmitted invocation boundary."""
    if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT, errno.EIO):
        return Stage1ClaimError('checkpoint_storage', str(error))
    return error

def run_segment_cli_lifecycle(
    request: SegmentRequest, action: Callable[[], SegmentResult], *, started: float,
) -> int:
    """Shared real CLI/CPU-fixture receipt surface. LATEST alone proves completion.

    The campaign lock fences operational receipts as well as setup; the driver's
    existing study lease still fences the working SQLite DB through publication.
    """
    request.execution_admitted.clear()
    request.execution_disposition.selected = None
    request.execution_disposition.error = None
    request.execution_disposition.terminal_recorded = False
    disposition: JsonObject = {}
    try:
        return _run_segment_cli_lifecycle(request, action, disposition, started=started)
    except BaseException as error:
        # This region owns the entire invocation, including context teardown.
        # Selected outcomes survive secondary persistence errors. Reporting needs
        # stdout, not campaign disk; admission alone does not imply failure.
        selected = request.execution_disposition.selected or disposition.get('disposition')
        if isinstance(error, SegmentPause):
            request.execution_disposition.select('PAUSED')
            selected = 'PAUSED'
        if selected in ('REJECTED', 'PAUSED'):
            code = 4 if selected == 'REJECTED' else 0
            disposition.update({'segment_id': request.segment_id, 'disposition': selected,
                                'exit_code': code})
            logger.exception('%s segment: disposition persistence deferred', selected)
            print(json.dumps(disposition, sort_keys=True), flush=True)
            return code
        # Bootstrap has no request/phase information. An admitted failure must
        # never cross that boundary as a secondary storage-availability error.
        if request.execution_admitted.is_set() or selected == 'FAILED':
            request.execution_disposition.select('FAILED')
            try:
                _latch_segment_cli_failure(request.campaign_root, error)
            except OSError:
                logger.exception('FAILED segment: failure latch persistence unavailable')
            disposition.update({
                'segment_id': request.segment_id, 'disposition': 'FAILED',
                'exit_code': 3, 'error': str(error),
                'elapsed_seconds': time.monotonic() - started,
            })
            logger.exception('FAILED segment: disposition persistence deferred')
            print(json.dumps(disposition, sort_keys=True), flush=True)
            return 3
        raise
    finally:
        # Only this invocation's reserve may be removed. If even promotion failed,
        # retain the pre-existing evidence of an unresolved invocation for retry.
        owns_reserve = request.execution_disposition.record_admission is not None
        request.execution_disposition.record_admission = None
        request.execution_disposition.record_selection = None
        failed = disposition.get('disposition') == 'FAILED'
        try:
            if owns_reserve and ((not failed and request.execution_disposition.terminal_recorded)
                                 or (request.campaign_root / 'FAILED.json').exists()):
                reserve = request.campaign_root / f'.failure-reserve-{os.getpid()}.json'
                with (request.campaign_root / '.segment.lock').open('a') as lease:
                    fcntl.flock(lease.fileno(), fcntl.LOCK_EX)
                    if reserve.exists():
                        pending = parse_json_value(reserve.read_text())
                        # Fence the full binding check and unlink against reuse.
                        # A later pause still cannot erase a durable F.
                        if (is_json_object(pending) and binding_matches(pending, disposition)
                                and ((request.campaign_root / 'FAILED.json').exists()
                                     or pending.get('selected_outcome') in ('U', 'P', 'R'))):
                            reserve.unlink()
        except OSError:
            logger.exception('Segment failure reserve cleanup deferred')

def _run_segment_cli_lifecycle(
    request: SegmentRequest, action: Callable[[], SegmentResult], disposition: JsonObject,
    *, started: float,
) -> int:
    # Consume the batch's one-child capability, or create a direct-CLI one.
    # Only the commitment is durable before a resolving terminal outcome.
    invocation_token = os.environ.pop('STAGE1_INVOCATION_TOKEN', None) or secrets.token_hex(32)
    invocation_token_sha256 = hashlib.sha256(invocation_token.encode()).hexdigest()
    root = request.campaign_root
    root.mkdir(parents=True, exist_ok=True)
    receipts = root / 'receipts'
    receipts.mkdir(exist_ok=True)
    state_path = root / 'STATE.json'
    with (root / '.segment.lock').open('a') as lease:
        try:
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            receipt: JsonObject = {
                'segment_id': request.segment_id, 'disposition': 'REJECTED',
                'error': 'writer_exists', 'exit_code': 4,
                'invocation_token_sha256': invocation_token_sha256,
                'terminal_token': invocation_token,
                'elapsed_seconds': time.monotonic() - started,
                'checkpoint_before': None, 'checkpoint_after': None,
                'terminal_trials_before': None, 'terminal_trials_after': None,
                'stop_signal_received': False,
            }
            disposition.update(receipt)
            atomic_write_json(receipts / f'segment-rejected-unreserved-{uuid4()}-{request.segment_id}.json', receipt)
            print(json.dumps(receipt, sort_keys=True), flush=True)
            return 4
        used = 0
        retained_cap = request.max_segments
        before: int | None = None
        after: int | None = None
        terminal_before = 0
        terminal_after = 0
        status = 'REJECTED'
        code = 4
        error_text: str | None = None
        receipt_path = receipts / f'segment-000001-{request.segment_id}.json'
        receipt: JsonObject = {}
        action_returned = False
        restart_metadata: JsonObject = {}
        with segment_signal_handlers(request.stop_event):
            try:
                try:
                    state = parse_json_value(state_path.read_text()) if state_path.exists() else {}
                except json.JSONDecodeError as error:
                    raise Stage1ClaimError('segment_state', 'Invalid STATE JSON') from error
                if not is_json_object(state):
                    raise Stage1ClaimError('segment_state', 'STATE must be a JSON object')
                for restart_key in ('rejection_restart', 'finalization_repair'):
                    if restart_key in state:
                        restart_metadata[restart_key] = state[restart_key]
                try:
                    if state_path.exists():
                        if state.get('status') not in ('RUNNING', 'PAUSED', 'COMPLETE', 'FAILED', 'REJECTED'):
                            raise ValueError('missing or invalid status')
                        used = required_counter(state, 'segments_used', minimum=0)
                        retained_cap = required_counter(state, 'max_segments')
                except ValueError as error:
                    raise Stage1ClaimError('segment_state', str(error)) from error
                # A durable start receipt counts even if STATE was not replaced.
                previous_receipts: list[tuple[Path, JsonObject]] = []
                executed = 0
                for path in receipts.glob('segment-*.json'):
                    try:
                        old = parse_json_value(path.read_text())
                    except json.JSONDecodeError as error:
                        raise Stage1ClaimError('segment_receipt', 'Invalid receipt JSON') from error
                    if not is_json_object(old):
                        raise Stage1ClaimError('segment_receipt', 'Invalid segment receipt')
                    try:
                        ordinal = execution_ordinal(old)
                        # Only unbound batch/bootstrap records lack a physical
                        # reservation. A child invocation must carry its own.
                        reservation = (required_counter(old, 'physical_sequence')
                                       if 'physical_sequence' in old or 'invocation_id' in old else ordinal)
                    except ValueError as error:
                        raise Stage1ClaimError('segment_receipt', str(error)) from error
                    used = max(used, reservation)
                    executed = max(executed, ordinal)
                    previous_receipts.append((path, old))
                receipt_path = receipts / f'segment-{used + 1:06d}-{request.segment_id}.json'
                pending_reserves: list[JsonObject] = []
                if not (root / 'FAILED.json').exists() and state.get('status') != 'FAILED':
                    for reserve in root.glob('.failure-reserve-*.json'):
                        pending = parse_json_value(reserve.read_text())
                        if not is_json_object(pending):
                            raise Stage1ClaimError('segment_receipt', 'Invalid unresolved invocation reserve')
                        pending_reserves.append(pending)
                loaded = read_latest(root, request.identity)
                if loaded is not None:
                    before = after = loaded.cursor.sequence
                    terminal_before = terminal_after = len(loaded.cursor.terminal_trial_numbers)
                    owners = [old for _, old in previous_receipts
                              if old.get('segment_id') == loaded.cursor.segment_id
                              and old.get('scheduler_job_id') == loaded.cursor.scheduler_job_id]
                    if not (root / 'FAILED.json').exists() and state.get('status') != 'FAILED' and not any(
                            old.get('execution_admitted') is True or (
                                old.get('disposition') in ('PAUSED', 'COMPLETE')
                                and type(old.get('checkpoint_after')) is int
                                and old.get('checkpoint_after') == before) or (
                                # A full disk can prevent both admission and end
                                # receipt allocation. A bound durable pause fills
                                # that gap only for the original unfinished start,
                                # never for a conflicting/stale completion record.
                                old.get('disposition') == 'RUNNING' and 'checkpoint_after' not in old
                                and any(pending.get('selected_outcome') == 'P'
                                        and binding_matches(pending, old)
                                        for pending in pending_reserves))
                            for old in owners):
                        raise Stage1ClaimError('segment_receipt',
                            'unrecorded_admission: LATEST has committed work without admission or completion '
                            'evidence for its writer; preserve this root and obtain operator reconciliation '
                            'before retrying; do not delete records or infer success from an absent failure latch')
                if not (root / 'FAILED.json').exists() and state.get('status') != 'FAILED':
                    # Mandatory shared completeness, not just a loop over the
                    # reserves that happen to remain. Keep the existing LATEST
                    # owner refusal above, but validate before recovery or action.
                    try:
                        _ = campaign_evidence(
                            root, current_start=os.environ.get('STAGE1_BATCH_START_ID', ''),
                            current_job=request.scheduler_job_id,
                            current_name=os.environ.get('SLURM_JOB_NAME', ''),
                        )
                        if ((loaded is None or loaded.cursor.kind != CheckpointKind.PUBLISHED)
                                and owner_cancelled(root, [old for _, old in previous_receipts])):
                            raise ValueError('owner_cancelled: TERM ordering requires owner continuation')
                        timing_path = root / 'CHECKPOINT_TIMING.json'
                        if timing_path.exists():
                            timing = parse_json_value(timing_path.read_text())
                            contract = Stage1StudyContract.create(request.identity.study_name,
                                                                  request.identity.config_sha256)
                            if not is_json_object(timing) or timing.get('contract_sha256') != contract.sha256:
                                raise ValueError('unresolved_segment: checkpoint timing contract differs')
                    except ValueError as error:
                        raise Stage1ClaimError('segment_receipt', str(error)) from error
                    for pending in pending_reserves:
                        # Public record identity is not terminal-writer authority.
                        # Verify a preimage of the pre-admission commitment using
                        # existing bytes only, even when no durable write is possible.
                        # Legacy reserves without this binding remain unresolved.
                        bound = [old for _, old in previous_receipts if binding_matches(pending, old)]
                        resolved = [old for old in bound
                                    if isinstance(token := old.get('terminal_token'), str) and token
                                    and hashlib.sha256(token.encode()).hexdigest() == pending.get('invocation_token_sha256')]
                        if pending.get('selected_outcome') == 'F':
                            from offshore_dl.finalization_repair import (
                                load_finalization_repair,
                            )

                            repair = load_finalization_repair(root)
                            if repair is not None and repair.acknowledges_failed_reserve(pending):
                                continue
                        if pending.get('selected_outcome') in ('P', 'R') and len(bound) == 1:
                            continue  # This invocation's durable selection, not a subset binding.
                        if pending.get('selected_outcome') != 'U' or not any(old.get('disposition') in ('PAUSED', 'COMPLETE', 'REJECTED') or (
                                old.get('disposition') in ('LOST', 'KILLED_WALLTIME', 'KILLED_EXTERNAL')
                                and old.get('exit_code') in (137, 139)) for old in resolved):
                            raise Stage1ClaimError('segment_receipt',
                                'unresolved_segment: an invocation reserve has no terminal or hard-death '
                                'receipt; failure persistence may have been unavailable. Preserve all state '
                                'and obtain operator reconciliation; absence of FAILED.json is not permission')
                for path, old in previous_receipts:
                    # A failed best-effort rejection rename leaves one truthful
                    # receipt. Recover its name only after validating the history.
                    if old.get('disposition') == 'REJECTED' and not path.name.startswith('segment-rejected-'):
                        os.replace(path, receipts / ('segment-rejected-recovered-' + path.name))
                    if old.get('disposition') == 'RUNNING':
                        old['disposition'] = 'LOST'
                        # LATEST bounds the lost writer's committed lineage;
                        # its actual death time was not observed.
                        old['checkpoint_after'] = before
                        old['terminal_trials_after'] = terminal_before
                        old['ended_utc'] = None
                        old['elapsed_seconds'] = None
                        atomic_write_json(path, old)
                if state.get('status') == 'COMPLETE' and (loaded is None or loaded.cursor.kind != CheckpointKind.PUBLISHED):
                    raise Stage1ClaimError('segment_outcome', 'COMPLETE requires PUBLISHED')
                if state_path.exists() and state['max_segments'] != request.max_segments:
                    raise Stage1ClaimError('segment_budget', 'max_segments differs from campaign budget')
                if (root / 'FAILED.json').exists() or state.get('status') == 'FAILED':
                    status, code = 'FAILED', 3
                    error_text = 'claim_failed: Campaign failure is permanently latched'
                elif loaded is not None and loaded.cursor.kind == CheckpointKind.PUBLISHED:
                    status, code = 'COMPLETE', 0
                elif used >= request.max_segments:
                    status, code = 'PAUSED', 5
                else:
                    if any(old.get('segment_id') == request.segment_id and execution_ordinal(old)
                           for _, old in previous_receipts):
                        raise Stage1ClaimError('segment_receipt', 'execution segment_id must be unique')
                    used += 1
                    receipt = {
                        'segment_sequence': executed + 1, 'physical_sequence': used,
                        'invocation_id': str(uuid4()),
                        'invocation_token_sha256': invocation_token_sha256,
                        'segment_id': request.segment_id,
                        'scheduler_job_id': request.scheduler_job_id, 'disposition': 'RUNNING',
                        'checkpoint_before': before, 'terminal_trials_before': terminal_before,
                        'started_utc': datetime.now(timezone(timedelta(0))).isoformat(),
                    }
                    batch_start_id = os.environ.pop('STAGE1_BATCH_START_ID', None)
                    if batch_start_id is not None:
                        receipt['batch_start_id'] = batch_start_id
                    atomic_write_json(receipt_path, receipt)
                    atomic_write_json(state_path, {
                        **restart_metadata,
                        'status': 'RUNNING', 'latest_sequence': before, 'segments_used': used,
                        'max_segments': request.max_segments, 'last_segment_id': request.segment_id,
                        'updated_utc': datetime.now(timezone(timedelta(0))).isoformat(),
                    })
                    # Reserve a durable, allocation-free fallback BEFORE any
                    # admission. It is not a latch until a genuine failure owns
                    # the invocation; rejection and SegmentPause never promote it.
                    reserve_path = root / f'.failure-reserve-{os.getpid()}.json'
                    if reserve_path.exists():
                        # PIDs can repeat across nodes. The predecessor's bound
                        # evidence was validated above; retain it before reusing
                        # this invocation-local failure-promotion address.
                        os.rename(reserve_path, root / f'.failure-reserve-retained-{uuid4()}.json')
                        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                        try:
                            os.fsync(directory)
                        finally:
                            os.close(directory)
                    atomic_write_json(reserve_path, {
                        'trial_number': None, 'phase': 'cli', 'sequence': None,
                        'exception_type': 'FailureDetailsUnavailable',
                        'message': 'Execution failed; storage unavailable while recording details',
                        'segment_id': request.segment_id,
                        'invocation_id': receipt['invocation_id'],
                        'invocation_token_sha256': invocation_token_sha256,
                        'scheduler_job_id': request.scheduler_job_id,
                        'physical_sequence': used, 'started_utc': receipt['started_utc'],
                        'reserved_utc': datetime.now(timezone(timedelta(0))).isoformat(),
                        'selected_outcome': 'U',
                    })
                    slot = reserve_path.read_bytes().index(b'"selected_outcome": "U"') + len(b'"selected_outcome": "')
                    durable_outcome = 'U'

                    def record_selection(outcome: Literal['PAUSED', 'REJECTED', 'FAILED']) -> None:
                        nonlocal durable_outcome
                        value = {'PAUSED': 'P', 'REJECTED': 'R', 'FAILED': 'F'}[outcome]
                        if durable_outcome in (value, 'F'):
                            return
                        # The atomic creation above fsynced these allocated bytes.
                        # Never truncate/replace: one byte also avoids torn tokens.
                        # ENOSPC-free overwrite requires a non-CoW filesystem;
                        # fsync/write errors propagate, never claim durability.
                        with reserve_path.open('r+b', buffering=0) as stream:
                            # A signal may interrupt the prior call after its
                            # write but before the cache update. F is irreversible.
                            if os.pread(stream.fileno(), 1, slot) == b'F':
                                value = 'F'
                            if os.pwrite(stream.fileno(), value.encode('ascii'), slot) != 1:
                                raise OSError(errno.EIO, 'Incomplete segment outcome write')
                            os.fsync(stream.fileno())
                        durable_outcome = value

                    request.execution_disposition.record_selection = record_selection
                    def record_admission() -> None:
                        if receipt.get('execution_admitted') is not True:
                            admitted = {**receipt, 'execution_admitted': True}
                            atomic_write_json(receipt_path, admitted)
                            receipt.update(admitted)

                    request.execution_disposition.record_admission = record_admission
                    result = action()
                    action_returned = True
                    if result.outcome == SegmentOutcome.PAUSED:
                        request.execution_disposition.select('PAUSED')
                        disposition.update({'disposition': 'PAUSED', 'exit_code': 0})
                    elif result.outcome == SegmentOutcome.FAILED:
                        request.execution_disposition.select('FAILED')
                        disposition.update({'disposition': 'FAILED', 'exit_code': 3})
                    loaded = read_latest(root, request.identity)
                    if loaded is not None:
                        after = loaded.cursor.sequence
                        terminal_after = len(loaded.cursor.terminal_trial_numbers)
                    if result.outcome == SegmentOutcome.COMPLETE:
                        if loaded is None or loaded.cursor.kind != CheckpointKind.PUBLISHED:
                            raise Stage1ClaimError('segment_outcome', 'COMPLETE requires PUBLISHED')
                        status, code = 'COMPLETE', 0
                    elif result.outcome == SegmentOutcome.PAUSED:
                        status, code = 'PAUSED', 0
                    elif result.outcome == SegmentOutcome.FAILED:
                        status, code = 'FAILED', 3
                    else:
                        raise Stage1ClaimError('segment_outcome', 'HPO_DONE is invalid on the full CLI route')
            except SegmentPause:
                request.execution_disposition.select('PAUSED')
                if not receipt:
                    # No start reservation exists yet. Let bootstrap record the
                    # pause outside execution lineage, without fabricating a
                    # PAUSED execution row that lacks its required ordinal.
                    raise
                status, code = 'PAUSED', 0
            except BaseException as caught_error:
                selected = request.execution_disposition.selected or disposition.get('disposition')
                error = (
                    request.execution_disposition.error
                    if request.execution_disposition.error is not None
                    else caught_error
                )
                if not selected and not action_returned and not request.execution_admitted.is_set():
                    error = _segment_startup_error(error)
                error_text = str(error)
                if selected == 'PAUSED':
                    status, code = 'PAUSED', 0
                elif selected == 'REJECTED' or (not selected and is_segment_rejection(error) and not action_returned
                        and not request.execution_admitted.is_set()):
                    # The driver shares its admission phase with composition;
                    # outcome/producer validation after work is a runtime contract.
                    request.execution_disposition.select('REJECTED')
                    status, code = 'REJECTED', 4
                else:
                    # Open-ended failure branch: type/code lists apply ONLY to
                    # rejections; arbitrary scientific and numeric errors latch.
                    request.execution_disposition.select('FAILED')
                    status, code = 'FAILED', 3
                    disposition.update({'disposition': status, 'exit_code': code})
                    _latch_segment_cli_failure(root, error)
                    logger.exception('Segment execution failed')
            disposition.update({'disposition': status, 'exit_code': code})
            if status == 'PAUSED':
                # Retain the selected pause through terminal receipt persistence.
                # A hard death here must not turn it back into an unselected crash.
                try:
                    loaded = read_latest(root, request.identity)
                    if loaded is not None:
                        after = loaded.cursor.sequence
                        terminal_after = len(loaded.cursor.terminal_trial_numbers)
                except SegmentPause:
                    # Authentication itself can yield. Retain the last already
                    # authenticated cursor; never claim this read completed.
                    logger.exception('Paused checkpoint authentication yielded')
                except BaseException as error:
                    error_text = str(error)
                    logger.exception('Paused checkpoint authentication deferred')
            if (root / 'FAILED.json').exists():
                # A durable failure outranks rejection classification: this root
                # cannot resume, regardless of the original exception's type.
                status, code = 'FAILED', 3
            receipt.update({
                'segment_id': request.segment_id, 'disposition': status,
                'checkpoint_before': before, 'checkpoint_after': after,
                'terminal_trials_before': terminal_before, 'terminal_trials_after': terminal_after,
                'elapsed_seconds': time.monotonic() - started, 'exit_code': code,
                'ended_utc': datetime.now(timezone(timedelta(0))).isoformat(),
                'stop_signal_received': request.stop_event.is_set(), 'error': error_text,
            })
            receipt['invocation_token_sha256'] = invocation_token_sha256
            if status in ('PAUSED', 'COMPLETE', 'REJECTED'):
                receipt['terminal_token'] = invocation_token
            disposition.update(receipt)
            if status == 'REJECTED':
                # Release execution lineage, never the physical reservation.
                started_receipt = receipt_path if 'segment_sequence' in receipt else None
                if started_receipt is not None:
                    del receipt['segment_sequence']
                disposition.update(receipt)
                receipt_path = receipts / f'segment-rejected-{used:06d}-{uuid4()}-{request.segment_id}.json'
                atomic_write_json(started_receipt or receipt_path, receipt)
                if started_receipt is not None:
                    os.replace(started_receipt, receipt_path)
            else:
                atomic_write_json(receipt_path, receipt)
            request.execution_disposition.terminal_recorded = True
            # A budget refusal must not replace the contract it just rejected.
            if retained_cap == request.max_segments:
                atomic_write_json(state_path, {
                    **restart_metadata,
                    'status': status, 'latest_sequence': after, 'segments_used': used,
                    'max_segments': request.max_segments, 'last_segment_id': request.segment_id,
                    'updated_utc': datetime.now(timezone(timedelta(0))).isoformat(),
                })
            print(json.dumps(receipt, sort_keys=True), flush=True)
            return code


def _segment_hpo_result(result: SegmentResult) -> Mapping[str, object]:
    from offshore_dl.training.optuna_trial_metrics import trial_metric_summaries
    winner = result.cursor
    if winner.best_trial_number is None or winner.best_params is None or winner.best_value is None:
        raise Stage1ClaimError('best_trial', 'Durable HPO winner is missing')
    return {**result.state_fields, 'study': result.study,
            'best_trial': winner.best_trial_number, 'best_params': winner.best_params,
            'best_value': winner.best_value, 'trials': trial_metric_summaries(result.study)}


def segment_checkpoint_identity(cfg: DictConfig, search_space: JsonObject, study_name: str) -> CheckpointIdentity:
    import torch
    commit, tree = os.environ.get('SOURCE_COMMIT'), os.environ.get('SOURCE_TREE')
    if bool(commit) != bool(tree):
        raise Stage1ClaimError('segment_identity', 'SOURCE_COMMIT and SOURCE_TREE must be supplied together')
    if not commit:
        try:
            commit, tree = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD', 'HEAD^{tree}'],
                cwd=Path(__file__).resolve().parents[1], text=True,
            ).splitlines()
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            raise Stage1ClaimError('segment_identity', 'Cannot resolve source commit and tree') from error
    assert tree is not None
    if any(len(pin) != 40 or any(c not in '0123456789abcdef' for c in pin) for pin in (commit, tree)):
        raise Stage1ClaimError('segment_identity', 'Source pins must be lowercase Git SHA-1 values')
    return CheckpointIdentity(
        commit, tree, digest_of_text(OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True)),
        digest_of_text(json.dumps(search_space, sort_keys=True, separators=(',', ':'), allow_nan=False)),
        study_name, optuna.__version__, str(torch.__version__), platform.python_version(),
        torch.cuda.device_count(),
    )


def _reject_segment_bootstrap(args: _Args, error: BaseException, started: float) -> int:
    """Classify source/config setup without inventing a checkpoint identity.

    An unauthenticated startup must not overwrite an existing campaign's STATE.
    The receipt still records this invocation's precise rejection.
    """
    assert args.campaign_root is not None
    root = args.campaign_root
    error = _segment_startup_error(error)
    segment_id = args.segment_id or os.environ.get('SLURM_JOB_ID') or _utc_campaign_id('local')
    receipt: JsonObject = {
        'segment_id': segment_id, 'disposition': 'REJECTED', 'error': str(error),
        'checkpoint_before': None, 'checkpoint_after': None,
        'terminal_trials_before': None, 'terminal_trials_after': None,
        'elapsed_seconds': time.monotonic() - started, 'exit_code': 4,
        'stop_signal_received': False,
    }
    if isinstance(error, SegmentPause):
        receipt['disposition'], receipt['exit_code'] = 'PAUSED', 0
    elif not is_segment_rejection(error):
        receipt['disposition'], receipt['exit_code'] = 'FAILED', 3
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / '.segment.lock').open('a') as lease:
            try:
                fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                receipt['error'] = 'writer_exists'
                receipt['disposition'], receipt['exit_code'] = 'REJECTED', 4
            else:
                if receipt['disposition'] == 'FAILED':
                    _latch_segment_cli_failure(root, error)
                if (root / 'FAILED.json').exists():
                    receipt['disposition'], receipt['exit_code'] = 'FAILED', 3
                if not (root / 'STATE.json').exists():
                    atomic_write_json(root / 'STATE.json', {
                        'status': receipt['disposition'], 'latest_sequence': None, 'segments_used': 0,
                        'max_segments': args.max_segments, 'last_segment_id': segment_id,
                        'updated_utc': datetime.now(timezone(timedelta(0))).isoformat(),
                    })
            atomic_write_json(root / 'receipts' / f'segment-rejected-bootstrap-{uuid4()}-{segment_id}.json', receipt)
    except SegmentPause:
        receipt['disposition'], receipt['exit_code'] = 'PAUSED', 0
        if (root / 'FAILED.json').exists():
            receipt['disposition'], receipt['exit_code'] = 'FAILED', 3
        logger.exception('Segment bootstrap disposition yielded')
    except OSError:
        # Bootstrap is the last reporting boundary. Failure to persist a FAILED
        # or PAUSED outcome must not escape as an unclassified process exit either.
        logger.exception('Segment bootstrap disposition persistence deferred')
    print(json.dumps(receipt, sort_keys=True), flush=True)
    code = receipt['exit_code']
    assert isinstance(code, int)
    return code


def _run_segment_cli(args: _Args, model_name: str, started: float) -> int:
    assert args.campaign_root is not None
    assert args.segment_walltime_seconds is not None and args.max_segments is not None
    campaign_id = args.campaign_id
    assert campaign_id is not None
    governed = model_name in REQUIRED_MEMBER_NAMES
    _dataset_class, data_config_relative = _resolve_3w_feature_variant(
        args.feature_variant
    )
    if governed and args.feature_variant != 'standard':
        raise Stage1ClaimError(
            'segment_identity',
            'the governed 3W split authority binds configs/data/3w.yaml; '
            'a non-standard feature variant would record a standard dataset '
            'fingerprint',
        )
    config_path = member_spec(model_name).config_relative_path if governed else _get_3w_models()[model_name]['config']
    paths = ('configs/base.yaml', data_config_relative, config_path)
    if governed:
        paths = tuple(str(canonical_repository_root() / path) for path in paths)
    cfg = _load_3w_trial_config(paths, args.device, governed=governed)
    study_name = _campaign_study_name('3w', model_name, campaign_id=args.campaign_id,
                                     preprocessing_profile=args.preprocessing_profile)
    _ = _configure_optuna_storage(cfg, args.storage_dir, study_name, resume=True, force=False)
    request = SegmentRequest(
        args.campaign_root, args.segment_id or os.environ.get('SLURM_JOB_ID') or _utc_campaign_id('local'),
        os.environ.get('SLURM_JOB_ID', 'local'),
        started + args.segment_walltime_seconds - args.segment_reserve_seconds,
        args.max_segments, threading.Event(),
        segment_checkpoint_identity(cfg, model_search_space(config_path), study_name),
        # The CLI deadline already excludes this reserve; the engine subtracts its field.
        reserve_seconds=0, first_unit_reserve_seconds=args.first_unit_reserve_seconds,
        checkpoint_boundary=args.checkpoint_boundary, admission_factor=args.admission_factor,
    )
    from offshore_dl.finalization_repair import (
        FinalizationRepairError,
        load_finalization_repair,
    )

    try:
        repair = load_finalization_repair(args.campaign_root, campaign_id)
    except FinalizationRepairError as error:
        raise Stage1ClaimError('checkpoint_identity', str(error)) from error
    if repair is not None:
        if request.identity.to_json() != repair.record["new_identity"]:
            raise Stage1ClaimError('checkpoint_identity', 'Finalization repair identity differs')
        loaded_repair = read_latest(args.campaign_root, request.identity)
        if (loaded_repair is None
                or loaded_repair.cursor.kind not in (CheckpointKind.FINAL_FIT_DONE, CheckpointKind.PREDICTED, CheckpointKind.PUBLISHED)
                or loaded_repair.cursor.terminal_trial_numbers != list(range(30))
                or loaded_repair.cursor.final_next_fold != 5
                or not loaded_repair.cursor.final_fit_done):
            raise Stage1ClaimError('checkpoint_identity', 'Repair may only finish an already trained model')

    feature_kwargs: _FeatureVariantKwargs = (
        {} if args.feature_variant == 'standard' else {'feature_variant': args.feature_variant})

    def execute() -> SegmentResult:
        from offshore_dl.training.stage1_segment_lineage import build_segment_lineage
        protocol = load_three_w_protocol() if governed else None
        repository_root = canonical_repository_root() if governed else None
        plan = _build_three_w_prediction_plan(repository_root, protocol) if repository_root is not None and protocol is not None else None
        identity = capture_repository_identity(repository_root) if repository_root is not None else None
        output_dir = _resolve_output_dir(args.output_dir)
        metadata = build_campaign_metadata(
            campaign_id=args.campaign_id if args.preprocessing_profile else None,
            preprocessing_profile=args.preprocessing_profile,
        )
        output_path = _claim_grade_output_path(_result_path(
            output_dir, '3w', args.campaign_id, model_name,
            preprocessing_profile=args.preprocessing_profile,
        ))
        summary_path = _summary_path(output_dir, '3w', args.campaign_id,
                                     preprocessing_profile=args.preprocessing_profile)
        result = run_3w_hpo(
            model_name, args.n_trials, args.device, campaign_id=args.campaign_id,
            storage_dir=args.storage_dir, trial_folds=args.trial_folds, final_eval=args.final_eval,
            preprocessing_profile=args.preprocessing_profile, prediction_plan=plan,
            stage1_claim=True, segment=request,
            **feature_kwargs,
            final_publication=FinalPhasePublication(
                output_path=output_path, model_name=model_name, dataset='3w',
                campaign_summary_path=summary_path, campaign_metadata=metadata,
                campaign_id=args.campaign_id, prediction_plan=plan, prediction_protocol=protocol,
                repository_identity=identity, repository_root=repository_root,
                segmentation=lambda: build_segment_lineage(request.campaign_root, campaign_id),
                finalization_repair=None if repair is None else repair.provenance,
                json_writer=atomic_write_json, witness_writer=write_benchmark_witness,
                prediction_writer=write_prediction_artifact,
            ),
        )
        if not isinstance(result, SegmentResult):
            raise Stage1ClaimError('segment_outcome', 'Expected a full SegmentResult')
        if result.outcome == SegmentOutcome.COMPLETE and not args.no_summary:
            summary, sources = merge_summary(output_dir=output_dir, dataset='3w',
                campaign_id=args.campaign_id, models=[model_name], horizon=args.horizon,
                preprocessing_profile=args.preprocessing_profile)
            _publish_summary(_SummaryPublication(summary_path, '3w', sources), summary)
        return result

    return run_segment_cli_lifecycle(request, execute, started=started)


def main() -> None:
    segment_started = time.monotonic()
    parser = argparse.ArgumentParser(description="Optuna HPO for trained models")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["3w", "ganymede", "spe_berg", "volve"],
        help="Dataset to optimize on",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Models to optimize (default: all trained)",
    )
    parser.add_argument(
        "--horizon", default="h7", help="Ganymede horizon (h7/h14/h30/h90)"
    )
    parser.add_argument(
        "--feature-variant",
        default="standard",
        choices=["standard", "wavelet", "physics", "multiscale"],
        help=(
            "3W feature variant: selects the data config and dataset class "
            "(standard=configs/data/3w.yaml). Scientific identity, pinned by "
            "the selected data-config SHA-256."
        ),
    )
    parser.add_argument(
        "--n-trials", type=int, default=30, help="Number of Optuna trials per model"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--campaign-id",
        default=None,
        help=(
            "Campaign identifier. For 3W, omitted means a fresh UTC id; "
            "for forecasting datasets, omitted preserves legacy output paths."
        ),
    )
    parser.add_argument(
        "--preprocessing-profile",
        default=None,
        help="Optional forecasting preprocessing profile for HPO trials/final eval",
    )
    parser.add_argument(
        "--evaluation-track",
        default=None,
        choices=["all_period", "productive_filtered"],
        help="Campaign evaluation track metadata for forecasting HPO outputs",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_HPO_OUTPUT_DIR),
        help="HPO output root (default: results/hpo; not final benchmark output unless final eval is present)",
    )
    parser.add_argument(
        "--storage-dir",
        default=None,
        help="Optuna SQLite directory (default: <output-dir>/<dataset>/<campaign-id>/optuna)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip only complete, validator-acceptable result JSONs",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing artifacts and replace campaign storage when not resuming",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Do not write a summary JSON (use this in SLURM array tasks)",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Merge existing per-model campaign outputs into a summary and exit",
    )
    parser.add_argument(
        "--no-convergence-stop",
        dest="convergence_stop",
        action="store_false",
        help="Disable convergence stopping for forecasting HPO; retain trial pruning",
    )
    parser.add_argument(
        "--trial-folds",
        type=int,
        default=None,
        help="Use fewer inner folds during HPO trials; final evaluation remains full-fold",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume existing campaign Optuna studies instead of requiring fresh storage",
    )
    parser.add_argument(
        "--runtime-shape-preflight",
        action="store_true",
        help="Construct and forward all six neural 3W models at the loaded feature shape, then exit",
    )
    _ = parser.add_argument(
        "--stage1-claim",
        action="store_true",
        help="Run the exact governed 3W Stage-1 claim protocol",
    )
    parser.add_argument('--stage1-segmented', action='store_true',
                        help='Run one resumable Stage-1 segment; exit 0 means PAUSED or COMPLETE (see receipt)')
    parser.add_argument('--campaign-root', type=Path)
    parser.add_argument('--segment-walltime-seconds', type=int)
    parser.add_argument('--max-segments', type=int)
    parser.add_argument('--segment-reserve-seconds', type=int, default=900)
    parser.add_argument('--checkpoint-boundary', choices=('fold', 'trial'), default='fold')
    parser.add_argument('--first-unit-reserve-seconds', type=int, default=10800)
    parser.add_argument('--segment-id', default=None)
    parser.add_argument('--admission-factor', type=float, default=1.25)
    final_eval_group = parser.add_mutually_exclusive_group()
    final_eval_group.add_argument(
        "--final-eval",
        dest="final_eval",
        action="store_true",
        help="Run final nested evaluation with best params (default)",
    )
    final_eval_group.add_argument(
        "--no-final-eval",
        dest="final_eval",
        action="store_false",
        help="Skip final nested evaluation; useful only for smoke/preflight runs",
    )
    parser.set_defaults(final_eval=True)
    args = _Args()
    _ = parser.parse_args(namespace=args)

    if args.dataset == "3w":
        # Valid 3W models — names only for validation (lazy import of PyTorch deps)
        valid_models = {
            "lstm",
            "deeponet",
            "patchtst",
            "random_forest",
            "fkmad",
            "mambasl",
            "convtimenet",
            "convtran",
        }
        default_models = _load_model_manifest() or [
            "lstm",
            "deeponet",
            "patchtst",
            "random_forest",
            "fkmad",
            "mambasl",
            "convtimenet",
            "convtran",
        ]
    elif args.dataset == "spe_berg":
        # Valid SPE BERG models
        valid_models = {"lstm", "deeponet", "patchtst", "tcn"}
        default_models = ["lstm", "deeponet", "patchtst", "tcn"]
    elif args.dataset == "volve":
        # Valid Volve models
        valid_models = {"lstm", "deeponet", "patchtst", "tcn"}
        default_models = ["lstm", "deeponet", "patchtst", "tcn"]
    else:
        # Valid Ganymede models
        valid_models = {"lstm", "deeponet", "patchtst", "tcn"}
        default_models = ["lstm", "deeponet", "patchtst", "tcn"]

    models = args.models or default_models
    if args.trial_folds is not None and args.trial_folds < 2:
        parser.error("--trial-folds must be >= 2")
    if args.stage1_claim or args.stage1_segmented:
        if args.dataset != "3w":
            parser.error("--stage1-claim requires --dataset 3w")
        if len(models) != 1:
            parser.error("--stage1-claim requires exactly one model writer")
        if args.force and args.resume:
            parser.error("--force cannot be combined with Stage-1 resume")
        if args.force:
            parser.error("--force cannot replace immutable Stage-1 claim storage")
        if args.resume:
            parser.error("Stage-1 resume requires an owner-authorized route")
        if args.n_trials != 30:
            parser.error("--stage1-claim requires global target --n-trials 30")
        if args.trial_folds is None:
            args.trial_folds = 5
        if args.trial_folds != 5:
            parser.error("--stage1-claim requires --trial-folds 5")
        if not args.final_eval:
            parser.error("--stage1-claim requires final evaluation")
    if args.stage1_segmented:
        for flag in ('campaign-root', 'segment-walltime-seconds', 'max-segments'):
            if getattr(args, flag.replace('-', '_')) is None:
                parser.error(f'--stage1-segmented requires --{flag}')
        assert args.campaign_root is not None
        assert args.segment_walltime_seconds is not None
        assert args.max_segments is not None
        if (args.segment_reserve_seconds < 0 or args.first_unit_reserve_seconds < 0
                or args.segment_walltime_seconds <= args.segment_reserve_seconds
                or args.max_segments < 1 or not math.isfinite(args.admission_factor)
                or args.admission_factor < 1):
            parser.error('invalid segment admission controls')
        if args.segment_id is not None:
            try:
                _ = _path_component(args.segment_id, 'segment_id')
            except ResultContractError:
                parser.error('--segment-id must be a safe path component')
        if args.summary_only or args.skip_existing or args.runtime_shape_preflight:
            parser.error('--stage1-segmented cannot bypass execution with summary, skip or preflight controls')
        if models[0] not in valid_models or models[0] == 'random_forest':
            parser.error('--stage1-segmented requires a supported neural model')
        args.campaign_root = args.campaign_root.resolve()
        if args.storage_dir is not None and Path(args.storage_dir).resolve() != args.campaign_root / 'optuna':
            parser.error('--stage1-segmented storage must be <campaign-root>/optuna')
        args.storage_dir = str(args.campaign_root / 'optuna')
        if args.campaign_id is None:
            args.campaign_id = args.campaign_root.name
        try:
            exit_code = _run_segment_cli(args, models[0], segment_started)
        except BaseException as error:
            logger.debug("Stage-1 bootstrap refused", exc_info=True)
            exit_code = _reject_segment_bootstrap(args, error, segment_started)
        raise SystemExit(exit_code)
    if args.dataset != "3w" and args.feature_variant != "standard":
        parser.error("--feature-variant applies only to --dataset 3w")
    if args.dataset == "3w" and args.feature_variant != "standard":
        # Resolve (and refuse absent configs) before any dataset work so a
        # retired variant fails fast instead of mid-campaign. The standard
        # path performs no new check: it must resolve exactly as before.
        _resolve_3w_feature_variant(args.feature_variant)
    if args.runtime_shape_preflight:
        if args.dataset != "3w":
            parser.error("--runtime-shape-preflight requires --dataset 3w")
        if args.feature_variant != "standard":
            parser.error("--runtime-shape-preflight covers the standard feature set only")
        print(
            json.dumps(
                run_three_w_runtime_shape_preflight(),
                allow_nan=False,
                sort_keys=True,
            )
        )
        return

    output_dir = _resolve_output_dir(args.output_dir)
    campaign_id = args.campaign_id
    if args.dataset == "3w" and campaign_id is None:
        campaign_id = _utc_campaign_id("3w-hpo")
    if args.dataset == "3w":
        campaign_metadata = build_campaign_metadata(
            campaign_id=campaign_id if args.preprocessing_profile else None,
            preprocessing_profile=args.preprocessing_profile,
        )
    else:
        campaign_metadata = build_campaign_metadata(
            campaign_id=campaign_id,
            preprocessing_profile=args.preprocessing_profile,
            evaluation_track=args.evaluation_track,
        )
    if args.dataset != "3w" and campaign_metadata.get("campaign_id"):
        campaign_id = campaign_metadata["campaign_id"]
    forecasting_preprocessing_profile = (
        campaign_metadata.get("preprocessing_profile") or None
    )
    forecasting_evaluation_track = campaign_metadata.get("evaluation_track") or None
    storage_dir = args.storage_dir
    if storage_dir is None and campaign_id:
        storage_dir = output_dir / args.dataset / campaign_id
        if args.dataset == "3w" and campaign_metadata.get("preprocessing_profile"):
            storage_dir = storage_dir / campaign_metadata["preprocessing_profile"]
        elif campaign_metadata.get("preprocessing_profile") and campaign_metadata.get(
            "evaluation_track"
        ):
            storage_dir = (
                storage_dir
                / campaign_metadata["preprocessing_profile"]
                / campaign_metadata["evaluation_track"]
            )
        storage_dir = storage_dir / "optuna"

    campaign_summary_path = _summary_path(
        output_dir,
        args.dataset,
        campaign_id,
        preprocessing_profile=campaign_metadata.get("preprocessing_profile"),
        evaluation_track=campaign_metadata.get("evaluation_track"),
    )
    if args.summary_only:
        summary, expected_sources = merge_summary(
            output_dir=output_dir,
            dataset=args.dataset,
            campaign_id=campaign_id,
            models=models,
            horizon=args.horizon,
            preprocessing_profile=campaign_metadata.get("preprocessing_profile"),
            evaluation_track=campaign_metadata.get("evaluation_track"),
        )
        if any(
            not is_json_object(row) or row.get("status") != "ok"
            for row in summary.values()
        ):
            logger.error("Refusing to write HPO summary: one or more artifacts are incomplete")
            raise SystemExit(1)
        _publish_summary(
            _SummaryPublication(
                campaign_summary_path,
                args.dataset,
                expected_sources,
            ),
            summary,
        )
        logger.info("HPO summary saved: %s", campaign_summary_path)
        return

    prediction_protocol = None
    prediction_plan = None
    repository_identity = None
    repository_root: Path | None = None
    eligible_members = tuple(
        model_name
        for model_name in models
        if model_name in REQUIRED_MEMBER_NAMES
    )
    if (
        args.dataset == "3w"
        and args.final_eval
        and eligible_members
        and args.feature_variant != "standard"
    ):
        parser.error(
            "--feature-variant requires non-governed models: the governed 3W "
            "split authority binds configs/data/3w.yaml"
        )
    if args.dataset == "3w" and args.final_eval and eligible_members:
        for model_name in eligible_members:
            _ = load_registered_model_class(model_name)
        prediction_protocol = load_three_w_protocol()
        repository_root = canonical_repository_root()
        prediction_plan = _build_three_w_prediction_plan(
            repository_root,
            prediction_protocol,
        )
        repository_identity = capture_repository_identity(repository_root)

    logger.info("═" * 70)
    logger.info("OPTUNA HPO — %s", args.dataset.upper())
    logger.info(
        "  models=%s  n_trials=%d  device=%s  campaign=%s",
        models,
        args.n_trials,
        args.device,
        campaign_id or "legacy",
    )
    logger.info(
        "  output_dir=%s  storage_dir=%s", output_dir, storage_dir or "config/default"
    )
    logger.info("═" * 70)

    summary: JsonObject = {}
    expected_sources: dict[str, Path] = {}
    had_errors = False
    stage1_dispatch: _Stage1DispatchKwargs = (
        {"stage1_claim": True} if args.stage1_claim else {}
    )
    # The standard variant keeps the pre-flag call signature byte-identical.
    feature_variant_dispatch: _FeatureVariantKwargs = (
        {}
        if args.feature_variant == "standard"
        else {"feature_variant": args.feature_variant}
    )
    for model_name in models:
        source_path = _result_path(
            output_dir,
            args.dataset,
            campaign_id,
            model_name,
            horizon=args.horizon,
            preprocessing_profile=campaign_metadata.get("preprocessing_profile"),
            evaluation_track=campaign_metadata.get("evaluation_track"),
        )
        if model_name not in valid_models:
            had_errors = True
            logger.error("Unknown model: %s", model_name)
            artifact = _SummaryArtifact(
                model_name,
                args.dataset,
                campaign_summary_path,
                source_path,
            )
            row = _diagnostic_summary_row(artifact, ValidationStatus.INVALID)
            row["status"] = "error"
            row["error"] = "unknown_model"
            summary[model_name] = row
            continue

        logger.info("─" * 60)
        logger.info("HPO: %s", model_name)
        logger.info("─" * 60)
        start = time.time()
        inspection_path = _current_artifact_path(source_path)
        if not args.force and should_skip_existing(
            source_path,
            args.dataset,
            args.skip_existing,
        ):
            artifact = _SummaryArtifact(
                model_name,
                args.dataset,
                campaign_summary_path,
                inspection_path,
            )
            expected_sources[model_name] = inspection_path
            try:
                row = _skipped_summary_row(artifact)
            except ResultContractError as error:
                had_errors = True
                row = _diagnostic_summary_row(
                    artifact,
                    ValidationStatus.INCOMPLETE,
                )
                row["error"] = "incomplete_hpo_result"
                row["reasons"] = [f"{error.code}:{error.field}"]
            else:
                row["elapsed"] = 0.0
            summary[model_name] = row
            continue
        out_path = _claim_grade_output_path(source_path)
        preserve_existing_on_failure = source_path.exists()
        publication = _PendingJsonPublication(out_path)
        ordinary_result_finalized = False
        new_prediction_paths: list[Path] = []
        claim_publication_expected = (
            args.dataset == "3w"
            and prediction_plan is not None
            and model_name in REQUIRED_MEMBER_NAMES
        )

        try:
            prediction_material = None
            if args.dataset == "3w":
                if model_name == "random_forest":
                    result = run_3w_rf_hpo(
                        args.n_trials,
                        args.device,
                        campaign_id=campaign_id,
                        storage_dir=storage_dir,
                        resume=args.resume,
                        force=args.force,
                        trial_folds=args.trial_folds,
                        final_eval=args.final_eval,
                        preprocessing_profile=args.preprocessing_profile,
                        prediction_plan=prediction_plan,
                        **stage1_dispatch,
                        **feature_variant_dispatch,
                    )
                else:
                    result = run_3w_hpo(
                        model_name,
                        args.n_trials,
                        args.device,
                        campaign_id=campaign_id,
                        storage_dir=storage_dir,
                        resume=args.resume,
                        force=args.force,
                        trial_folds=args.trial_folds,
                        final_eval=args.final_eval,
                        preprocessing_profile=args.preprocessing_profile,
                        prediction_plan=(
                            prediction_plan
                            if model_name in REQUIRED_MEMBER_NAMES
                            else None
                        ),
                        **stage1_dispatch,
                        **feature_variant_dispatch,
                    )
            elif args.dataset == "spe_berg":
                result = run_spe_berg_hpo(
                    model_name,
                    args.horizon,
                    args.n_trials,
                    args.device,
                    campaign_id=campaign_id,
                    storage_dir=storage_dir,
                    resume=args.resume,
                    force=args.force,
                    final_eval=args.final_eval,
                    trial_folds=args.trial_folds,
                    convergence_stop=args.convergence_stop,
                    preprocessing_profile=forecasting_preprocessing_profile,
                    evaluation_track=forecasting_evaluation_track,
                )
            elif args.dataset == "volve":
                result = run_volve_hpo(
                    model_name,
                    args.horizon,
                    args.n_trials,
                    args.device,
                    campaign_id=campaign_id,
                    storage_dir=storage_dir,
                    resume=args.resume,
                    force=args.force,
                    final_eval=args.final_eval,
                    trial_folds=args.trial_folds,
                    convergence_stop=args.convergence_stop,
                    preprocessing_profile=forecasting_preprocessing_profile,
                    evaluation_track=forecasting_evaluation_track,
                )
            else:
                result = run_ganymede_hpo(
                    model_name,
                    args.horizon,
                    args.n_trials,
                    args.device,
                    campaign_id=campaign_id,
                    storage_dir=storage_dir,
                    resume=args.resume,
                    force=args.force,
                    final_eval=args.final_eval,
                    trial_folds=args.trial_folds,
                    convergence_stop=args.convergence_stop,
                    preprocessing_profile=forecasting_preprocessing_profile,
                    evaluation_track=forecasting_evaluation_track,
                )

            if isinstance(result, SegmentResult):
                raise Stage1ClaimError("segment_outcome", "Segment result on ordinary route")
            if isinstance(result, tuple):
                result, prediction_material = result
            elapsed = time.time() - start

            attach_campaign_metadata(
                cast("Mapping[str, CampaignPayloadValue]", result),
                campaign_metadata,
                output_path=out_path,
            )
            serialized_result = _make_serializable(result)
            if not args.final_eval:
                if not is_json_object(serialized_result):
                    raise ResultContractError(
                        "invalid_json_root", "artifact", "expected object"
                    )
                diagnostic_payload = dict(serialized_result)
                diagnostic_payload.update({
                    "artifact_kind": "hpo_model_result",
                    "hpo_schema_version": HPO_SCHEMA_VERSION,
                    "trial_metric_schema_version": TRIAL_METRIC_SCHEMA_VERSION,
                    "validation_status": ValidationStatus.INCOMPLETE.value,
                    "claim_grade": False,
                    "final_eval": False,
                })
                atomic_write_json(out_path, diagnostic_payload, publication=publication)
                artifact = _SummaryArtifact(
                    model_name, args.dataset, campaign_summary_path, out_path,
                )
                row = _diagnostic_summary_row(artifact, ValidationStatus.INCOMPLETE)
                row["elapsed"] = round(elapsed, 1)
                summary[model_name] = row
                expected_sources[model_name] = out_path
                publication.complete()
                ordinary_result_finalized = True
                logger.info("HPO diagnostic saved (final evaluation skipped): %s", out_path)
                continue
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
                    or campaign_id is None
                    or repository_identity is None
                    or repository_root is None
                ):
                    raise PredictionContractError(
                        "publication",
                        model_name,
                        "missing campaign source identity",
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
                    serialized_result,
                    campaign_id,
                    repository_identity,
                )
            claim_payload = _claim_grade_payload(serialized_result, args.dataset)
            if prediction_material is not None:
                if repository_root is None or repository_identity is None:
                    raise PredictionContractError(
                        "publication",
                        model_name,
                        "missing repository identity",
                    )
                require_repository_identity(
                    repository_root,
                    repository_identity,
                )
            atomic_write_json(out_path, claim_payload, publication=publication)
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
                        "protocol",
                        model_name,
                        "prediction protocol unavailable",
                    )
                artifact = _SummaryArtifact(
                    model_name,
                    args.dataset,
                    campaign_summary_path,
                    out_path,
                )
                selection = build_selection_receipt(artifact)
                if selection.effective_execution != execution_snapshot:
                    raise PredictionContractError(
                        "config_binding",
                        model_name,
                        "HPO source execution snapshot differs",
                    )
                witness = prediction_plan.witness
                witness_sha256 = hashlib.sha256(
                    canonical_file_bytes(witness_payload(witness))
                ).hexdigest()
                oof_rows = sorted(
                    (
                        (identity, target)
                        for fold in prediction_material.folds
                        for identity, target in zip(
                            fold.identities,
                            fold.targets,
                            strict=True,
                        )
                    ),
                    key=lambda row: row[0],
                )
                oof_ids = tuple(row[0] for row in oof_rows)
                oof_targets = tuple(row[1] for row in oof_rows)
                target_bytes = targets_canonical_json.encode("utf-8")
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
                    targets_sha256=hashlib.sha256(target_bytes).hexdigest(),
                    oof_alignment_fingerprint=partition_alignment(
                        "oof",
                        witness.dataset_fingerprint,
                        witness.split_fingerprint,
                        witness.class_labels,
                        oof_ids,
                        oof_targets,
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
                    evidence,
                    model_name,
                    witness,
                    witness_sha256,
                    selection,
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
                        "member",
                        model_name,
                        "member missing from protocol",
                    )
                sidecar_sha256 = hashlib.sha256(
                    canonical_file_bytes(prediction_evidence_payload(evidence))
                ).hexdigest()
                prediction_receipt = prediction_artifact_receipt(
                    protocol_member.artifact_path,
                    sidecar_sha256,
                    prediction_protocol.witness_path,
                    evidence,
                )
                prepared_row = _complete_summary_row(
                    artifact,
                    prediction_receipt,
                )
                require_repository_identity(
                    repository_root,
                    repository_identity,
                )
                witness_path = resolve_relative(
                    campaign_summary_path.parent,
                    prediction_protocol.witness_path,
                    "witness_path",
                )
                if not witness_path.exists():
                    new_prediction_paths.append(witness_path)
                observed_witness_sha256 = write_benchmark_witness(
                    campaign_summary_path.parent,
                    prediction_protocol.witness_path,
                    witness,
                )
                if observed_witness_sha256 != witness_sha256:
                    raise PredictionContractError(
                        "witness",
                        model_name,
                        "published witness digest differs",
                    )
                require_repository_identity(
                    repository_root,
                    repository_identity,
                )
                sidecar_path = resolve_relative(
                    campaign_summary_path.parent,
                    protocol_member.artifact_path,
                    "prediction_artifact",
                )
                if not sidecar_path.exists():
                    new_prediction_paths.append(sidecar_path)
                observed_sidecar_sha256 = write_prediction_artifact(
                    campaign_summary_path.parent,
                    protocol_member.artifact_path,
                    evidence,
                )
                if observed_sidecar_sha256 != sidecar_sha256:
                    raise PredictionContractError(
                        "artifact_digest",
                        model_name,
                        "published sidecar digest differs",
                    )
                require_repository_identity(
                    repository_root,
                    repository_identity,
                )
                publication.complete()
                ordinary_result_finalized = True

            tm = parse_metric_json_object(
                json.dumps(
                    claim_payload.get("test_metrics", {}), allow_nan=False
                )
            )
            hpo_metrics = parse_metric_json_object(
                json.dumps(claim_payload.get("hpo", {}), allow_nan=False)
            )
            best_value = format_metric(
                read_direct_metric(hpo_metrics, "best_value"), precision=4
            )
            if args.dataset == "3w":
                logger.info(
                    "✓ %s: %s (best_trial_value=%s, %d trials, %.0fs)",
                    model_name,
                    format_direct_metrics(
                        tm, ("accuracy", "f1_macro"), precision=4
                    ),
                    best_value,
                    hpo_metrics.get("n_trials", 0),
                    elapsed,
                )
            else:
                logger.info(
                    "✓ %s: %s (best_trial_value=%s, %d trials, %.0fs)",
                    model_name,
                    format_direct_metrics(tm, ("mae", "r2_prod"), precision=4),
                    best_value,
                    hpo_metrics.get("n_trials", 0),
                    elapsed,
                )

            if prepared_row is None:
                artifact = _SummaryArtifact(
                    model_name,
                    args.dataset,
                    campaign_summary_path,
                    out_path,
                )
                row = _complete_summary_row(artifact, prediction_receipt)
            else:
                row = prepared_row
            row["elapsed"] = round(elapsed, 1)
            summary[model_name] = row
            expected_sources[model_name] = out_path
            publication.complete()
            ordinary_result_finalized = True

        except (Exception, KeyboardInterrupt) as e:
            publication.rollback()
            if not ordinary_result_finalized:
                for created_path in reversed(new_prediction_paths):
                    created_path.unlink(missing_ok=True)
                for created_parent in sorted(
                    {path.parent for path in new_prediction_paths},
                    key=lambda path: len(path.parts),
                    reverse=True,
                ):
                    try:
                        created_parent.rmdir()
                    except OSError as cleanup_error:
                        logger.debug(
                            "Prediction rollback kept directory %s: %s",
                            created_parent,
                            cleanup_error,
                        )
            had_errors = True
            elapsed = time.time() - start
            logger.error("✗ %s failed: %s (%.1fs)", model_name, e, elapsed)
            traceback.print_exc()
            error_result = _hpo_error_payload(e, elapsed=elapsed, path=out_path)
            error_result["status"] = "error"
            error_result["traceback"] = traceback.format_exc()
            error_artifact = _SummaryArtifact(
                model_name,
                args.dataset,
                campaign_summary_path,
                out_path,
            )
            error_result["trial_metrics"] = _diagnostic_summary_row(
                error_artifact,
                ValidationStatus.INVALID,
            )["trial_metrics"]
            summary[model_name] = error_result
            try:
                attach_campaign_metadata(
                    error_result, campaign_metadata, output_path=out_path
                )
                serialized_error = _make_serializable(error_result)
                if not is_json_object(serialized_error):
                    raise ResultContractError(
                        "invalid_json_root",
                        "hpo_error",
                        "expected object",
                    )
                error_path = (
                    _diagnostic_error_path(source_path)
                    if (
                        preserve_existing_on_failure
                        or ordinary_result_finalized
                        or claim_publication_expected
                    )
                    else out_path
                )
                atomic_write_json(error_path, serialized_error)
            except OSError as write_err:
                logger.warning(
                    "Could not write error artifact for %s: %s", out_path, write_err
                )
            if isinstance(e, KeyboardInterrupt):
                raise SystemExit(130) from e

    # Save summary unless this is an array task.
    if args.no_summary:
        logger.info("HPO summary skipped (--no-summary)")
    elif had_errors:
        logger.error("Refusing to write HPO summary: one or more models failed")
    else:
        _publish_summary(
            _SummaryPublication(
                campaign_summary_path,
                args.dataset,
                expected_sources,
            ),
            summary,
        )
        logger.info("HPO summary saved: %s", campaign_summary_path)

    if had_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    _ = main()
