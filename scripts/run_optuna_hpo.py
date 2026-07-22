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
import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, Unpack

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import optuna
from omegaconf import OmegaConf

from offshore_dl.utils.config import load_merged_config
from offshore_dl.data.datasets import (
    ThreeWFeatureDataset,
    GanymedeDataset,
    SPEBergDataset,
    VolveDataset,
)
from offshore_dl.evaluation.cv import (
    GroupedExpandingWindowCV,
    GroupedTemporalHoldoutSplitter,
    HoldoutSplitter,
    StratifiedGroupKFoldSKLearn,
    resolve_cv_gap,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.aggregation import (
    FoldResult,
    MetricInputValue,
    format_direct_metrics,
    format_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_metric_json_object,
    parse_json_value,
)
from offshore_dl.training import optuna_objective_metric
from offshore_dl.training.hpo_result_schema import (
    ResultContractError,
    ValidationStatus,
    is_claim_grade_hpo_result,
)
from offshore_dl.training.hpo_summary_publication import (
    SummaryPublication as _SummaryPublication,
    complete_summary_row as _complete_summary_row,
    diagnostic_summary_row as _diagnostic_summary_row,
    publish_summary as _publish_summary,
    skipped_summary_row as _skipped_summary_row,
)
from offshore_dl.training.hpo_summary_integrity import (
    SummaryArtifact as _SummaryArtifact,
)
from offshore_dl.training.hpo_claim_parser import (
    HpoClaimContractError,
    parse_complete_trial_evidence,
)
from offshore_dl.training.hpo_artifact_writer import (
    PendingJsonPublication as _PendingJsonPublication,
    artifact_authority_exists as _artifact_authority_exists,
    claim_grade_output_path as _claim_grade_output_path,
    claim_grade_payload as _claim_grade_payload,
    current_artifact_path as _current_artifact_path,
    diagnostic_error_path as _diagnostic_error_path,
    hpo_error_payload as _hpo_error_payload,
    path_component as _path_component,
    resolve_output_dir as _resolve_output_dir,
    result_dir as _result_dir,
    storage_safe as _storage_safe, atomic_write_json, should_skip_existing,
)
from offshore_dl.training.hpo_random_forest_schema import (
    RandomForestKwargs as _RandomForestKwargs,
    random_forest_kwargs as _random_forest_kwargs,
)
from offshore_dl.training.hpo_runtime_helpers import (
    forecast_model_kwargs as _forecast_model_kwargs,
    load_pytorch_deps as _load_pytorch_deps,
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
from offshore_dl.utils.campaign import (
    attach_campaign_metadata,
    build_campaign_metadata,
    track_filter_shutdowns,
)
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.serialization import make_serializable as _make_serializable

if TYPE_CHECKING:
    from sklearn.ensemble import RandomForestClassifier as _RandomForestClassifier
    from offshore_dl.training.optuna_utils import HpoResult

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


class _RandomForestObjectiveTrial(TrialWithCvAttrs, Protocol):
    def report(self, value: float, step: int) -> None: ...

    def should_prune(self) -> bool: ...


_ModelEntry = TypedDict(
    "_ModelEntry",
    {"class": type, "config": str, "kwargs": JsonObject},
)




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
    resume: bool = False
    final_eval: bool = True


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


def _load_3w_feature_dataset_for_hpo() -> ThreeWFeatureDataset:
    """Load 3W statistical features with an HPO-safe memory profile.

    The default 3W config keeps raw instance DataFrames in memory.  That is
    convenient for interactive training but too large for the lab GPU
    partition: Stage-1 HPO array tasks were killed while pre-computing
    descriptors.  For HPO we cache only raw float arrays during descriptor
    extraction, then release those raw caches because the feature dataset serves
    pre-computed ``(14, 27)`` matrices afterwards.
    """
    dataset = ThreeWFeatureDataset("configs/data/3w.yaml", cache_in_memory=False)
    dataset.release_inner_cache()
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
) -> None:
    """Set a campaign-scoped SQLite storage path on the config."""
    if storage_dir is None:
        return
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
    OmegaConf.update(cfg, "optuna.storage", f"sqlite:///{db_path}", merge=True)


def _split_metadata(
    *,
    n_train: int,
    n_test: int,
    n_cv_folds: int,
    n_trial_folds: int | None = None,
) -> dict:
    """Build common split metadata for result artifacts."""
    meta = {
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
    best_params: dict,
    best_kwargs: dict,
    required_params: tuple[str, ...] = (),
) -> dict:
    result_params = dict(best_params)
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
) -> dict:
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
    best_params: dict,
    base_kwargs: dict,
    cfg,
) -> dict:
    """Apply selected HPO params consistently for final retraining/eval.

    ``BaseModel.configure_optimizers`` reads optimizer settings from config
    before falling back to model attributes, so final evaluation must mirror
    the trial-time routing in ``OptunaObjective`` for ``lr`` and
    ``weight_decay``.
    """
    from offshore_dl.training.optuna_utils import OptunaObjective

    final_kwargs = dict(base_kwargs)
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
    deps = _load_pytorch_deps()
    models: dict[str, _ModelEntry] = {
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


def _model_search_space(config_path: str) -> JsonObject:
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
    return parsed


def _model_architecture(config_path: str) -> JsonObject:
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




# ═══════════════════════════════════════════════════════════════════
# 3W CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════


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
) -> dict:
    """Run HPO for a 3W model."""
    from offshore_dl.training.experiment import ExperimentRunner
    from offshore_dl.training.optuna_utils import run_hpo

    _reject_forbidden_a3_preprocessing(
        campaign_id=campaign_id,
        preprocessing_profile=preprocessing_profile,
    )
    set_global_seed(42)

    THREE_W_MODELS = _get_3w_models()
    entry = THREE_W_MODELS[model_name]
    search_space = _model_search_space(entry["config"])
    logger.info("  Search space: %s", list(search_space.keys()))

    cfg = load_merged_config(
        "configs/base.yaml", "configs/data/3w.yaml", entry["config"]
    )
    cfg.training.max_epochs = 50  # shorter per trial for HPO
    cfg.training.batch_size = 64
    cfg.device = device
    cfg.training.scheduler = "cosine"
    cfg.training.checkpoint_metric = "f1_macro"
    cfg.training.checkpoint_mode = "max"
    study_name = _campaign_study_name(
        "3w",
        model_name,
        campaign_id=campaign_id,
        preprocessing_profile=preprocessing_profile,
    )
    _configure_optuna_storage(
        cfg,
        storage_dir,
        study_name,
        resume=resume,
        force=force,
    )

    dataset = _load_3w_feature_dataset_for_hpo()
    logger.info("  3W loaded: %d samples", len(dataset))

    # Holdout split for final evaluation
    labels = np.array([int(dataset[i][1]) for i in range(len(dataset))])
    groups = np.array(
        [dataset[i][2].get("instance_id", i) for i in range(len(dataset))]
    )
    holdout = HoldoutSplitter(
        test_ratio=0.2,
        mode="stratified_group",
        labels=labels,
        groups=groups,
    )
    train_pool, test_indices = holdout.split(len(dataset))
    logger.info("  Holdout: train=%d, test=%d", len(train_pool), len(test_indices))

    # Inner CV for HPO trials — needs labels/groups for stratified split
    pool_labels = labels[train_pool]
    pool_groups = groups[train_pool]

    from torch.utils.data import Subset

    train_dataset = Subset(dataset, train_pool.tolist())

    n_trial_folds = trial_folds or 5
    cv = StratifiedGroupKFoldSKLearn(
        n_folds=n_trial_folds,
        labels=pool_labels,
        groups=pool_groups,
        seed=42,
    )

    hpo_result = run_hpo(
        model_class=entry["class"],
        dataset=train_dataset,
        cv_strategy=cv,
        cfg=cfg,
        model_kwargs=entry["kwargs"],
        primary_metric="f1_macro",
        search_space=search_space,
        n_trials=n_trials,
        study_name=study_name,
        direction="maximize",
        resume=resume,
        classification_preprocessing_profile=preprocessing_profile,
    )

    logger.info(
        "  Best params: %s (value=%.4f, trials=%d)",
        hpo_result["best_params"],
        hpo_result["best_value"],
        hpo_result["n_trials_started_this_run"],
    )

    # ── Final evaluation with best params ──
    best_kwargs = dict(entry["kwargs"])
    best_cfg = load_merged_config(
        "configs/base.yaml", "configs/data/3w.yaml", entry["config"]
    )
    best_cfg.training.max_epochs = 50  # same as HPO trials — lr schedule must match
    best_cfg.training.batch_size = 64
    best_cfg.device = device
    best_cfg.training.scheduler = "cosine"
    best_cfg.training.checkpoint_metric = "f1_macro"
    best_cfg.training.checkpoint_mode = "max"

    best_kwargs = _apply_best_params_to_final_eval(
        best_params=hpo_result["best_params"],
        base_kwargs=best_kwargs,
        cfg=best_cfg,
    )
    if model_name == "fkmad":
        if preprocessing_profile == A2_DUAL_BRANCH_PROFILE:
            best_kwargs.setdefault("branch_mode", A2_BRANCH_MODE)
        elif _is_a3_single_branch_campaign(campaign_id):
            best_kwargs.setdefault("branch_mode", A3_BRANCH_MODE)
    required_result_params = _required_result_params(
        model_name,
        campaign_id=campaign_id,
        preprocessing_profile=preprocessing_profile,
    )
    result_best_params = _best_params_for_result(
        best_params=hpo_result["best_params"],
        best_kwargs=best_kwargs,
        required_params=required_result_params,
    )

    split_metadata = _split_metadata(
        n_train=len(train_pool),
        n_test=len(test_indices),
        n_cv_folds=5,
        n_trial_folds=n_trial_folds,
    )
    if final_eval:
        final_cv = StratifiedGroupKFoldSKLearn(
            n_folds=5,
            labels=pool_labels,
            groups=pool_groups,
            seed=42,
        )
        runner = ExperimentRunner(
            model_class=entry["class"],
            dataset=dataset,
            cv_strategy=final_cv,
            cfg=best_cfg,
            model_kwargs=best_kwargs,
            classification_preprocessing_profile=preprocessing_profile,
        )
        nested_result = runner.run_nested(
            train_pool=train_pool,
            test_indices=test_indices,
            use_mlflow=True,
        )
        test_metrics = nested_result["test_metrics"]
        cv_aggregate = nested_result["cv_aggregate"]
        retrain_history = nested_result.get("retrain_history", {})
        preprocessing_metadata = nested_result.get("preprocessing_metadata")
        model_shape_metadata = nested_result.get("model_shape_metadata")
        if model_shape_metadata is not None:
            for model_kwarg_key in (
                "branch_mode",
                "n_vars",
                "raw_n_vars",
                "profile_n_vars",
                "profile_name",
            ):
                metadata_value = model_shape_metadata.get(model_kwarg_key)
                if metadata_value is not None:
                    best_kwargs[model_kwarg_key] = metadata_value
    else:
        logger.warning(
            "  Final evaluation disabled; artifact will not validate as complete"
        )
        test_metrics = {}
        cv_aggregate = {}
        retrain_history = {}
        preprocessing_metadata = None
        model_shape_metadata = None

    serialized_trials = parse_json_value(
        json.dumps(hpo_result.get("trials", []), allow_nan=False)
    )
    serialized_best_params = parse_json_value(
        json.dumps(result_best_params, allow_nan=False)
    )
    if not is_json_object(serialized_best_params):
        raise ResultContractError(
            "invalid_best_params",
            "hpo.best_params",
            "expected JSON object",
        )
    serialized_state = parse_json_value(
        json.dumps(copy_trial_state_fields(hpo_result), allow_nan=False)
    )
    if not is_json_object(serialized_state):
        raise ResultContractError(
            "invalid_trial_state",
            "hpo",
            "expected JSON object",
        )
    hpo_payload: JsonObject = dict(serialized_state)
    hpo_payload["best_params"] = serialized_best_params
    hpo_payload["best_value"] = hpo_result["best_value"]
    hpo_payload["trials"] = serialized_trials
    best_trial = hpo_result.get("best_trial")
    if best_trial is None:
        logger.warning(
            "  HPO result has no best_trial; output remains diagnostic-only"
        )
    else:
        hpo_payload["best_trial"] = best_trial

    return {
        "hpo": hpo_payload,
        "selection_metric": "f1_macro",
        "checkpoint_metric": "f1_macro",
        "test_metrics": test_metrics,
        "cv_aggregate": cv_aggregate,
        "split_metadata": split_metadata,
        "retrain_history": retrain_history,
        "preprocessing_metadata": preprocessing_metadata,
        "model_shape_metadata": model_shape_metadata,
        "preprocessing_profile": preprocessing_profile or "A0_current_baseline",
        "baseline_kwargs": entry["kwargs"],
        "best_kwargs": best_kwargs,
    }


# ═══════════════════════════════════════════════════════════════════
# 3W CLASSIFICATION — SKLEARN MODELS (Random Forest, etc.)
# ═══════════════════════════════════════════════════════════════════


def _suggest_param(trial, name: str, spec: dict):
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
) -> dict:
    """Run sklearn Random Forest HPO for 3W classification.

    Custom Optuna objective: each trial samples RF hyperparameters from
    the YAML search space, runs 5-fold StratifiedGroupKFoldSKLearn inner CV,
    and maximizes mean f1_macro.  After the study completes, the best params
    are used to retrain on the full training pool and evaluate on held-out test.
    """
    if TYPE_CHECKING:
        def classifier_factory(
            **_kwargs: Unpack[_RandomForestKwargs],
        ) -> _RandomForestClassifier: ...
    else:
        from sklearn.ensemble import RandomForestClassifier as classifier_factory

    def build_classifier(
        kwargs: _RandomForestKwargs,
    ) -> _RandomForestClassifier:
        return classifier_factory(
            n_estimators=kwargs["n_estimators"],
            max_depth=kwargs["max_depth"],
            min_samples_split=kwargs["min_samples_split"],
            min_samples_leaf=kwargs["min_samples_leaf"],
            max_features=kwargs["max_features"],
            class_weight=kwargs["class_weight"],
            n_jobs=kwargs["n_jobs"],
            random_state=kwargs["random_state"],
        )

    _reject_forbidden_a3_preprocessing(
        campaign_id=campaign_id,
        preprocessing_profile=preprocessing_profile,
    )
    set_global_seed(42)

    model_cfg = OmegaConf.load("configs/models/random_forest.yaml")
    search_space = OmegaConf.to_container(
        model_cfg.model.optuna_search_space,
        resolve=True,
    )
    base_arch = _model_architecture("configs/models/random_forest.yaml")
    logger.info("  RF search space: %s", list(search_space.keys()))

    # Load dataset and extract numpy arrays
    dataset = _load_3w_feature_dataset_for_hpo()
    n = len(dataset)
    logger.info("  3W loaded: %d samples", n)

    n_features = dataset[0][0].shape[0]  # window_size (14)
    n_sensors = dataset[0][0].shape[1]  # 27
    flat_dim = n_features * n_sensors

    X_all = np.empty((n, flat_dim), dtype=np.float32)
    Y_all = np.empty(n, dtype=np.int64)
    for i in range(n):
        x, y, _ = dataset[i]
        X_all[i] = x.numpy().reshape(-1)
        Y_all[i] = int(y)

    labels = np.array([int(dataset[i][1]) for i in range(n)])
    groups = np.array([dataset[i][2].get("instance_id", i) for i in range(n)])

    # Holdout split
    holdout = HoldoutSplitter(
        test_ratio=0.2,
        mode="stratified_group",
        labels=labels,
        groups=groups,
    )
    train_pool, test_indices = holdout.split(n)
    logger.info("  Holdout: train=%d, test=%d", len(train_pool), len(test_indices))

    X_train_pool, Y_train_pool = X_all[train_pool], Y_all[train_pool]
    X_test, Y_test = X_all[test_indices], Y_all[test_indices]

    pool_labels = labels[train_pool]
    pool_groups = groups[train_pool]

    # Inner CV for trials
    n_trial_folds = trial_folds or 5
    inner_cv = StratifiedGroupKFoldSKLearn(
        n_folds=n_trial_folds,
        labels=pool_labels,
        groups=pool_groups,
        seed=42,
    )
    inner_splits = inner_cv.get_splits(len(train_pool))
    final_cv = StratifiedGroupKFoldSKLearn(
        n_folds=5,
        labels=pool_labels,
        groups=pool_groups,
        seed=42,
    )
    final_splits = final_cv.get_splits(len(train_pool))

    # Optuna objective
    def objective(trial: _RandomForestObjectiveTrial) -> float:
        reset_trial_metric_attrs(trial)
        params = {
            name: _suggest_param(trial, name, spec)
            for name, spec in search_space.items()
        }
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

            clf = build_classifier(rf_kwargs)
            clf.fit(X_tr, Y_tr)
            preds = clf.predict(X_va)
            probs = clf.predict_proba(X_va)

            metrics: dict[str, MetricInputValue] = MetricRegistry.compute(
                "classification",
                preds,
                Y_va,
                prediction_scores=probs,
            )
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
        "configs/base.yaml",
        "configs/data/3w.yaml",
        "configs/models/random_forest.yaml",
    )
    study_name = (
        f"3w_random_forest_{campaign_id}" if campaign_id else "3w_random_forest"
    )
    _configure_optuna_storage(
        cfg,
        storage_dir,
        study_name,
        resume=resume,
        force=force,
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
        load_if_exists=resume,
    )

    def run_attributed_optimization() -> HpoTrialStateFields:
        invocation = start_optuna_invocation(study)
        study.optimize(
            attribute_objective_to_invocation(objective, invocation),
            n_trials=n_trials,
        )
        return trial_state_accounting(study, invocation).serialized_fields()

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
        return {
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
        }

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
    for fold_idx, (local_train, local_val) in enumerate(final_splits):
        X_tr, Y_tr = X_train_pool[local_train], Y_train_pool[local_train]
        X_va, Y_va = X_train_pool[local_val], Y_train_pool[local_val]

        clf = build_classifier(final_rf_kwargs)
        clf.fit(X_tr, Y_tr)
        preds = clf.predict(X_va)
        probs = clf.predict_proba(X_va)
        metrics = MetricRegistry.compute(
            "classification",
            preds,
            Y_va,
            prediction_scores=probs,
        )
        cv_fold_results.append({"fold_idx": fold_idx, "metrics": metrics})
        if mlflow:
            metric_payload = parse_metric_json_object(json.dumps(metrics))
            f1 = read_direct_metric(metric_payload, "f1_macro")
            if f1.available and f1.value is not None:
                mlflow.log_metric(f"cv_fold_{fold_idx}_f1_macro", f1.value)

    cv_agg = aggregate_cv_fold_metrics(cv_fold_results)

    # Retrain on full pool → held-out test
    final_clf = build_classifier(final_rf_kwargs)
    final_clf.fit(X_train_pool, Y_train_pool)
    test_preds = final_clf.predict(X_test)
    test_probs = final_clf.predict_proba(X_test)
    test_metrics = MetricRegistry.compute(
        "classification",
        test_preds,
        Y_test,
        prediction_scores=test_probs,
    )
    test_metric_payload = parse_metric_json_object(json.dumps(test_metrics))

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

    return {
        "hpo": {
            "best_trial": best_trial.number,
            "best_params": best_params,
            "best_value": best_value,
            **state_fields,
            "trials": trial_summaries,
        },
        "test_metrics": test_metrics,
        "cv_aggregate": cv_agg,
        "cv_fold_results": cv_fold_results,
        "selection_metric": "f1_macro",
        "checkpoint_metric": "not_applicable_sklearn",
        "split_metadata": split_metadata,
        "baseline_kwargs": base_arch,
        "best_kwargs": final_kwargs,
    }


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
) -> dict:
    """Run HPO for a Ganymede model at a specific horizon."""
    from offshore_dl.training.experiment import ExperimentRunner
    from offshore_dl.training.optuna_utils import run_hpo

    set_global_seed(42)

    GANYMEDE_MODELS = _get_ganymede_models()
    entry = GANYMEDE_MODELS[model_name]
    search_space = _model_search_space(entry["config"])

    cfg = load_merged_config(
        "configs/base.yaml", "configs/data/ganymede.yaml", entry["config"]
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
    _configure_optuna_storage(
        cfg,
        storage_dir,
        study_name,
        resume=resume,
        force=force,
    )

    horizon_days = int(horizon.replace("h", ""))
    dataset = GanymedeDataset(
        "configs/data/ganymede.yaml",
        horizon=horizon_days,
        filter_shutdowns=track_filter_shutdowns(evaluation_track),
    )
    logger.info("  Ganymede %s loaded: %d samples", horizon, len(dataset))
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
    cv = GroupedExpandingWindowCV(groups=groups[train_pool], n_splits=3, gap=cv_gap)

    from torch.utils.data import Subset

    train_dataset = Subset(dataset, train_pool.tolist())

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
    )

    logger.info(
        "  Best params: %s (value=%.4f)",
        hpo_result["best_params"],
        hpo_result["best_value"],
    )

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

    return {
        "hpo": {
            "best_trial": _required_best_trial(hpo_result),
            "best_params": hpo_result["best_params"],
            "best_value": hpo_result["best_value"],
            **copy_trial_state_fields(hpo_result),
            "trials": hpo_result.get("trials", []),
        },
        "selection_metric": "mae",
        "checkpoint_metric": str(
            _cfg_get(best_cfg.training, "checkpoint_metric", "val_loss")
        ),
        "test_metrics": nested_result["test_metrics"],
        "cv_aggregate": nested_result["cv_aggregate"],
        "split_metadata": _forecast_split_metadata(
            cfg,
            dataset,
            n_train=len(train_pool),
            n_test=len(test_indices),
            n_cv_folds=nested_result.get("n_cv_folds", 0),
            n_trial_folds=3,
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
) -> dict:
    """Run HPO for a SPE BERG model at a specific horizon."""
    from offshore_dl.training.experiment import ExperimentRunner
    from offshore_dl.training.optuna_utils import run_hpo

    set_global_seed(42)

    SPE_BERG_MODELS = _get_spe_berg_models()
    entry = SPE_BERG_MODELS[model_name]
    search_space = _model_search_space(entry["config"])

    cfg = load_merged_config(
        "configs/base.yaml", "configs/data/spe_berg.yaml", entry["config"]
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
    _configure_optuna_storage(
        cfg,
        storage_dir,
        study_name,
        resume=resume,
        force=force,
    )

    horizon_days = int(horizon.replace("h", ""))
    dataset = SPEBergDataset(
        "configs/data/spe_berg.yaml",
        horizon=horizon_days,
        filter_shutdowns=track_filter_shutdowns(evaluation_track),
    )
    logger.info("  SPE BERG %s loaded: %d samples", horizon, len(dataset))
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
    cv = GroupedExpandingWindowCV(groups=groups[train_pool], n_splits=3, gap=cv_gap)

    from torch.utils.data import Subset

    train_dataset = Subset(dataset, train_pool.tolist())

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
    )

    logger.info(
        "  Best params: %s (value=%.4f)",
        hpo_result["best_params"],
        hpo_result["best_value"],
    )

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

    return {
        "hpo": {
            "best_trial": _required_best_trial(hpo_result),
            "best_params": hpo_result["best_params"],
            "best_value": hpo_result["best_value"],
            **copy_trial_state_fields(hpo_result),
            "trials": hpo_result.get("trials", []),
        },
        "selection_metric": "mae",
        "checkpoint_metric": str(
            _cfg_get(best_cfg.training, "checkpoint_metric", "val_loss")
        ),
        "test_metrics": nested_result["test_metrics"],
        "cv_aggregate": nested_result["cv_aggregate"],
        "split_metadata": _forecast_split_metadata(
            cfg,
            dataset,
            n_train=len(train_pool),
            n_test=len(test_indices),
            n_cv_folds=nested_result.get("n_cv_folds", 0),
            n_trial_folds=3,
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
) -> dict:
    """Run HPO for a Volve model at a specific horizon."""
    from offshore_dl.training.experiment import ExperimentRunner
    from offshore_dl.training.optuna_utils import run_hpo

    set_global_seed(42)

    VOLVE_MODELS = _get_volve_models()
    entry = VOLVE_MODELS[model_name]
    search_space = _model_search_space(entry["config"])

    cfg = load_merged_config(
        "configs/base.yaml", "configs/data/volve.yaml", entry["config"]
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
    _configure_optuna_storage(
        cfg,
        storage_dir,
        study_name,
        resume=resume,
        force=force,
    )

    horizon_days = int(horizon.replace("h", ""))
    dataset = VolveDataset(
        "configs/data/volve.yaml",
        horizon=horizon_days,
        filter_shutdowns=track_filter_shutdowns(evaluation_track),
    )
    logger.info("  Volve %s loaded: %d samples", horizon, len(dataset))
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
    cv = GroupedExpandingWindowCV(groups=groups[train_pool], n_splits=3, gap=cv_gap)

    from torch.utils.data import Subset

    train_dataset = Subset(dataset, train_pool.tolist())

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
    )

    logger.info(
        "  Best params: %s (value=%.4f)",
        hpo_result["best_params"],
        hpo_result["best_value"],
    )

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

    return {
        "hpo": {
            "best_trial": _required_best_trial(hpo_result),
            "best_params": hpo_result["best_params"],
            "best_value": hpo_result["best_value"],
            **copy_trial_state_fields(hpo_result),
            "trials": hpo_result.get("trials", []),
        },
        "selection_metric": "mae",
        "checkpoint_metric": str(
            _cfg_get(best_cfg.training, "checkpoint_metric", "val_loss")
        ),
        "test_metrics": nested_result["test_metrics"],
        "cv_aggregate": nested_result["cv_aggregate"],
        "split_metadata": _forecast_split_metadata(
            cfg,
            dataset,
            n_train=len(train_pool),
            n_test=len(test_indices),
            n_cv_folds=nested_result.get("n_cv_folds", 0),
            n_trial_folds=3,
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
            summary[model_name] = _complete_summary_row(artifact)
        except ResultContractError as error:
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


def main() -> None:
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
        }
        default_models = _load_model_manifest() or [
            "lstm",
            "deeponet",
            "patchtst",
            "random_forest",
            "fkmad",
            "mambasl",
            "convtimenet",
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

        try:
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
                    preprocessing_profile=forecasting_preprocessing_profile,
                    evaluation_track=forecasting_evaluation_track,
                )

            elapsed = time.time() - start

            attach_campaign_metadata(result, campaign_metadata, output_path=out_path)
            serialized_result = _make_serializable(result)
            claim_payload = _claim_grade_payload(serialized_result, args.dataset)
            atomic_write_json(out_path, claim_payload, publication=publication)

            tm = parse_metric_json_object(
                json.dumps(claim_payload.get("test_metrics", {}))
            )
            hpo_metrics = parse_metric_json_object(
                json.dumps(claim_payload.get("hpo", {}))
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

            artifact = _SummaryArtifact(
                model_name,
                args.dataset,
                campaign_summary_path,
                out_path,
            )
            row = _complete_summary_row(artifact)
            row["elapsed"] = round(elapsed, 1)
            summary[model_name] = row
            expected_sources[model_name] = out_path
            publication.complete()

        except (Exception, KeyboardInterrupt) as e:
            publication.rollback()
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
                    if preserve_existing_on_failure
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
