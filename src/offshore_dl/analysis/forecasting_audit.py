"""Forecasting-result audit utilities for MASE-first reporting.

The audit is intentionally protocol-preserving: it reads existing result JSONs,
classifies metric provenance, and writes evidence artifacts before any model or
experiment protocol changes are considered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Callable, Hashable, Iterable, Mapping
from pathlib import Path
from statistics import median
from typing import Any, Literal, Protocol, TypeAlias

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_consumer import (
    forecasting_purpose_provenances,
    load_forecasting_artifact_for_consumer,
)
from offshore_dl.data.forecasting_well_selection import (
    resolve_forecasting_well_selection,
)
from offshore_dl.data.preprocessing_schema import validate_preprocessing_config
from offshore_dl.evaluation.aggregation import (
    MetricAvailability,
    MetricContainerInput,
    read_direct_metric,
)
from offshore_dl.evaluation.artifact_purpose_guard import (
    ArtifactPurposeError,
    reject_non_claim_artifact,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_metric_json_object,
)
from offshore_dl.utils.campaign import CAMPAIGN_METADATA_KEYS, infer_result_context
from offshore_dl.utils.config import load_merged_config

DATASETS = ("ganymede", "spe_berg", "inner_mongolia", "volve")
HORIZONS = (7, 14, 30, 90)
METRICS = ("mae", "rmse", "r2", "r2_prod", "mase")
METRIC_METADATA = (
    "mase_denominator_source",
    "mase_naive_mae",
    "mase_scale_n",
    "mase_valid",
    "mase_warning",
    "mase_denominator_sample_size",
    "mase_flat",
    "mase_group_macro",
    "mase_group_weighted",
    "mase_aggregation",
)
NUMERIC_METRIC_METADATA = frozenset(
    {
        "mase_naive_mae",
        "mase_scale_n",
        "mase_denominator_sample_size",
        "mase_flat",
        "mase_group_macro",
        "mase_group_weighted",
    }
)
TRAINED_MODELS = frozenset({"lstm", "deeponet", "patchtst", "tcn"})
FM_MODELS = frozenset({"chronos", "timesfm", "tirex"})
AD_HOC_MODELS = frozenset({"chronos_finetuned", "ensemble_stack"})
DEFAULT_FORECAST_MODELS = tuple(sorted(TRAINED_MODELS | FM_MODELS))
COHORT_COLUMNS = ["campaign_id", "preprocessing_profile", "evaluation_track"]
RESULT_IDENTITY_COLUMNS = [
    *COHORT_COLUMNS, "dataset", "horizon", "mode", "well", "model",
]
GroupScalar: TypeAlias = str | int | float | bool | None
GroupKey: TypeAlias = GroupScalar | tuple[GroupScalar, ...]

RESULT_FILENAME_RE = re.compile(
    r"^(?P<dataset>" + "|".join(DATASETS) + r")_h(?P<horizon>\d+)_"
    r"(?P<mode>multi_well|per_well)(?:_(?P<well>.+))?\.json$"
)

CONFIG_PATHS = {
    "ganymede": Path("configs/data/ganymede.yaml"),
    "spe_berg": Path("configs/data/spe_berg.yaml"),
    "inner_mongolia": Path("configs/data/inner_mongolia.yaml"),
    "volve": Path("configs/data/volve.yaml"),
}

AD_HOC_PROVENANCE_ROWS = (
    {
        "model": "chronos_finetuned",
        "dataset": "ganymede",
        "horizon": None,
        "mode": "multi_well",
        "well": "",
        "fold_or_split": "writer_path",
        "row_type": "writer_provenance",
        "denominator_source": "raw_train",
        "suspected_failure_mode": "current_writer_passes_y_train_groups_order;missing_current_artifact",
        "classification": "writer_path_repaired_no_current_artifact",
        "evidence_path": "scripts/run_ganymede_chronos_finetune.py",
    },
    {
        "model": "ensemble_stack",
        "dataset": "ganymede",
        "horizon": None,
        "mode": "multi_well",
        "well": "",
        "fold_or_split": "writer_path",
        "row_type": "writer_provenance",
        "denominator_source": "raw_train",
        "suspected_failure_mode": "current_writer_passes_y_train_groups_order;missing_current_artifact",
        "classification": "writer_path_repaired_no_current_artifact",
        "evidence_path": "scripts/run_ganymede_ensemble.py",
    },
)


class ForecastingDatasetProtocol(Protocol):
    cfg: DictConfig
    input_window: int
    horizon: int
    gap: int
    _samples: list[tuple[int, int]]

    def __len__(self) -> int: ...


class RawDenominatorComputer:
    """Compute protocol-matching raw-training MASE denominators on demand.

    The current stored metrics do not retain denominator provenance. This helper
    reconstructs the grouped temporal holdout and inner-CV train indices used by
    the production scripts, then computes the seasonal-naive MAE from raw target
    values without applying a second target denormalization.
    """

    def __init__(self, seasonal_period: int | None = None) -> None:
        if seasonal_period is not None and seasonal_period < 1:
            msg = "seasonal_period must be >= 1"
            raise ValueError(msg)
        self._seasonal_period_override = seasonal_period
        self._dataset_cache: dict[tuple[str, int, str, str], ForecastingDatasetProtocol] = {}
        self._denominator_cache: dict[tuple[str, int, str, str, str, int | None, int], float] = {}
        self.errors: dict[tuple[str, int, str, str, str, int | None, int], str] = {}
        self._well_maps: dict[str, dict[str, str]] = {}

    def naive_mae(
        self,
        dataset_name: str,
        horizon: int,
        mode: str,
        well: str,
        fold_or_split: str,
    ) -> float:
        """Return raw-training seasonal-naive MAE for a test or CV split."""
        fold_idx = _parse_fold_idx(fold_or_split)
        split_kind = "cv_fold" if fold_idx is not None else "test"
        try:
            dataset = self._dataset(dataset_name, int(horizon), mode, well or "")
            seasonal_period = self._seasonal_period(dataset_name, dataset)
            cache_key = (
                dataset_name,
                int(horizon),
                mode,
                well or "",
                split_kind,
                fold_idx,
                seasonal_period,
            )
            if cache_key in self._denominator_cache:
                return self._denominator_cache[cache_key]
            train_indices = self._train_indices(dataset, split_kind, fold_idx)
            values = _collect_targets(dataset, train_indices)
            naive_mae = seasonal_naive_mae(values, seasonal_period)
            self._denominator_cache[cache_key] = naive_mae
            return naive_mae
        except Exception as exc:  # pragma: no cover - exercised by artifact runs.
            error_key = (
                dataset_name,
                int(horizon),
                mode,
                well or "",
                split_kind,
                fold_idx,
                self._seasonal_period_override or 1,
            )
            self.errors[error_key] = f"{type(exc).__name__}: {exc}"
            raise

    def _seasonal_period(
        self,
        dataset_name: str,
        dataset: ForecastingDatasetProtocol | None = None,
    ) -> int:
        if self._seasonal_period_override is not None:
            return self._seasonal_period_override

        period = None
        cfg = getattr(dataset, "cfg", None)
        if cfg is not None:
            period = OmegaConf.select(cfg, "data.forecasting.mase_seasonal_period", default=None)
        if period is None and dataset_name in CONFIG_PATHS and CONFIG_PATHS[dataset_name].exists():
            period = OmegaConf.select(
                OmegaConf.load(CONFIG_PATHS[dataset_name]),
                "data.forecasting.mase_seasonal_period",
                default=None,
            )

        period_int = int(period if period is not None else 1)
        if period_int < 1:
            msg = "data.forecasting.mase_seasonal_period must be >= 1"
            raise ValueError(msg)
        return period_int

    def _dataset(self, dataset_name: str, horizon: int, mode: str, well: str):
        restored_well = self.restore_well(dataset_name, well) if well else ""
        key = (dataset_name, horizon, mode, restored_well)
        if key in self._dataset_cache:
            return self._dataset_cache[key]

        from offshore_dl.data.datasets import (  # noqa: PLC0415 - lazy heavy import.
            GanymedeDataset,
            InnerMongoliaDataset,
            SPEBergDataset,
            VolveDataset,
        )

        cls_by_dataset = {
            "ganymede": GanymedeDataset,
            "spe_berg": SPEBergDataset,
            "inner_mongolia": InnerMongoliaDataset,
            "volve": VolveDataset,
        }
        cls = cls_by_dataset[dataset_name]
        kwargs: dict[str, Any] = {
            "horizon": horizon,
            "mode": mode,
            "filter_shutdowns": False,
        }
        if mode == "per_well" and restored_well:
            kwargs["well_name"] = restored_well
        dataset = cls(CONFIG_PATHS[dataset_name], **kwargs)
        self._dataset_cache[key] = dataset
        return dataset

    def restore_well(self, dataset_name: str, safe_well_name: str) -> str:
        """Map result-file well names back to config well names when needed."""
        if not safe_well_name:
            return ""
        if dataset_name not in self._well_maps:
            cfg = OmegaConf.load(CONFIG_PATHS[dataset_name])
            wells = list(cfg.data.get("wells", []))
            self._well_maps[dataset_name] = {_safe_well(str(w)): str(w) for w in wells}
        return self._well_maps[dataset_name].get(safe_well_name, safe_well_name)

    @staticmethod
    def _train_indices(dataset, split_kind: str, fold_idx: int | None) -> np.ndarray:
        from offshore_dl.evaluation.cv import (  # noqa: PLC0415 - lazy import.
            GroupedExpandingWindowCV,
            GroupedTemporalHoldoutSplitter,
            resolve_cv_gap,
        )

        data_cfg = dataset.cfg.data
        policy = data_cfg.get("cv_gap_policy", "causal_horizon")
        explicit_gap = data_cfg.get("cv_gap", None)
        cv_gap = resolve_cv_gap(
            policy,
            task="forecasting",
            input_window=int(getattr(dataset, "input_window", 0)),
            horizon=int(getattr(dataset, "horizon", data_cfg.forecasting.default_horizon)),
            dataset_gap=int(getattr(dataset, "gap", data_cfg.forecasting.get("gap", 0))),
            explicit_gap=explicit_gap,
        )

        groups = np.asarray([well_idx for well_idx, _ in dataset._samples], dtype=np.int32)
        holdout = GroupedTemporalHoldoutSplitter(test_ratio=0.2, groups=groups, gap=cv_gap)
        train_pool, _test_indices = holdout.split(len(dataset))
        if split_kind == "test":
            return np.asarray(train_pool, dtype=np.int64)

        if fold_idx is None:
            msg = "fold_idx is required for cv_fold denominator reconstruction"
            raise ValueError(msg)
        cv = GroupedExpandingWindowCV(
            groups=groups[train_pool],
            n_splits=3,
            min_train_ratio=0.5,
            gap=cv_gap,
        )
        splits = cv.get_splits(len(train_pool))
        if fold_idx >= len(splits):
            msg = f"Requested fold {fold_idx}, but only {len(splits)} folds exist"
            raise IndexError(msg)
        local_train, _local_val = splits[fold_idx]
        return np.asarray(train_pool[local_train], dtype=np.int64)


def _safe_well(name: str) -> str:
    return str(name).replace("/", "_")


def _parse_fold_idx(fold_or_split: str) -> int | None:
    match = re.match(r"cv_fold_(\d+)$", str(fold_or_split))
    return int(match.group(1)) if match else None


def _collect_targets(dataset, indices: np.ndarray) -> np.ndarray:
    targets = []
    for idx in np.asarray(indices, dtype=np.int64):
        _features, target, _metadata = dataset[int(idx)]
        targets.append(np.asarray(target, dtype=np.float64).ravel())
    if not targets:
        return np.asarray([], dtype=np.float64)
    return np.concatenate(targets).astype(np.float64, copy=False)


def seasonal_naive_mae(values: np.ndarray, seasonal_period: int = 1) -> float:
    """Compute the MASE denominator used by ``MetricRegistry``."""
    if seasonal_period < 1:
        msg = "seasonal_period must be >= 1"
        raise ValueError(msg)
    scale_data = np.asarray(values, dtype=np.float64).ravel()
    if len(scale_data) <= seasonal_period:
        return float("inf")
    return float(np.mean(np.abs(scale_data[seasonal_period:] - scale_data[:-seasonal_period])))


def parse_result_filename(path: Path) -> dict[str, Any] | None:
    match = RESULT_FILENAME_RE.match(path.name)
    if not match:
        return None
    return {
        "dataset": match.group("dataset"),
        "horizon": int(match.group("horizon")),
        "mode": match.group("mode"),
        "well": match.group("well") or "",
    }


def load_expected_scenarios(config_dir: Path = Path("configs/data")) -> pd.DataFrame:
    """Build the dataset × horizon × mode × well scenario grid from configs."""
    rows: list[dict[str, Any]] = []
    for dataset_name in DATASETS:
        cfg_path = config_dir / f"{dataset_name}.yaml"
        cfg = load_merged_config("configs/base.yaml", cfg_path)
        horizons = [int(h) for h in cfg.data.forecasting.get("horizons", HORIZONS)]
        policy = validate_preprocessing_config(cfg).forecasting_policy
        if policy is None:
            msg = f"{dataset_name}: forecasting well policy is required"
            raise ValueError(msg)
        modes = list(policy.allowed_modes)
        wells = list(
            resolve_forecasting_well_selection(
                cfg, "multi_well", None
            ).selected_wells
        )
        for horizon in horizons:
            for mode in modes:
                if mode == "per_well":
                    for well in wells:
                        rows.append(
                            {
                                "dataset": dataset_name,
                                "horizon": horizon,
                                "mode": mode,
                                "well": well,
                            }
                        )
                else:
                    rows.append(
                        {
                            "dataset": dataset_name,
                            "horizon": horizon,
                            "mode": mode,
                            "well": "",
                        }
                    )
    frame = pd.DataFrame(rows).drop_duplicates()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("expected scenario rows to form a DataFrame")
    return _sort_frame(frame, ["dataset", "horizon", "mode", "well"])


def _flat_metrics(
    payload: MetricContainerInput,
) -> tuple[dict[str, MetricContainerInput], bool]:
    """Return flat numeric test metrics and whether the payload is malformed."""
    if not isinstance(payload, dict):
        return {}, payload is not None
    metric_payload: dict[str, MetricContainerInput] = payload
    metrics: dict[str, MetricContainerInput] = {}
    malformed = False
    for metric in METRICS:
        parsed = read_direct_metric(metric_payload, metric)
        metrics[metric] = parsed.value
        metrics[f"{metric}_valid"] = parsed.available
        metrics[f"{metric}_unavailable_reason"] = parsed.unavailable_reason
        if metric in metric_payload and not parsed.available:
            malformed = True
    for key in METRIC_METADATA:
        if key in NUMERIC_METRIC_METADATA:
            parsed = read_direct_metric(metric_payload, key)
            metrics[key] = parsed.value
            metrics[f"{key}_valid"] = parsed.available
            metrics[f"{key}_unavailable_reason"] = parsed.unavailable_reason
            if key in metric_payload and not parsed.available:
                malformed = True
        else:
            metrics[key] = metric_payload.get(key, "")
    if "metrics" in metric_payload:
        malformed = True
    return metrics, malformed


def _result_json_paths(root: Path) -> list[Path]:
    """Return forecasting result JSONs in legacy or nested campaign layouts."""
    if not root.exists() or not root.is_dir():
        return []
    return sorted(
        path
        for path in root.rglob("*.json")
        if path.is_file() and parse_result_filename(path) is not None
    )


def _contains_model_result_jsons(root: Path) -> bool:
    """Return whether ``root`` contains forecasting result JSON artifacts."""
    return bool(_result_json_paths(root))


def resolve_results_dir(results_dir: Path | None = None) -> Path:
    """Resolve the result root for the current prefix/postfix layout.

    Historical artifacts live under ``results/pre_fix`` and repaired reruns
    should land under ``results/post_fix``.  When no explicit root is supplied,
    prefer non-empty repaired outputs, then historical pre-fix outputs, then the
    legacy top-level ``results`` root.
    """
    if results_dir is not None:
        root = Path(results_dir)
        if root.name == "results":
            post_fix = root / "post_fix"
            pre_fix = root / "pre_fix"
            if _contains_model_result_jsons(post_fix):
                return post_fix
            if _contains_model_result_jsons(pre_fix):
                return pre_fix
        if _contains_model_result_jsons(root):
            return root
        return root

    root = Path("results")
    post_fix = root / "post_fix"
    pre_fix = root / "pre_fix"
    if _contains_model_result_jsons(post_fix):
        return post_fix
    if _contains_model_result_jsons(pre_fix):
        return pre_fix
    return root


def collect_result_records(
    results_dir: Path | None = None,
) -> list[dict[str, MetricContainerInput]]:
    results_dir = resolve_results_dir(results_dir)
    rows: list[dict[str, MetricContainerInput]] = []
    if not results_dir.exists():
        return []

    for path in _result_json_paths(results_dir):
        parsed = parse_result_filename(path)
        if parsed is None:
            continue
        data: JsonObject = {}
        context = infer_result_context(path, results_dir, data)
        row: dict[str, MetricContainerInput] = {
            "model": context["model"],
            **parsed,
            "file_path": str(path),
            "source_sha256": None,
            "purpose_validation_status": "not_loaded",
            "purpose_rejection_reason": "",
        }
        cfg = load_merged_config(
            "configs/base.yaml", CONFIG_PATHS[str(parsed["dataset"])]
        )
        try:
            source = path.read_bytes()
            row["source_sha256"] = hashlib.sha256(source).hexdigest()
            data, identity = load_forecasting_artifact_for_consumer(cfg, path, source_bytes=source)
        except (FeatureSchemaContractError, ValueError, OSError) as exc:
            row.update(
                {
                    "status": "malformed",
                    "raw_status": "malformed",
                    "consumer_validation_status": "invalid",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            for key in CAMPAIGN_METADATA_KEYS:
                row[key] = context.get(key, "")
            for metric in METRICS:
                row[metric] = None
            rows.append(row)
            continue
        row.update(
            {
                "dataset": identity.selection.dataset_name,
                "horizon": identity.horizon,
                "mode": identity.selection.well_mode,
                "well": identity.well,
            }
        )

        try:
            for provenance in forecasting_purpose_provenances(data, path, results_dir):
                reject_non_claim_artifact(
                    data, "forecasting_aggregation", provenance, legacy_pre_smoke=True,
                )
        except ArtifactPurposeError as exc:
            row["purpose_validation_status"] = "invalid"
            row["purpose_rejection_reason"] = f"{type(exc).__name__}: {exc}"
        else:
            row["purpose_validation_status"] = "validated"

        context = infer_result_context(path, results_dir, data)
        row["model"] = context["model"]
        for key in CAMPAIGN_METADATA_KEYS:
            row[key] = context.get(key, "")
        raw_status = str(data.get("status", "ok"))
        metrics, malformed_metrics = _flat_metrics(data.get("test_metrics", {}))
        status = raw_status
        if raw_status == "ok" and malformed_metrics:
            status = "malformed"
        elif raw_status == "ok" and not any(metrics[m] is not None for m in METRICS):
            status = "partial"

        raw_folds = data.get("cv_fold_results", [])
        row.update(
            {
                "status": status,
                "raw_status": raw_status,
                "claim_grade": data.get("claim_grade"),
                "validation_status": data.get("validation_status", "unreported"),
                "consumer_validation_status": (
                    "validated" if raw_status == "ok" else "identity_only"
                ),
                "reason": data.get("reason", ""),
                "n_train": data.get("n_train"),
                "n_test": data.get("n_test"),
                "n_cv_folds": data.get("n_cv_folds"),
                "has_test_predictions": "test_predictions" in data,
                "has_test_targets": "test_targets" in data,
                "cv_fold_count": len(raw_folds) if isinstance(raw_folds, list) else 0,
                "_validated_payload": data,
            }
        )
        row.update(metrics)
        rows.append(row)

    return rows


def collect_result_rows(results_dir: Path | None = None) -> pd.DataFrame:
    """Collect aggregate-ingestable forecasting result rows from JSON files."""
    rows = collect_result_records(results_dir)
    if not rows:
        return pd.DataFrame()
    sort_columns = ["dataset", "horizon", "mode", "well", "model", "campaign_id", "preprocessing_profile", "evaluation_track"]
    return pd.DataFrame(rows).sort_values(sort_columns)


def build_coverage_audit(
    results_dir: Path | None = None,
    summary_csv: Path | None = None,
    *,
    result_rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Classify expected forecasting artifacts as ok/unavailable/missing/etc."""
    results_dir = resolve_results_dir(results_dir)
    scenarios = load_expected_scenarios()
    actual = _with_cohorts(
        collect_result_rows(results_dir) if result_rows is None else result_rows
    )
    if actual.empty:
        actual = actual.reindex(columns=[*RESULT_IDENTITY_COLUMNS, "status"])
    discovered_models = set(actual["model"].dropna().astype(str)) if not actual.empty else set()
    expected_models = sorted(set(DEFAULT_FORECAST_MODELS) | discovered_models)

    expected_rows = []
    for model in expected_models:
        for scenario in scenarios.to_dict("records"):
            expected_rows.append({"model": model, **scenario, "expected": True})
    cohorts = actual[COHORT_COLUMNS].drop_duplicates()
    if cohorts.empty:
        cohorts = pd.DataFrame([{key: "" for key in COHORT_COLUMNS}])
    expected = pd.DataFrame(expected_rows).merge(cohorts, how="cross")

    merge_keys = RESULT_IDENTITY_COLUMNS
    coverage = expected.merge(
        actual, on=merge_keys, how="outer", suffixes=("", "_actual"),
        validate="one_to_many",
    )
    coverage["expected"] = coverage["expected"].fillna(False).astype(bool)
    coverage["status"] = coverage["status"].fillna("missing")
    coverage["file_path"] = coverage.get("file_path", pd.Series(dtype=str)).fillna("")

    summary_csv = summary_csv or results_dir / "forecasting_summary.csv"
    if summary_csv.exists():
        summary = _with_cohorts(pd.read_csv(summary_csv))
        summary = _select_columns(summary, [*merge_keys, "status"]).rename(
            columns={"status": "summary_status"}
        )
        coverage = coverage.merge(summary, on=merge_keys, how="left", validate="many_to_one")
        coverage["in_forecasting_summary_csv"] = coverage["summary_status"].notna()
    else:
        coverage["summary_status"] = ""
        coverage["in_forecasting_summary_csv"] = False

    status_order = {
        "ok": 0,
        "unavailable": 1,
        "skipped": 2,
        "partial": 3,
        "malformed": 4,
        "missing": 5,
    }
    coverage["status_sort"] = coverage["status"].map(status_order).fillna(9).astype(int)
    columns = [
        "model",
        "dataset",
        "horizon",
        "mode",
        "well",
        "expected",
        "status",
        "raw_status",
        "summary_status",
        "in_forecasting_summary_csv",
        "file_path",
        "reason",
        "n_train",
        "n_test",
        "n_cv_folds",
        "has_test_predictions",
        "has_test_targets",
        "cv_fold_count",
        *METRICS,
    ]
    for column in columns:
        if column not in coverage.columns:
            coverage[column] = None if column in METRICS else ""
    columns = [*COHORT_COLUMNS, *columns, *(
        key for key in actual.columns
        if key not in columns and key not in COHORT_COLUMNS and not key.startswith("_")
    )]
    return _sort_frame(_select_columns(coverage, columns), RESULT_IDENTITY_COLUMNS)


def denominator_source_for(
    model: str,
    status: str,
    stored_source: str | None = None,
) -> str:
    if status not in {"ok", "partial", "malformed"}:
        return "unavailable"
    if stored_source in {"raw_train", "y_train", "train_flat", "grouped_train"}:
        return "raw_train"
    if stored_source in {"evaluation_targets_fallback", "eval_flat", "grouped_eval"}:
        if model in AD_HOC_MODELS:
            return "ad_hoc_validation_fallback"
        return "validation_target_fallback"
    if stored_source in {
        "missing_order",
        "missing_group",
        "multi_group_flat_unavailable",
        "unavailable",
    }:
        return "unavailable"
    if model in TRAINED_MODELS:
        return "double_denorm_suspect"
    if model in FM_MODELS:
        return "validation_target_fallback"
    if model in AD_HOC_MODELS:
        return "ad_hoc_validation_fallback"
    return "unknown"


def select_mase_audit_candidates(result_rows: pd.DataFrame, worst_n: int = 25) -> pd.DataFrame:
    """Select ranking-critical rows for Gate 2 denominator auditing."""
    if result_rows.empty:
        empty = result_rows.copy()
        empty["row_type"] = pd.Series(dtype=str)
        return empty

    result_rows = _with_cohorts(result_rows).reset_index(drop=True)
    selected: dict[int, set[str]] = {}

    def mark(frame: pd.DataFrame, reason: str) -> None:
        for position in frame.index:
            selected.setdefault(int(position), set()).add(reason)

    eligible = _eligibility_mask(result_rows)
    ok = _select_rows(result_rows, eligible).copy()
    finite = _select_rows(ok, _finite_metric_mask(_series(ok, "mase")))
    if not finite.empty:
        for _cohort, group in _group_frames(finite, COHORT_COLUMNS):
            mark(group.sort_values("mase", ascending=False).head(worst_n), "worst_finite_mase")

    zero_nonzero = _select_rows(
        ok,
        _map_series(_series(ok, "mase"), _is_zero_metric)
        & _map_series(_series(ok, "mae"), _is_positive_metric)
    )
    mark(zero_nonzero, "zero_mase_nonzero_mae")

    z06 = result_rows[
        result_rows["dataset"].eq("ganymede")
        & result_rows["well"].astype(str).str.contains("Z06", na=False)
    ]
    mark(z06, "ganymede_z06")

    controls: list[pd.DataFrame] = []
    normal = _select_rows(
        finite,
        _map_series(
            _series(finite, "mase"),
            lambda value: (
                (numeric := _metric_scalar(value)) is not None
                and 0.0 < numeric < 100.0
            ),
        ),
    )
    for _dataset, group in _group_frames(normal, [*COHORT_COLUMNS, "dataset"]):
        controls.append(_nearest_to_median(group, "mase", 3))
    if controls:
        mark(pd.concat(controls), "normal_control")

    mark(_select_rows(result_rows, ~eligible), "unavailable_or_non_ok")

    rows = []
    for position, reasons in selected.items():
        row = result_rows.iloc[position].to_dict()
        row["row_type"] = ";".join(sorted(reasons))
        rows.append(row)
    if not rows:
        return result_rows.head(0).assign(row_type="")
    return pd.DataFrame(rows).sort_values(RESULT_IDENTITY_COLUMNS)


def _with_cohorts(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the historical blank cohort separate from every explicit cohort."""
    frame = frame.copy()
    for column in [*COHORT_COLUMNS, "well"]:
        if column not in frame:
            frame[column] = ""
        frame[column] = _series(frame, column).fillna("").astype(str)
    return frame


def _eligible_evidence(row: Mapping[str, Any]) -> bool:
    claim = row.get("claim_grade")
    validity = row.get("validation_status")
    # CSV missing values remain unreported, not affirmative claim-grade flags.
    claim_missing = claim is None or (isinstance(claim, float) and math.isnan(claim))
    validity_missing = validity is None or (
        isinstance(validity, float) and math.isnan(validity)
    )
    return (
        row.get("status") == "ok"
        and (claim is True or claim_missing)
        and (validity_missing or validity in ("unreported", "complete"))
        and row.get("consumer_validation_status", "validated") == "validated"
        and row.get("purpose_validation_status", "validated") == "validated"
    )


def _eligibility_mask(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [_eligible_evidence(row) for row in frame.to_dict("records")],
        index=frame.index, dtype=bool,
    )


def eligible_result_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Select evidence eligible for comparisons without changing claim metadata."""
    return _select_rows(frame, _eligibility_mask(frame)).copy()


def _ranking_rows(frame: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    frame = _with_cohorts(frame)
    if frame.empty:
        return frame
    if frame.duplicated(subset=RESULT_IDENTITY_COLUMNS).any():
        raise ValueError("Duplicate forecasting cohort/model/scenario identities")
    usable = _eligibility_mask(frame) & _finite_metric_mask(_series(frame, metric_col))
    return _select_rows(frame, usable).copy()


def _metric_scalar(value: MetricContainerInput) -> float | None:
    return read_direct_metric({"value": value}, "value").value


def _series(frame: pd.DataFrame, column: str) -> pd.Series:
    series = frame[column]
    if not isinstance(series, pd.Series):
        raise TypeError(f"expected column {column!r} to select a Series")
    return series


def _map_series(
    series: pd.Series, function: Callable[[MetricContainerInput], MetricContainerInput]
) -> pd.Series:
    mapped = series.map(function)
    if not isinstance(mapped, pd.Series):
        raise TypeError("expected Series.map to return a Series")
    return mapped


def _is_finite_metric(value: MetricContainerInput) -> bool:
    return _metric_scalar(value) is not None


def _is_positive_metric(value: MetricContainerInput) -> bool:
    numeric = _metric_scalar(value)
    return numeric is not None and numeric > 1e-12


def _is_zero_metric(value: MetricContainerInput) -> bool:
    return _metric_scalar(value) == 0.0


def _is_ok_status(value: MetricContainerInput) -> bool:
    return value == "ok"


def _finite_metric_mask(values: pd.Series) -> pd.Series:
    return _map_series(values, _is_finite_metric)


def _select_rows(frame: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    selected = frame.loc[mask]
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("expected a row mask to select a DataFrame")
    return selected


def _select_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    selected = frame[columns]
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("expected column selection to return a DataFrame")
    return selected


def _sort_frame(
    frame: pd.DataFrame,
    columns: str | list[str],
    *,
    na_position: Literal["first", "last"] | None = None,
    ascending: bool | list[bool] = True,
) -> pd.DataFrame:
    sorted_frame = (
        frame.sort_values(columns, na_position=na_position, ascending=ascending)
        if na_position is not None
        else frame.sort_values(columns, ascending=ascending)
    )
    if not isinstance(sorted_frame, pd.DataFrame):
        raise TypeError("expected DataFrame.sort_values to return a DataFrame")
    return sorted_frame


def _group_frames(
    frame: pd.DataFrame, columns: str | list[str]
) -> Iterable[tuple[GroupKey, pd.DataFrame]]:
    for key, group in frame.groupby(columns, dropna=False):
        if not isinstance(group, pd.DataFrame):
            raise TypeError("expected DataFrame.groupby to yield DataFrame groups")
        if isinstance(key, tuple):
            group_key: GroupKey = tuple(
                _require_group_scalar(value) for value in key
            )
        else:
            group_key = _require_group_scalar(key)
        yield group_key, group


def _require_group_scalar(
    value: Hashable,
) -> GroupScalar:
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("expected a scalar DataFrame group key")


def _series_values(series: pd.Series) -> list[MetricContainerInput]:
    values: list[MetricContainerInput] = series.tolist()
    return values


def _take_positions(frame: pd.DataFrame, positions: list[int]) -> pd.DataFrame:
    selected = frame.iloc[positions]
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("expected positional row selection to return a DataFrame")
    return selected


def _nearest_to_median(
    frame: pd.DataFrame, column: str, count: int
) -> pd.DataFrame:
    values = [_metric_scalar(value) for value in _series_values(_series(frame, column))]
    numeric = [value for value in values if value is not None]
    if not numeric:
        return frame.head(0)
    center = median(numeric)

    def distance_from_center(index: int) -> float:
        value = values[index]
        if value is None:
            raise TypeError("expected a finite metric while selecting median controls")
        return abs(value - center)

    positions = sorted(
        range(len(values)),
        key=distance_from_center,
    )[:count]
    return _take_positions(frame, positions)


def _group_metric_mean(
    frame: pd.DataFrame,
    group_columns: list[str],
    metric_column: str,
    result_column: str,
) -> pd.DataFrame:
    mean_metric = frame.groupby(group_columns, dropna=False)[metric_column].mean()
    if not isinstance(mean_metric, pd.Series):
        raise TypeError("expected grouped metric means to form a Series")
    mean_metric.name = result_column
    result = mean_metric.reset_index()
    if not isinstance(result, pd.DataFrame):
        raise TypeError("expected grouped metric means to form a DataFrame")
    return result


def _rank_metric(series: pd.Series) -> pd.Series:
    ranked = series.rank(ascending=True, method="average")
    if not isinstance(ranked, pd.Series):
        raise TypeError("expected Series.rank to return a Series")
    return ranked


def _model_mase_summary(frame: pd.DataFrame) -> pd.DataFrame:
    aggregated = frame.groupby([*COHORT_COLUMNS, "model"], dropna=False).agg(
        scenario_count=("scenario_mase", "count"),
        mean_mase=("scenario_mase", "mean"),
        median_mase=("scenario_mase", "median"),
        mean_rank=("scenario_rank", "mean"),
    )
    result = aggregated.reset_index()
    if not isinstance(result, pd.DataFrame):
        raise TypeError("expected model MASE aggregates to form a DataFrame")
    return result


def _metric_value(
    metrics: Mapping[str, MetricContainerInput], key: str
) -> MetricAvailability:
    return read_direct_metric(metrics, key)


def _stored_naive_from_metrics(
    mae: float | None, mase: float | None
) -> float | None:
    if mae is None or mase is None:
        return None
    if mase > 1e-12:
        return float(mae / mase)
    return None


def _failure_flags(
    denominator_source: str,
    mae: float | None,
    stored_mase: float | None,
    inferred_naive_mae: float | None,
    recompute_error: str = "",
) -> list[str]:
    flags: list[str] = []
    if denominator_source == "double_denorm_suspect":
        flags.extend(
            [
                "double_denormalized_raw_train",
                "random_subsample_denominator",
                "non_chronological_flattened_scale",
            ]
        )
    elif denominator_source == "validation_target_fallback":
        flags.extend(["eval_target_fallback", "non_chronological_flattened_scale"])
    elif denominator_source == "ad_hoc_validation_fallback":
        flags.extend(["ad_hoc_writer_no_y_train", "eval_target_fallback"])
    elif denominator_source == "unknown":
        flags.append("unknown_writer")
    elif denominator_source == "unavailable":
        flags.append("unavailable_result")

    if mae is not None and stored_mase == 0 and mae > 1e-12:
        flags.append("zero_mase_nonzero_mae")
    if inferred_naive_mae is not None and 0 < inferred_naive_mae < 1e-4:
        flags.append("tiny_inferred_naive_mae")
    if mae is None or stored_mase is None:
        flags.append("nonfinite_metric")
    if recompute_error:
        flags.append("missing_recompute_artifacts")
    return sorted(set(flags))


def _classification(
    denominator_source: str,
    flags: list[str],
    recomputed_mase: float | None,
) -> str:
    if denominator_source == "unavailable":
        return "unavailable"
    if denominator_source == "unknown":
        return "unknown_blocker"
    severe = {"zero_mase_nonzero_mae", "inf_mase_short_scale", "nonfinite_metric"}
    if severe & set(flags):
        return "invalid_stored_recomputable" if recomputed_mase is not None else "invalid_stored"
    if denominator_source in {
        "double_denorm_suspect",
        "validation_target_fallback",
        "ad_hoc_validation_fallback",
    }:
        return "suspect_stored_recomputable" if recomputed_mase is not None else "suspect_stored"
    if denominator_source == "raw_train":
        return "valid_stored"
    return "valid_recomputed" if recomputed_mase is not None else "unknown_blocker"


def audit_mase_denominators(
    result_rows: pd.DataFrame,
    denominator_computer: RawDenominatorComputer | None = None,
    recompute_raw: bool = True,
) -> pd.DataFrame:
    """Create the Gate 2 MASE denominator audit table."""
    denominator_computer = denominator_computer or RawDenominatorComputer()
    candidates = select_mase_audit_candidates(result_rows)
    records: list[dict[str, Any]] = []

    for candidate in candidates.to_dict("records"):
        model = str(candidate.get("model", ""))
        status = str(candidate.get("status", "missing"))
        raw = candidate.get("_validated_payload")
        data: JsonObject = raw if is_json_object(raw) else {}

        metric_payloads: list[tuple[str, Mapping[str, MetricContainerInput]]] = []
        test_metrics = data.get("test_metrics")
        if is_json_object(test_metrics):
            metric_payloads.append(("test", test_metrics))
        elif status == "ok":
            metric_payloads.append(("test", candidate))

        raw_folds = data.get("cv_fold_results")
        folds = raw_folds if isinstance(raw_folds, list) else []
        for fold in folds:
            if not is_json_object(fold):
                continue
            fold_idx = fold.get("fold_idx", len(metric_payloads))
            metrics = fold.get("metrics")
            if is_json_object(metrics):
                metric_payloads.append(
                    (f"cv_fold_{fold_idx}", metrics)
                )

        if not metric_payloads:
            metric_payloads.append(("test", {}))

        for fold_or_split, metrics in metric_payloads:
            stored_source = str(
                metrics.get(
                    "mase_denominator_source",
                    candidate.get("mase_denominator_source", ""),
                )
                or ""
            )
            source = denominator_source_for(model, status, stored_source)
            mae_metric = _metric_value(metrics, "mae")
            rmse_metric = _metric_value(metrics, "rmse")
            mase_metric = _metric_value(metrics, "mase")
            mae = mae_metric.value
            rmse = rmse_metric.value
            stored_mase = mase_metric.value
            inferred_naive_mae = _stored_naive_from_metrics(mae, stored_mase)
            raw_naive_mae: float | None = None
            recomputed_mase: float | None = None
            recompute_error = (
                "cohort_specific_raw_recompute_unsupported"
                if recompute_raw and any(candidate.get(key) for key in COHORT_COLUMNS)
                else ""
            )
            if recompute_raw and _eligible_evidence(candidate) and mae is not None and not recompute_error:
                try:
                    raw_value = denominator_computer.naive_mae(
                        str(candidate["dataset"]),
                        int(candidate["horizon"]),
                        str(candidate["mode"]),
                        str(candidate.get("well", "") or ""),
                        fold_or_split,
                    )
                    raw_naive_mae = _metric_scalar(raw_value)
                    if raw_naive_mae is None:
                        recompute_error = "invalid_raw_naive_mae"
                    elif raw_naive_mae > 1e-12:
                        recomputed_mase = float(mae / raw_naive_mae)
                    elif abs(mae) <= 1e-12:
                        recomputed_mase = 0.0
                    else:
                        recompute_error = "nonpositive_raw_naive_mae"
                except Exception as exc:  # pragma: no cover - depends on local data.
                    recompute_error = f"{type(exc).__name__}: {exc}"

            flags = _failure_flags(
                source,
                mae,
                stored_mase,
                inferred_naive_mae,
                recompute_error,
            )
            classification = _classification(source, flags, recomputed_mase)
            if status == "ok" and not _eligible_evidence(candidate):
                classification = "ineligible_evidence"
            delta = (
                recomputed_mase - stored_mase
                if recomputed_mase is not None and stored_mase is not None
                else None
            )
            records.append(
                {
                    **{key: value for key, value in candidate.items() if not key.startswith("_")},
                    "dataset": candidate.get("dataset"),
                    "model": model,
                    "horizon": candidate.get("horizon"),
                    "mode": candidate.get("mode"),
                    "well_or_group": candidate.get("well", "") or "multi_well",
                    "fold_or_split": fold_or_split,
                    "row_type": candidate.get("row_type", "selected"),
                    "mae": mae,
                    "mae_unavailable_reason": mae_metric.unavailable_reason,
                    "rmse": rmse,
                    "rmse_unavailable_reason": rmse_metric.unavailable_reason,
                    "naive_mae": raw_naive_mae,
                    "stored_naive_mae_inferred": inferred_naive_mae,
                    "stored_mase": stored_mase,
                    "stored_mase_unavailable_reason": mase_metric.unavailable_reason,
                    "recomputed_mase": recomputed_mase,
                    "delta": delta,
                    "denominator_source": source,
                    "suspected_failure_mode": ";".join(flags),
                    "classification": classification,
                    "ranking_delta_if_repaired": None,
                    "evidence_path": candidate.get("file_path", ""),
                    "recompute_error": recompute_error,
                }
            )

    for row in AD_HOC_PROVENANCE_ROWS:
        complete = {
            "mae": None,
            "mae_unavailable_reason": "missing_current_artifact",
            "rmse": None,
            "rmse_unavailable_reason": "missing_current_artifact",
            "naive_mae": None,
            "stored_naive_mae_inferred": None,
            "stored_mase": None,
            "stored_mase_unavailable_reason": "missing_current_artifact",
            "recomputed_mase": None,
            "delta": None,
            "ranking_delta_if_repaired": None,
            "recompute_error": "",
            **row,
        }
        complete["well_or_group"] = complete.pop("well") or "multi_well"
        records.append(complete)

    columns = [
        "dataset",
        "model",
        "horizon",
        "mode",
        "well_or_group",
        "fold_or_split",
        "row_type",
        "mae",
        "mae_unavailable_reason",
        "rmse",
        "rmse_unavailable_reason",
        "naive_mae",
        "stored_naive_mae_inferred",
        "stored_mase",
        "stored_mase_unavailable_reason",
        "recomputed_mase",
        "delta",
        "denominator_source",
        "suspected_failure_mode",
        "classification",
        "ranking_delta_if_repaired",
        "evidence_path",
        "recompute_error",
    ]
    frame = _with_cohorts(pd.DataFrame(records))
    columns = [*COHORT_COLUMNS, *columns, *(
        key for key in frame.columns if key not in columns and key not in COHORT_COLUMNS
    )]
    return _sort_frame(
        _select_columns(frame, columns),
        [*COHORT_COLUMNS, "dataset", "horizon", "mode", "well_or_group", "model", "fold_or_split"],
        na_position="last",
    )


def add_recomputed_test_mase(
    result_rows: pd.DataFrame,
    denominator_computer: RawDenominatorComputer,
) -> pd.DataFrame:
    """Add raw-train MASE columns to final-test result rows where possible."""
    rows = []
    for row in result_rows.to_dict("records"):
        row = dict(row)
        metric_row = parse_metric_json_object(json.dumps(row))
        mae = _metric_scalar(metric_row.get("mae"))
        stored_mase = _metric_scalar(metric_row.get("mase"))
        row["raw_train_naive_mae"] = None
        row["recomputed_mase"] = None
        row["effective_mase"] = stored_mase
        row["effective_mase_source"] = (
            "stored_mase" if stored_mase is not None else "unavailable"
        )
        row["recompute_error"] = (
            "cohort_specific_raw_recompute_unsupported"
            if any(row.get(key) for key in COHORT_COLUMNS) else ""
        )
        if _eligible_evidence(row) and mae is not None and not row["recompute_error"]:
            try:
                naive_value = denominator_computer.naive_mae(
                    str(row["dataset"]),
                    int(row["horizon"]),
                    str(row["mode"]),
                    str(row.get("well", "") or ""),
                    "test",
                )
                naive = _metric_scalar(naive_value)
                row["raw_train_naive_mae"] = naive
                if naive is None:
                    row["recompute_error"] = "invalid_raw_naive_mae"
                elif naive > 1e-12:
                    row["recomputed_mase"] = float(mae / naive)
                elif abs(mae) <= 1e-12:
                    row["recomputed_mase"] = 0.0
                else:
                    row["recompute_error"] = "nonpositive_raw_naive_mae"
                if row["recomputed_mase"] is not None:
                    row["effective_mase"] = row["recomputed_mase"]
                    row["effective_mase_source"] = "raw_train_recomputed"
            except Exception as exc:  # pragma: no cover - depends on local data.
                row["recompute_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return pd.DataFrame(rows)


def compute_weighted_mase_summary(
    result_rows: pd.DataFrame,
    metric_col: str = "effective_mase",
) -> pd.DataFrame:
    """Collapse wells, then rank scenarios and summarize models within cohorts.

    Dataset x horizon x mode scenarios retain equal cross-dataset weight inside
    each campaign/profile/track cohort. The historical treatment of scenarios
    with fewer than two models is applied independently to each cohort.
    """
    work = _ranking_rows(result_rows, metric_col)
    if work.empty:
        return pd.DataFrame(columns=pd.Index([
            *COHORT_COLUMNS, "model", "scenario_count", "mean_mase", "median_mase", "mean_rank",
        ]))
    scenario_columns = [*COHORT_COLUMNS, "dataset", "horizon", "mode"]
    scenario_values = _group_metric_mean(
        work, [*scenario_columns, "model"], metric_col, "scenario_mase",
    )
    summaries = []
    for _cohort, cohort_frame in _group_frames(scenario_values, COHORT_COLUMNS):
        ranks = []
        for _scenario, group in _group_frames(cohort_frame, scenario_columns):
            valid = _select_rows(
                group, _finite_metric_mask(_series(group, "scenario_mase")),
            ).copy()
            if len(valid) < 2:
                continue
            valid["scenario_rank"] = _rank_metric(_series(valid, "scenario_mase"))
            ranks.append(valid)
        if ranks:
            ranked = pd.concat(ranks, ignore_index=True)
        else:
            ranked = cohort_frame.copy()
            ranked["scenario_rank"] = float("nan")
        summaries.append(_model_mase_summary(ranked))
    return _sort_frame(
        pd.concat(summaries, ignore_index=True),
        [*COHORT_COLUMNS, "mean_rank", "mean_mase", "model"],
        na_position="last",
    )


def scenario_level_mase(result_rows: pd.DataFrame, metric_col: str = "effective_mase") -> pd.DataFrame:
    work = _ranking_rows(result_rows, metric_col)
    columns = [*COHORT_COLUMNS, "dataset", "horizon", "mode", "model"]
    if work.empty:
        return pd.DataFrame(columns=pd.Index([*columns, "scenario_mase"]))
    scenario_values = _group_metric_mean(work, columns, metric_col, "scenario_mase")
    return _sort_frame(scenario_values, columns)


def _markdown_table(df: pd.DataFrame, max_rows: int = 20, float_digits: int = 4) -> str:
    if df.empty:
        return "_No rows._"
    view = df.head(max_rows).copy()
    for col in view.select_dtypes(include=["float"]).columns:
        view[col] = view[col].map(
            lambda x: "" if pd.isna(x) else ("inf" if math.isinf(x) else f"{x:.{float_digits}g}")
        )
    text = view.fillna("").astype(str)
    headers = list(text.columns)
    rows = text.values.tolist()
    widths = [
        max(len(header), *(len(row[idx]) for row in rows))
        for idx, header in enumerate(headers)
    ]
    header_line = "| " + " | ".join(
        header.ljust(widths[idx]) for idx, header in enumerate(headers)
    ) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(row[idx].ljust(widths[idx]) for idx in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator, *body])


def write_coverage_report(coverage: pd.DataFrame, out_path: Path) -> None:
    coverage = _with_cohorts(coverage)
    status_counts = coverage["status"].value_counts(dropna=False).reset_index()
    status_counts.columns = ["status", "count"]
    group_columns = [*COHORT_COLUMNS, "dataset", "status"]
    counts = coverage.groupby(group_columns).size()
    if not isinstance(counts, pd.Series):
        raise TypeError("expected coverage counts to be a Series")
    grouped = _sort_frame(counts.reset_index(name="count"), group_columns)
    unavailable = _select_rows(coverage, _series(coverage, "status").eq("unavailable"))
    unavailable_sample = _select_columns(unavailable,
        [*COHORT_COLUMNS, "model", "dataset", "horizon", "mode", "well", "reason"]
    ).drop_duplicates()

    content = f"""# Forecasting Coverage Audit

## Global status distribution

{_markdown_table(status_counts, max_rows=50)}

## Status by dataset

{_markdown_table(grouped, max_rows=100)}

## Unavailable reasons (sample)

    {_markdown_table(unavailable_sample, max_rows=30)}

## Notes

- Expected grid is built from the four forecasting data configs and the discovered/default forecasting model set.
- `missing` means a model × dataset × horizon × mode × well/scenario artifact is expected by config but no aggregate-ingestable JSON currently exists.
- `unavailable` means an artifact exists but records dependency/runtime unavailability rather than metrics.
"""
    out_path.write_text(content)


def write_mase_table_proposal(
    original_summary: pd.DataFrame,
    effective_summary: pd.DataFrame,
    audited_rows: pd.DataFrame,
    out_path: Path,
) -> None:
    audited_rows = _with_cohorts(audited_rows)
    deltas = _select_rows(
        audited_rows, _finite_metric_mask(_series(audited_rows, "delta"))
    ).copy()
    if not deltas.empty:
        deltas["abs_delta"] = _series(deltas, "delta").abs()
        deltas = _sort_frame(deltas,
            [*COHORT_COLUMNS, "abs_delta"], ascending=[True, True, True, False]
        )
    largest_delta_cols = [
        *COHORT_COLUMNS,
        "model",
        "dataset",
        "horizon",
        "mode",
        "well_or_group",
        "fold_or_split",
        "stored_mase",
        "recomputed_mase",
        "delta",
        "denominator_source",
        "classification",
    ]

    content = f"""# MASE-First Table Proposal

## Policy

- Primary metric: MASE.
- Cohort key: campaign_id × preprocessing_profile × evaluation_track. Cohorts are never ranked together.
- Primary scenario key within a cohort: dataset × horizon × mode.
- Per-well rows are averaged inside each scenario before cross-dataset aggregation within its cohort.
- Stored MASE and recomputed raw-train MASE are both retained; `effective_mase` uses recomputed raw-train denominators where available.
- Raw recomputation is unavailable for explicit cohorts: the historical reconstructor does not bind their split/preprocessing identities.

## Cross-scenario summary using stored MASE

{_markdown_table(original_summary, max_rows=30)}

## Cross-scenario summary using audited/effective MASE

{_markdown_table(effective_summary, max_rows=30)}

## Largest audited MASE changes

    {_markdown_table(_select_columns(deltas, largest_delta_cols), max_rows=25)}

## Draft table outputs

- `forecasting_mase_first_raw_wide_original.csv`
- `forecasting_mase_first_raw_wide_effective.csv`
- `forecasting_mase_weighted_summary_original.csv`
- `forecasting_mase_weighted_summary_effective.csv`
"""
    out_path.write_text(content)


def write_comparability_ledger(out_path: Path) -> None:
    rows = pd.DataFrame(
        [
            {
                "proposal": "Fix MASE denominator metadata and zero-denominator handling",
                "tier": "table-preserving",
                "rationale": "Changes metric validity without changing data splits, windows, horizons, or training protocol.",
            },
            {
                "proposal": "Recompute MASE from stored MAE plus raw-train denominator",
                "tier": "recompute-only comparable",
                "rationale": "Comparable if predictions/targets/MAE remain from the same original protocol and only the denominator is repaired.",
            },
            {
                "proposal": "Regenerate MASE-first weighted tables",
                "tier": "table-preserving",
                "rationale": "Changes reporting aggregation, not experiment protocol; original row-level metrics remain visible.",
            },
            {
                "proposal": "Rerun trained models after MASE fix only",
                "tier": "recompute-only comparable",
                "rationale": "Comparable if seeds, splits, windows, data filters, and model configs are unchanged.",
            },
            {
                "proposal": "Enable shutdown filtering",
                "tier": "protocol-changing/not directly comparable",
                "rationale": "Changes sample population; must be dual-reported beside unfiltered benchmark.",
            },
            {
                "proposal": "Change target transforms, input windows, horizons, modes, or splits",
                "tier": "protocol-changing/not directly comparable",
                "rationale": "Changes task definition or evaluation protocol; cannot be mixed into original ranking.",
            },
            {
                "proposal": "Add ensembles or new baselines",
                "tier": "protocol-changing/not directly comparable",
                "rationale": "Can be reported as an additional model family only after denominator provenance is fixed and labeled.",
            },
        ]
    )
    content = f"""# Forecasting Comparability Ledger

{_markdown_table(rows, max_rows=20)}

## Rule

Any shutdown-filtered, target-protocol-altered, split-altered, mode-altered, feature-population-altered, or horizon-altered result is dual-reported and never mixed into the original-protocol ranking.
"""
    out_path.write_text(content)


def write_pivot_recommendation(
    coverage: pd.DataFrame,
    audited_rows: pd.DataFrame,
    original_summary: pd.DataFrame,
    effective_summary: pd.DataFrame,
    out_path: Path,
) -> None:
    status_counts = coverage["status"].value_counts(dropna=False).to_dict()
    source_counts = (
        audited_rows["denominator_source"].value_counts(dropna=False).to_dict()
    )
    class_counts = audited_rows["classification"].value_counts(dropna=False).to_dict()
    zero_nonzero = (
        audited_rows["suspected_failure_mode"]
        .fillna("")
        .str.contains("zero_mase_nonzero_mae")
        .sum()
    )
    recomputed = audited_rows[np.isfinite(audited_rows["recomputed_mase"].astype(float))]
    big_delta = recomputed[
        np.isfinite(recomputed["stored_mase"].astype(float))
        & (recomputed["delta"].abs() > 0.25)
    ]

    rank_keys = [*COHORT_COLUMNS, "model"]
    original_summary = _with_cohorts(original_summary)
    effective_summary = _with_cohorts(effective_summary)
    merged = _select_columns(original_summary, [*rank_keys, "mean_rank"]).rename(
        columns={"mean_rank": "stored_mean_rank"}
    ).merge(
        _select_columns(effective_summary, [*rank_keys, "mean_rank"]).rename(
            columns={"mean_rank": "effective_mean_rank"}
        ),
        on=rank_keys,
        how="outer",
        validate="one_to_one",
    )
    merged["rank_delta"] = merged["effective_mean_rank"] - merged["stored_mean_rank"]
    merged["abs_rank_delta"] = _series(merged, "rank_delta").abs()
    merged = merged.sort_values(
        [*COHORT_COLUMNS, "abs_rank_delta"],
        ascending=[True, True, True, False],
        na_position="last",
    ).drop(columns="abs_rank_delta")

    content = f"""# Forecasting Pivot Recommendation

## Recommendation

Proceed next with **metric repair + MASE-first table regeneration before model/objective/HPO work**.

## Evidence

- Coverage status counts: `{status_counts}`.
- Denominator source counts in the Gate 2 audit: `{source_counts}`.
- Audit classification counts: `{class_counts}`.
- Zero-MASE/nonzero-MAE audited records: `{int(zero_nonzero)}`.
- Audited records with absolute recomputed-vs-stored MASE delta > 0.25: `{len(big_delta)}`.

## Rank sensitivity snapshot

{_markdown_table(merged, max_rows=20)}

## Ranked next steps

1. **Repair metric implementation and metadata**: make zero denominator with nonzero MAE invalid/inf instead of silently `0.0`; store denominator source, raw naive MAE, and whether `y_train` was used.
2. **Repair trained-model denominator collection**: stop denormalizing raw dataset targets a second time; preserve chronological/group provenance for MASE scale data.
3. **Regenerate MASE-first tables from repaired metrics**: use the weighted dataset × horizon × mode policy generated in this audit.
4. **Rerun only where artifacts are insufficient**: trained JSONs usually lack predictions/targets, so controlled reruns may be needed after metric repair if stored MAE + raw denominator is not accepted as sufficient.
5. **Only then start model/objective/HPO improvements**: tune against validated MASE and keep any shutdown-filter/window/protocol sensitivity dual-reported.

## Pivot lane

Default lane: `metric repair + table regeneration without broad production reruns`.

Escalate to controlled reruns only for rows where repaired MASE cannot be recomputed from trustworthy existing artifacts.
"""
    out_path.write_text(content)


def write_wide_mase(result_rows: pd.DataFrame, metric_col: str, out_path: Path) -> None:
    work = _ranking_rows(result_rows, metric_col)
    pivot = work.pivot(
        index=[*COHORT_COLUMNS, "dataset", "horizon", "mode", "well"],
        columns="model",
        values=metric_col,
    )
    pivot.to_csv(out_path)


def run_audit(
    output_dir: Path = Path("reports/forecasting_performance_audit"),
    results_dir: Path | None = None,
    recompute_raw: bool = True,
) -> dict[str, Path]:
    """Run all five audit gates and return artifact paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    branch = _current_git_branch()
    resolved_results_dir = resolve_results_dir(results_dir)

    result_rows = collect_result_rows(resolved_results_dir)
    coverage = build_coverage_audit(resolved_results_dir, result_rows=result_rows)
    denominator_computer = RawDenominatorComputer()
    audited_rows = audit_mase_denominators(
        result_rows,
        denominator_computer=denominator_computer,
        recompute_raw=recompute_raw,
    )
    enriched = add_recomputed_test_mase(result_rows, denominator_computer) if recompute_raw else result_rows.assign(
        raw_train_naive_mae=None,
        recomputed_mase=None,
        effective_mase=result_rows["mase"],
        effective_mase_source="stored_mase",
    )

    original_summary = compute_weighted_mase_summary(enriched.assign(effective_mase=enriched["mase"]), "effective_mase")
    effective_summary = compute_weighted_mase_summary(enriched, "effective_mase")

    artifacts = {
        "coverage_csv": output_dir / "forecasting_coverage_audit.csv",
        "coverage_report": output_dir / "forecasting_coverage_report.md",
        "mase_denominator_csv": output_dir / "forecasting_mase_denominator_audit.csv",
        "raw_rows_csv": output_dir / "forecasting_result_rows_with_effective_mase.csv",
        "wide_original_csv": output_dir / "forecasting_mase_first_raw_wide_original.csv",
        "wide_effective_csv": output_dir / "forecasting_mase_first_raw_wide_effective.csv",
        "scenario_effective_csv": output_dir / "forecasting_mase_scenario_values_effective.csv",
        "weighted_original_csv": output_dir / "forecasting_mase_weighted_summary_original.csv",
        "weighted_effective_csv": output_dir / "forecasting_mase_weighted_summary_effective.csv",
        "table_proposal": output_dir / "forecasting_mase_first_table_proposal.md",
        "comparability_ledger": output_dir / "forecasting_comparability_ledger.md",
        "pivot_recommendation": output_dir / "forecasting_pivot_recommendation.md",
        "manifest": output_dir / "forecasting_audit_manifest.json",
    }

    coverage.to_csv(artifacts["coverage_csv"], index=False)
    write_coverage_report(coverage, artifacts["coverage_report"])
    audited_rows.to_csv(artifacts["mase_denominator_csv"], index=False)
    enriched.to_csv(artifacts["raw_rows_csv"], index=False)
    write_wide_mase(enriched.assign(original_mase=enriched["mase"]), "original_mase", artifacts["wide_original_csv"])
    write_wide_mase(enriched, "effective_mase", artifacts["wide_effective_csv"])
    scenario_level_mase(enriched, "effective_mase").to_csv(artifacts["scenario_effective_csv"], index=False)
    original_summary.to_csv(artifacts["weighted_original_csv"], index=False)
    effective_summary.to_csv(artifacts["weighted_effective_csv"], index=False)
    write_mase_table_proposal(
        original_summary,
        effective_summary,
        audited_rows,
        artifacts["table_proposal"],
    )
    write_comparability_ledger(artifacts["comparability_ledger"])
    write_pivot_recommendation(
        coverage,
        audited_rows,
        original_summary,
        effective_summary,
        artifacts["pivot_recommendation"],
    )

    manifest = {
        "branch": branch,
        "results_dir": str(resolved_results_dir),
        "output_dir": str(output_dir),
        "result_rows": int(len(result_rows)),
        "coverage_rows": int(len(coverage)),
        "mase_audit_rows": int(len(audited_rows)),
        "raw_recompute_errors": len(denominator_computer.errors),
        "artifacts": {k: str(v) for k, v in artifacts.items() if k != "manifest"},
    }
    artifacts["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
    )
    return artifacts


def _current_git_branch() -> str:
    import subprocess

    try:
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return ""
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run forecasting MASE-first audit gates.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=(
            "Result root to audit. Defaults to non-empty results/post_fix, then "
            "results/pre_fix, then legacy results/."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/forecasting_performance_audit"))
    parser.add_argument("--skip-raw-recompute", action="store_true")
    args = parser.parse_args(argv)

    artifacts = run_audit(
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        recompute_raw=not args.skip_raw_recompute,
    )
    print("Forecasting audit artifacts:")
    for name, path in artifacts.items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
