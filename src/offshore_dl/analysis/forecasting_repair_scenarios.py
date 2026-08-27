"""Build provenance-governed scenario diagnostics from historical forecasts."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, TypeAlias, runtime_checkable

import numpy as np
import numpy.typing as npt
import pandas as pd  # noqa: PANDAS_OK - reused forecasting_audit contract is pandas.
from pydantic import BaseModel, ConfigDict

from ..data.forecasting_split_identity import ContractValue
from ..evaluation.aggregation import read_direct_metric
from .forecasting_audit import (
    ForecastingDatasetProtocol,
    RawDenominatorComputer,
    add_recomputed_test_mase,
    audit_mase_denominators,
    build_coverage_audit,
    collect_result_rows,
    parse_result_filename,
    seasonal_naive_mae,
)

DIAGNOSTIC_COLUMNS: Final = (
    "dataset", "horizon", "mode", "well_or_group", "model", "fold_or_split", "row_type",
    "evaluation_track", "preprocessing_profile", "source_commit", "split_fingerprint", "selection_fingerprint",
    "data_fingerprint", "evidence_path", "evidence_bucket", "n_train", "n_test", "n_cv_folds", "has_test_predictions",
    "has_test_targets", "input_window", "gap", "cv_gap_policy", "mase_seasonal_period", "train_target_median_abs",
    "train_target_p90_abs", "train_target_iqr", "test_target_median_abs", "test_target_p90_abs", "test_target_iqr",
    "shutdown_point_count", "productive_point_count", "shutdown_fraction", "missing_indicator_prevalence",
    "absent_indicator_prevalence", "base_channel_count",
    "channels_at_prevalence_ge_50pct", "status", "mae", "rmse", "r2", "r2_prod", "mase", "mase_valid", "mase_warning",
    "mase_denominator_source", "mase_naive_mae", "mase_scale_n", "raw_train_naive_mae", "recomputed_mase", "effective_mase",
    "effective_mase_source", "effective_mase_provenance", "persistence_naive_mae", "persistence_naive_rmse", "persistence_naive_mase",
    "seasonal_naive_mae", "seasonal_naive_mase", "mae_shutdown_points", "mae_productive_points",
    "top_decile_abs_error_share", "recompute_error", "labels", "not_assessable_reasons",
)
JsonMap: TypeAlias = dict[str, ContractValue]
FloatArray: TypeAlias = npt.NDArray[np.float64]
IndexArray: TypeAlias = npt.NDArray[np.int64]


class _ColumnBlocks(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    identity_block: tuple[str, ...]
    data_block: tuple[str, ...]
    metrics_block: tuple[str, ...]


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    diagnostic_table_columns: _ColumnBlocks


@runtime_checkable
class ScenarioDataset(Protocol):
    @property
    def input_window(self) -> int: ...
    @property
    def horizon(self) -> int: ...
    @property
    def gap(self) -> int: ...
    @property
    def feature_columns(self) -> Sequence[str]: ...
    @property
    def _samples(self) -> Sequence[tuple[int, int]]: ...
    @property
    def _raw_targets(self) -> Sequence[FloatArray]: ...

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> tuple[FloatArray, FloatArray, Mapping[str, ContractValue]]: ...


DatasetProvider: TypeAlias = Callable[[str, int, str, str], ForecastingDatasetProtocol | ScenarioDataset]


@dataclass(frozen=True, slots=True)
class ScenarioDiagnosticError(ValueError):
    code: str
    detail: str

    def __str__(self) -> str:
        return f"{self.code}: {self.detail}"


def _json_map(value: ContractValue) -> JsonMap:
    if not isinstance(value, dict):
        return {}
    return value


def _metric(metrics: JsonMap, name: str) -> float | None:
    parsed = read_direct_metric(metrics, name)
    return float(parsed.value) if parsed.available and parsed.value is not None else None


def _stats(values: FloatArray) -> tuple[float | None, float | None, float | None]:
    finite = np.abs(values[np.isfinite(values)])
    if finite.size == 0:
        return None, None, None
    return float(np.median(finite)), float(np.quantile(finite, 0.9)), float(np.subtract(*np.quantile(finite, [0.75, 0.25])))


def _split_payloads(payload: JsonMap) -> list[tuple[str, JsonMap, ContractValue, ContractValue, ContractValue]]:
    rows = [("test", _json_map(payload.get("test_metrics")), payload.get("test_indices", []), payload.get("test_predictions"), payload.get("test_targets"))]
    folds = payload.get("cv_fold_results", [])
    if isinstance(folds, Sequence) and not isinstance(folds, (str, bytes)):
        for value in folds:
            fold = _json_map(value)
            rows.append((f"cv_fold_{fold.get('fold_idx', '')}", _json_map(fold.get("metrics")), fold.get("sample_indices", []), fold.get("predictions"), fold.get("targets")))
    return rows


def _arrays(indices_value: ContractValue, predictions_value: ContractValue, targets_value: ContractValue) -> tuple[IndexArray, FloatArray, FloatArray] | None:
    if not isinstance(indices_value, Sequence) or isinstance(indices_value, (str, bytes)):
        return None
    try:
        indices = np.asarray(indices_value, dtype=np.int64)
        predictions = np.asarray(predictions_value, dtype=np.float64)
        targets = np.asarray(targets_value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if predictions.ndim != 2 or targets.shape != predictions.shape or len(indices) != len(targets):
        return None
    return indices, predictions, targets


def _baselines(dataset: ScenarioDataset, indices: IndexArray, targets: FloatArray, train_indices: IndexArray, period: int) -> tuple[float, float, float, float, float]:
    persistence = np.empty_like(targets)
    seasonal = np.empty_like(targets)
    denominators: dict[int, float] = {}
    for well in sorted({dataset._samples[int(index)][0] for index in train_indices}):
        ordered = sorted((dataset._samples[int(index)][1], np.asarray(dataset[int(index)][1], dtype=np.float64)[0]) for index in train_indices if dataset._samples[int(index)][0] == well)
        denominators[well] = seasonal_naive_mae(np.asarray([value for _, value in ordered]), period)
    row_mases: list[float] = []
    seasonal_row_mases: list[float] = []
    for row, index in enumerate(indices):
        well, start = dataset._samples[int(index)]
        raw = np.asarray(dataset._raw_targets[well], dtype=np.float64)
        origin = start + dataset.input_window - 1
        finite_history = raw[: origin + 1][np.isfinite(raw[: origin + 1])]
        if finite_history.size == 0:
            raise ScenarioDiagnosticError("missing_origin", f"sample {int(index)} has no finite history")
        persistence[row] = finite_history[-1]
        cycle = finite_history[-period:] if finite_history.size >= period else finite_history
        seasonal[row] = np.resize(cycle, targets.shape[1])
        denominator = denominators.get(well, float("nan"))
        row_mae = float(np.mean(np.abs(targets[row] - persistence[row])))
        seasonal_row_mae = float(np.mean(np.abs(targets[row] - seasonal[row])))
        row_mases.append(row_mae / denominator if denominator > 1e-12 else float("nan"))
        seasonal_row_mases.append(seasonal_row_mae / denominator if denominator > 1e-12 else float("nan"))
    errors = np.abs(targets - persistence)
    seasonal_errors = np.abs(targets - seasonal)
    return float(errors.mean()), float(np.sqrt(np.square(errors).mean())), float(np.mean(row_mases)), float(seasonal_errors.mean()), float(np.mean(seasonal_row_mases))


def _provenance(metrics: JsonMap, predictions: FloatArray, row: Mapping[str, ContractValue], split: str) -> tuple[float | None, str, str]:
    if not np.isfinite(predictions).all():
        return None, "unavailable", "nonfinite_prediction"
    source = str(metrics.get("mase_denominator_source", ""))
    stored = _metric(metrics, "mase")
    if source == "grouped_train" and stored is not None:
        return stored, "stored_grouped_train", ""
    if source == "train_flat" and stored is not None:
        return stored, "stored_train_flat", ""
    recomputed = row.get("recomputed_mase") if split == "test" else None
    if isinstance(recomputed, (int, float)) and not isinstance(recomputed, bool) and math.isfinite(recomputed):
        return float(recomputed), "recomputed_flattened_legacy", "legacy_flattened_non_selection_grade"
    return None, "unavailable", f"unknown_mase_provenance:{source or 'missing'}"


def hydrate_historical_rows(result_rows: pd.DataFrame) -> pd.DataFrame:
    """Retain legacy payloads whose standard JSON contains non-finite constants."""
    hydrated: list[dict[str, ContractValue]] = []
    metric_names = (
        "mae", "rmse", "r2", "r2_prod", "mase", "mase_valid", "mase_warning",
        "mase_denominator_source", "mase_naive_mae", "mase_scale_n",
    )
    for raw_row in result_rows.to_dict("records"):
        row: dict[str, ContractValue] = dict(raw_row)
        path = Path(str(row.get("file_path", "")))
        loaded: ContractValue = json.loads(path.read_text(encoding="utf-8"))
        payload = _json_map(loaded)
        metrics = _json_map(payload.get("test_metrics"))
        row["_validated_payload"] = payload
        row["status"] = str(payload.get("status", "ok"))
        row["raw_status"] = row["status"]
        for name in metric_names:
            row[name] = metrics.get(name)
        hydrated.append(row)
    return pd.DataFrame(hydrated)


def build_diagnostic_rows(result_rows: pd.DataFrame, spec_path: Path, dataset_provider: DatasetProvider) -> pd.DataFrame:
    """Expand artifact rows into held-out and fold-level diagnostics without dropping failures."""
    spec = _Spec.model_validate_json(spec_path.read_text(encoding="utf-8"))
    registered = (*spec.diagnostic_table_columns.identity_block, *spec.diagnostic_table_columns.data_block, *spec.diagnostic_table_columns.metrics_block)
    if tuple(registered) != DIAGNOSTIC_COLUMNS:
        raise ScenarioDiagnosticError("column_contract", "registered diagnostic columns differ from implementation")
    output: list[dict[str, ContractValue]] = []
    denominator = RawDenominatorComputer()
    for raw_row in result_rows.to_dict("records"):
        row: dict[str, ContractValue] = raw_row
        payload = _json_map(row.get("_validated_payload"))
        if parse_result_filename(Path(str(row.get("file_path", "")))) is None:
            raise ScenarioDiagnosticError("artifact_identity", str(row.get("file_path", "")))
        dataset = dataset_provider(str(row.get("dataset", "")), int(str(row.get("horizon", 0))), str(row.get("mode", "")), str(row.get("well", "") or ""))
        if not isinstance(dataset, ScenarioDataset):
            raise ScenarioDiagnosticError("dataset_contract", type(dataset).__name__)
        period = 1
        for split, metrics, indices_value, predictions_value, targets_value in _split_payloads(payload):
            reasons: list[str] = []
            labels: list[str] = []
            parsed = _arrays(indices_value, predictions_value, targets_value)
            baselines: tuple[float | None, ...] = (None, None, None, None, None)
            predictions = np.asarray([], dtype=np.float64)
            targets = np.asarray([], dtype=np.float64)
            train_values = np.asarray([], dtype=np.float64)
            if parsed is None:
                reasons.append("NOT_ASSESSABLE:missing_or_misaligned_pointwise_arrays")
            else:
                indices, predictions, targets = parsed
                try:
                    rebuilt = np.stack([np.asarray(dataset[int(index)][1], dtype=np.float64) for index in indices])
                    if not np.array_equal(rebuilt, targets):
                        raise ScenarioDiagnosticError("target_alignment", split)
                    fold_idx = int(split.removeprefix("cv_fold_")) if split.startswith("cv_fold_") else None
                    train_indices = denominator._train_indices(dataset, "cv_fold" if fold_idx is not None else "test", fold_idx)
                    train_values = np.concatenate([np.asarray(dataset[int(index)][1], dtype=np.float64) for index in train_indices])
                    baselines = _baselines(dataset, indices, targets, train_indices, period)
                except (IndexError, ScenarioDiagnosticError, ValueError) as exc:
                    reasons.append(f"NOT_ASSESSABLE:{type(exc).__name__}:{exc}")
            effective, provenance, provenance_reason = _provenance(metrics, predictions, row, split)
            if provenance_reason:
                reasons.append(f"NOT_ASSESSABLE:{provenance_reason}")
            if predictions.size and not np.isfinite(predictions).all():
                labels.append("NONFINITE_PREDICTION")
            test_stats = _stats(targets)
            train_stats = _stats(train_values)
            absolute_errors = np.abs(targets - predictions) if targets.shape == predictions.shape else np.asarray([])
            finite_points = np.isfinite(absolute_errors) & np.isfinite(targets) if absolute_errors.size else np.asarray([], dtype=bool)
            shutdown = finite_points & (targets <= 0) if finite_points.size else finite_points
            productive = finite_points & (targets > 0) if finite_points.size else finite_points
            base_names = [name for name in dataset.feature_columns if not name.endswith(("__was_missing", "__was_absent"))]
            indicator_prevalence: FloatArray | None = None
            absent = np.asarray([], dtype=np.float64)
            if parsed is not None and base_names:
                feature_data = np.concatenate([np.asarray(dataset[int(index)][0], dtype=np.float64) for index in parsed[0]])
                missing = feature_data[:, [dataset.feature_columns.index(f"{name}__was_missing") for name in base_names]]
                absent = feature_data[:, [dataset.feature_columns.index(f"{name}__was_absent") for name in base_names]]
                indicator_prevalence = np.maximum(missing, absent).mean(axis=0)
            top_share: float | None = None
            if finite_points.any() and float(absolute_errors[finite_points].sum()) > 0:
                top_mask = finite_points & (np.abs(targets) >= np.quantile(np.abs(targets[finite_points]), 0.9))
                top_share = float(absolute_errors[top_mask].sum() / absolute_errors[finite_points].sum())
            record: dict[str, ContractValue] = {column: "" for column in DIAGNOSTIC_COLUMNS}
            record.update({"dataset": row.get("dataset", ""), "horizon": row.get("horizon", ""), "mode": row.get("mode", ""), "well_or_group": row.get("well", "") or "", "model": row.get("model", ""), "fold_or_split": split, "row_type": "heldout" if split == "test" else "cv_fold", "evaluation_track": row.get("evaluation_track", ""), "preprocessing_profile": row.get("preprocessing_profile", ""), "source_commit": row.get("source_commit", ""), "split_fingerprint": row.get("split_fingerprint", ""), "selection_fingerprint": row.get("selection_fingerprint", ""), "data_fingerprint": row.get("data_fingerprint", ""), "evidence_path": row.get("file_path", ""), "evidence_bucket": "historical", "n_train": row.get("n_train", ""), "n_test": len(targets), "n_cv_folds": row.get("n_cv_folds", ""), "has_test_predictions": bool(predictions.size), "has_test_targets": bool(targets.size), "input_window": dataset.input_window, "gap": dataset.gap, "cv_gap_policy": "causal_horizon", "mase_seasonal_period": period, "train_target_median_abs": train_stats[0], "train_target_p90_abs": train_stats[1], "train_target_iqr": train_stats[2], "test_target_median_abs": test_stats[0], "test_target_p90_abs": test_stats[1], "test_target_iqr": test_stats[2], "shutdown_point_count": int(shutdown.sum()), "productive_point_count": int(productive.sum()), "shutdown_fraction": float(shutdown.sum() / finite_points.sum()) if finite_points.any() else None, "missing_indicator_prevalence": float(indicator_prevalence.mean()) if indicator_prevalence is not None else None, "absent_indicator_prevalence": float(absent.mean()) if indicator_prevalence is not None else None, "base_channel_count": len(base_names), "channels_at_prevalence_ge_50pct": int((indicator_prevalence >= 0.5).sum()) if indicator_prevalence is not None else None, "status": payload.get("status", row.get("status", "")), "mae": _metric(metrics, "mae"), "rmse": _metric(metrics, "rmse"), "r2": _metric(metrics, "r2"), "r2_prod": _metric(metrics, "r2_prod"), "mase": _metric(metrics, "mase"), "mase_valid": metrics.get("mase_valid", ""), "mase_warning": metrics.get("mase_warning", ""), "mase_denominator_source": metrics.get("mase_denominator_source", ""), "mase_naive_mae": _metric(metrics, "mase_naive_mae"), "mase_scale_n": _metric(metrics, "mase_scale_n"), "raw_train_naive_mae": row.get("raw_train_naive_mae", "") if split == "test" else "", "recomputed_mase": row.get("recomputed_mase", "") if split == "test" else "", "effective_mase": effective, "effective_mase_source": provenance, "effective_mase_provenance": provenance, "persistence_naive_mae": baselines[0], "persistence_naive_rmse": baselines[1], "persistence_naive_mase": baselines[2], "seasonal_naive_mae": baselines[3], "seasonal_naive_mase": baselines[4], "mae_shutdown_points": float(absolute_errors[shutdown].mean()) if shutdown.any() else None, "mae_productive_points": float(absolute_errors[productive].mean()) if productive.any() else None, "top_decile_abs_error_share": top_share, "recompute_error": row.get("recompute_error", "") if split == "test" else "", "labels": ";".join(labels), "not_assessable_reasons": ";".join(reasons)})
            output.append(record)
    frame = pd.DataFrame(output)
    return frame.reindex(columns=pd.Index(DIAGNOSTIC_COLUMNS))


def write_diagnostics(historical_root: Path, spec_path: Path, out_csv: Path, out_json: Path, datasets: Sequence[str], limit: int | None) -> pd.DataFrame:
    """Build and persist deterministic diagnostic CSV and reconciliation summary."""
    root = historical_root / "results" / "post_fix" if (historical_root / "results" / "post_fix").is_dir() else historical_root
    rows = collect_result_rows(root)
    rows = rows.loc[rows["dataset"].isin(datasets)].head(limit) if limit is not None else rows.loc[rows["dataset"].isin(datasets)]
    rows = hydrate_historical_rows(rows)
    denominator = RawDenominatorComputer()
    enriched = add_recomputed_test_mase(rows, denominator)
    coverage = build_coverage_audit(root, root / "forecasting_summary.csv")
    mase_audit = audit_mase_denominators(rows, denominator, recompute_raw=True)
    diagnostics = build_diagnostic_rows(enriched, spec_path, denominator._dataset)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(out_csv, index=False, lineterminator="\n", na_rep="")
    expected = sum(len(_split_payloads(_json_map(value))) for value in rows["_validated_payload"])
    summary = {"artifact_rows": len(rows), "coverage_discovered_rows": int((coverage["status"] != "missing").sum()), "diagnostic_rows": len(diagnostics), "expected_identity_rows": expected, "identity_cardinality_reconciled": len(diagnostics) == expected, "mase_audit_rows": len(mase_audit), "datasets": list(datasets), "limit": limit, "effective_mase_provenance_counts": diagnostics["effective_mase_provenance"].value_counts(dropna=False).sort_index().to_dict()}
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return diagnostics
