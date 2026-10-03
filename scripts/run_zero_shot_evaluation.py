#!/usr/bin/env python3
"""Evaluate the 64 Wave-9 zero-shot cells on the fhpo final holdout.

Run from the repository root, e.g.:
  python -m scripts.run_zero_shot_evaluation --cell chronos2-volve-h7-c90-univariate \
      --output-dir results/zero-shot --device cpu
Use --cell all for the full matrix. --max-samples is explicitly diagnostic only.
No training, preprocessing writes, or HPO campaign mutations occur here.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import platform
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Protocol, TypedDict, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from offshore_dl.data.datasets import GanymedeDataset, VolveDataset
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.models.base import BaseModel
from offshore_dl.models.chronos_wrapper import ChronosWrapper
from offshore_dl.models.timesfm_wrapper import TimesFMWrapper
from offshore_dl.models.tirex_wrapper import TiRexWrapper
from offshore_dl.models.zero_shot_forecasting import ForecastResult
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.trainer import observed_target_values
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.serialization import JsonValue, make_serializable_mapping
from scripts.sweep_utils import make_holdout

Dataset = VolveDataset | GanymedeDataset
RawCovariates = list[dict[str, NDArray[np.float32]]]
DL_COMPUTE_COMMIT = "e34dd06ff609bf883f0095c8f5964adeb356b8c3"
PROFILE = "A1_missing_robust"


class Adapter(Protocol):
    def forecast(self, histories: object, *,
                 past_covariates: Sequence[Mapping[str, NDArray[np.generic]]] | None = None
                 ) -> ForecastResult: ...


class ForecastMetricContext(TypedDict):
    observed_target_mask: NDArray[np.bool_]
    production_state: NDArray[np.object_] | None
    forecast_point_identity: Sequence[Mapping[str, object]] | None
    production_state_policy: Mapping[str, object] | None
    production_state_source: str | None
    split_fingerprint: str | None
    data_fingerprint: str | None
    raw_target_identity: str | None
    raw_target_unit: str | None


class MetricArguments(ForecastMetricContext):
    seasonal_period: int
    y_train: NDArray[np.generic] | None
    groups: NDArray[np.generic] | None
    order: NDArray[np.generic] | None
    y_train_groups: NDArray[np.generic] | None
    y_train_order: NDArray[np.generic] | None


@dataclass(frozen=True)
class Cell:
    model: str
    dataset: str
    horizon: int
    context: int
    inputs: str

    @property
    def name(self) -> str:
        return f"{self.model}-{self.dataset}-h{self.horizon}-c{self.context}-{self.inputs}"

    @property
    def scenario(self) -> str:
        return {"volve": "S4", "ganymede": "S1"}[self.dataset]


def matrix() -> list[Cell]:
    return [Cell(model, dataset, horizon, context, inputs)
            for model, inputs in (("chronos2", "univariate"), ("timesfm25", "univariate"),
                                  ("tirex", "univariate"), ("chronos2", "past_covariates"))
            for dataset in ("volve", "ganymede")
            for horizon in (7, 14, 30, 90) for context in (90, 512)]


@dataclass
class EvaluationProtocol:
    dataset: Dataset
    runner: ExperimentRunner
    train_indices: NDArray[np.int64]
    test_indices: NDArray[np.int64]


def load_protocol(dataset_name: str, horizon: int) -> EvaluationProtocol:
    """Same dataset constructors and grouped holdout as run_{volve,ganymede}_hpo.

    The context sensitivity MUST NOT change input_window or rebuild samples.
    ExperimentRunner is only used for its exact final-evaluation metric helpers;
    no model, trainer, fold or feature transform is fitted.
    """
    dataset_class = {"volve": VolveDataset, "ganymede": GanymedeDataset}[dataset_name]
    dataset = dataset_class(f"configs/data/{dataset_name}.yaml", horizon=horizon,
                            mode="multi_well", filter_shutdowns=False)
    train, test = make_holdout(dataset).split(len(dataset))
    runner = ExperimentRunner(BaseModel, dataset, None, dataset.cfg,
                              forecasting_preprocessing_profile=PROFILE)
    return EvaluationProtocol(dataset, runner, train, test)


def sample_identities(dataset: Dataset, indices: Sequence[int] | NDArray[np.int64]) -> list[tuple[str, int]]:
    return [(dataset._well_data[dataset._samples[int(i)][0]][0],
             dataset._samples[int(i)][1] + dataset.input_window + dataset.gap) for i in indices]


def _causal_history(values: NDArray[np.float32], dates: pd.Index,
                    origin: int, context: int) -> NDArray[np.float32]:
    left = max(0, origin - context)
    seed = max(0, left - 7)
    history = values[seed:origin].copy()
    date_values = dates.to_numpy(dtype="datetime64[ns]")
    last = np.nan
    last_index = seed - 8
    for j in range(len(history)):
        row = seed + j
        if np.isfinite(history[j]):
            last, last_index = history[j], row
        elif row - last_index <= 7 and date_values[row] - date_values[last_index] <= np.timedelta64(7, "D"):
            history[j] = last
    return history[left - seed:]


def stored_to_physical(values: NDArray[np.generic], dataset_name: str) -> NDArray[np.float64]:
    """Invert the approved pinned Volve encoding; never mutate the snapshot.

    Float64 inversion preserves accuracy of the float32 dataset snapshot. NaNs
    remain missing; stored log-zero roundoff below zero is clipped to exact 0.
    """
    values = np.asarray(values, dtype=np.float64)
    if dataset_name == "volve":
        with np.errstate(over="raise"):
            return np.maximum(np.exp(values) - 1e-8, 0)
    return values.copy()


def physical_to_log(values: NDArray[np.generic]) -> NDArray[np.float64]:
    return np.log(np.maximum(np.asarray(values, dtype=np.float64), 0) + 1e-8)


def scale_transform(dataset_name: str) -> dict[str, str | float]:
    if dataset_name == "volve":
        return {"stored_to_physical": "max(exp(v)-epsilon,0)", "physical_to_log": "log(max(p,0)+epsilon)",
                "epsilon": 1e-8, "physical_unit": "Sm3/day", "stored_scale": "log_volume"}
    return {"stored_to_physical": "identity", "physical_unit": "MMSCF/day", "stored_scale": "physical"}


def target_history(dataset: Dataset, index: int, context: int) -> NDArray[np.float32]:
    well, start = dataset._samples[index]
    origin = start + dataset.input_window + dataset.gap
    # Slice BEFORE inversion, so even invalid/overflowing future values cannot
    # affect this origin. Filling in stored space copies the same past value.
    stored = _causal_history(dataset._raw_targets[well], dataset._well_data[well][1].index, origin, context)
    return stored_to_physical(stored, str(dataset.cfg.data.name)).astype(np.float32)


def covariate_exclusions(dataset: Dataset) -> dict[str, str]:
    """Fixed, numerically audited target aliases; never selected on test scores."""
    excluded = {str(dataset.target_col): "forecast target supplied separately as physical history"}
    if str(dataset.cfg.data.name) == "ganymede":
        excluded["ALLOC_GAS_VOL_SM3"] = "unit/log alias: log(ALLOC_GAS_VOL_MMSCF * 28316.85)"
    return excluded


def fill_provenance(dataset_name: str) -> dict[str, object]:
    stored: dict[str, object] = {
        "bounded_7_days": False,
        "policy": "legacy upstream fills preserved; original missingness is not reconstructed",
        "audit": "forecasting-fm-zeroshot-code-review_2026-09-24",
    }
    if dataset_name == "volve":
        stored.update({
            "forward_fill_limit": None, "leading_backfill_present": True,
            "forward_filled_rows_examples": {
                "NO_15_9-F-1_C:AVG_ANNULUS_PRESS": 729,
                "NO_15_9-F-14_H:AVG_ANNULUS_PRESS": 608,
            },
            "leading_backfilled_rows_examples": {
                "NO_15_9-F-14_H:AVG_CHOKE_SIZE_P": 47,
                "NO_15_9-F-5_AH:AVG_WHT_P": 9,
            },
            "missing_date_target_rows_forward_filled": 175,
            "zero_filled_absent_sensors": {"NO_15_9-F-5_AH": [
                "AVG_DOWNHOLE_PRESSURE", "AVG_DOWNHOLE_TEMPERATURE", "AVG_DP_TUBING",
            ]},
        })
    return {"stored_data": stored, "evaluator": {
        "method": "causal_forward_fill", "max_gap_days": 7, "max_gap_rows": 7,
        "scope": "remaining NaNs only; does not bound or undo upstream fills",
    }}


def load_raw_covariates(dataset: Dataset) -> RawCovariates:
    """Stored pre-A1 columns, excluding target aliases. Past rows only.

    Legacy fills, including zero-filled absent Volve sensors, remain as stored.
    Only genuinely absent parquet columns become NaN at this seam.
    """
    excluded = covariate_exclusions(dataset)
    columns = [str(c) for c in dataset.cfg.data.preprocessing_contract.causal_features.ema.columns
               if c not in excluded]
    # Missing parquet columns are NaN, but upstream filled values are preserved.
    return [{column: aligned[column].to_numpy(dtype="float32", copy=True) for column in columns}
            for _, frame in dataset._well_data
            for aligned in [frame.reindex(columns=columns)]]


def forecast_indices(model: Adapter, dataset: Dataset, indices: Sequence[int] | NDArray[np.int64],
                     context: int, covariates: RawCovariates | None = None,
                     batch_size: int = 32) -> ForecastResult:
    if batch_size < 1 or len(indices) == 0:
        raise ValueError("forecast needs a positive batch size and nonempty test indices")
    predictions = []
    metadata = None
    for left in range(0, len(indices), batch_size):
        batch = indices[left:left + batch_size]
        histories = [target_history(dataset, int(i), context) for i in batch]
        if covariates is None:
            result = model.forecast(histories)
        else:
            past = []
            for index in batch:
                well, start = dataset._samples[int(index)]
                origin = start + dataset.input_window + dataset.gap
                dates = dataset._well_data[well][1].index
                past.append({name: _causal_history(values, dates, origin, context)
                             for name, values in covariates[well].items()})
            result = model.forecast(histories, past_covariates=past)
        if result.predictions.shape != (len(batch), dataset.horizon) or not np.isfinite(result.predictions).all():
            raise ValueError("adapter predictions must be finite (n_test, horizon)")
        if metadata is not None and metadata != result.metadata:
            raise ValueError("adapter provenance changed between batches")
        metadata = result.metadata
        predictions.append(result.predictions)
    return ForecastResult(np.concatenate(predictions).astype(np.float32), dict(metadata or {}))


def persistence_predictions(dataset: Dataset, indices: Sequence[int] | NDArray[np.int64]) -> NDArray[np.float32]:
    last_values = []
    for index in indices:
        well, start = dataset._samples[int(index)]
        origin = start + dataset.input_window + dataset.gap
        observed = dataset._raw_targets[well][:origin]
        observed = observed[np.isfinite(observed)]
        if not len(observed):
            raise ValueError("persistence has no past observation")
        last_values.append(observed[-1])
    physical = stored_to_physical(np.asarray(last_values), str(dataset.cfg.data.name)).astype(np.float32)
    return np.repeat(physical[:, None], dataset.horizon, axis=1)


def metric_inputs(protocol: EvaluationProtocol, indices: NDArray[np.int64], *, scale: str
                  ) -> tuple[NDArray[np.generic], MetricArguments]:
    """Shared FM/DL-rescoring seam: exact DL train context and point population.

    Log scoring keeps the stored targets, including -18.42068099975586, exactly
    as DL scored them. Physical scoring converts both test AND train targets,
    then derives production state from physical targets > 0 without dropping
    shutdown points from MAE/RMSE/R2/MASE.
    """
    if scale not in ("physical", "log") or (scale == "log" and str(protocol.dataset.cfg.data.name) != "volve"):
        raise ValueError("log scoring is defined only for Volve")
    runner = protocol.runner
    targets, groups, order = runner._collect_forecasting_mase_context(indices)
    y_train, train_groups, train_order = runner._collect_forecasting_mase_context(protocol.train_indices)
    context = cast(ForecastMetricContext, cast(object, runner._forecasting_metric_context(indices.tolist())))
    targets = cast(NDArray[np.generic], targets)
    if scale == "physical":
        name = str(protocol.dataset.cfg.data.name)
        targets = stored_to_physical(targets, name)
        y_train = stored_to_physical(cast(NDArray[np.generic], y_train), name)
        context["production_state"] = np.where(
            np.isfinite(targets), np.where(targets > 0, "productive", "nonproductive"), "unknown"
        ).astype(object)
    target_tensor = torch.as_tensor(targets)
    observed = observed_target_values(target_tensor, target_tensor,
                                      {"observed_target_mask": torch.as_tensor(context["observed_target_mask"])})
    kwargs: MetricArguments = {
        "seasonal_period": runner.mase_seasonal_period, "y_train": y_train,
        "groups": runner._ids_for_observed_targets(groups, observed),
        "order": runner._ids_for_observed_targets(order, observed),
        "y_train_groups": train_groups, "y_train_order": train_order, **context,
    }
    return targets, kwargs


def load_model(cell: Cell, device: str) -> Adapter:
    model_class = {"chronos2": ChronosWrapper, "timesfm25": TimesFMWrapper, "tirex": TiRexWrapper}[cell.model]
    return cast(Adapter, model_class(task="forecasting", n_vars=1, horizon=cell.horizon,
                                     window_size=90, context_length=cell.context, device=device))


def evaluator_code_version() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    # Hash a conservative superset, including transitive/lazy imports. A staged
    # source archive has no Git metadata, so no result-affecting local module
    # (adapters, data contracts, metrics, seeding, serialization) may be omitted.
    files = [Path(__file__), root / "scripts/rescore_dl_physical.py", root / "scripts/sweep_utils.py",
             *sorted((root / "src/offshore_dl").rglob("*.py")),
             *sorted((root / "configs").rglob("*.yaml"))]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    commit = (subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
              if (root / ".git").exists() else "source_archive_see_sha256")
    return {"git_commit": commit,
            "source_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
            **hashes}


def compact_metrics(metrics: Mapping[str, object]) -> dict[str, JsonValue]:
    """Keep every scalar metric and provenance summary, not repeated point data.

    The accompanying NPZ contains the ordered arrays needed to reconstruct
    masks/identities and re-score; witness hashes and aggregate counts stay here.
    Compact before JSON conversion so multiple full witnesses are never retained.
    """
    result = dict(metrics)
    evidence = result.get("forecasting_metric_evidence")
    if isinstance(evidence, dict):
        point_fields = {"production_state", "observed_target_mask", "productive_mask",
                        "observed_predictions", "observed_targets", "productive_predictions", "productive_targets"}
        summary = {key: value for key, value in evidence.items() if key not in point_fields}
        witness = summary.get("productive_mask_witness")
        if isinstance(witness, dict):
            summary["productive_mask_witness"] = {key: value for key, value in witness.items() if key != "points"}
        result["forecasting_metric_evidence"] = summary
    return make_serializable_mapping(result)


def state_codes(states: NDArray[np.object_] | None) -> NDArray[np.int8]:
    values = np.asarray(states, dtype=object)
    return np.where(values == "productive", 1, np.where(values == "nonproductive", 0, -1)).astype(np.int8)


def run_cell(cell: Cell, output_dir: Path, *, device: str = "cpu", max_samples: int | None = None,
             batch_size: int = 32, protocol: EvaluationProtocol | None = None,
             model: Adapter | None = None) -> dict[str, JsonValue]:
    if cell not in matrix():
        raise ValueError(f"unknown matrix cell: {cell.name}")
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")
    protocol = protocol or load_protocol(cell.dataset, cell.horizon)
    dataset = protocol.dataset
    if str(dataset.cfg.data.name) != cell.dataset or dataset.horizon != cell.horizon:
        raise ValueError("protocol dataset/horizon does not match cell")
    indices = protocol.test_indices if max_samples is None else protocol.test_indices[:max_samples]
    set_global_seed(42, strict=True)
    model = model or load_model(cell, device)
    covariates = load_raw_covariates(dataset) if cell.inputs == "past_covariates" else None
    forecast = forecast_indices(model, dataset, indices, cell.context, covariates, batch_size)
    persistence = persistence_predictions(dataset, indices)
    targets, metric_kwargs = metric_inputs(protocol, indices, scale="physical")
    metrics = compact_metrics(MetricRegistry.compute_forecasting(forecast.predictions, targets, **metric_kwargs))
    persistence_metrics = compact_metrics(MetricRegistry.compute_forecasting(persistence, targets, **metric_kwargs))
    identities = sample_identities(dataset, indices)
    arrays = {
        "predictions_physical": forecast.predictions.astype("<f4"),
        "targets_physical": np.asarray(targets, dtype="<f8"),
        "targets_stored": np.asarray(targets, dtype="<f4"),
        "persistence_physical": persistence.astype("<f4"),
        "observed_target_mask": metric_kwargs["observed_target_mask"],
        "production_state_physical": state_codes(metric_kwargs["production_state"]),
        "well_names": np.asarray([well for well, _ in dataset._well_data]),
        "well_indices": np.asarray([dataset._samples[int(i)][0] for i in indices], dtype="<i4"),
        "sample_starts": np.asarray([dataset._samples[int(i)][1] for i in indices], dtype="<i8"),
        "forecast_origins": np.asarray([origin for _, origin in identities], dtype="<i8"),
    }
    # Drop the large point-identity and train-context objects before log scoring.
    del metric_kwargs
    secondary = {}
    if cell.dataset == "volve":
        stored_targets, log_kwargs = metric_inputs(protocol, indices, scale="log")
        arrays["targets_stored"] = np.asarray(stored_targets, dtype="<f4")
        arrays["production_state_log"] = state_codes(log_kwargs["production_state"])
        secondary = {
            "metrics_log": compact_metrics(MetricRegistry.compute_forecasting(physical_to_log(forecast.predictions), stored_targets, **log_kwargs)),
            "persistence_metrics_log": compact_metrics(MetricRegistry.compute_forecasting(physical_to_log(persistence), stored_targets, **log_kwargs)),
        }
        del log_kwargs
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    array_path = output_dir / f"{cell.name}.npz"
    np.savez_compressed(array_path, allow_pickle=False, **arrays)
    note = ("Pinned Volve targets store log(volume+1e-8). Inputs and headline metrics invert this encoding; "
            "secondary metrics retain stored DL log targets including log-zero points.") if cell.dataset == "volve" else "Ganymede targets and metrics are physical MMSCF/day."
    artifact = make_serializable_mapping({
        "schema_version": 3, "cell": cell.name, "model": cell.model,
        "weight_revision": forecast.metadata["weight_revision"], "adapter_metadata": forecast.metadata,
        "backend": forecast.metadata.get("backend", "torch"),
        "package_versions": {name: version(name) for name in ("chronos-forecasting", "timesfm", "tirex-ts", "torch", "transformers", "numpy", "pandas")},
        "python_version": platform.python_version(), "dataset": cell.dataset, "scenario": cell.scenario,
        "horizon": cell.horizon, "context": cell.context, "inputs": cell.inputs,
        "well_mode": "multi_well", "preprocessing_profile": PROFILE, "evaluation_track": "all_period",
        "input_scale": "physical", "scale_note": note, "scale_transform": scale_transform(cell.dataset),
        "claim_grade": max_samples is None and all(metrics[f"{key}_valid"] for key in ("mae", "rmse", "r2", "mase")),
        "n_test": len(indices), "n_test_full": len(protocol.test_indices), "n_train": len(protocol.train_indices),
        "evaluation_scope": "full_holdout" if max_samples is None else "smoke_subset",
        "metric_aliases": {"metrics": "metrics_physical", "persistence_metrics": "persistence_metrics_physical"},
        "metrics_physical": metrics, "persistence_metrics_physical": persistence_metrics, **secondary,
        "arrays": {"file": array_path.name, "sha256": hashlib.sha256(array_path.read_bytes()).hexdigest(),
                   "compressed_bytes": array_path.stat().st_size,
                   "uncompressed_array_bytes": sum(value.nbytes for value in arrays.values()),
                   "production_state_encoding": {"unknown": -1, "nonproductive": 0, "productive": 1}},
        "predictions_sha256": hashlib.sha256(forecast.predictions.astype("<f4").tobytes()).hexdigest(),
        "predictions_encoding": "C-order little-endian float32 (n_test,horizon)",
        "test_sample_identity_sha256": hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest(),
        "evaluator_code_version": evaluator_code_version(), "dl_compute_commit": DL_COMPUTE_COMMIT,
        "split_fingerprint": dataset.split_identity.metadata()["split_fingerprint"],
        "data_fingerprint": dataset.split_identity.metadata()["data_fingerprint"],
        "seed": 42, "batch_size": batch_size,
        "covariate_source": "stored_parquet_dynamic_columns_pre_A1" if covariates else None,
        "covariate_columns": list(covariates[0]) if covariates else [],
        "excluded_covariates": covariate_exclusions(dataset),
        "fill_policy": fill_provenance(cell.dataset),
        "cluster_verification": {"tirex_backend_and_determinism": "required_todo_35",
                                 "determinism_requires_same_batch_size": True},
    })
    (output_dir / f"{cell.name}.json").write_text(json.dumps(artifact, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return artifact


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cells = {cell.name: cell for cell in matrix()}
    parser.add_argument("--cell", choices=["all", *cells], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-samples", type=int, help="Diagnostic prefix only, never a full benchmark")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    for cell in cells.values() if args.cell == "all" else [cells[args.cell]]:
        artifact = run_cell(cell, args.output_dir, device=args.device, max_samples=args.max_samples,
                            batch_size=args.batch_size)
        if artifact is not None:
            print(json.dumps({key: artifact[key] for key in ("cell", "n_test", "predictions_sha256", "test_sample_identity_sha256", "scale_note")}))


if __name__ == "__main__":
    main()
