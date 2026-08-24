"""Aggregate per-model forecasting result JSONs into manuscript-ready tables.

Walks ``results/<model>/<dataset>_h<H>_<mode>[_<well>].json`` files, collects
``test_metrics`` for each combination, and writes:

- ``results/forecasting_summary.csv``  — long format, one row per
  (dataset, horizon, mode, well, model).
- ``results/forecasting_summary_wide_<metric>.csv`` — wide pivots for MAE
  and R²_prod (rows = scenarios, columns = models).
- ``reports/forecasting_borda.json`` — Borda rank-aggregate per dataset and
  cross-dataset, identifying the model that wins the most scenarios.
"""

from __future__ import annotations

import argparse
import json
import logging
import numbers
import re
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_consumer import (
    load_forecasting_artifact_for_consumer,
)
from offshore_dl.evaluation.aggregation import MetricContainerInput, read_direct_metric
from offshore_dl.evaluation.artifact_purpose_guard import reject_non_claim_artifact
from offshore_dl.utils.campaign import CAMPAIGN_METADATA_KEYS, infer_result_context
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.results import resolve_results_dir

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

RESULTS_DIR = resolve_results_dir(for_write=False)
REPORT_DIR = Path("reports")

DATASETS = ["ganymede", "spe_berg", "inner_mongolia", "volve"]
METRICS = ["mae", "rmse", "r2", "r2_prod", "mase"]
METRIC_METADATA = [
    "mase_denominator_source",
    "mase_naive_mae",
    "mase_scale_n",
    "mase_uses_y_train",
    "mase_valid",
    "mase_warning",
    "mase_denominator_sample_size",
    "mase_flat",
    "mase_flat_naive_mae",
    "mase_flat_scale_n",
    "mase_group_macro",
    "mase_group_macro_naive_mae",
    "mase_group_weighted",
    "mase_group_weighted_naive_mae",
    "mase_group_scale_n",
    "mase_aggregation",
]


class BordaRankings(TypedDict):
    per_dataset: dict[str, dict[str, dict[str, float]]]
    cross_dataset: dict[str, dict[str, float]]


def _series(frame: pd.DataFrame, column: str) -> pd.Series:
    series = frame[column]
    if not isinstance(series, pd.Series):
        raise TypeError(f"expected one Series for column {column!r}")
    return series


def _available_metric(value: MetricContainerInput) -> bool:
    return read_direct_metric({"metric": value}, "metric").available


def _metric_value(value: MetricContainerInput) -> float | None:
    return read_direct_metric({"metric": value}, "metric").value


def _map_series(
    series: pd.Series, function: Callable[[MetricContainerInput], MetricContainerInput]
) -> pd.Series:
    mapped = series.map(function)
    if not isinstance(mapped, pd.Series):
        raise TypeError("Series.map() must return a Series")
    return mapped


def _select_rows(frame: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    selected = frame.loc[mask]
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("row selection must return a DataFrame")
    return selected


FILENAME_RE = re.compile(
    r"^(?P<dataset>" + "|".join(DATASETS) + r")_h(?P<horizon>\d+)_"
    r"(?P<mode>multi_well|per_well)(?:_(?P<well>.+))?\.json$"
)


def _result_json_paths(results_dir: Path) -> list[Path]:
    """Return legacy and nested-campaign result JSON files under ``results_dir``."""
    if not results_dir.exists():
        return []
    return sorted(
        path
        for path in results_dir.rglob("*.json")
        if path.is_file() and FILENAME_RE.match(path.name)
    )


def collect_rows(results_dir: Path | None = None) -> pd.DataFrame:
    """Collect forecasting result rows from legacy or campaign result roots."""
    resolved_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    rows = []
    for path in _result_json_paths(resolved_dir):
        m = FILENAME_RE.match(path.name)
        if not m:
            continue
        cfg = load_merged_config(
            "configs/base.yaml", f"configs/data/{m.group('dataset')}.yaml"
        )
        try:
            data, identity = load_forecasting_artifact_for_consumer(cfg, path)
            reject_non_claim_artifact(
                data,
                "forecasting_aggregation",
                {"source_path": path, "campaign_id": None},
                legacy_pre_smoke=True,
            )
        except (FeatureSchemaContractError, ValueError, OSError) as exc:
            logger.warning("Skipping %s: %s", path, exc)
            continue
        tm_value = data.get("test_metrics")
        tm = tm_value if isinstance(tm_value, dict) else {}
        context = infer_result_context(path, resolved_dir, data)
        row = {
            "model": context["model"],
            "dataset": identity.selection.dataset_name,
            "horizon": identity.horizon,
            "mode": identity.selection.well_mode,
            "well": identity.well,
            "status": data["status"],
            "file_path": str(path),
        }
        for key in CAMPAIGN_METADATA_KEYS:
            row[key] = context.get(key, "")
        for k in METRICS:
            parsed_metric = read_direct_metric(tm, k)
            row[k] = parsed_metric.value
            row[f"{k}_unavailable_reason"] = parsed_metric.unavailable_reason
        for k in METRIC_METADATA:
            row[k] = tm.get(k, "")
        rows.append(row)
    return pd.DataFrame(rows)


def write_long(df: pd.DataFrame, out: Path) -> None:
    df.sort_values(["dataset", "horizon", "mode", "well", "model"]).to_csv(
        out, index=False
    )
    logger.info("Wrote %s (%d rows)", out, len(df))


def write_wide(df: pd.DataFrame, metric: str, out: Path) -> None:
    claim_grade = _select_rows(
        df,
        _map_series(_series(df, "status"), lambda value: value == "ok"),
    )
    pivot = claim_grade.pivot_table(
        index=["dataset", "horizon", "mode", "well"],
        columns="model",
        values=metric,
        aggfunc="first",
    )
    if not isinstance(pivot, pd.DataFrame):
        raise TypeError("forecasting pivot must return a DataFrame")
    pivot.to_csv(out)
    logger.info("Wrote %s (%d rows)", out, len(pivot))


def borda_rankings(
    df: pd.DataFrame,
) -> BordaRankings:
    """Borda count: for each scenario, rank models by metric (lower=better for
    error metrics, higher=better for r2/r2_prod). Sum ranks across scenarios.
    """
    higher_better = {"r2", "r2_prod"}
    out: BordaRankings = {"per_dataset": {}, "cross_dataset": {}}

    for metric in METRICS:
        per_dataset: dict[str, dict[str, float]] = {}
        global_ranks: dict[str, list[float]] = defaultdict(list)

        for ds in df["dataset"].unique():
            sub = df[(df["dataset"] == ds) & (df["status"] == "ok")].copy()
            scenario_keys = ["horizon", "mode", "well"]
            ranks_per_model: dict[str, list[float]] = defaultdict(list)
            for _, group in sub.groupby(scenario_keys):
                if not isinstance(group, pd.DataFrame):
                    raise TypeError("forecasting scenario group must be a DataFrame")
                group_frame = group
                usable = _map_series(_series(group_frame, metric), _available_metric)
                selected = _select_rows(group_frame, usable)
                vals = selected.copy()
                if len(vals) < 2:
                    continue
                vals[metric] = _map_series(_series(vals, metric), _metric_value)
                ascending = metric not in higher_better
                ranked = _series(vals, metric).rank(
                    ascending=ascending, method="average"
                )
                for model, raw_rank in zip(
                    _series(vals, "model"), ranked, strict=False
                ):
                    rank = (
                        _metric_value(raw_rank)
                        if isinstance(raw_rank, numbers.Real)
                        else None
                    )
                    if not isinstance(model, str) or rank is None:
                        continue
                    ranks_per_model[model].append(rank)
                    global_ranks[model].append(rank)
            per_dataset[ds] = {
                m: round(float(np.mean(rs)), 3)
                for m, rs in ranks_per_model.items()
                if rs
            }

        cross = {
            m: round(float(np.mean(rs)), 3) for m, rs in global_ranks.items() if rs
        }
        out["per_dataset"][metric] = per_dataset
        out["cross_dataset"][metric] = cross
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Result root to aggregate. Defaults to OFFSHORE_DL_RESULTS_DIR/post_fix/pre_fix resolution.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=REPORT_DIR,
        help="Directory for Borda/report outputs.",
    )
    args = parser.parse_args(argv)

    results_dir = resolve_results_dir(args.results_dir, for_write=False)
    df = collect_rows(results_dir)
    if df.empty:
        logger.warning("No forecasting result files matched. Nothing to aggregate.")
        return

    logger.info(
        "Collected %d rows: %d models × %d datasets × scenarios",
        len(df),
        df["model"].nunique(),
        df["dataset"].nunique(),
    )

    write_long(df, results_dir / "forecasting_summary.csv")
    write_wide(df, "mae", results_dir / "forecasting_summary_wide_mae.csv")
    write_wide(df, "r2_prod", results_dir / "forecasting_summary_wide_r2_prod.csv")

    borda = borda_rankings(df)
    args.reports_dir.mkdir(exist_ok=True)
    (args.reports_dir / "forecasting_borda.json").write_text(
        json.dumps(borda, indent=2, allow_nan=False)
    )
    logger.info("Wrote %s", args.reports_dir / "forecasting_borda.json")

    logger.info("Cross-dataset Borda (lower = better) — MAE:")
    for m, r in sorted(borda["cross_dataset"]["mae"].items(), key=lambda kv: kv[1]):
        logger.info("  %-12s %.3f", m, r)
    logger.info("Cross-dataset Borda (lower = better) — R²_prod:")
    for m, r in sorted(borda["cross_dataset"]["r2_prod"].items(), key=lambda kv: kv[1]):
        logger.info("  %-12s %.3f", m, r)


if __name__ == "__main__":
    main()
