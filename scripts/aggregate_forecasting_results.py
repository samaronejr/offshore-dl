"""Publish forecasting evidence and cohort-specific tables as a new TAR bundle.

Inputs are read-only. An explicit expected-artifact manifest defines coverage.
Long evidence retains every ingestible cohort; rankings never mix cohorts.
Pareto comparison is a separate, explicitly requested existing procedure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import numbers
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from offshore_dl.analysis import forecasting_audit, forecasting_pareto
from offshore_dl.analysis.forecasting_report_bundle import publish_report_bundle
from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_consumer import (
    forecasting_purpose_provenances,
    load_forecasting_artifact_for_consumer,
)
from offshore_dl.evaluation.aggregation import MetricContainerInput, read_direct_metric
from offshore_dl.evaluation.artifact_purpose_guard import reject_non_claim_artifact
from offshore_dl.evaluation.scalar_metric import JsonObject, parse_json_value
from offshore_dl.utils.campaign import (
    CAMPAIGN_METADATA_KEYS,
    WELL_SELECTION_METADATA_KEYS,
    infer_result_context,
)
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.results import resolve_results_dir

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

RESULTS_DIR = resolve_results_dir(for_write=False)

DATASETS = ["ganymede", "spe_berg", "inner_mongolia", "volve"]
METRICS = ["mae", "rmse", "r2", "r2_prod", "mase"]
COHORT_KEYS = ["campaign_id", "preprocessing_profile", "evaluation_track"]
SCENARIO_KEYS = ["dataset", "horizon", "mode", "well", "model"]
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
    """Collect ingestible rows; use collect_evidence() for the coverage inventory."""
    resolved_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    rows, _ = collect_evidence(resolved_dir)
    return rows


def collect_evidence(
    results_dir: Path,
    *,
    expected_paths: Sequence[str] | None = None,
    results_root_provenance: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read each artifact once and inventory declared missing or invalid inputs.

    Without an expected path list, this is discovery evidence only; it cannot
    establish completeness. Unexpected result files are inventoried but excluded
    from the declared comparison set when expectations are supplied.

    Optional mount-source provenance adds purpose checks; it never replaces the
    literal/resolved input checks or supplies paths used to read artifacts.
    """
    literal_dir = Path(results_dir)
    resolved_dir = literal_dir.resolve()
    provenance_roots = [literal_dir]
    if results_root_provenance is not None:
        provenance_roots.append(Path(results_root_provenance))
    expected: set[str] | None = None
    if expected_paths is not None:
        expected = set()
        for name in expected_paths:
            path = Path(name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.as_posix() != name
                or path.suffix != ".json"
                or name in expected
            ):
                raise ValueError(f"invalid or duplicate expected artifact path: {name!r}")
            expected.add(name)
    discovered = {
        path.relative_to(resolved_dir).as_posix()
        for path in _result_json_paths(resolved_dir)
    }
    candidates = discovered | (expected or set())
    rows = []
    inventory = []
    for relative_path in sorted(candidates):
        path = resolved_dir / relative_path
        entry: JsonObject = {
            "relative_path": relative_path,
            "file_path": str(path),
            "source_sha256": None,
            "expected": None if expected is None else relative_path in expected,
            "inventory_status": "invalid",
            "artifact_status": None,
            "claim_grade": None,
            "validation_status": None,
            "consumer_validation_status": "not_loaded",
            "ranking_eligible": False,
            "reason": "",
        }
        if not path.resolve().is_relative_to(resolved_dir):
            entry["reason"] = "artifact resolves outside the selected input root"
            inventory.append(entry)
            continue
        try:
            source = path.read_bytes()
        except FileNotFoundError:
            entry["inventory_status"] = "missing"
            entry["reason"] = "declared artifact is absent"
            inventory.append(entry)
            continue
        except OSError as exc:
            entry["reason"] = f"{type(exc).__name__}: {exc}"
            inventory.append(entry)
            continue
        entry["source_sha256"] = hashlib.sha256(source).hexdigest()
        if expected is not None and relative_path not in expected:
            entry["inventory_status"] = "unexpected"
            entry["reason"] = "not in the declared expected artifact set"
            inventory.append(entry)
            continue
        match = FILENAME_RE.fullmatch(path.name)
        if match is None:
            entry["reason"] = "invalid forecasting artifact filename"
            inventory.append(entry)
            continue
        cfg = load_merged_config(
            "configs/base.yaml", f"configs/data/{match.group('dataset')}.yaml"
        )
        try:
            data, identity = load_forecasting_artifact_for_consumer(
                cfg, path, source_bytes=source
            )
            entry["artifact_status"] = data["status"]
            entry["claim_grade"] = data.get("claim_grade")
            entry["validation_status"] = data.get("validation_status", "unreported")
            for provenance_root in provenance_roots:
                for provenance in forecasting_purpose_provenances(
                    data, provenance_root / relative_path, provenance_root,
                ):
                    reject_non_claim_artifact(
                        data,
                        "forecasting_aggregation",
                        provenance,
                        legacy_pre_smoke=True,
                    )
        except (FeatureSchemaContractError, ValueError, UnicodeError, OSError) as exc:
            entry["reason"] = f"{type(exc).__name__}: {exc}"
            inventory.append(entry)
            continue
        entry["inventory_status"] = "loaded"
        entry["artifact_status"] = data["status"]
        entry["claim_grade"] = data.get("claim_grade")
        entry["validation_status"] = data.get("validation_status", "unreported")
        entry["consumer_validation_status"] = (
            "validated" if data["status"] == "ok" else "identity_only"
        )
        entry["ranking_eligible"] = forecasting_audit._eligible_evidence({
            **data, "consumer_validation_status": entry["consumer_validation_status"],
        })
        if not entry["ranking_eligible"]:
            entry["inventory_status"] = "nonclaim"
            entry["reason"] = "artifact status or declared validity excludes it from ranking"
        inventory.append(entry)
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
            "source_sha256": entry["source_sha256"],
            "consumer_validation_status": entry["consumer_validation_status"],
            "validation_status": data.get("validation_status", "unreported"),
            "claim_grade": data.get("claim_grade"),
        }
        for key in CAMPAIGN_METADATA_KEYS:
            row[key] = context.get(key, "")
        for k in METRICS:
            parsed_metric = read_direct_metric(tm, k)
            row[k] = parsed_metric.value
            row[f"{k}_unavailable_reason"] = parsed_metric.unavailable_reason
        for k in METRIC_METADATA:
            row[k] = tm.get(k, "")
        for key in WELL_SELECTION_METADATA_KEYS:
            value = data.get(key)
            row[key] = (
                json.dumps(value, sort_keys=True, allow_nan=False)
                if isinstance(value, (dict, list))
                else value
            )
        row["metric_provenance"] = json.dumps(
            {key: tm[key] for key in METRIC_METADATA if key in tm},
            sort_keys=True,
            allow_nan=False,
        )
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(inventory).reindex(
        columns=[
            "relative_path", "file_path", "source_sha256", "expected",
            "inventory_status", "artifact_status", "claim_grade", "validation_status",
            "consumer_validation_status", "ranking_eligible", "reason",
        ],
    )


def _validate_result_identity(df: pd.DataFrame) -> None:
    """Reject repeated model/scenario observations within the same cohort."""
    if df.empty:
        return
    identities = df.reindex(columns=[*COHORT_KEYS, *SCENARIO_KEYS]).fillna("")
    if identities.duplicated().any():
        raise ValueError("Duplicate forecasting cohort/model/scenario identities")


def write_long(df: pd.DataFrame, out: Path) -> None:
    _validate_result_identity(df)
    df.sort_values([key for key in COHORT_KEYS if key in df] + SCENARIO_KEYS).to_csv(
        out, index=False
    )
    logger.info("Wrote %s (%d rows)", out, len(df))


def _validate_aggregation_identity(df: pd.DataFrame) -> None:
    """Reject identities the wide and Borda output schemas cannot represent."""
    if df.empty:
        return
    _validate_result_identity(df)
    cohorts = df.reindex(columns=COHORT_KEYS).fillna("").drop_duplicates()
    if len(cohorts) > 1:
        raise ValueError(
            "Forecasting aggregation requires a single "
            "campaign_id/preprocessing_profile/evaluation_track cohort; "
            "select one cohort before producing wide tables or Borda rankings."
        )


def write_wide(df: pd.DataFrame, metric: str, out: Path) -> None:
    _validate_aggregation_identity(df)
    claim_grade = forecasting_audit.eligible_result_rows(df)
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
    _validate_aggregation_identity(df)
    df = forecasting_audit.eligible_result_rows(df)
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
        required=True,
        help="Explicit preserved input root; it is never an output destination.",
    )
    parser.add_argument(
        "--results-root-provenance",
        type=Path,
        help="Additional literal source root before mount canonicalization; purpose checks only.",
    )
    parser.add_argument(
        "--report-bundle",
        type=Path,
        required=True,
        help="New TAR file outside the input root; its parent must already exist.",
    )
    parser.add_argument("--expected-artifacts", type=Path, required=True)
    parser.add_argument("--long-only", action="store_true", help="Publish evidence and inventory only")
    parser.add_argument("--pareto", action="store_true", help="Run the separately defined Pareto procedure")
    parser.add_argument("--baseline-profile", default="A0_current_baseline")
    args = parser.parse_args(argv)
    if args.long_only and args.pareto:
        parser.error("--long-only cannot be combined with --pareto")

    results_dir = args.results_dir.resolve()
    destination = args.report_bundle.resolve()
    if (
        destination.is_relative_to(results_dir)
        or results_dir.is_relative_to(destination)
    ):
        raise ValueError("report bundle must be separate from the preserved input root")
    if args.report_bundle.exists() or args.report_bundle.is_symlink():
        raise FileExistsError(args.report_bundle)
    expected_source = args.expected_artifacts.read_bytes()
    expected = parse_json_value(expected_source.decode("utf-8"))
    if (
        not isinstance(expected, dict)
        or set(expected) != {"schema_version", "artifact_paths"}
        or type(expected["schema_version"]) is not int
        or expected["schema_version"] != 1
        or not isinstance(expected["artifact_paths"], list)
    ):
        raise ValueError("expected-artifact manifest must contain schema_version=1 and artifact_paths")
    expected_paths: list[str] = []
    for path in expected["artifact_paths"]:
        if not isinstance(path, str):
            # Keep the established ValueError refusal class and message.
            raise ValueError("expected artifact paths must be strings")  # noqa: TRY004
        expected_paths.append(path)
    df, inventory = collect_evidence(
        args.results_dir, expected_paths=expected_paths,
        results_root_provenance=args.results_root_provenance,
    )
    _validate_result_identity(df)
    cohort_rows = df.copy()
    for key in COHORT_KEYS:
        if key not in cohort_rows:
            cohort_rows[key] = ""
        cohort_rows[key] = cohort_rows[key].fillna("")
    cohorts = list(cohort_rows.groupby(COHORT_KEYS, dropna=False)) if not df.empty else []
    root = Path(__file__).resolve().parents[1]
    source_paths = [
        Path(__file__).resolve(),
        Path(forecasting_audit.__file__),
        Path(forecasting_pareto.__file__),
        root / "src/offshore_dl/analysis/forecasting_report_bundle.py",
        root / "src/offshore_dl/data/forecasting_artifact_consumer.py",
        root / "src/offshore_dl/evaluation/artifact_purpose_guard.py",
        root / "src/offshore_dl/utils/campaign.py",
        root / "configs/base.yaml",
        *(root / f"configs/data/{dataset}.yaml" for dataset in DATASETS),
    ]
    metadata = {
        "schema_version": 1,
        "report_status": "diagnostic",
        "input_root": str(results_dir),
        "literal_input_root": str(args.results_dir),
        "results_root_provenance": (
            str(args.results_root_provenance) if args.results_root_provenance is not None else None
        ),
        "expected_manifest_path": str(args.expected_artifacts.resolve()),
        "expected_manifest_sha256": hashlib.sha256(expected_source).hexdigest(),
        "expected_count": len(expected_paths),
        "complete_membership": (
            not bool(_series(inventory, "inventory_status").isin(["missing", "unexpected"]).any())
            and bool(_series(inventory, "source_sha256").notna().all())
        ),
        "invalid_count": int(inventory["inventory_status"].eq("invalid").sum()),
        "cohort_count": len(cohorts),
        "long_only": args.long_only,
        "pareto_requested": args.pareto,
        "raw_recompute_performed": False,
        "runtime": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
        "code_and_config_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
        "reference_lock_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("requirements/cpu.lock.txt", "requirements/gpu.lock.txt")
        },
    }

    def write_members(stage: Path) -> None:
        long_rows = df if not df.empty else df.reindex(
            columns=[*COHORT_KEYS, *SCENARIO_KEYS, "status", "source_sha256", *METRICS]
        )
        write_long(long_rows, stage / "forecasting_summary.csv")
        inventory.to_csv(stage / "artifact_inventory.csv", index=False)
        (stage / "expected_artifacts.json").write_bytes(expected_source)
        (stage / "report_metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False)
        )
        if args.long_only:
            return
        for _, frame in cohorts:
            cohort = {key: str(_series(frame, key).iloc[0]) for key in COHORT_KEYS}
            cohort_json = json.dumps(cohort, sort_keys=True, allow_nan=False)
            cohort_id = hashlib.sha256(cohort_json.encode()).hexdigest()
            directory = stage / "cohorts" / cohort_id
            directory.mkdir(parents=True)
            (directory / "cohort.json").write_text(cohort_json)
            write_wide(frame, "mae", directory / "forecasting_summary_wide_mae.csv")
            write_wide(frame, "r2_prod", directory / "forecasting_summary_wide_r2_prod.csv")
            (directory / "forecasting_borda.json").write_text(
                json.dumps(borda_rankings(frame), indent=2, sort_keys=True, allow_nan=False)
            )
        if not df.empty:
            forecasting_audit.compute_weighted_mase_summary(
                df, metric_col="mase"
            ).to_csv(stage / "forecasting_mase_weighted_summary.csv", index=False)
            forecasting_audit.scenario_level_mase(
                df, metric_col="mase"
            ).to_csv(stage / "forecasting_mase_scenario_values.csv", index=False)
            if args.pareto:
                forecasting_pareto.pareto_campaign_summary(
                    df, baseline_profile=args.baseline_profile
                ).to_csv(stage / "forecasting_pareto_summary.csv", index=False)

    publish_report_bundle(args.report_bundle, write_members)
    logger.info("Published complete report bundle: %s", args.report_bundle)


if __name__ == "__main__":
    main()
