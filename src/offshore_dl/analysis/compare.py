"""Comparative analysis across all models and tracks.

Loads results from ``results/{model}/{track}.json``, builds ranked
comparison tables, and runs statistical significance tests where
fold-level data is available.

Usage::

    python -m offshore_dl.analysis.compare
    python -m offshore_dl.analysis.compare --results-dir results --output-dir reports
"""

from __future__ import annotations

import argparse
import json
import logging
import numbers
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, TypeAlias, TypedDict, cast, runtime_checkable

from offshore_dl.evaluation.aggregation import (
    MetricContainerInput,
    read_cv_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    finite_json_float,
    is_json_object,
    parse_json_value,
)
from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_consumer import (
    load_forecasting_artifact_for_consumer,
)
from offshore_dl.utils.config import load_merged_config

logger = logging.getLogger(__name__)

# ─── Primary metrics per track ───
TRACK_PRIMARY_METRIC = {
    "3w": ("f1_macro", "max"),  # higher is better
    "ganymede": ("mae", "min"),  # lower is better
    "cdf": ("error_mean", "min"),  # lower is better
}

TRACK_DISPLAY_NAME = {
    "3w": "3W Classification",
    "ganymede": "Ganymede Forecasting",
    "cdf": "CDF Anomaly Detection",
}

ALL_MODELS = [
    "lstm",
    "deeponet",
    "patchtst",
    "tcn",
    "chronos",
    "timesfm",
    "tirex",
    "random_forest",
    "fkmad",
    "mambasl",
    "convtimenet",
]
ALL_TRACKS = ["3w", "ganymede", "cdf"]
BenchmarkResults: TypeAlias = Mapping[
    str, Mapping[str, Mapping[str, MetricContainerInput]]
]
LoadedResults: TypeAlias = dict[str, dict[str, JsonObject]]


class ComparisonEntry(TypedDict):
    model: str
    primary_value: float
    all_metrics: dict[str, float]
    n_folds: int | None
    rank: int


class PairwiseResult(TypedDict, total=False):
    model_a: str
    model_b: str
    fold_indices: list[int]
    status: str
    reason: str
    statistic: float | None
    p_value: float | None
    p_value_uncorrected: float
    significant: bool | None
    note: str
    correction: str


class FriedmanResult(TypedDict, total=False):
    status: str
    reason: str
    statistic: float | None
    p_value: float | None
    significant: bool | None
    models: list[str]
    fold_indices: list[int]
    kendalls_w: float | None


class TrackTestResult(TypedDict, total=False):
    status: str
    reason: str
    n_models: int
    fold_populations: dict[str, list[int]]
    wilcoxon_pairwise: list[PairwiseResult]
    friedman: FriedmanResult
    friedman_warning: str
    wilcoxon_warning: str


@runtime_checkable
class _StatisticResult(Protocol):
    @property
    def statistic(self) -> numbers.Real: ...

    @property
    def pvalue(self) -> numbers.Real: ...


def _statistic_values(
    result: _StatisticResult,
) -> tuple[float | None, float | None]:
    return finite_json_float(result.statistic), finite_json_float(result.pvalue)


def _contains_result_jsons(root: Path) -> bool:
    """Return True when ``root`` looks like a benchmark result directory."""
    if not root.exists():
        return False
    if (root / "tirex_3w_nested.json").exists():
        return True
    for model in [*ALL_MODELS, "baselines"]:
        model_dir = root / model
        if model_dir.is_dir() and any(model_dir.glob("*.json")):
            return True
    return False


def resolve_results_dir(results_dir: str | Path = "results") -> Path:
    """Resolve legacy ``results`` roots after pre/post-fix partitioning.

    Existing analysis entry points historically accepted ``results/`` directly.
    After benchmark outputs were partitioned into ``results/pre_fix`` and
    ``results/post_fix``, callers should still be able to pass the parent root.
    Prefer repaired outputs when present, otherwise fall back to the archived
    pre-fix snapshot.
    """
    root = Path(results_dir)
    if _contains_result_jsons(root):
        return root

    for child_name in ("post_fix", "pre_fix"):
        child = root / child_name
        if _contains_result_jsons(child):
            return child
    return root


def load_all_results(results_dir: str | Path = "results") -> LoadedResults:
    """Load all model results from disk.

    Returns:
        Nested dict: ``results[model][track] = result_dict``.
    """
    results_dir = resolve_results_dir(results_dir)
    all_results: LoadedResults = {}

    for model in ALL_MODELS:
        all_results[model] = {}
        for track in ALL_TRACKS:
            if track == "ganymede":
                continue
            path = results_dir / model / f"{track}.json"
            # TiRex 3W has a non-standard result path
            if model == "tirex" and track == "3w":
                alt_path = results_dir / "tirex_3w_nested.json"
                if not path.exists() and alt_path.exists():
                    path = alt_path
            if path.exists():
                with open(path) as f:
                    data = parse_json_value(f.read())
                if is_json_object(data):
                    all_results[model][track] = data

    # Load naive baselines
    all_results["naive"] = {}
    baseline_map = {
        "3w": "3w_majority_baseline.json",
        "ganymede": "ganymede_seasonal_naive_baseline.json",
        "cdf": "cdf_mean_reconstruction_baseline.json",
    }
    for track, filename in baseline_map.items():
        if track == "ganymede":
            continue
        path = results_dir / "baselines" / filename
        if path.exists():
            with open(path) as f:
                data = parse_json_value(f.read())
            if is_json_object(data):
                all_results["naive"][track] = data

    return all_results


def get_metric_value(
    result: Mapping[str, MetricContainerInput], metric: str
) -> float | None:
    """Extract a metric value from a result dict."""
    test_metrics = result.get("test_metrics")
    if is_json_object(test_metrics) and test_metrics:
        return read_direct_metric(test_metrics, metric).value
    cv_aggregate = result.get("cv_aggregate")
    if is_json_object(cv_aggregate) and cv_aggregate:
        return read_cv_metric(cv_aggregate, metric).value
    aggregate = result.get("aggregate")
    return read_cv_metric(
        aggregate if is_json_object(aggregate) else None, metric
    ).value


def get_fold_values(
    result: Mapping[str, MetricContainerInput], metric: str
) -> list[float]:
    """Extract per-fold metric values for statistical testing."""
    values = get_fold_value_map(result, metric)
    return [values[fold_idx] for fold_idx in sorted(values)]


def get_fold_value_map(
    result: Mapping[str, MetricContainerInput], metric: str
) -> dict[int, float]:
    fold_results = result.get("cv_fold_results", result.get("fold_results", []))
    values: dict[int, float] = {}
    if not isinstance(fold_results, list):
        return {}
    for raw_fold in fold_results:
        if not is_json_object(raw_fold):
            return {}
        metrics_value = raw_fold.get("metrics")
        metrics = metrics_value if is_json_object(metrics_value) else None
        parsed = read_direct_metric(metrics, metric)
        if parsed.value is None:
            return {}
        fold_index = raw_fold.get("fold_idx")
        if isinstance(fold_index, bool) or not isinstance(fold_index, int):
            return {}
        if fold_index in values:
            return {}
        values[fold_index] = parsed.value
    return values


def build_comparison_table(
    all_results: BenchmarkResults,
) -> dict[str, list[ComparisonEntry]]:
    """Build ranked comparison tables per track.

    Returns:
        Dict mapping track name to list of model entries, sorted by primary metric.
    """
    tables: dict[str, list[ComparisonEntry]] = {}

    for track in ALL_TRACKS:
        metric_name, direction = TRACK_PRIMARY_METRIC[track]
        entries: list[ComparisonEntry] = []

        for model in ALL_MODELS + ["naive"]:
            if track not in all_results.get(model, {}):
                continue

            result = all_results[model][track]
            value = get_metric_value(result, metric_name)

            if value is None:
                continue

            # Collect all metrics for display
            all_metrics: dict[str, float] = {}
            test_metrics = result.get("test_metrics")
            if is_json_object(test_metrics) and test_metrics:
                metrics_input = test_metrics
                for key in metrics_input:
                    parsed = read_direct_metric(metrics_input, key)
                    if parsed.value is not None:
                        all_metrics[key] = parsed.value
            else:
                aggregate = result.get("cv_aggregate")
                if aggregate is None:
                    aggregate = result.get("aggregate")
                if is_json_object(aggregate):
                    aggregate_input = aggregate
                    for key in aggregate_input:
                        if not key.endswith("_mean"):
                            continue
                        metric_key = key.removesuffix("_mean")
                        parsed = read_cv_metric(aggregate_input, metric_key)
                        if parsed.value is not None:
                            all_metrics[metric_key] = parsed.value

            raw_n_folds = result.get("n_folds")
            n_folds = (
                raw_n_folds
                if isinstance(raw_n_folds, int)
                and not isinstance(raw_n_folds, bool)
                and raw_n_folds > 0
                else None
            )
            entries.append(
                {
                    "model": model,
                    "primary_value": value,
                    "all_metrics": all_metrics,
                    "n_folds": n_folds,
                    "rank": 0,
                }
            )

        # Sort: min → ascending, max → descending
        reverse = direction == "max"
        entries.sort(key=lambda e: e["primary_value"], reverse=reverse)

        # Add rank
        for i, entry in enumerate(entries):
            entry["rank"] = i + 1

        tables[track] = entries

    return tables


def run_statistical_tests(all_results: BenchmarkResults) -> dict[str, TrackTestResult]:
    """Run Wilcoxon and Friedman tests where fold data is available.

    Returns:
        Dict with test results per track.
    """
    from scipy import stats

    test_results: dict[str, TrackTestResult] = {}

    for track in ALL_TRACKS:
        metric_name, _direction = TRACK_PRIMARY_METRIC[track]

        # Collect fold-level values for each model
        model_folds: dict[str, dict[int, float]] = {}
        for model in ALL_MODELS:
            if track in all_results.get(model, {}):
                folds = get_fold_value_map(all_results[model][track], metric_name)
                if len(folds) >= 2:
                    model_folds[model] = folds

        if len(model_folds) < 2:
            test_results[track] = {
                "status": "insufficient_folds",
                "n_models": len(model_folds),
            }
            continue

        fold_populations = {
            model: sorted(folds) for model, folds in model_folds.items()
        }
        if len({tuple(indices) for indices in fold_populations.values()}) != 1:
            test_results[track] = {
                "status": "unaligned_fold_populations",
                "reason": "unaligned_fold_populations",
                "n_models": len(model_folds),
                "fold_populations": fold_populations,
                "wilcoxon_pairwise": [],
                "friedman": {
                    "status": "unavailable",
                    "reason": "unaligned_fold_populations",
                    "statistic": None,
                    "p_value": None,
                },
            }
            continue

        track_tests: TrackTestResult = {"n_models": len(model_folds)}
        common_fold_indices = next(iter(fold_populations.values()))

        # ── Pairwise Wilcoxon signed-rank tests ──
        model_names = sorted(model_folds.keys())
        pairwise: list[PairwiseResult] = []
        for i, m1 in enumerate(model_names):
            for m2 in model_names[i + 1 :]:
                v1 = model_folds[m1]
                v2 = model_folds[m2]
                fold_indices = common_fold_indices
                n = len(fold_indices)
                if n < 2:
                    continue
                aligned_v1 = [v1[fold_idx] for fold_idx in fold_indices]
                aligned_v2 = [v2[fold_idx] for fold_idx in fold_indices]
                if aligned_v1 == aligned_v2:
                    pairwise.append(
                        {
                            "model_a": m1,
                            "model_b": m2,
                            "fold_indices": fold_indices,
                            "statistic": 0.0,
                            "p_value": 1.0,
                            "significant": False,
                            "note": "identical values",
                        }
                    )
                    continue
                try:
                    wilcoxon_result = stats.wilcoxon(aligned_v1, aligned_v2)
                    if not isinstance(wilcoxon_result, _StatisticResult):
                        pairwise.append(
                            {
                                "model_a": m1,
                                "model_b": m2,
                                "fold_indices": fold_indices,
                                "status": "unavailable",
                                "reason": "invalid_wilcoxon_result_shape",
                                "statistic": None,
                                "p_value": None,
                                "significant": None,
                            }
                        )
                        continue
                    statistic, probability = _statistic_values(wilcoxon_result)
                    if statistic is None or probability is None:
                        pairwise.append(
                            {
                                "model_a": m1,
                                "model_b": m2,
                                "fold_indices": fold_indices,
                                "status": "unavailable",
                                "reason": "nonfinite_wilcoxon_result",
                                "statistic": None,
                                "p_value": None,
                                "significant": None,
                            }
                        )
                    else:
                        pairwise.append(
                            {
                                "model_a": m1,
                                "model_b": m2,
                                "fold_indices": fold_indices,
                                "statistic": statistic,
                                "p_value": probability,
                                "significant": probability < 0.05,
                            }
                        )
                except ValueError:
                    # All differences are zero
                    pairwise.append(
                        {
                            "model_a": m1,
                            "model_b": m2,
                            "fold_indices": fold_indices,
                            "statistic": 0.0,
                            "p_value": 1.0,
                            "significant": False,
                            "note": "identical values",
                        }
                    )

        # Apply Holm correction for multiple comparisons
        if pairwise:
            valid_pairs: list[tuple[PairwiseResult, float]] = []
            for result in pairwise:
                p_value = result.get("p_value")
                if isinstance(p_value, float):
                    valid_pairs.append((result, p_value))
            raw_pvals = [p_value for _, p_value in valid_pairs]
            try:
                from statsmodels.stats.multitest import multipletests

                correction_result = cast(
                    tuple[object, Sequence[object], object, object],
                    multipletests(raw_pvals, method="holm"),
                )
                corrected_pvals = correction_result[1]
                for index, (r, uncorrected) in enumerate(valid_pairs):
                    raw_corrected = corrected_pvals[index]
                    cp = (
                        finite_json_float(raw_corrected)
                        if isinstance(raw_corrected, numbers.Real)
                        else None
                    )
                    if cp is None:
                        r["status"] = "unavailable"
                        r["reason"] = "nonfinite_holm_result"
                        r["p_value"] = None
                        r["significant"] = None
                        continue
                    r["p_value_uncorrected"] = uncorrected
                    r["p_value"] = cp
                    r["significant"] = cp < 0.05
                    r["correction"] = "holm"
            except ImportError:
                for r, _ in valid_pairs:
                    r["correction"] = "none"

        track_tests["wilcoxon_pairwise"] = pairwise

        # ── Sample-size warnings ──
        n_models = len(model_folds)
        n_folds = len(common_fold_indices)

        # Warn if n_folds < n_models (Friedman chi-sq approximation unreliable)
        if n_folds < n_models:
            track_tests["friedman_warning"] = (
                f"n_folds={n_folds} < n_models={n_models}: "
                "chi-squared approximation may be unreliable (Iman & Davenport 1980)"
            )

        # Warn if Wilcoxon cannot reach significance
        min_wilcoxon_p = 2.0 / (2**n_folds) if n_folds > 0 else 1.0
        if min_wilcoxon_p > 0.05:
            track_tests["wilcoxon_warning"] = (
                f"With n={n_folds} paired observations, minimum achievable "
                f"Wilcoxon p-value is {min_wilcoxon_p:.4f} > 0.05"
            )

        # ── Friedman test (multi-model) ──
        if len(model_folds) >= 3:
            min_folds = len(common_fold_indices)
            if min_folds >= 2:
                matrix_model_names = list(model_folds)
                aligned = [
                    [model_folds[model][fold_idx] for fold_idx in common_fold_indices]
                    for model in matrix_model_names
                ]
                if all(values == aligned[0] for values in aligned[1:]):
                    track_tests["friedman"] = {
                        "status": "unavailable",
                        "reason": "degenerate_friedman_input",
                        "statistic": None,
                        "p_value": None,
                        "significant": None,
                        "models": matrix_model_names,
                        "fold_indices": common_fold_indices,
                        "kendalls_w": None,
                    }
                    test_results[track] = track_tests
                    continue
                try:
                    friedman_result = stats.friedmanchisquare(*aligned)
                    statistic, probability = _statistic_values(friedman_result)
                    if statistic is None or probability is None:
                        track_tests["friedman"] = {
                            "status": "unavailable",
                            "reason": "nonfinite_friedman_result",
                            "statistic": None,
                            "p_value": None,
                            "significant": None,
                            "models": matrix_model_names,
                            "fold_indices": common_fold_indices,
                            "kendalls_w": None,
                        }
                    else:
                        kendalls_w = statistic / (min_folds * (n_models - 1))
                        track_tests["friedman"] = {
                            "statistic": statistic,
                            "p_value": probability,
                            "significant": probability < 0.05,
                            "models": matrix_model_names,
                            "fold_indices": common_fold_indices,
                            "kendalls_w": kendalls_w,
                        }
                except ValueError:
                    track_tests["friedman"] = {"status": "insufficient_data"}

        test_results[track] = track_tests

    return test_results


def format_comparison_table(track: str, entries: list[ComparisonEntry]) -> str:
    """Format a comparison table as a readable string."""
    metric_name, direction = TRACK_PRIMARY_METRIC[track]
    display = TRACK_DISPLAY_NAME[track]
    arrow = "↑" if direction == "max" else "↓"

    lines = [
        f"\n{'=' * 70}",
        f"  {display} — Primary metric: {metric_name} ({arrow} better)",
        f"{'=' * 70}",
        f"  {'Rank':>4s}  {'Model':<12s}  {metric_name:<15s}  {'Folds':>5s}  Other metrics",
        f"  {'-' * 4}  {'-' * 12}  {'-' * 15}  {'-' * 5}  {'-' * 30}",
    ]

    for entry in entries:
        model = entry["model"]
        val = entry["primary_value"]
        rank = entry["rank"]
        raw_n_folds = entry["n_folds"]
        n_folds = (
            str(raw_n_folds)
            if raw_n_folds is not None
            else "N/A (missing_or_invalid_n_folds)"
        )

        # Select a few other metrics to show
        other = entry.get("all_metrics", {})
        other_str = ", ".join(
            f"{k}={v:.4f}" for k, v in sorted(other.items()) if k != metric_name
        )[:50]

        lines.append(
            f"  {rank:>4d}  {model:<12s}  {val:<15.4f}  {n_folds:>5}  {other_str}"
        )

    lines.append(f"{'=' * 70}")
    return "\n".join(lines)


def format_test_results(track: str, test_result: TrackTestResult) -> str:
    """Format statistical test results."""
    display = TRACK_DISPLAY_NAME[track]
    lines = [f"\n  Statistical Tests — {display}"]

    if test_result.get("status") == "insufficient_folds":
        lines.append("  ⚠ Insufficient fold data for statistical testing")
        return "\n".join(lines)

    # Wilcoxon pairwise
    pairwise = test_result.get("wilcoxon_pairwise", [])
    if pairwise:
        lines.append("  Wilcoxon signed-rank (pairwise):")
        for pw in pairwise:
            probability = pw.get("p_value")
            model_a = pw.get("model_a")
            model_b = pw.get("model_b")
            if probability is None or model_a is None or model_b is None:
                reason = pw.get("reason", "unavailable")
                lines.append(f"    N/A ({reason})")
                continue
            sig = "✓" if pw.get("significant") else "✗"
            lines.append(
                f"    {model_a:>10s} vs {model_b:<10s}  p={probability:.4f} {sig}"
            )

    # Friedman
    friedman = test_result.get("friedman")
    if friedman:
        statistic = friedman.get("statistic")
        probability = friedman.get("p_value")
        if statistic is None or probability is None:
            reason = friedman.get("reason", "unavailable")
            lines.append(f"  Friedman N/A ({reason})")
            return "\n".join(lines)
        sig = "✓" if friedman.get("significant") else "✗"
        lines.append(f"  Friedman χ²={statistic:.4f}, p={probability:.4f} {sig}")

    return "\n".join(lines)


def generate_latex_table(track: str, entries: Sequence[ComparisonEntry]) -> str:
    """Generate a LaTeX table for COPPE thesis format."""
    metric_name, direction = TRACK_PRIMARY_METRIC[track]
    display = TRACK_DISPLAY_NAME[track]
    arrow = r"$\uparrow$" if direction == "max" else r"$\downarrow$"

    # Collect all unique metrics across entries
    all_metric_keys: set[str] = set()
    for entry in entries:
        all_metric_keys.update(entry["all_metrics"])

    # Select top metrics to include
    if track == "3w":
        show_metrics = ["f1_macro", "accuracy", "auc_pr"]
    elif track == "ganymede":
        show_metrics = ["mae", "rmse", "r2", "mase"]
    elif track == "cdf":
        show_metrics = ["error_mean", "error_p50", "error_p95"]
    else:
        show_metrics = list(all_metric_keys)[:4]

    col_spec = "l" + "r" * len(show_metrics)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        f"  \\caption{{{display} — Model Comparison}}",
        f"  \\label{{tab:{track}_comparison}}",
        f"  \\begin{{tabular}}{{{col_spec}}}",
        r"    \toprule",
    ]

    # Header
    header = "    Model"
    for m in show_metrics:
        header += f" & {m.replace('_', ' ').title()}"
        if m == metric_name:
            header += f" {arrow}"
    header += r" \\"
    lines.append(header)
    lines.append(r"    \midrule")

    # Best values per metric (for bolding)
    best_vals: dict[str, float] = {}
    for m in show_metrics:
        vals = []
        for raw_entry in entries:
            entry = raw_entry
            metric = read_direct_metric(entry.get("all_metrics"), m)
            if metric.value is not None:
                vals.append(metric.value)
        if vals:
            _, dir_m = TRACK_PRIMARY_METRIC.get(track, (None, "min"))
            # Use same direction logic for primary; default min for others
            if m == metric_name:
                best_vals[m] = max(vals) if direction == "max" else min(vals)
            else:
                best_vals[m] = min(vals)  # lower is better for error metrics

    # Data rows
    for raw_entry in entries:
        entry = raw_entry
        model = entry["model"].replace("_", r"\_")
        row = f"    {model}"
        for m in show_metrics:
            metric = read_direct_metric(entry.get("all_metrics"), m)
            if metric.value is not None:
                v = metric.value
                val_str = f"{v:.4f}"
                if m in best_vals and abs(v - best_vals[m]) < 1e-6:
                    val_str = r"\textbf{" + val_str + "}"
                row += f" & {val_str}"
            else:
                row += " & —"
        row += r" \\"
        lines.append(row)

    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
        ]
    )

    return "\n".join(lines)


HORIZONS = [7, 14, 30, 90]
MultiHorizonResults: TypeAlias = dict[str, dict[int, JsonObject]]
PerWellResults: TypeAlias = dict[str, dict[str, JsonObject]]


def load_multihorizon_results(
    results_dir: Path,
) -> MultiHorizonResults:
    """Load multi-horizon result files for all models.

    Returns:
        ``{model: {horizon: result_dict}}`` — only populated for models
        that have ``ganymede_h{h}_multi_well.json`` files.
    """
    results_dir = resolve_results_dir(results_dir)
    cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
    mh: MultiHorizonResults = {}
    for model in ALL_MODELS:
        model_horizons: dict[int, JsonObject] = {}
        for h in HORIZONS:
            path = results_dir / model / f"ganymede_h{h}_multi_well.json"
            if path.exists():
                try:
                    data, identity = load_forecasting_artifact_for_consumer(cfg, path)
                except (FeatureSchemaContractError, ValueError, OSError) as exc:
                    logger.warning(
                        "Skipping invalid forecasting result %s: %s", path, exc
                    )
                    continue
                if data["status"] != "ok":
                    continue
                model_horizons[identity.horizon] = data
            else:
                logger.warning("Missing multi-horizon file: %s", path)
        if model_horizons:
            mh[model] = model_horizons
    return mh


def load_baseline_mae(results_dir: Path) -> float | None:
    """Load seasonal naive baseline MAE for table footer."""
    results_dir = resolve_results_dir(results_dir)
    path = results_dir / "baselines" / "ganymede_seasonal_naive_baseline.json"
    if not path.exists():
        logger.warning("Missing baseline file: %s", path)
        return None
    with open(path) as f:
        data = parse_json_value(f.read())
    if not is_json_object(data):
        return None
    return get_metric_value(data, "mae")


def generate_multihorizon_table(
    mh_results: MultiHorizonResults,
    baseline_mae: float | None,
) -> str:
    """Generate a COPPE LaTeX table comparing MAE across forecast horizons.

    Rows = models, columns = 7d / 14d / 30d / 90d.
    """
    # Extract MAE per (model, horizon)
    cells: dict[str, dict[int, float | None]] = {}
    for model in ALL_MODELS:
        if model not in mh_results:
            continue
        row: dict[int, float | None] = {}
        for h in HORIZONS:
            r = mh_results[model].get(h)
            row[h] = get_metric_value(r, "mae") if r else None
        cells[model] = row

    # Best (min) MAE per horizon column — only over real models, not baseline
    best: dict[int, float] = {}
    for h in HORIZONS:
        vals = [
            value
            for model_cells in cells.values()
            if (value := model_cells.get(h)) is not None
        ]
        if vals:
            best[h] = min(vals)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Ganymede Forecasting --- MAE by Forecast Horizon}",
        r"  \label{tab:ganymede_multihorizon}",
        r"  \begin{tabular}{lrrrr}",
        r"    \toprule",
        r"    Model & 7d & 14d & 30d & 90d \\",
        r"    \midrule",
    ]

    for model in ALL_MODELS:
        if model not in cells:
            continue
        row_str = f"    {model}"
        for h in HORIZONS:
            v = cells[model].get(h)
            if v is not None:
                val_str = f"{v:.4f}"
                if h in best and abs(v - best[h]) < 1e-6:
                    val_str = r"\textbf{" + val_str + "}"
                row_str += f" & {val_str}"
            else:
                row_str += r" & ---"
        row_str += r" \\"
        lines.append(row_str)

    # Baseline row
    if baseline_mae is not None:
        lines.append(r"    \midrule")
        bl_val = f"{baseline_mae:.4f}"
        lines.append(
            f"    Seasonal Naive & {bl_val} & {bl_val} & {bl_val} & {bl_val}" + r" \\"
        )

    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def load_perwell_results(
    results_dir: Path,
) -> tuple[PerWellResults, dict[str, JsonObject]]:
    """Load per-well and multi-well results for horizon 30.

    Returns:
        ``(perwell_results, multiwell_results)`` where
        ``perwell_results = {model: {well_name: result_dict}}`` and
        ``multiwell_results = {model: result_dict}``.
    """
    results_dir = resolve_results_dir(results_dir)
    cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
    perwell: PerWellResults = {}
    multiwell: dict[str, JsonObject] = {}

    for model in ALL_MODELS:
        model_dir = results_dir / model

        mw_path = model_dir / "ganymede_h30_multi_well.json"
        if mw_path.exists():
            try:
                data, _identity = load_forecasting_artifact_for_consumer(cfg, mw_path)
            except (FeatureSchemaContractError, ValueError, OSError) as exc:
                logger.warning(
                    "Skipping invalid forecasting result %s: %s", mw_path, exc
                )
            else:
                if data["status"] == "ok":
                    multiwell[model] = data

        # Per-well: discover via glob
        pw_files = sorted(model_dir.glob("ganymede_h30_per_well_*.json"))
        if not pw_files:
            logger.warning("No per-well files for model %s", model)
            continue
        wells: dict[str, JsonObject] = {}
        for pw_path in pw_files:
            try:
                data, identity = load_forecasting_artifact_for_consumer(cfg, pw_path)
            except (FeatureSchemaContractError, ValueError, OSError) as exc:
                logger.warning(
                    "Skipping invalid forecasting result %s: %s", pw_path, exc
                )
                continue
            if data["status"] != "ok":
                continue
            wells[identity.well] = data
        perwell[model] = wells

    return perwell, multiwell


def generate_perwell_table(
    perwell_results: PerWellResults,
    multiwell_results: Mapping[str, JsonObject],
) -> str:
    """Generate a COPPE LaTeX table comparing per-well vs multi-well MAE.

    Rows = wells (sorted), columns depend on how many models have per-well data.
    """
    models_with_pw = sorted(perwell_results.keys())
    if not models_with_pw:
        return "% No per-well results available.\n"

    # Collect all well names across models
    all_wells: set[str] = set()
    for model in models_with_pw:
        all_wells.update(perwell_results[model].keys())
    wells_sorted = sorted(all_wells)

    # Simplified layout when only one model has per-well data
    single_model = len(models_with_pw) == 1

    if single_model:
        model = models_with_pw[0]
        mw_result = multiwell_results.get(model)
        mw_mae = get_metric_value(mw_result, "mae") if mw_result else None

        lines = [
            r"\begin{table}[htbp]",
            r"  \centering",
            f"  \\caption{{Per-Well vs Multi-Well MAE --- {model.upper()} (h=30d)}}",
            r"  \label{tab:ganymede_perwell}",
            r"  \begin{tabular}{lrr}",
            r"    \toprule",
            r"    Well & Multi-well MAE & Per-well MAE \\",
            r"    \midrule",
        ]

        for well in wells_sorted:
            pw_result = perwell_results[model].get(well)
            pw_mae = get_metric_value(pw_result, "mae") if pw_result else None

            mw_str = f"{mw_mae:.4f}" if mw_mae is not None else "---"
            pw_str = f"{pw_mae:.4f}" if pw_mae is not None else "---"

            # Bold the better value
            if mw_mae is not None and pw_mae is not None:
                if pw_mae < mw_mae:
                    pw_str = r"\textbf{" + pw_str + "}"
                elif mw_mae < pw_mae:
                    mw_str = r"\textbf{" + mw_str + "}"
                # equal → no bold

            safe_well = well.replace("_", r"\_")
            lines.append(f"    {safe_well} & {mw_str} & {pw_str}" + r" \\")

    else:
        # Multi-model layout
        col_spec = "l" + "rr" * len(models_with_pw)
        header_top = "    Well"
        header_sub = "    "
        for m in models_with_pw:
            header_top += f" & \\multicolumn{{2}}{{c}}{{{m.upper()}}}"
            header_sub += " & MW & PW"
        header_top += r" \\"
        header_sub += r" \\"

        lines = [
            r"\begin{table}[htbp]",
            r"  \centering",
            r"  \caption{Per-Well vs Multi-Well MAE Comparison (h=30d)}",
            r"  \label{tab:ganymede_perwell}",
            f"  \\begin{{tabular}}{{{col_spec}}}",
            r"    \toprule",
            header_top,
            header_sub,
            r"    \midrule",
        ]

        for well in wells_sorted:
            safe_well = well.replace("_", r"\_")
            row = f"    {safe_well}"
            for m in models_with_pw:
                mw_result = multiwell_results.get(m)
                mw_mae = get_metric_value(mw_result, "mae") if mw_result else None
                pw_result = perwell_results[m].get(well)
                pw_mae = get_metric_value(pw_result, "mae") if pw_result else None

                mw_str = f"{mw_mae:.4f}" if mw_mae is not None else "---"
                pw_str = f"{pw_mae:.4f}" if pw_mae is not None else "---"

                if mw_mae is not None and pw_mae is not None:
                    if pw_mae < mw_mae:
                        pw_str = r"\textbf{" + pw_str + "}"
                    elif mw_mae < pw_mae:
                        mw_str = r"\textbf{" + mw_str + "}"

                row += f" & {mw_str} & {pw_str}"
            row += r" \\"
            lines.append(row)

    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Run the full comparison pipeline."""
    parser = argparse.ArgumentParser(description="Compare model results")
    parser.add_argument("--results-dir", default="results", help="Results directory")
    parser.add_argument("--output-dir", default="reports", help="Output directory")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
    )

    # Load all results
    all_results = load_all_results(args.results_dir)
    logger.info("Loaded results for %d models", len(all_results))

    # Build comparison tables
    tables = build_comparison_table(all_results)

    # Print comparison tables
    for track, entries in tables.items():
        print(format_comparison_table(track, entries))

    # Run statistical tests
    test_results = run_statistical_tests(all_results)
    print("\n" + "=" * 70)
    print("  STATISTICAL SIGNIFICANCE TESTS")
    print("=" * 70)
    for track, result in test_results.items():
        print(format_test_results(track, result))

    # Generate LaTeX tables
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for track, entries in tables.items():
        latex = generate_latex_table(track, entries)
        latex_path = output_dir / f"{track}_comparison.tex"
        latex_path.write_text(latex)
        logger.info("LaTeX table saved: %s", latex_path)

    # ── Multi-horizon comparison ──
    results_path = Path(args.results_dir)
    mh_results = load_multihorizon_results(results_path)
    baseline_mae = load_baseline_mae(results_path)
    mh_latex = generate_multihorizon_table(mh_results, baseline_mae)
    mh_path = output_dir / "ganymede_multihorizon_comparison.tex"
    mh_path.write_text(mh_latex)
    logger.info("Multi-horizon table saved: %s", mh_path)

    # ── Per-well comparison ──
    pw_results, mw_results = load_perwell_results(results_path)
    pw_latex = generate_perwell_table(pw_results, mw_results)
    pw_path = output_dir / "ganymede_perwell_comparison.tex"
    pw_path.write_text(pw_latex)
    logger.info("Per-well table saved: %s", pw_path)

    # Save summary markdown
    summary_lines = ["# Model Comparison Summary\n"]
    for track, entries in tables.items():
        summary_lines.append(format_comparison_table(track, entries))
    summary_lines.append("\n## Statistical Tests\n")
    for track, result in test_results.items():
        summary_lines.append(format_test_results(track, result))

    # Multi-horizon summary section
    summary_lines.append("\n## Multi-Horizon Degradation (Ganymede)\n")
    if mh_results:
        summary_lines.append("| Model | 7d MAE | 14d MAE | 30d MAE | 90d MAE |")
        summary_lines.append("|-------|--------|---------|---------|---------|")
        for model in ALL_MODELS:
            if model not in mh_results:
                continue
            row = f"| {model}"
            for h in HORIZONS:
                r = mh_results[model].get(h)
                v = get_metric_value(r, "mae") if r else None
                row += f" | {v:.4f}" if v is not None else " | —"
            row += " |"
            summary_lines.append(row)
        if baseline_mae is not None:
            summary_lines.append(
                f"| Seasonal Naive | {baseline_mae:.4f} | {baseline_mae:.4f}"
                f" | {baseline_mae:.4f} | {baseline_mae:.4f} |"
            )
    else:
        summary_lines.append("No multi-horizon results available.\n")

    # Per-well summary section
    summary_lines.append("\n## Per-Well vs Multi-Well (h=30d)\n")
    if pw_results:
        for model in sorted(pw_results.keys()):
            mw_result = mw_results.get(model)
            mw_mae = get_metric_value(mw_result, "mae") if mw_result else None
            summary_lines.append(f"### {model.upper()}")
            summary_lines.append("| Well | Multi-well MAE | Per-well MAE |")
            summary_lines.append("|------|---------------|-------------|")
            for well in sorted(pw_results[model].keys()):
                pw_r = pw_results[model][well]
                pw_mae = get_metric_value(pw_r, "mae")
                mw_str = f"{mw_mae:.4f}" if mw_mae is not None else "—"
                pw_str = f"{pw_mae:.4f}" if pw_mae is not None else "—"
                summary_lines.append(f"| {well} | {mw_str} | {pw_str} |")
    else:
        summary_lines.append("No per-well results available.\n")

    summary_path = output_dir / "comparison_summary.md"
    summary_path.write_text("\n".join(summary_lines))
    logger.info("Summary saved: %s", summary_path)

    # Save test results JSON
    json_path = output_dir / "statistical_tests.json"
    json_path.write_text(json.dumps(test_results, indent=2, allow_nan=False))
    logger.info("Test results saved: %s", json_path)


if __name__ == "__main__":
    main()
