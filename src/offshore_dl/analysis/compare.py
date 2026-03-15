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
from pathlib import Path
from typing import Any

import numpy as np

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

ALL_MODELS = ["lstm", "deeponet", "patchtst", "chronos"]
ALL_TRACKS = ["3w", "ganymede", "cdf"]


def load_all_results(results_dir: str | Path = "results") -> dict[str, dict[str, dict]]:
    """Load all model results from disk.

    Returns:
        Nested dict: ``results[model][track] = result_dict``.
    """
    results_dir = Path(results_dir)
    all_results: dict[str, dict[str, dict]] = {}

    for model in ALL_MODELS:
        all_results[model] = {}
        for track in ALL_TRACKS:
            path = results_dir / model / f"{track}.json"
            if path.exists():
                with open(path) as f:
                    all_results[model][track] = json.load(f)

    # Load naive baselines
    all_results["naive"] = {}
    baseline_map = {
        "3w": "3w_majority_baseline.json",
        "ganymede": "ganymede_seasonal_naive_baseline.json",
        "cdf": "cdf_mean_reconstruction_baseline.json",
    }
    for track, filename in baseline_map.items():
        path = results_dir / "baselines" / filename
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            # Normalize baseline format to match model results
            all_results["naive"][track] = {"aggregate": data, "n_folds": 0}

    return all_results


def get_metric_value(result: dict, metric: str) -> float | None:
    """Extract a metric value from a result dict."""
    agg = result.get("aggregate", {})

    # Try aggregate format first (mean suffix)
    key = f"{metric}_mean"
    if key in agg:
        return agg[key]

    # Try direct key (baselines)
    if metric in agg:
        return agg[metric]

    # Try fold_results
    fold_results = result.get("fold_results", [])
    if fold_results:
        values = []
        for fr in fold_results:
            v = fr.get("metrics", {}).get(metric)
            if v is not None:
                values.append(v)
        if values:
            return float(np.mean(values))

    return None


def get_fold_values(result: dict, metric: str) -> list[float]:
    """Extract per-fold metric values for statistical testing."""
    fold_results = result.get("fold_results", [])
    values = []
    for fr in fold_results:
        v = fr.get("metrics", {}).get(metric)
        if v is not None:
            values.append(float(v))
    return values


def build_comparison_table(all_results: dict) -> dict[str, list[dict]]:
    """Build ranked comparison tables per track.

    Returns:
        Dict mapping track name to list of model entries, sorted by primary metric.
    """
    tables: dict[str, list[dict]] = {}

    for track in ALL_TRACKS:
        metric_name, direction = TRACK_PRIMARY_METRIC[track]
        entries = []

        for model in ALL_MODELS + ["naive"]:
            if track not in all_results.get(model, {}):
                continue

            result = all_results[model][track]
            value = get_metric_value(result, metric_name)

            if value is None:
                continue

            # Collect all metrics for display
            all_metrics = {}
            agg = result.get("aggregate", {})
            for k, v in agg.items():
                if k.endswith("_mean") and isinstance(v, (int, float)):
                    clean_key = k.replace("_mean", "")
                    all_metrics[clean_key] = v
                elif isinstance(v, (int, float)) and not k.endswith("_std"):
                    all_metrics[k] = v

            entries.append({
                "model": model,
                "primary_value": value,
                "all_metrics": all_metrics,
                "n_folds": result.get("n_folds", 0),
            })

        # Sort: min → ascending, max → descending
        reverse = direction == "max"
        entries.sort(key=lambda e: e["primary_value"], reverse=reverse)

        # Add rank
        for i, entry in enumerate(entries):
            entry["rank"] = i + 1

        tables[track] = entries

    return tables


def run_statistical_tests(all_results: dict) -> dict[str, dict]:
    """Run Wilcoxon and Friedman tests where fold data is available.

    Returns:
        Dict with test results per track.
    """
    from scipy import stats

    test_results: dict[str, dict] = {}

    for track in ALL_TRACKS:
        metric_name, direction = TRACK_PRIMARY_METRIC[track]

        # Collect fold-level values for each model
        model_folds: dict[str, list[float]] = {}
        for model in ALL_MODELS:
            if track in all_results.get(model, {}):
                folds = get_fold_values(all_results[model][track], metric_name)
                if len(folds) >= 2:
                    model_folds[model] = folds

        if len(model_folds) < 2:
            test_results[track] = {"status": "insufficient_folds", "n_models": len(model_folds)}
            continue

        track_tests: dict[str, Any] = {"n_models": len(model_folds)}

        # ── Pairwise Wilcoxon signed-rank tests ──
        model_names = sorted(model_folds.keys())
        pairwise: list[dict] = []
        for i, m1 in enumerate(model_names):
            for m2 in model_names[i + 1:]:
                v1 = model_folds[m1]
                v2 = model_folds[m2]
                n = min(len(v1), len(v2))
                if n < 2:
                    continue
                try:
                    stat, p_value = stats.wilcoxon(v1[:n], v2[:n])
                    pairwise.append({
                        "model_a": m1, "model_b": m2,
                        "statistic": float(stat), "p_value": float(p_value),
                        "significant": p_value < 0.05,
                    })
                except ValueError:
                    # All differences are zero
                    pairwise.append({
                        "model_a": m1, "model_b": m2,
                        "statistic": 0.0, "p_value": 1.0,
                        "significant": False, "note": "identical values",
                    })

        track_tests["wilcoxon_pairwise"] = pairwise

        # ── Friedman test (multi-model) ──
        if len(model_folds) >= 3:
            # Align fold counts
            min_folds = min(len(v) for v in model_folds.values())
            if min_folds >= 2:
                aligned = [v[:min_folds] for v in model_folds.values()]
                try:
                    stat, p_value = stats.friedmanchisquare(*aligned)
                    track_tests["friedman"] = {
                        "statistic": float(stat), "p_value": float(p_value),
                        "significant": p_value < 0.05,
                        "models": model_names,
                    }
                except ValueError:
                    track_tests["friedman"] = {"status": "insufficient_data"}

        test_results[track] = track_tests

    return test_results


def format_comparison_table(track: str, entries: list[dict]) -> str:
    """Format a comparison table as a readable string."""
    metric_name, direction = TRACK_PRIMARY_METRIC[track]
    display = TRACK_DISPLAY_NAME[track]
    arrow = "↑" if direction == "max" else "↓"

    lines = [
        f"\n{'='*70}",
        f"  {display} — Primary metric: {metric_name} ({arrow} better)",
        f"{'='*70}",
        f"  {'Rank':>4s}  {'Model':<12s}  {metric_name:<15s}  {'Folds':>5s}  Other metrics",
        f"  {'-'*4}  {'-'*12}  {'-'*15}  {'-'*5}  {'-'*30}",
    ]

    for entry in entries:
        model = entry["model"]
        val = entry["primary_value"]
        rank = entry["rank"]
        n_folds = entry.get("n_folds", "—")

        # Select a few other metrics to show
        other = entry.get("all_metrics", {})
        other_str = ", ".join(
            f"{k}={v:.4f}" for k, v in sorted(other.items())
            if k != metric_name and isinstance(v, (int, float))
        )[:50]

        lines.append(f"  {rank:>4d}  {model:<12s}  {val:<15.4f}  {n_folds:>5}  {other_str}")

    lines.append(f"{'='*70}")
    return "\n".join(lines)


def format_test_results(track: str, test_result: dict) -> str:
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
            sig = "✓" if pw["significant"] else "✗"
            lines.append(f"    {pw['model_a']:>10s} vs {pw['model_b']:<10s}  p={pw['p_value']:.4f} {sig}")

    # Friedman
    friedman = test_result.get("friedman")
    if friedman and "statistic" in friedman:
        sig = "✓" if friedman["significant"] else "✗"
        lines.append(f"  Friedman χ²={friedman['statistic']:.4f}, p={friedman['p_value']:.4f} {sig}")

    return "\n".join(lines)


def generate_latex_table(track: str, entries: list[dict]) -> str:
    """Generate a LaTeX table for COPPE thesis format."""
    metric_name, direction = TRACK_PRIMARY_METRIC[track]
    display = TRACK_DISPLAY_NAME[track]
    arrow = r"$\uparrow$" if direction == "max" else r"$\downarrow$"

    # Collect all unique metrics across entries
    all_metric_keys = set()
    for e in entries:
        all_metric_keys.update(e.get("all_metrics", {}).keys())

    # Select top metrics to include
    if track == "3w":
        show_metrics = ["f1_macro", "accuracy", "auc_pr"]
    elif track == "ganymede":
        show_metrics = ["mae", "rmse", "r2", "mase"]
    elif track == "cdf":
        show_metrics = ["error_mean", "error_p50", "error_p95"]
    else:
        show_metrics = list(all_metric_keys)[:4]

    n_cols = len(show_metrics) + 1  # model + metrics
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
        for e in entries:
            v = e.get("all_metrics", {}).get(m)
            if v is not None:
                vals.append(v)
        if vals:
            _, dir_m = TRACK_PRIMARY_METRIC.get(track, (None, "min"))
            # Use same direction logic for primary; default min for others
            if m == metric_name:
                best_vals[m] = max(vals) if direction == "max" else min(vals)
            else:
                best_vals[m] = min(vals)  # lower is better for error metrics

    # Data rows
    for entry in entries:
        model = entry["model"].replace("_", r"\_")
        row = f"    {model}"
        for m in show_metrics:
            v = entry.get("all_metrics", {}).get(m)
            if v is not None:
                val_str = f"{v:.4f}"
                if m in best_vals and abs(v - best_vals[m]) < 1e-6:
                    val_str = r"\textbf{" + val_str + "}"
                row += f" & {val_str}"
            else:
                row += " & —"
        row += r" \\"
        lines.append(row)

    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def main() -> None:
    """Run the full comparison pipeline."""
    parser = argparse.ArgumentParser(description="Compare model results")
    parser.add_argument("--results-dir", default="results", help="Results directory")
    parser.add_argument("--output-dir", default="reports", help="Output directory")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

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

    # Save summary markdown
    summary_lines = ["# Model Comparison Summary\n"]
    for track, entries in tables.items():
        summary_lines.append(format_comparison_table(track, entries))
    summary_lines.append("\n## Statistical Tests\n")
    for track, result in test_results.items():
        summary_lines.append(format_test_results(track, result))

    summary_path = output_dir / "comparison_summary.md"
    summary_path.write_text("\n".join(summary_lines))
    logger.info("Summary saved: %s", summary_path)

    # Save test results JSON
    json_path = output_dir / "statistical_tests.json"
    json_path.write_text(json.dumps(test_results, indent=2, default=str))
    logger.info("Test results saved: %s", json_path)


if __name__ == "__main__":
    main()
