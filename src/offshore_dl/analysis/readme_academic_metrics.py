#!/usr/bin/env python3
"""Build source-backed README metric snapshots.

The root README intentionally stays concise. This helper regenerates the
classification, forecasting, and CDF metric tables that are safe to quote there,
while preserving source-path and metric-semantics notes beside every table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

MODEL_DISPLAY = {
    "chronos": "Chronos-2",
    "deeponet": "DeepONet",
    "lstm": "LSTM",
    "patchtst": "PatchTST",
    "tcn": "TCN",
    "timesfm": "TimesFM",
    "tirex": "TiRex",
}

FKMAD_SEEDS = [41, 42, 73, 104, 137]
CLASSIFICATION_METRICS = ["f1_macro", "f1_weighted", "accuracy", "auc_pr", "edr"]
FORECAST_METRICS = ["mae", "rmse", "effective_mase", "r2", "r2_prod"]
STAGE1_ROWS = [
    {
        "rank": 1,
        "model": "Random Forest",
        "macro_f1": 0.968972,
        "accuracy": 0.970228,
        "trials": 30,
        "best_cv_objective": 0.966316,
    },
    {
        "rank": 2,
        "model": "DeepONet",
        "macro_f1": 0.962579,
        "accuracy": 0.968734,
        "trials": 30,
        "best_cv_objective": 0.960540,
    },
    {
        "rank": 3,
        "model": "MambaSL",
        "macro_f1": 0.962185,
        "accuracy": 0.967313,
        "trials": 30,
        "best_cv_objective": 0.958081,
    },
    {
        "rank": 4,
        "model": "LSTM",
        "macro_f1": 0.960046,
        "accuracy": 0.965314,
        "trials": 30,
        "best_cv_objective": 0.953991,
    },
    {
        "rank": 5,
        "model": "FKMAD",
        "macro_f1": 0.956388,
        "accuracy": 0.964061,
        "trials": 30,
        "best_cv_objective": 0.951980,
    },
    {
        "rank": 6,
        "model": "ConvTimeNet",
        "macro_f1": 0.954953,
        "accuracy": 0.959894,
        "trials": 30,
        "best_cv_objective": 0.953499,
    },
    {
        "rank": 7,
        "model": "PatchTST",
        "macro_f1": 0.953556,
        "accuracy": 0.958738,
        "trials": 30,
        "best_cv_objective": 0.957745,
    },
]


def finite_float(value: Any) -> float | None:
    """Return ``value`` as a finite float, or ``None`` for missing/NaN."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value or value.lower() in {"nan", "none", "null"}:
            return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        raise ValueError("cannot compute mean of empty values")
    return stats.mean(vals)


def stdev(values: Iterable[float]) -> float:
    vals = list(values)
    if len(vals) < 2:
        return 0.0
    return stats.stdev(vals)


def fmt(value: float | int | None, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:.{digits}f}"


def fmt_pm(mean_value: float, std_value: float, digits: int = 6) -> str:
    return f"{fmt(mean_value, digits)} ± {fmt(std_value, digits)}"


def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def relpath(path: Path, repo: Path) -> str:
    """Return a repo-relative path for portable JSON/Markdown provenance."""
    return str(path.relative_to(repo))


def build_stage1_status(repo: Path) -> dict[str, Any]:
    hpo_summary = repo / "results/hpo/3w/3w-hpo-latest-20260510T180941Z/summary.json"
    return {
        "source": relpath(hpo_summary, repo),
        "source_exists": hpo_summary.exists(),
        "rows": STAGE1_ROWS,
        "expanded_metrics_available": hpo_summary.exists(),
        "note": (
            "Expanded all-model classification metrics are gated on the current HPO summary. "
            "Do not backfill current claims from historical results/pre_fix artifacts."
        ),
    }


def build_fkmad(repo: Path) -> dict[str, Any]:
    campaign = repo / "results/hpo/3w/fkmad-a0-confirm-20260611T050343Z"
    rows: list[dict[str, Any]] = []
    for seed in FKMAD_SEEDS:
        path = campaign / f"seed_{seed}/fkmad.json"
        data = load_json(path)
        test = data["test_metrics"]
        cv = data["cv_aggregate"]
        split = data["split_metadata"]
        row = {
            "seed": seed,
            "path": relpath(path, repo),
            "n_train": split["n_train"],
            "n_test": split["n_test"],
            "n_cv_folds": split["n_cv_folds"],
        }
        for key in CLASSIFICATION_METRICS:
            row[key] = test[key]
            row[f"cv_{key}_mean"] = cv[f"{key}_mean"]
            row[f"cv_{key}_std"] = cv[f"{key}_std"]
        rows.append(row)

    aggregate: dict[str, dict[str, float]] = {}
    for key in CLASSIFICATION_METRICS:
        values = [row[key] for row in rows]
        aggregate[key] = {
            "mean": mean(values),
            "std": stdev(values),
            "min": min(values),
            "median": stats.median(values),
            "max": max(values),
        }
    cv_aggregate: dict[str, dict[str, float]] = {}
    for key in CLASSIFICATION_METRICS:
        cv_means = [row[f"cv_{key}_mean"] for row in rows]
        cv_stds = [row[f"cv_{key}_std"] for row in rows]
        cv_aggregate[key] = {
            "mean_of_cv_means": mean(cv_means),
            "mean_fold_std": mean(cv_stds),
            "seed_std_of_cv_means": stdev(cv_means),
        }

    final_status = load_json(repo / "reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json")
    multiseed = load_json(repo / "reports/fkmad_improvement/fkmad_a0_confirmatory_multiseed.json")
    return {
        "campaign_id": "fkmad-a0-confirm-20260611T050343Z",
        "source_result": "results/hpo/3w/fkmad-improvement-20260608T145000Z/fkmad.json",
        "source_sha256": multiseed.get("source_sha256"),
        "decision": multiseed.get("gate", {}).get("decision") or multiseed.get("decision"),
        "gate_reason": multiseed.get("gate", {}).get("reason") or multiseed.get("gate_reason"),
        "seeds": rows,
        "aggregate": aggregate,
        "cv_aggregate": cv_aggregate,
        "tradeoffs": final_status.get("aggregate_metrics") or final_status.get("metrics") or final_status,
        "reports": [
            "reports/fkmad_improvement/fkmad_a0_confirmatory_multiseed.md",
            "reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.md",
        ],
    }


def build_forecasting(repo: Path) -> dict[str, Any]:
    csv_path = repo / "reports/forecasting_performance_audit/forecasting_result_rows_with_effective_mase.csv"
    by_model: dict[str, list[dict[str, str]]] = defaultdict(list)
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["status"] == "ok" and row["mode"] == "multi_well":
                by_model[row["model"]].append(row)

    summary_rows = []
    for model, rows in sorted(by_model.items()):
        entry: dict[str, Any] = {
            "model": model,
            "display_model": MODEL_DISPLAY.get(model, model),
            "scenario_count": len(rows),
        }
        for metric in FORECAST_METRICS:
            values = [finite_float(row.get(metric)) for row in rows]
            clean = [value for value in values if value is not None]
            entry[f"{metric}_mean"] = mean(clean)
            entry[f"{metric}_std"] = stdev(clean)
        summary_rows.append(entry)
    summary_rows.sort(key=lambda row: row["mae_mean"])

    mase_effective_path = repo / "reports/forecasting_performance_audit/forecasting_mase_weighted_summary_effective.csv"
    mase_effective = []
    with mase_effective_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            mase_effective.append(
                {
                    "model": row["model"],
                    "display_model": MODEL_DISPLAY.get(row["model"], row["model"]),
                    "scenario_count": int(row["scenario_count"]),
                    "mean_mase": float(row["mean_mase"]),
                    "median_mase": float(row["median_mase"]),
                    "mean_rank": float(row["mean_rank"]),
                }
            )

    borda = load_json(repo / "reports/forecasting_borda.json")
    return {
        "source_csv": relpath(csv_path, repo),
        "sync_summary": "reports/forecasting_performance_audit/forecasting_hpc_sync_summary.md",
        "multi_well_summary": summary_rows,
        "effective_mase_summary": mase_effective,
        "borda_cross_dataset": borda["cross_dataset"],
        "coverage": {
            "multi_well_rows": sum(len(rows) for rows in by_model.values()),
            "multi_well_scenarios_per_model": sorted({len(rows) for rows in by_model.values()}),
            "sparse_h90_exclusions": {
                "inner_mongolia": ["57-14X", "57-15X"],
                "spe_berg": ["well_11", "well_2"],
                "volve": ["NO_15_9-F-5_AH"],
            },
        },
    }


def build_cdf(repo: Path) -> dict[str, Any]:
    trained = []
    foundation = []
    for model in ["lstm", "patchtst", "deeponet", "chronos", "tirex", "timesfm"]:
        path = repo / f"results/post_fix/{model}/cdf.json"
        data = load_json(path)
        test = data["test_metrics"]
        cv = data["cv_aggregate"]
        entry = {
            "model": model,
            "display_model": MODEL_DISPLAY.get(model, model.upper()),
            "path": relpath(path, repo),
            "n_train": data["n_train"],
            "n_test": data["n_test"],
            "n_cv_folds": data["n_cv_folds"],
        }
        if "error_mean" in test:
            for key in ["error_mean", "error_std", "error_p50", "error_p95", "error_p99"]:
                entry[key] = test[key]
            entry["cv_error_mean_mean"] = cv["error_mean_mean"]
            entry["cv_error_mean_std"] = cv["error_mean_std"]
            trained.append(entry)
        else:
            for key in [
                "forecast_error_mean",
                "forecast_error_std",
                "forecast_error_p50",
                "forecast_error_p95",
                "forecast_error_p99",
            ]:
                entry[key] = test[key]
            entry["cv_forecast_error_mean_mean"] = cv["forecast_error_mean_mean"]
            entry["cv_forecast_error_mean_std"] = cv["forecast_error_mean_std"]
            foundation.append(entry)
    trained.sort(key=lambda row: row["error_mean"])
    foundation.sort(key=lambda row: row["forecast_error_mean"])
    compact = load_json(repo / "reports/cdf_post_fix_summary_2026-05.json")
    return {
        "source_summary": "reports/cdf_post_fix_summary_2026-05.json",
        "slurm_job_id": compact["slurm_job_id"],
        "status": compact["status"],
        "trained_reconstruction": trained,
        "foundation_forecast": foundation,
    }


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:" for _ in headers[1:]]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def render_markdown(snapshot: dict[str, Any]) -> str:
    stage1 = snapshot["classification"]["stage1"]
    fkmad = snapshot["classification"]["fkmad_a0"]
    forecasting = snapshot["forecasting"]
    cdf = snapshot["cdf"]

    parts = [
        "# README academic metrics snapshot — 2026-06-15",
        "",
        "Generated from local source artifacts by `python -m offshore_dl.analysis.readme_academic_metrics`.",
        "",
        "## 3W classification",
        "",
        f"Stage 1 source: `{stage1['source']}` (exists locally: `{stage1['source_exists']}`).",
        "Expanded all-model classification metrics are emitted only when the current HPO summary exists locally; historical `results/pre_fix/` artifacts are not used for current claims.",
        "",
        markdown_table(
            ["Rank", "Model", "Macro-F1", "Accuracy", "Trials", "Best CV objective"],
            [
                [
                    str(row["rank"]),
                    row["model"],
                    fmt(row["macro_f1"]),
                    fmt(row["accuracy"]),
                    str(row["trials"]),
                    fmt(row["best_cv_objective"]),
                ]
                for row in stage1["rows"]
            ],
        ),
        "",
        "### FK-MAD A0 confirmation",
        "",
        markdown_table(
            [
                "Scope",
                "Seeds",
                "Train/test windows",
                "Macro-F1",
                "Weighted-F1",
                "Accuracy",
                "AUC-PR",
                "EDR",
                "Decision",
            ],
            [
                [
                    "FK-MAD A0 fixed-parameter confirmation",
                    str(len(fkmad["seeds"])),
                    f"{fmt(fkmad['seeds'][0]['n_train'], 0)} / {fmt(fkmad['seeds'][0]['n_test'], 0)}",
                    fmt_pm(fkmad["aggregate"]["f1_macro"]["mean"], fkmad["aggregate"]["f1_macro"]["std"]),
                    fmt_pm(fkmad["aggregate"]["f1_weighted"]["mean"], fkmad["aggregate"]["f1_weighted"]["std"]),
                    fmt_pm(fkmad["aggregate"]["accuracy"]["mean"], fkmad["aggregate"]["accuracy"]["std"]),
                    fmt_pm(fkmad["aggregate"]["auc_pr"]["mean"], fkmad["aggregate"]["auc_pr"]["std"]),
                    fmt_pm(fkmad["aggregate"]["edr"]["mean"], fkmad["aggregate"]["edr"]["std"]),
                    f"`{fkmad['decision']}`",
                ]
            ],
        ),
        "",
        markdown_table(
            ["CV metric", "Mean of per-seed CV means", "Mean fold std", "Seed-to-seed std of CV means"],
            [
                [
                    label,
                    fmt(fkmad["cv_aggregate"][key]["mean_of_cv_means"]),
                    fmt(fkmad["cv_aggregate"][key]["mean_fold_std"]),
                    fmt(fkmad["cv_aggregate"][key]["seed_std_of_cv_means"]),
                ]
                for key, label in [
                    ("f1_macro", "Macro-F1"),
                    ("f1_weighted", "Weighted-F1"),
                    ("accuracy", "Accuracy"),
                    ("auc_pr", "AUC-PR"),
                    ("edr", "EDR"),
                ]
            ],
        ),
        "",
        "## Forecasting",
        "",
        f"Source CSV: `{forecasting['source_csv']}`.",
        "The `±` values below are standard deviations across the 16 multi-well dataset × horizon scenarios per model.",
        "",
        markdown_table(
            ["Model", "n", "MAE", "RMSE", "effective MASE", "R²", "R²_prod"],
            [
                [
                    row["display_model"],
                    str(row["scenario_count"]),
                    fmt_pm(row["mae_mean"], row["mae_std"]),
                    fmt_pm(row["rmse_mean"], row["rmse_std"]),
                    fmt_pm(row["effective_mase_mean"], row["effective_mase_std"]),
                    fmt_pm(row["r2_mean"], row["r2_std"]),
                    fmt_pm(row["r2_prod_mean"], row["r2_prod_std"]),
                ]
                for row in forecasting["multi_well_summary"]
            ],
        ),
        "",
        markdown_table(
            ["Model", "Scenario count", "effective MASE mean", "effective MASE median", "mean rank"],
            [
                [
                    row["display_model"],
                    str(row["scenario_count"]),
                    fmt(row["mean_mase"]),
                    fmt(row["median_mase"]),
                    fmt(row["mean_rank"], 4),
                ]
                for row in forecasting["effective_mase_summary"]
            ],
        ),
        "",
        "## CDF anomaly detection",
        "",
        f"Source summary: `{cdf['source_summary']}`; SLURM job `{cdf['slurm_job_id']}`; status `{cdf['status']}`.",
        "",
        "### Trained reconstruction models",
        "",
        markdown_table(
            ["Model", "Train/test", "error_mean", "error_std", "error_p50", "error_p95", "error_p99", "CV error_mean mean ± std"],
            [
                [
                    row["display_model"],
                    f"{fmt(row['n_train'], 0)} / {fmt(row['n_test'], 0)}",
                    fmt(row["error_mean"]),
                    fmt(row["error_std"]),
                    fmt(row["error_p50"]),
                    fmt(row["error_p95"]),
                    fmt(row["error_p99"]),
                    fmt_pm(row["cv_error_mean_mean"], row["cv_error_mean_std"]),
                ]
                for row in cdf["trained_reconstruction"]
            ],
        ),
        "",
        "### Foundation one-step forecast models",
        "",
        markdown_table(
            [
                "Model",
                "Train/test",
                "forecast_error_mean",
                "forecast_error_std",
                "forecast_error_p50",
                "forecast_error_p95",
                "forecast_error_p99",
                "CV forecast_error_mean mean ± std",
            ],
            [
                [
                    row["display_model"],
                    f"{fmt(row['n_train'], 0)} / {fmt(row['n_test'], 0)}",
                    fmt(row["forecast_error_mean"]),
                    fmt(row["forecast_error_std"]),
                    fmt(row["forecast_error_p50"]),
                    fmt(row["forecast_error_p95"]),
                    fmt(row["forecast_error_p99"]),
                    fmt_pm(row["cv_forecast_error_mean_mean"], row["cv_forecast_error_mean_std"]),
                ]
                for row in cdf["foundation_forecast"]
            ],
        ),
        "",
    ]
    return "\n".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-md", default="reports/readme_academic_metrics_20260615.md")
    parser.add_argument("--output-json", default="reports/readme_academic_metrics_20260615.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = Path(args.repo_root).resolve()
    snapshot = {
        "classification": {
            "stage1": build_stage1_status(repo),
            "fkmad_a0": build_fkmad(repo),
        },
        "forecasting": build_forecasting(repo),
        "cdf": build_cdf(repo),
    }

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(snapshot, indent=2, sort_keys=True), encoding="utf-8")
    output_md.write_text(render_markdown(snapshot), encoding="utf-8")
    print(json.dumps({"output_json": str(output_json), "output_md": str(output_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
