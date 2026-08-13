#!/usr/bin/env python3
"""Build source-backed README metric snapshots.

The root README intentionally stays concise. This helper regenerates the
classification, forecasting, and CDF metric tables that are safe to quote there,
while preserving source-path and metric-semantics notes beside every table.
"""

from __future__ import annotations

import argparse
import json
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from offshore_dl.evaluation.aggregation import (
    MetricContainerInput,
    aggregate_scalar_fold_metrics,
    format_metric,
    read_cv_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_metric_json_object,
)


class _RecordsFrame(Protocol):
    def to_dict(
        self, orient: Literal["records"]
    ) -> list[dict[str, MetricContainerInput]]: ...


@runtime_checkable
class _PandasModule(Protocol):
    def read_csv(self, path: Path) -> _RecordsFrame: ...


def _load_pandas() -> _PandasModule:
    module = import_module("pandas")
    if not isinstance(module, _PandasModule):
        raise TypeError("pandas module does not provide the required read_csv API")
    return module


pd = _load_pandas()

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


def finite_float(value: MetricContainerInput) -> float | None:
    return read_direct_metric({"metric": value}, "metric").value


def fmt(value: float | int | None, digits: int = 6) -> str:
    return format_metric(
        read_direct_metric({"metric": value}, "metric"),
        precision=digits,
    )


def fmt_pm(
    mean_value: float | None,
    std_value: float | None,
    digits: int = 6,
) -> str:
    return f"{fmt(mean_value, digits)} ± {fmt(std_value, digits)}"


def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def relpath(path: Path, repo: Path) -> str:
    """Return a repo-relative path for portable JSON/Markdown provenance."""
    return str(path.relative_to(repo))


def _require_json_object(value: MetricContainerInput, *, context: str) -> JsonObject:
    if not is_json_object(value):
        raise TypeError(f"{context} must be a JSON object")
    return value


def _require_json_object_list(
    value: MetricContainerInput,
    *,
    context: str,
) -> list[JsonObject]:
    if not isinstance(value, list):
        raise TypeError(f"{context} must be a list of JSON objects")
    rows: list[JsonObject] = []
    for row in value:
        if not is_json_object(row):
            raise TypeError(f"{context} must be a list of JSON objects")
        rows.append(row)
    return rows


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
        test_input = parse_metric_json_object(json.dumps(test))
        cv_input = parse_metric_json_object(json.dumps(cv))
        split = data["split_metadata"]
        row = {
            "seed": seed,
            "path": relpath(path, repo),
            "n_train": split["n_train"],
            "n_test": split["n_test"],
            "n_cv_folds": split["n_cv_folds"],
        }
        for key in CLASSIFICATION_METRICS:
            direct = read_direct_metric(test_input, key)
            cv_mean = read_cv_metric(cv_input, key)
            cv_std = read_cv_metric(cv_input, key, statistic="std")
            row[key] = direct.value
            row[f"{key}_unavailable_reason"] = direct.unavailable_reason
            row[f"cv_{key}_mean"] = cv_mean.value
            row[f"cv_{key}_mean_unavailable_reason"] = cv_mean.unavailable_reason
            row[f"cv_{key}_std"] = cv_std.value
            row[f"cv_{key}_std_unavailable_reason"] = cv_std.unavailable_reason
        rows.append(row)

    aggregate = aggregate_scalar_fold_metrics(
        [
            {"metrics": {key: row[key] for key in CLASSIFICATION_METRICS}}
            for row in rows
        ]
    )
    cv_aggregate = aggregate_scalar_fold_metrics(
        [
            {
                "metrics": {
                    **{
                        f"{key}_cv_mean": row[f"cv_{key}_mean"]
                        for key in CLASSIFICATION_METRICS
                    },
                    **{
                        f"{key}_cv_std": row[f"cv_{key}_std"]
                        for key in CLASSIFICATION_METRICS
                    },
                }
            }
            for row in rows
        ]
    )

    final_status = load_json(repo / "reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.json")
    multiseed = load_json(repo / "reports/fkmad_improvement/fkmad_a0_confirmatory_multiseed.json")
    return {
        "campaign_id": "fkmad-a0-confirm-20260611T050343Z",
        "source_result": "results/hpo/3w/fkmad-improvement-20260608T145000Z/fkmad.json",
        "source_sha256": multiseed.get("source_sha256"),
        "decision": multiseed.get("gate", {}).get("decision"),
        "gate_reason": multiseed.get("gate", {}).get("reason"),
        "seeds": rows,
        "aggregate": aggregate,
        "cv_aggregate": cv_aggregate,
        "tradeoffs": final_status.get("aggregate_metrics"),
        "reports": [
            "reports/fkmad_improvement/fkmad_a0_confirmatory_multiseed.md",
            "reports/fkmad_improvement/fkmad_a0_confirmatory_final_status.md",
        ],
    }


def build_forecasting(repo: Path) -> JsonObject:
    csv_path = repo / "reports/forecasting_performance_audit/forecasting_result_rows_with_effective_mase.csv"
    source_rows = pd.read_csv(csv_path).to_dict("records")
    by_model: dict[str, list[dict[str, MetricContainerInput]]] = {}
    for row in source_rows:
        if row["status"] == "ok" and row["mode"] == "multi_well":
            by_model.setdefault(str(row["model"]), []).append(row)

    ranked_summary: list[tuple[float, JsonObject]] = []
    for model, rows in sorted(by_model.items()):
        entry: JsonObject = {
            "model": model,
            "display_model": MODEL_DISPLAY.get(model, model),
            "scenario_count": len(rows),
        }
        metric_aggregate = aggregate_scalar_fold_metrics(
            [
                {
                    "metrics": {
                        metric: read_direct_metric(row, metric).value
                        for metric in FORECAST_METRICS
                    }
                }
                for row in rows
            ]
        )
        entry.update(metric_aggregate)
        metric = read_cv_metric(metric_aggregate, "mae")
        if metric.value is not None:
            ranked_summary.append((metric.value, entry))
    summary_rows = [
        row for _, row in sorted(ranked_summary, key=lambda item: item[0])
    ]

    mase_effective_path = repo / "reports/forecasting_performance_audit/forecasting_mase_weighted_summary_effective.csv"
    mase_effective: list[JsonObject] = []
    mase_rows = pd.read_csv(mase_effective_path).to_dict("records")
    for row in mase_rows:
        mean_mase = read_direct_metric(row, "mean_mase")
        median_mase = read_direct_metric(row, "median_mase")
        mean_rank = read_direct_metric(row, "mean_rank")
        if mean_mase.value is not None and median_mase.value is not None and mean_rank.value is not None:
            model = row.get("model")
            scenario_count = read_direct_metric(row, "scenario_count")
            if not isinstance(model, str) or scenario_count.value is None:
                continue
            mase_effective.append(
                {
                    "model": model,
                    "display_model": MODEL_DISPLAY.get(model, model),
                    "scenario_count": int(scenario_count.value),
                    "mean_mase": mean_mase.value,
                    "median_mase": median_mase.value,
                    "mean_rank": mean_rank.value,
                }
            )

    borda = parse_metric_json_object(
        json.dumps(load_json(repo / "reports/forecasting_borda.json"))
    )
    summary_values: list[JsonValue] = list(summary_rows)
    mase_values: list[JsonValue] = list(mase_effective)
    scenario_counts: list[JsonValue] = []
    for count in sorted({len(rows) for rows in by_model.values()}):
        scenario_counts.append(count)
    inner_mongolia_exclusions: list[JsonValue] = ["57-14X", "57-15X"]
    spe_berg_exclusions: list[JsonValue] = ["well_11", "well_2"]
    volve_exclusions: list[JsonValue] = ["NO_15_9-F-5_AH"]
    sparse_exclusions: JsonObject = {
        "inner_mongolia": inner_mongolia_exclusions,
        "spe_berg": spe_berg_exclusions,
        "volve": volve_exclusions,
    }
    coverage: JsonObject = {
        "multi_well_rows": sum(len(rows) for rows in by_model.values()),
        "multi_well_scenarios_per_model": scenario_counts,
        "sparse_h90_exclusions": sparse_exclusions,
    }
    return {
        "source_csv": relpath(csv_path, repo),
        "sync_summary": "reports/forecasting_performance_audit/forecasting_hpc_sync_summary.md",
        "multi_well_summary": summary_values,
        "effective_mase_summary": mase_values,
        "borda_cross_dataset": borda.get("cross_dataset"),
        "coverage": coverage,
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
    fkmad_aggregate = _require_json_object(
        fkmad["aggregate"], context="FK-MAD aggregate"
    )
    fkmad_cv_aggregate = _require_json_object(
        fkmad["cv_aggregate"], context="FK-MAD CV aggregate"
    )
    forecasting_rows = _require_json_object_list(
        forecasting["multi_well_summary"], context="forecasting multi-well summary"
    )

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
                    fmt_pm(
                        read_cv_metric(fkmad_aggregate, "f1_macro").value,
                        read_cv_metric(
                            fkmad_aggregate, "f1_macro", statistic="std"
                        ).value,
                    ),
                    fmt_pm(
                        read_cv_metric(fkmad_aggregate, "f1_weighted").value,
                        read_cv_metric(
                            fkmad_aggregate, "f1_weighted", statistic="std"
                        ).value,
                    ),
                    fmt_pm(
                        read_cv_metric(fkmad_aggregate, "accuracy").value,
                        read_cv_metric(
                            fkmad_aggregate, "accuracy", statistic="std"
                        ).value,
                    ),
                    fmt_pm(
                        read_cv_metric(fkmad_aggregate, "auc_pr").value,
                        read_cv_metric(
                            fkmad_aggregate, "auc_pr", statistic="std"
                        ).value,
                    ),
                    fmt_pm(
                        read_cv_metric(fkmad_aggregate, "edr").value,
                        read_cv_metric(
                            fkmad_aggregate, "edr", statistic="std"
                        ).value,
                    ),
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
                    fmt(
                        read_cv_metric(
                            fkmad_cv_aggregate, f"{key}_cv_mean"
                        ).value
                    ),
                    fmt(
                        read_cv_metric(
                            fkmad_cv_aggregate, f"{key}_cv_std"
                        ).value
                    ),
                    fmt(
                        read_cv_metric(
                            fkmad_cv_aggregate,
                            f"{key}_cv_mean",
                            statistic="std",
                        ).value
                    ),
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
                    str(row["display_model"]),
                    str(row["scenario_count"]),
                    fmt_pm(
                        read_cv_metric(row, "mae").value,
                        read_cv_metric(
                            row, "mae", statistic="std"
                        ).value,
                    ),
                    fmt_pm(
                        read_cv_metric(row, "rmse").value,
                        read_cv_metric(
                            row, "rmse", statistic="std"
                        ).value,
                    ),
                    fmt_pm(
                        read_cv_metric(
                            row, "effective_mase"
                        ).value,
                        read_cv_metric(
                            row,
                            "effective_mase",
                            statistic="std",
                        ).value,
                    ),
                    fmt_pm(
                        read_cv_metric(row, "r2").value,
                        read_cv_metric(
                            row, "r2", statistic="std"
                        ).value,
                    ),
                    fmt_pm(
                        read_cv_metric(row, "r2_prod").value,
                        read_cv_metric(
                            row, "r2_prod", statistic="std"
                        ).value,
                    ),
                ]
                for row in forecasting_rows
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
    output_json.write_text(
        json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    output_md.write_text(render_markdown(snapshot), encoding="utf-8")
    print(
        json.dumps(
            {"output_json": str(output_json), "output_md": str(output_md)},
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
