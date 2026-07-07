"""Report assembly and rendering for FK-MAD confirmatory evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from offshore_dl.analysis.fkmad_confirmatory_gate import (
    PromotionGate,
    promotion_decision,
    split_metadata,
    validate_seed_result,
)
from offshore_dl.analysis.fkmad_confirmatory_metrics import (
    metric_stats,
    normal_hydrate_errors,
    per_class_from_confusion,
)
from offshore_dl.analysis.fkmad_confirmatory_paths import (
    DEFAULT_REPORT_DIR,
    DEFAULT_REPORT_STEM,
    load_json,
    seed_result_path,
    sha256_file,
    trusted_fkmad_baseline,
    validate_report_stem,
)
from offshore_dl.utils.serialization import make_serializable


def build_confirmatory_report(
    *,
    campaign_id: str,
    output_dir: str | Path,
    source_result: str | Path,
    baseline_report: str | Path,
    seeds: list[int],
    gate: PromotionGate | None = None,
) -> dict[str, Any]:
    """Build the FK-MAD A0 confirmatory evidence report."""
    source_path = Path(source_result)
    source = load_json(source_path)
    source_best_params = source.get("hpo", {}).get("best_params", {})
    if not source_best_params:
        msg = f"Source result has no hpo.best_params: {source_result}"
        raise ValueError(msg)
    if source_best_params.get("input_norm_mode") in (None, ""):
        msg = f"Source result lacks hpo.best_params.input_norm_mode: {source_result}"
        raise ValueError(msg)
    baseline = trusted_fkmad_baseline(baseline_report)
    gate = gate or PromotionGate()

    seed_rows: list[dict[str, Any]] = []
    f1_values: list[float] = []
    accuracy_values: list[float] = []
    auc_pr_values: list[float] = []

    for seed in seeds:
        path = seed_result_path(output_dir, campaign_id, seed)
        data = load_json(path) if path.exists() else None
        valid, reasons = validate_seed_result(
            data,
            source_result=source_path,
            source_best_params=source_best_params,
            expected_seed=seed,
        )
        test_metrics = data.get("test_metrics", {}) if isinstance(data, dict) else {}
        cv_aggregate = data.get("cv_aggregate", {}) if isinstance(data, dict) else {}
        f1 = test_metrics.get("f1_macro")
        accuracy = test_metrics.get("accuracy")
        auc_pr = test_metrics.get("auc_pr")
        if valid and f1 is not None:
            f1_values.append(float(f1))
        if valid and accuracy is not None:
            accuracy_values.append(float(accuracy))
        if valid and auc_pr is not None:
            auc_pr_values.append(float(auc_pr))
        seed_rows.append(
            {
                "seed": int(seed),
                "status": "ok" if valid else "invalid",
                "path": str(path),
                "reasons": reasons,
                "test_metrics": test_metrics,
                "cv_aggregate": cv_aggregate,
                "hpo": data.get("hpo", {}) if isinstance(data, dict) else {},
                "split_metadata": split_metadata(data)
                if isinstance(data, dict)
                else {},
                "per_class": per_class_from_confusion(test_metrics),
                "normal_hydrate_errors": normal_hydrate_errors(test_metrics),
            }
        )

    baseline_f1 = float(baseline["test_f1_macro"])
    decision = promotion_decision(
        f1_values=f1_values,
        baseline_f1=baseline_f1,
        gate=gate,
    )
    return {
        "report": "fkmad_a0_confirmatory_multiseed",
        "campaign_id": campaign_id,
        "source_result": str(source_path),
        "source_result_sha256": sha256_file(source_path),
        "source_metrics": source.get("test_metrics", {}),
        "source_split_metadata": split_metadata(source),
        "source_hpo": source.get("hpo", {}),
        "baseline": {
            "artifact": baseline.get("path"),
            "test_f1_macro": baseline.get("test_f1_macro"),
            "test_accuracy": baseline.get("test_accuracy"),
            "test_auc_pr": baseline.get("test_auc_pr"),
            "cv_f1_macro_mean": baseline.get("cv_f1_macro_mean"),
            "cv_f1_macro_std": baseline.get("cv_f1_macro_std"),
            "n_test": baseline.get("n_test"),
        },
        "gate": decision,
        "aggregate": {
            "f1_macro": metric_stats(f1_values),
            "accuracy": metric_stats(accuracy_values),
            "auc_pr": metric_stats(auc_pr_values),
        },
        "seeds": seed_rows,
    }


def _metric(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown decision report."""
    gate = report["gate"]
    agg = report["aggregate"]
    baseline = report["baseline"]
    source_metrics = report["source_metrics"]
    lines = [
        "# FK-MAD A0 confirmatory multi-seed evidence",
        "",
        f"- Campaign: `{report['campaign_id']}`",
        f"- Source result: `{report['source_result']}`",
        f"- Source SHA256: `{report['source_result_sha256']}`",
        f"- Decision: `{gate['decision']}`",
        f"- Gate reason: `{gate['reason']}`",
        "",
        "## Baseline and source candidate",
        "",
        "| Artifact | Test macro-F1 | Accuracy | AUC-PR | N test |",
        "|---|---:|---:|---:|---:|",
        (
            "| Trusted pre-fix FK-MAD | {f1} | {acc} | {auc} | {n} |".format(
                f1=_metric(baseline.get("test_f1_macro")),
                acc=_metric(baseline.get("test_accuracy")),
                auc=_metric(baseline.get("test_auc_pr")),
                n=_metric(baseline.get("n_test"), digits=0),
            )
        ),
        (
            "| Source A0 HPO | {f1} | {acc} | {auc} | {n} |".format(
                f1=_metric(source_metrics.get("f1_macro")),
                acc=_metric(source_metrics.get("accuracy")),
                auc=_metric(source_metrics.get("auc_pr")),
                n=_metric(
                    report.get("source_split_metadata", {}).get("n_test"), digits=0
                ),
            )
        ),
        "",
        "## Multi-seed aggregate",
        "",
        "| Metric | Mean | Std | Min | Median | Max | Count |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in agg.items():
        lines.append(
            "| {name} | {mean} | {std} | {min} | {median} | {max} | {count} |".format(
                name=name,
                mean=_metric(stats.get("mean")),
                std=_metric(stats.get("std")),
                min=_metric(stats.get("min")),
                median=_metric(stats.get("median")),
                max=_metric(stats.get("max")),
                count=_metric(stats.get("count"), digits=0),
            )
        )

    lines.extend(
        [
            "",
            "## Per-seed results",
            "",
            "| Seed | Status | Test macro-F1 | Accuracy | AUC-PR | CV macro-F1 mean ± std | Normal↔Hydrate errors |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["seeds"]:
        metrics = row.get("test_metrics", {})
        cv = row.get("cv_aggregate", {})
        nh = row.get("normal_hydrate_errors", {})
        lines.append(
            "| {seed} | `{status}` | {f1} | {acc} | {auc} | {cv_mean} ± {cv_std} | {nh} |".format(
                seed=row["seed"],
                status=row["status"],
                f1=_metric(metrics.get("f1_macro")),
                acc=_metric(metrics.get("accuracy")),
                auc=_metric(metrics.get("auc_pr")),
                cv_mean=_metric(cv.get("f1_macro_mean")),
                cv_std=_metric(cv.get("f1_macro_std")),
                nh=_metric(nh.get("bidirectional_errors"), digits=0),
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation guard",
            "",
            "- This report is scoped to 3W FK-MAD classification only.",
            "- It does not support forecasting or protocol-change claims.",
            "- README/dissertation headline claims remain blocked unless the decision is `promote_candidate` and the evidence is reviewed.",
            "",
        ]
    )
    return "\n".join(lines)


def write_confirmatory_report(
    report: dict[str, Any],
    *,
    output_dir: str | Path = DEFAULT_REPORT_DIR,
    report_stem: str = DEFAULT_REPORT_STEM,
) -> dict[str, str]:
    """Write JSON and Markdown versions of ``report``."""
    stem = validate_report_stem(report_stem)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{stem}.json"
    md_path = out / f"{stem}.md"
    json_path.write_text(
        json.dumps(make_serializable(report), indent=2, sort_keys=True)
    )
    md_path.write_text(render_markdown(report))
    return {"json": str(json_path), "markdown": str(md_path)}
