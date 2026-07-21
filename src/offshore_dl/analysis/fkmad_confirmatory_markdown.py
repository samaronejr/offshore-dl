from __future__ import annotations

from collections.abc import Mapping

from offshore_dl.evaluation.aggregation import (
    MetricContainerInput,
    format_metric,
    read_cv_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import is_json_object


def render_markdown(report: Mapping[str, MetricContainerInput]) -> str:
    gate_value = report["gate"]
    gate = gate_value if is_json_object(gate_value) else {}
    aggregate_value = report["aggregate"]
    aggregate = aggregate_value if is_json_object(aggregate_value) else {}
    aggregate_mapping = aggregate
    baseline_value = report["baseline"]
    baseline = baseline_value if is_json_object(baseline_value) else {}
    source_metrics_value = report["source_metrics"]
    source_metrics = (
        source_metrics_value if is_json_object(source_metrics_value) else {}
    )
    source_split_value = report.get("source_split_metadata", {})
    source_split = source_split_value if is_json_object(source_split_value) else {}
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
        "| Trusted pre-fix FK-MAD | {f1} | {acc} | {auc} | {n} |".format(
            f1=format_metric(read_direct_metric(baseline, "test_f1_macro")),
            acc=format_metric(read_direct_metric(baseline, "test_accuracy")),
            auc=format_metric(read_direct_metric(baseline, "test_auc_pr")),
            n=format_metric(read_direct_metric(baseline, "n_test"), precision=0),
        ),
        "| Source A0 HPO | {f1} | {acc} | {auc} | {n} |".format(
            f1=format_metric(read_direct_metric(source_metrics, "f1_macro")),
            acc=format_metric(read_direct_metric(source_metrics, "accuracy")),
            auc=format_metric(read_direct_metric(source_metrics, "auc_pr")),
            n=format_metric(
                read_direct_metric(source_split, "n_test"),
                precision=0,
            ),
        ),
        "",
        "## Multi-seed aggregate",
        "",
        "| Metric | Mean | Std | Valid / Expected | Coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("f1_macro", "accuracy", "auc_pr"):
        mean = read_cv_metric(aggregate, name)
        std = read_cv_metric(aggregate, name, statistic="std")
        if mean.available:
            valid_count = aggregate_mapping.get(f"{name}_valid_count")
            expected_count = aggregate_mapping.get(f"{name}_expected_count")
            counts = (
                f"{valid_count} / {expected_count}"
                if isinstance(valid_count, int)
                and not isinstance(valid_count, bool)
                and isinstance(expected_count, int)
                and not isinstance(expected_count, bool)
                else "N/A (invalid_metric_family_counts)"
            )
            coverage = format_metric(
                read_direct_metric(aggregate_mapping, f"{name}_coverage")
            )
        else:
            unavailable = format_metric(mean)
            counts = unavailable
            coverage = unavailable
        lines.append(
            "| {name} | {mean} | {std} | {counts} | {coverage} |".format(
                name=name,
                mean=format_metric(mean),
                std=format_metric(std),
                counts=counts,
                coverage=coverage,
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
    seeds_value = report["seeds"]
    seeds = (
        [item for item in seeds_value if is_json_object(item)]
        if isinstance(seeds_value, list)
        else []
    )
    for row in seeds:
        metrics_value = row.get("test_metrics", {})
        metrics = metrics_value if is_json_object(metrics_value) else {}
        cv_value = row.get("cv_aggregate", {})
        cv = cv_value if is_json_object(cv_value) else {}
        nh_value = row.get("normal_hydrate_errors", {})
        nh = nh_value if is_json_object(nh_value) else {}
        lines.append(
            "| {seed} | `{status}` | {f1} | {acc} | {auc} | {cv_mean} ± {cv_std} | {nh} |".format(
                seed=row["seed"],
                status=row["status"],
                f1=format_metric(read_direct_metric(metrics, "f1_macro")),
                acc=format_metric(read_direct_metric(metrics, "accuracy")),
                auc=format_metric(read_direct_metric(metrics, "auc_pr")),
                cv_mean=format_metric(read_cv_metric(cv, "f1_macro")),
                cv_std=format_metric(
                    read_cv_metric(cv, "f1_macro", statistic="std")
                ),
                nh=format_metric(
                    read_direct_metric(nh, "bidirectional_errors"), precision=0
                ),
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
