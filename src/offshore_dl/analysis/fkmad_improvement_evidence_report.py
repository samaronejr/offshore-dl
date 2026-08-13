"""Synthesize the FK-MAD-on-3W improvement evidence packet.

This report is deliberately conservative: it separates locally validated
historical evidence from implementation-ready hooks, dry-run campaign assets,
and research-only follow-ups so that FK-MAD performance claims are never made
before held-out validation.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from offshore_dl.evaluation.aggregation import (
    MetricAvailability,
    MetricContainerInput,
    format_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import (
    is_json_object,
    parse_metric_json_object,
)

DEFAULT_REPORT_DIR = Path("reports/fkmad_improvement")
REPORT_FILENAMES = {
    "baseline_inventory": "baseline_inventory.json",
    "diagnostics": "fkmad_feature_pre_fix_diagnostics.json",
    "feature_families": "feature_family_variants.json",
    "hpo_refinement": "fkmad_hpo_refinement_plan.json",
    "ensemble": "fkmad_ensemble_evaluation.json",
    "aggressive_research": "fkmad_aggressive_research.json",
    "hpc_campaign": "fkmad_hpc_campaign.json",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _load_inputs(report_dir: Path) -> dict[str, dict[str, Any]]:
    inputs: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for key, filename in REPORT_FILENAMES.items():
        path = report_dir / filename
        if not path.exists():
            missing.append(str(path))
            continue
        inputs[key] = _load_json(path)
    if missing:
        raise FileNotFoundError(
            "Cannot build FK-MAD evidence report; missing inputs: " + ", ".join(missing)
        )
    return inputs


def _require_mapping_list(
    value: object,
    *,
    context: str,
) -> list[Mapping[str, object]]:
    if not isinstance(value, list):
        raise TypeError(f"{context} must be a list of objects")
    rows: list[Mapping[str, object]] = []
    for row in value:
        if not isinstance(row, Mapping) or any(not isinstance(key, str) for key in row):
            raise TypeError(f"{context} must be a list of string-keyed objects")
        rows.append(row)
    return rows


def _require_metric_rows(
    value: object,
    *,
    context: str,
) -> list[dict[str, MetricContainerInput]]:
    if not isinstance(value, list):
        raise TypeError(f"{context} must be a list of metric objects")
    rows: list[dict[str, MetricContainerInput]] = []
    for row in value:
        normalized = parse_metric_json_object(json.dumps(row, allow_nan=False))
        rows.append({key: item for key, item in normalized.items()})
    return rows


def _trusted_baseline(inventory: dict[str, Any]) -> dict[str, Any]:
    artifacts = _require_mapping_list(
        inventory["artifacts"], context="baseline inventory artifacts"
    )
    for artifact in artifacts:
        if artifact.get("valid_direct_heldout_baseline") and artifact.get("name") == "fkmad_feature_pre_fix":
            return dict(artifact)
    raise ValueError("No trusted FK-MAD held-out baseline found in baseline inventory")


def _worst_classes(
    diagnostics: dict[str, Any], *, count: int = 4
) -> list[dict[str, MetricContainerInput]]:
    rows = _require_metric_rows(
        diagnostics["per_class"], context="per-class diagnostics"
    )
    ranked = [
        (score.value, row)
        for row in rows
        if (score := read_direct_metric(row, "f1")).value is not None
    ]
    return [row for _, row in sorted(ranked, key=lambda item: item[0])[:count]]


def _best_fk_mad_ensemble(ensemble: dict[str, Any]) -> dict[str, Any]:
    candidates: list[tuple[float, dict[str, MetricContainerInput]]] = []
    rows = _require_metric_rows(
        ensemble["ensembles"], context="FK-MAD ensembles"
    )
    for row in rows:
        metrics_value = row.get("metrics")
        metrics = metrics_value if is_json_object(metrics_value) else None
        score = read_direct_metric(metrics, "f1_macro")
        members = row.get("members")
        if (
            isinstance(members, list)
            and "fkmad" in members
            and bool(row.get("claim_scope"))
            and score.value is not None
        ):
            candidates.append((score.value, row))
    if not candidates:
        raise ValueError("No FK-MAD-containing ensemble found")
    return max(candidates, key=lambda item: item[0])[1]


def _promotability_matrix(
    inputs: dict[str, dict[str, Any]],
    baseline: dict[str, Any],
    best_ensemble: dict[str, Any],
) -> list[dict[str, str]]:
    hpc_policy = inputs["hpc_campaign"]["submission_policy"]
    return [
        {
            "item": "FK-MAD-alone historical baseline",
            "status": "validated_local_baseline",
            "claim_scope": baseline["claim_scope"],
            "evidence": baseline["path"],
            "decision": "Use as the comparison floor, not as a new improvement claim.",
        },
        {
            "item": "Classification preprocessing profiles",
            "status": "implemented_tested_hook",
            "claim_scope": "FK-MAD ablation candidate",
            "evidence": "classification_preprocessing_profile routes through ExperimentRunner/HPO.",
            "decision": "Promote only after held-out 3W validation JSON passes the validator.",
        },
        {
            "item": "HPO refinement search space",
            "status": "implemented_tested_hook",
            "claim_scope": "FK-MAD ablation candidate",
            "evidence": inputs["hpo_refinement"]["config_path"],
            "decision": "Run staged HPO; keep CE/default macro-F1 checkpointing as the control.",
        },
        {
            "item": "FK-MAD-containing ensemble",
            "status": "local_evidence_not_fk_mad_alone",
            "claim_scope": best_ensemble["claim_scope"],
            "evidence": " + ".join(best_ensemble["members"]),
            "decision": "Use only as Stage-2 motivation; do not label as FK-MAD-alone lift.",
        },
        {
            "item": "Aggressive research queue",
            "status": "ranked_follow_up",
            "claim_scope": "future slices",
            "evidence": inputs["aggressive_research"]["next_action"],
            "decision": "Start with dependency-free dual-branch FK-MAD only after campaign validation.",
        },
        {
            "item": "HPC campaign",
            "status": hpc_policy["remote_submission"],
            "claim_scope": "dry_run_preflight",
            "evidence": hpc_policy["result_acceptance"],
            "decision": "No remote/HPC result is accepted without validator-passed held-out metrics.",
        },
    ]


def build_evidence_report(
    *,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    quality_gate: MetricContainerInput | None = None,
) -> dict[str, Any]:
    """Build a conservative evidence summary from generated FK-MAD reports."""
    root = Path(report_dir)
    inputs = _load_inputs(root)
    baseline = _trusted_baseline(inputs["baseline_inventory"])
    diagnostics = inputs["diagnostics"]
    best_ensemble = _best_fk_mad_ensemble(inputs["ensemble"])
    research_candidates = inputs["aggressive_research"]["candidates"]
    hpc_campaign = inputs["hpc_campaign"]

    return {
        "report": "fkmad_improvement_evidence_report",
        "claim_policy": {
            "primary_track": "classification-first FK-MAD on 3W",
            "forbidden_scope": [
                "forecasting fork",
                "protocol changes",
                "headline claims before held-out validation",
            ],
            "promotion_rule": (
                "A result can support a FK-MAD performance claim only when a held-out "
                "3W artifact has validator-passed metrics, CV aggregate, and split metadata."
            ),
        },
        "baseline": {
            "artifact": baseline["path"],
            "n_train": baseline["n_train"],
            "n_test": baseline["n_test"],
            "test_f1_macro": baseline["test_f1_macro"],
            "test_f1_macro_reason": baseline.get("test_f1_macro_reason"),
            "test_accuracy": baseline["test_accuracy"],
            "test_accuracy_reason": baseline.get("test_accuracy_reason"),
            "test_auc_pr": baseline["test_auc_pr"],
            "test_auc_pr_reason": baseline.get("test_auc_pr_reason"),
            "cv_f1_macro_mean": baseline["cv_f1_macro_mean"],
            "cv_f1_macro_mean_reason": baseline.get("cv_f1_macro_mean_reason"),
            "cv_f1_macro_std": baseline["cv_f1_macro_std"],
            "cv_f1_macro_std_reason": baseline.get("cv_f1_macro_std_reason"),
        },
        "diagnostics": {
            "worst_classes_by_f1": _worst_classes(diagnostics),
            "top_confusion_pairs": diagnostics["top_confusion_pairs"][:5],
            "normal_hydrate_slice": diagnostics["normal_hydrate_slice"],
            "confidence_summary": diagnostics["confidence_summary"],
            "group_breakdown": diagnostics["group_breakdown"],
        },
        "implemented_assets": {
            "preprocessing_profiles": [
                "A0_current_baseline",
                "robust_clip_scale",
                "delta_rolling",
                "robust_delta_rolling",
            ],
            "feature_family_policy": inputs["feature_families"]["stage_policy"],
            "hpo_stages": [stage["stage"] for stage in inputs["hpo_refinement"]["stages"]],
            "campaign_id": hpc_campaign["campaign_id"],
            "campaign_tasks": len(hpc_campaign["tasks"]),
            "remote_submission": hpc_campaign["submission_policy"]["remote_submission"],
        },
        "ensemble_signal": {
            "members": best_ensemble["members"],
            "claim_scope": best_ensemble["claim_scope"],
            "headline_export_allowed": False,
            "headline_warning": (
                "Do not copy ensemble macro-F1/delta into README, abstract, or "
                "headline FK-MAD-alone claims before held-out validation and "
                "protocol-compatibility acceptance."
            ),
            "f1_macro": best_ensemble["metrics"]["f1_macro"],
            "accuracy": best_ensemble["metrics"]["accuracy"],
            "delta_vs_fkmad": best_ensemble["delta_vs_fkmad"],
        },
        "research_queue": [
            {
                "rank": candidate["rank"],
                "name": candidate["name"],
                "risk": candidate["risk"],
                "dependencies": candidate["dependencies"],
                "gate": candidate["gate"],
            }
            for candidate in research_candidates
        ],
        "source_urls": inputs["aggressive_research"]["sources"],
        "promotability_matrix": _promotability_matrix(inputs, baseline, best_ensemble),
        "final_quality_gate": quality_gate
        or {
            "status": "pending_external_gate",
            "evidence": "See .omx/ultragoal/evidence/G010-quality-gate.json after final review.",
        },
    }


def _metric(
    value: MetricContainerInput,
    *,
    digits: int = 6,
    reason: MetricContainerInput = None,
) -> str:
    parsed = read_direct_metric({"metric": value}, "metric")
    if parsed.value is None and isinstance(reason, str) and reason:
        parsed = MetricAvailability(None, reason)
    return format_metric(parsed, precision=digits)


def render_markdown(report: dict[str, Any]) -> str:
    """Render the evidence report as a concise Markdown decision packet."""
    baseline = parse_metric_json_object(json.dumps(report["baseline"]))
    lines = [
        "# FK-MAD improvement evidence report",
        "",
        "## Scope and claim policy",
        "",
        f"- Primary track: {report['claim_policy']['primary_track']}",
        "- Forbidden scope: "
        + ", ".join(f"`{item}`" for item in report["claim_policy"]["forbidden_scope"]),
        f"- Promotion rule: {report['claim_policy']['promotion_rule']}",
        "",
        "## Trusted FK-MAD baseline",
        "",
        f"- Artifact: `{baseline['artifact']}`",
        f"- Held-out samples: {_metric(baseline['n_test'], digits=0)}",
        f"- Test macro-F1: {_metric(baseline['test_f1_macro'], reason=baseline.get('test_f1_macro_reason'))}",
        f"- Test accuracy: {_metric(baseline['test_accuracy'], reason=baseline.get('test_accuracy_reason'))}",
        f"- Test AUC-PR: {_metric(baseline['test_auc_pr'], reason=baseline.get('test_auc_pr_reason'))}",
        f"- CV macro-F1: {_metric(baseline['cv_f1_macro_mean'], reason=baseline.get('cv_f1_macro_mean_reason'))} ± {_metric(baseline['cv_f1_macro_std'], reason=baseline.get('cv_f1_macro_std_reason'))}",
        "",
        "## Error profile",
        "",
        "| Class | F1 | Precision | Recall | Support |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in report["diagnostics"]["worst_classes_by_f1"]:
        lines.append(
            "| {class_id} | {f1} | {precision} | {recall} | {support} |".format(
                class_id=row["class_id"],
                f1=_metric(row["f1"]),
                precision=_metric(row["precision"]),
                recall=_metric(row["recall"]),
                support=_metric(row["support"], digits=0),
            )
        )

    nh = report["diagnostics"]["normal_hydrate_slice"]
    lines.extend(
        [
            "",
            "- Normal→Hydrate errors: "
            f"{nh['normal_as_hydrate']} / {nh['normal_support']} "
            f"({_metric(nh['normal_to_hydrate_rate'])})",
            "- Hydrate→Normal errors: "
            f"{nh['hydrate_as_normal']} / {nh['hydrate_support']} "
            f"({_metric(nh['hydrate_to_normal_rate'])})",
            "- High-confidence errors (p ≥ 0.9): "
            f"{report['diagnostics']['confidence_summary']['high_confidence_error_count_ge_0_9']}",
            "- Per-group breakdown: "
            f"{report['diagnostics']['group_breakdown']['reason']}",
            "",
            "## Implemented campaign assets",
            "",
            "- Classification preprocessing profiles: "
            + ", ".join(f"`{name}`" for name in report["implemented_assets"]["preprocessing_profiles"]),
            "- Feature-family policy: "
            f"{report['implemented_assets']['feature_family_policy']['feature_family_followups']}",
            "- HPO stages: "
            + ", ".join(f"`{name}`" for name in report["implemented_assets"]["hpo_stages"]),
            f"- HPC campaign id: `{report['implemented_assets']['campaign_id']}`",
            f"- HPC campaign tasks: {report['implemented_assets']['campaign_tasks']}",
            f"- Remote submission: `{report['implemented_assets']['remote_submission']}`",
            "",
            "## Ensemble signal boundary",
            "",
            "- Headline export allowed: `false`",
            f"- Warning: {report['ensemble_signal']['headline_warning']}",
            "- Best local FK-MAD-containing ensemble: "
            + " + ".join(f"`{member}`" for member in report["ensemble_signal"]["members"]),
            f"- Scope: `{report['ensemble_signal']['claim_scope']}`",
            f"- Macro-F1: {_metric(report['ensemble_signal']['f1_macro'])}",
            f"- Δ macro-F1 vs FK-MAD baseline: {_metric(report['ensemble_signal']['delta_vs_fkmad']['f1_macro'])}",
            "- Decision: use this as complementary-evidence motivation, not as an FK-MAD-alone headline.",
            "",
            "## Promotability matrix",
            "",
            "| Item | Status | Claim scope | Evidence | Decision |",
            "|---|---|---|---|---|",
        ]
    )
    for row in report["promotability_matrix"]:
        lines.append(
            "| {item} | `{status}` | `{scope}` | {evidence} | {decision} |".format(
                item=row["item"],
                status=row["status"],
                scope=row["claim_scope"],
                evidence=row["evidence"],
                decision=row["decision"],
            )
        )

    lines.extend(["", "## Aggressive research queue", ""])
    for row in report["research_queue"]:
        lines.append(
            f"{row['rank']}. `{row['name']}` — risk `{row['risk']}`, dependencies `{row['dependencies']}`. Gate: {row['gate']}"
        )

    lines.extend(["", "## Sources captured for research queue", ""])
    for source in report["source_urls"]:
        lines.append(f"- [{source['title']}]({source['url']}) — {source['relevance']}")

    gate = report["final_quality_gate"]
    lines.extend(
        [
            "",
            "## Final quality gate",
            "",
            f"- Status: `{gate.get('status', 'see_quality_gate_json')}`",
            f"- Evidence: {gate.get('evidence', 'see quality gate JSON')}",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence_report(
    report: dict[str, Any],
    *,
    output_dir: str | Path = DEFAULT_REPORT_DIR,
) -> dict[str, str]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "fkmad_improvement_evidence_report.json"
    md_path = out_dir / "fkmad_improvement_evidence_report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    md_path.write_text(render_markdown(report))
    return {"json": str(json_path), "markdown": str(md_path)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--quality-gate-json", default=None)
    args = parser.parse_args(argv)

    quality_gate = _load_json(Path(args.quality_gate_json)) if args.quality_gate_json else None
    report = build_evidence_report(report_dir=args.report_dir, quality_gate=quality_gate)
    paths = write_evidence_report(report, output_dir=args.output_dir)
    print(json.dumps(paths, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
