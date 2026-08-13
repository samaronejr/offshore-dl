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
    normal_hydrate_errors,
    per_class_from_confusion,
)
from offshore_dl.analysis.fkmad_confirmatory_markdown import render_markdown
from offshore_dl.analysis.fkmad_confirmatory_paths import (
    DEFAULT_REPORT_DIR,
    DEFAULT_REPORT_STEM,
    load_json,
    seed_result_path,
    sha256_file,
    trusted_fkmad_baseline,
    validate_report_stem,
)
from offshore_dl.evaluation.aggregation import (
    FoldResult,
    aggregate_scalar_fold_metrics,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import parse_metric_json_object
from offshore_dl.utils.serialization import make_serializable
from offshore_dl.training.hpo_result_schema import (
    ClaimGradeHpoResult,
    assess_hpo_model_result,
)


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
    loaded_source = load_json(source_path)
    assessment = assess_hpo_model_result(loaded_source, dataset="3w")
    if not isinstance(assessment, ClaimGradeHpoResult):
        detail = ",".join(
            f"{issue.code}:{issue.field}" for issue in assessment.issues
        )
        msg = f"invalid claim-grade HPO source: {source_result}: {detail}"
        raise ValueError(msg)
    source = assessment.payload
    source_best_params = assessment.best_params
    if source_best_params.get("input_norm_mode") in (None, ""):
        msg = f"Source result lacks hpo.best_params.input_norm_mode: {source_result}"
        raise ValueError(msg)
    baseline = trusted_fkmad_baseline(baseline_report)
    gate = gate or PromotionGate()

    seed_rows: list[dict[str, Any]] = []
    f1_values: list[float] = []
    aggregate_folds: list[FoldResult] = []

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
        test_metrics_input = parse_metric_json_object(json.dumps(test_metrics))
        cv_aggregate = data.get("cv_aggregate", {}) if isinstance(data, dict) else {}
        parsed_metrics = {
            name: read_direct_metric(test_metrics_input, name)
            for name in ("f1_macro", "accuracy", "auc_pr")
        }
        f1 = parsed_metrics["f1_macro"]
        if valid and f1.value is not None:
            f1_values.append(f1.value)
        aggregate_folds.append(
            {
                "metrics": {
                    name: result.value if valid else None
                    for name, result in parsed_metrics.items()
                }
            }
        )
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

    baseline_f1 = read_direct_metric(baseline, "test_f1_macro")
    if not baseline_f1.available or baseline_f1.value is None:
        msg = f"Trusted baseline has unusable test_f1_macro: {baseline_f1.unavailable_reason}"
        raise ValueError(msg)
    decision = promotion_decision(
        f1_values=f1_values,
        baseline_f1=baseline_f1.value,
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
        "aggregate": aggregate_scalar_fold_metrics(aggregate_folds),
        "seeds": seed_rows,
    }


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
        json.dumps(
            make_serializable(report),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    md_path.write_text(render_markdown(report))
    return {"json": str(json_path), "markdown": str(md_path)}
