"""Inventory 3W feature-family variants for FK-MAD improvement planning.

The goal of this module is deliberately narrow: make the existing wavelet,
physics, multiscale, and statistical-feature paths auditable without promoting
them as FK-MAD-alone results.  Expensive training remains outside this report;
existing JSON artifacts are summarized as follow-up evidence only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    MetricAvailability,
    MetricUnavailableContractError,
    format_metric,
    parse_cv_aggregate,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
    parse_metric_json_object,
)

DEFAULT_OUTPUT_DIR = Path("reports/fkmad_improvement")
DEFAULT_RESULTS_ROOT = Path("results/pre_fix")


@dataclass(frozen=True)
class FeatureFamilySpec:
    """Static feature-family contract derived from existing repo paths."""

    name: str
    family: str
    dataset_config: str
    result_relative_path: str | None
    stage_label: str
    claim_scope: str
    fk_mad_alone_promotable: bool
    notes: str


FEATURE_FAMILY_SPECS: tuple[FeatureFamilySpec, ...] = (
    FeatureFamilySpec(
        name="fkmad",
        family="statistical_features",
        dataset_config="configs/data/3w.yaml",
        result_relative_path="fkmad/3w.json",
        stage_label="stage1_fk_mad_baseline",
        claim_scope="fk_mad_alone",
        fk_mad_alone_promotable=True,
        notes="Current trusted local FK-MAD baseline from G002/G003.",
    ),
    FeatureFamilySpec(
        name="random_forest",
        family="statistical_features_reference",
        dataset_config="configs/data/3w.yaml",
        result_relative_path="random_forest/3w.json",
        stage_label="stage2_reference_model",
        claim_scope="reference_not_fk_mad_alone",
        fk_mad_alone_promotable=False,
        notes="Classical statistical-feature reference for plateau context.",
    ),
    FeatureFamilySpec(
        name="wavelet_rf",
        family="wavelet_features",
        dataset_config="configs/data/3w_wavelet.yaml",
        result_relative_path="wavelet_rf/3w.json",
        stage_label="stage2_feature_family_followup",
        claim_scope="wavelet_feature_family_not_fk_mad_alone",
        fk_mad_alone_promotable=False,
        notes="RF on statistical + wavelet-energy feature rows.",
    ),
    FeatureFamilySpec(
        name="wavelet_deeponet",
        family="wavelet_features",
        dataset_config="configs/data/3w_wavelet.yaml",
        result_relative_path="wavelet_deeponet/3w.json",
        stage_label="stage2_feature_family_followup",
        claim_scope="wavelet_feature_family_not_fk_mad_alone",
        fk_mad_alone_promotable=False,
        notes="DeepONet on statistical + wavelet-energy feature rows.",
    ),
    FeatureFamilySpec(
        name="physics_rf",
        family="physics_features",
        dataset_config="configs/data/3w_physics.yaml",
        result_relative_path="physics_rf/3w.json",
        stage_label="stage2_feature_family_followup",
        claim_scope="physics_feature_family_not_fk_mad_alone",
        fk_mad_alone_promotable=False,
        notes="RF on statistical + physics-informed feature columns.",
    ),
    FeatureFamilySpec(
        name="physics_deeponet",
        family="physics_features",
        dataset_config="configs/data/3w_physics.yaml",
        result_relative_path="physics_deeponet/3w.json",
        stage_label="stage2_feature_family_followup",
        claim_scope="physics_feature_family_not_fk_mad_alone",
        fk_mad_alone_promotable=False,
        notes="DeepONet on statistical + physics-informed feature columns.",
    ),
    FeatureFamilySpec(
        name="multiscale_rf",
        family="multiscale_features",
        dataset_config="configs/data/3w_multiscale.yaml",
        result_relative_path="multiscale_rf/3w.json",
        stage_label="planned_feature_family_followup",
        claim_scope="multiscale_feature_family_not_fk_mad_alone",
        fk_mad_alone_promotable=False,
        notes="Registered Stage-2 multiscale RF path; local result may be absent.",
    ),
    FeatureFamilySpec(
        name="multiscale_deeponet",
        family="multiscale_features",
        dataset_config="configs/data/3w_multiscale.yaml",
        result_relative_path="multiscale_deeponet/3w.json",
        stage_label="planned_feature_family_followup",
        claim_scope="multiscale_feature_family_not_fk_mad_alone",
        fk_mad_alone_promotable=False,
        notes="Registered Stage-2 multiscale DeepONet path; local result may be absent.",
    ),
)


def config_summary(config_path: str | Path) -> dict[str, Any]:
    """Return shape and preprocessing metadata from a 3W config file."""
    path = Path(config_path)
    cfg = OmegaConf.load(path)
    preprocessing = OmegaConf.to_container(cfg.data.preprocessing, resolve=True)
    sensor_columns = list(OmegaConf.to_container(cfg.data.sensor_columns, resolve=True))
    feature_scales = list(preprocessing.get("feature_scales", []))
    n_features = cfg.data.get("n_features", None)
    if n_features is None:
        n_features = 14 * len(feature_scales) if feature_scales else 14
    return {
        "config_path": str(path),
        "data_name": str(cfg.data.name),
        "task": str(cfg.data.task),
        "n_classes": int(cfg.data.n_classes),
        "n_sensor_columns": len(sensor_columns),
        "n_features": int(n_features),
        "n_vars": int(cfg.data.get("n_vars", len(sensor_columns))),
        "window_size": int(preprocessing.get("window_size", 0)),
        "window_stride": int(preprocessing.get("window_stride", 0)),
        "wavelet_scales": list(preprocessing.get("wavelet_scales", [])),
        "feature_scales": feature_scales,
        "cache_in_memory": bool(preprocessing.get("cache_in_memory", False)),
    }


def result_summary(result_path: Path) -> dict[str, Any]:
    """Extract comparable scalar fields from an existing result JSON."""
    if not result_path.exists():
        return {
            "available": False,
            "path": str(result_path),
            "reason": "missing_result_json",
        }

    raw = parse_json_value(result_path.read_text())
    if not is_json_object(raw):
        return {
            "available": False,
            "path": str(result_path),
            "reason": "result_root_not_object",
        }
    data = raw
    metrics_value = data.get("test_metrics")
    metrics = metrics_value if is_json_object(metrics_value) else None
    metric_summary: JsonObject = {}
    for key in ("f1_macro", "f1_weighted", "accuracy", "auc_pr", "edr"):
        parsed = read_direct_metric(metrics, key)
        metric_summary[key] = parsed.value
        metric_summary[f"{key}_unavailable_reason"] = parsed.unavailable_reason
    cv_reason = None
    try:
        parsed_cv = parse_cv_aggregate(data.get("cv_aggregate"))
    except (AggregationContractError, MetricUnavailableContractError) as error:
        parsed_cv = None
        cv_reason = f"{error.code}:{error.field}"
    return {
        "available": True,
        "path": str(result_path),
        "n_train": data.get("n_train"),
        "n_test": data.get("n_test"),
        "n_cv_folds": data.get("n_cv_folds"),
        "test_metrics": metric_summary,
        "cv_aggregate": dict(parsed_cv) if parsed_cv is not None else None,
        "cv_aggregate_reason": cv_reason,
        "has_predictions": "test_predictions" in data,
        "has_probabilities": "test_probabilities" in data,
        "has_test_indices": "test_indices" in data,
        "has_split_metadata": "split_metadata" in data,
    }


def build_report(results_root: str | Path = DEFAULT_RESULTS_ROOT) -> dict[str, Any]:
    """Build the full feature-family inventory report."""
    root = Path(results_root)
    variants = []
    baseline_n_test = None
    baseline_path = root / "fkmad/3w.json"
    if baseline_path.exists():
        baseline_n_test = result_summary(baseline_path).get("n_test")

    for spec in FEATURE_FAMILY_SPECS:
        result = (
            result_summary(root / spec.result_relative_path)
            if spec.result_relative_path
            else {"available": False, "reason": "no_result_path"}
        )
        same_test_size = (
            result.get("n_test") == baseline_n_test
            if baseline_n_test is not None and result.get("n_test") is not None
            else None
        )
        protocol_compatibility = (
            "not_proven_without_split_metadata"
            if not result.get("has_split_metadata")
            else "metadata_present"
        )
        variants.append(
            {
                **asdict(spec),
                "config": config_summary(spec.dataset_config),
                "result": result,
                "same_n_test_as_fk_mad_baseline": same_test_size,
                "protocol_compatibility": protocol_compatibility,
            }
        )

    return {
        "report": "fkmad_feature_family_variants",
        "results_root": str(root),
        "stage_policy": {
            "fk_mad_alone_claims": (
                "Only FK-MAD-alone artifacts or validated FK-MAD preprocessing "
                "ablations may support FK-MAD-alone claims."
            ),
            "feature_family_followups": (
                "Wavelet, physics, multiscale, RF, and DeepONet variants are "
                "Stage-2/follow-up evidence unless split metadata and protocol "
                "compatibility are explicitly proven."
            ),
            "headline_claim_guard": "No performance-lift claim before held-out validation.",
        },
        "variants": variants,
    }


def write_report(
    report: dict[str, Any],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    """Write JSON and Markdown report files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "feature_family_variants.json"
    md_path = out_dir / "feature_family_variants.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    md_path.write_text(render_markdown(report))
    return json_path, md_path


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact Markdown report for human review."""
    lines = [
        "# FK-MAD 3W feature-family variant inventory",
        "",
        "## Stage policy",
        "",
        f"- FK-MAD-alone: {report['stage_policy']['fk_mad_alone_claims']}",
        f"- Feature-family follow-ups: {report['stage_policy']['feature_family_followups']}",
        f"- Guard: {report['stage_policy']['headline_claim_guard']}",
        "",
        "## Variants",
        "",
        "| Variant | Family | Stage | Scope | Config shape | Result | Macro-F1 | Protocol note |",
        "|---|---|---|---|---|---|---:|---|",
    ]
    payload = parse_metric_json_object(json.dumps(report))
    variants_value = payload.get("variants")
    variants = variants_value if isinstance(variants_value, list) else []
    for variant_value in variants:
        if not is_json_object(variant_value):
            continue
        variant = variant_value
        cfg_value = variant.get("config")
        cfg = cfg_value if is_json_object(cfg_value) else {}
        result_value = variant.get("result")
        result = result_value if is_json_object(result_value) else {}
        metrics_value = result.get("test_metrics", {})
        metrics = metrics_value if is_json_object(metrics_value) else {}
        macro_f1 = read_direct_metric(metrics, "f1_macro")
        reason = metrics.get("f1_macro_unavailable_reason")
        if macro_f1.value is None and isinstance(reason, str) and reason:
            macro_f1 = MetricAvailability(None, reason)
        macro_f1_text = format_metric(macro_f1)
        shape = f"{cfg['n_features']}×{cfg['n_vars']}"
        if cfg.get("wavelet_scales"):
            shape += f"; wavelet={cfg['wavelet_scales']}"
        if cfg.get("feature_scales"):
            shape += f"; scales={cfg['feature_scales']}"
        result_text = "available" if result.get("available") else result.get("reason", "missing")
        lines.append(
            "| {name} | {family} | {stage_label} | {claim_scope} | {shape} | "
            "{result_text} | {macro_f1_text} | {protocol} |".format(
                name=variant["name"],
                family=variant["family"],
                stage_label=variant["stage_label"],
                claim_scope=variant["claim_scope"],
                shape=shape,
                result_text=result_text,
                macro_f1_text=macro_f1_text,
                protocol=variant["protocol_compatibility"],
            )
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "Wavelet/physics/multiscale/reference rows above are not FK-MAD-alone "
            "claims. Treat them as Stage-2 evidence for plateau-breaking or later "
            "ensemble work unless a later story proves protocol compatibility.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args(argv)

    report = build_report(results_root=args.results_root)
    json_path, md_path = write_report(report, output_dir=args.output_dir)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
