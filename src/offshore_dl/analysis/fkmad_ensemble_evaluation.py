"""Evaluate split-aligned FK-MAD-containing 3W probability ensembles.

The evaluator only averages probabilities when every member has identical
held-out targets and compatible probability shapes.  Results are labeled as
ensemble evidence, never as FK-MAD-alone performance.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from offshore_dl.evaluation.aggregation import (
    format_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_metric_json_object,
)

DEFAULT_RESULTS_ROOT = Path("results/pre_fix")
DEFAULT_OUTPUT_DIR = Path("reports/fkmad_improvement")
DEFAULT_RESULT_PATHS = {
    "fkmad": "fkmad/3w.json",
    "random_forest": "random_forest/3w.json",
    "wavelet_rf": "wavelet_rf/3w.json",
    "physics_rf": "physics_rf/3w.json",
    "wavelet_deeponet": "wavelet_deeponet/3w.json",
    "physics_deeponet": "physics_deeponet/3w.json",
}
DEFAULT_ENSEMBLES = (
    ("fkmad", "random_forest"),
    ("fkmad", "wavelet_rf"),
    ("fkmad", "physics_rf"),
    ("fkmad", "wavelet_deeponet"),
    ("fkmad", "physics_deeponet"),
    ("fkmad", "wavelet_rf", "physics_rf"),
    ("fkmad", "random_forest", "wavelet_rf", "physics_rf"),
)


@dataclass(frozen=True)
class PredictionArtifact:
    name: str
    path: str
    targets: np.ndarray
    probabilities: np.ndarray


def load_prediction_artifact(name: str, path: str | Path) -> PredictionArtifact:
    """Load one result JSON with held-out targets and class probabilities."""
    result_path = Path(path)
    data = json.loads(result_path.read_text())
    if "test_targets" not in data or "test_probabilities" not in data:
        msg = f"{result_path} lacks test_targets/test_probabilities"
        raise ValueError(msg)
    targets = np.asarray(data["test_targets"], dtype=np.int64)
    probabilities = np.asarray(data["test_probabilities"], dtype=np.float64)
    if probabilities.ndim != 2:
        msg = f"{result_path} probabilities must be 2D, got {probabilities.shape}"
        raise ValueError(msg)
    if len(targets) != probabilities.shape[0]:
        msg = (
            f"{result_path} target/probability length mismatch: "
            f"{len(targets)} vs {probabilities.shape[0]}"
        )
        raise ValueError(msg)
    return PredictionArtifact(
        name=name,
        path=str(result_path),
        targets=targets,
        probabilities=probabilities,
    )


def _normal_hydrate_slice(
    targets: np.ndarray,
    predictions: np.ndarray,
    *,
    normal_label: int = 0,
    hydrate_label: int = 8,
) -> dict[str, int]:
    normal_as_hydrate = int(
        np.sum((targets == normal_label) & (predictions == hydrate_label))
    )
    hydrate_as_normal = int(
        np.sum((targets == hydrate_label) & (predictions == normal_label))
    )
    return {
        "normal_label": normal_label,
        "hydrate_label": hydrate_label,
        "normal_as_hydrate": normal_as_hydrate,
        "hydrate_as_normal": hydrate_as_normal,
        "bidirectional_errors": normal_as_hydrate + hydrate_as_normal,
    }


def evaluate_probabilities(
    targets: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    """Compute classification metrics from held-out probabilities."""
    predictions = probabilities.argmax(axis=1)
    labels = sorted(int(label) for label in np.unique(targets))
    per_class = f1_score(
        targets,
        predictions,
        labels=labels,
        average=None,
        zero_division=0,
    )
    return {
        "f1_macro": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "f1_weighted": float(
            f1_score(targets, predictions, average="weighted", zero_division=0)
        ),
        "accuracy": float(accuracy_score(targets, predictions)),
        "per_class_f1": {
            str(label): float(score) for label, score in zip(labels, per_class, strict=True)
        },
        "normal_hydrate_slice": _normal_hydrate_slice(targets, predictions),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=labels).tolist(),
    }


def _assert_aligned(artifacts: list[PredictionArtifact]) -> np.ndarray:
    if not artifacts:
        msg = "At least one prediction artifact is required"
        raise ValueError(msg)
    base = artifacts[0]
    for artifact in artifacts[1:]:
        if not np.array_equal(base.targets, artifact.targets):
            msg = f"Targets are not split-aligned: {base.name} vs {artifact.name}"
            raise ValueError(msg)
        if base.probabilities.shape != artifact.probabilities.shape:
            msg = (
                f"Probability shapes differ: {base.name} {base.probabilities.shape} "
                f"vs {artifact.name} {artifact.probabilities.shape}"
            )
            raise ValueError(msg)
    return base.targets


def evaluate_ensemble(
    artifacts: list[PredictionArtifact],
    *,
    weights: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate a split-aligned probability-average ensemble."""
    targets = _assert_aligned(artifacts)
    if weights is None:
        normalized_weights = np.full(len(artifacts), 1.0 / len(artifacts))
    else:
        normalized_weights = np.asarray(weights, dtype=np.float64)
        if normalized_weights.shape != (len(artifacts),):
            msg = "weights length must match artifacts"
            raise ValueError(msg)
        total = float(normalized_weights.sum())
        if total <= 0:
            msg = "weights must sum to a positive value"
            raise ValueError(msg)
        normalized_weights = normalized_weights / total
    stacked = np.stack([artifact.probabilities for artifact in artifacts], axis=0)
    probabilities = np.tensordot(normalized_weights, stacked, axes=(0, 0))
    metrics = evaluate_probabilities(targets, probabilities)
    return {
        "members": [artifact.name for artifact in artifacts],
        "weights": [float(weight) for weight in normalized_weights],
        "metrics": metrics,
        "n_test": int(len(targets)),
        "claim_scope": "fk_mad_containing_ensemble_not_fk_mad_alone",
    }


def build_report(
    results_root: str | Path = DEFAULT_RESULTS_ROOT,
    *,
    ensemble_specs: tuple[tuple[str, ...], ...] = DEFAULT_ENSEMBLES,
) -> dict[str, Any]:
    """Evaluate default FK-MAD-containing ensembles from local result JSONs."""
    root = Path(results_root)
    artifacts = {
        name: load_prediction_artifact(name, root / rel_path)
        for name, rel_path in DEFAULT_RESULT_PATHS.items()
        if (root / rel_path).exists()
    }
    if "fkmad" not in artifacts:
        msg = "FK-MAD baseline artifact is required for ensemble comparison"
        raise ValueError(msg)

    baseline_metrics = evaluate_probabilities(
        artifacts["fkmad"].targets,
        artifacts["fkmad"].probabilities,
    )
    single_models = {
        name: evaluate_probabilities(artifact.targets, artifact.probabilities)
        for name, artifact in artifacts.items()
    }
    ensembles: list[JsonObject] = []
    for spec in ensemble_specs:
        if "fkmad" not in spec or any(name not in artifacts for name in spec):
            continue
        ensemble = evaluate_ensemble([artifacts[name] for name in spec])
        ensemble["delta_vs_fkmad"] = {
            "f1_macro": ensemble["metrics"]["f1_macro"] - baseline_metrics["f1_macro"],
            "accuracy": ensemble["metrics"]["accuracy"] - baseline_metrics["accuracy"],
            "normal_hydrate_bidirectional_errors": (
                ensemble["metrics"]["normal_hydrate_slice"]["bidirectional_errors"]
                - baseline_metrics["normal_hydrate_slice"]["bidirectional_errors"]
            ),
        }
        ensembles.append(ensemble)
    ranked_ensembles: list[tuple[float, JsonObject]] = []
    for item in ensembles:
        metrics_value = item.get("metrics")
        metrics = metrics_value if is_json_object(metrics_value) else None
        score = read_direct_metric(metrics, "f1_macro")
        if score.value is not None:
            ranked_ensembles.append((score.value, item))
    ensembles = [
        item
        for _, item in sorted(
            ranked_ensembles,
            key=lambda ranked: ranked[0],
            reverse=True,
        )
    ]
    return {
        "report": "fkmad_ensemble_evaluation",
        "results_root": str(root),
        "baseline": {
            "name": "fkmad",
            "metrics": baseline_metrics,
            "n_test": int(len(artifacts["fkmad"].targets)),
            "claim_scope": "fk_mad_alone_baseline",
        },
        "single_models": single_models,
        "ensembles": ensembles,
        "claim_boundary": (
            "Rows under ensembles are FK-MAD-containing ensemble evidence, not "
            "FK-MAD-alone claims. Promote only after held-out validation and "
            "split/protocol compatibility review."
        ),
    }


def write_report(
    report: dict[str, Any],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "fkmad_ensemble_evaluation.json"
    md_path = out_dir / "fkmad_ensemble_evaluation.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    md_path.write_text(render_markdown(report))
    return json_path, md_path


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# FK-MAD-containing ensemble evaluation",
        "",
        f"Claim boundary: {report['claim_boundary']}",
        "",
        "## Baseline",
        "",
        "| Model | Macro-F1 | Accuracy | Normal↔Hydrate errors |",
        "|---|---:|---:|---:|",
    ]
    baseline = report["baseline"]
    baseline_metrics = baseline["metrics"]
    baseline_metric_payload = parse_metric_json_object(json.dumps(baseline_metrics))
    lines.append(
        "| {name} | {f1} | {acc} | {nh} |".format(
            name=baseline["name"],
            f1=format_metric(read_direct_metric(baseline_metric_payload, "f1_macro")),
            acc=format_metric(read_direct_metric(baseline_metric_payload, "accuracy")),
            nh=baseline_metrics["normal_hydrate_slice"]["bidirectional_errors"],
        )
    )
    lines.extend(
        [
            "",
            "## FK-MAD-containing ensembles",
            "",
            "| Members | Macro-F1 | Δ Macro-F1 vs FK-MAD | Accuracy | Δ Normal↔Hydrate errors | Scope |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for ensemble in report["ensembles"]:
        metrics = ensemble["metrics"]
        delta = ensemble["delta_vs_fkmad"]
        metric_payload = parse_metric_json_object(json.dumps(metrics))
        delta_payload = parse_metric_json_object(json.dumps(delta))
        lines.append(
            "| {members} | {f1} | {df1} | {acc} | {dnh} | {scope} |".format(
                members=" + ".join(ensemble["members"]),
                f1=format_metric(read_direct_metric(metric_payload, "f1_macro")),
                df1=format_metric(read_direct_metric(delta_payload, "f1_macro")),
                acc=format_metric(read_direct_metric(metric_payload, "accuracy")),
                dnh=format_metric(
                    read_direct_metric(
                        delta_payload, "normal_hydrate_bidirectional_errors"
                    ),
                    precision=0,
                ),
                scope=ensemble["claim_scope"],
            )
        )
    lines.append("")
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
