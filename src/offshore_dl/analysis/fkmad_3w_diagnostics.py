"""Generate FK-MAD/3W classification diagnostics from existing result JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from offshore_dl.evaluation.aggregation import (
    MetricAvailability,
    MetricContainerInput,
    format_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import (
    MetricPayload,
    is_json_object,
    parse_metric_json_object,
)

DEFAULT_ARTIFACT = Path("results/pre_fix/fkmad/3w.json")
DEFAULT_OUTPUT_DIR = Path("reports/fkmad_improvement")
DEFAULT_NORMAL_CLASS = 0
DEFAULT_HYDRATE_CLASS = 8


def load_result(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def confusion_from_payload(payload: dict[str, Any]) -> np.ndarray:
    metrics = payload.get("test_metrics", {})
    matrix = metrics.get("confusion_matrix")
    if matrix is not None:
        return np.asarray(matrix, dtype=np.int64)

    targets = np.asarray(payload.get("test_targets", []), dtype=np.int64)
    predictions = np.asarray(payload.get("test_predictions", []), dtype=np.int64)
    if targets.size == 0 or predictions.size == 0:
        raise ValueError("payload must include confusion_matrix or test_targets/test_predictions")
    n_classes = int(max(targets.max(initial=0), predictions.max(initial=0)) + 1)
    out = np.zeros((n_classes, n_classes), dtype=np.int64)
    for target, pred in zip(targets, predictions):
        out[int(target), int(pred)] += 1
    return out


def per_class_metrics(confusion: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cls in range(confusion.shape[0]):
        tp = int(confusion[cls, cls])
        support = int(confusion[cls, :].sum())
        predicted = int(confusion[:, cls].sum())
        fp = predicted - tp
        fn = support - tp
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "class_id": cls,
                "support": support,
                "predicted": predicted,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def top_confusion_pairs(confusion: np.ndarray, *, top_n: int = 15) -> list[dict[str, Any]]:
    total = int(confusion.sum())
    pairs: list[dict[str, Any]] = []
    for true_cls in range(confusion.shape[0]):
        support = int(confusion[true_cls, :].sum())
        for pred_cls in range(confusion.shape[1]):
            if true_cls == pred_cls:
                continue
            count = int(confusion[true_cls, pred_cls])
            if count <= 0:
                continue
            pairs.append(
                {
                    "true_class": true_cls,
                    "predicted_class": pred_cls,
                    "count": count,
                    "share_of_dataset": count / total if total else 0.0,
                    "share_of_true_class": count / support if support else 0.0,
                }
            )
    pairs.sort(key=lambda row: row["count"], reverse=True)
    return pairs[:top_n]


def binary_boundary_slice(
    confusion: np.ndarray,
    *,
    normal_class: int = DEFAULT_NORMAL_CLASS,
    hydrate_class: int = DEFAULT_HYDRATE_CLASS,
) -> dict[str, Any]:
    normal_as_hydrate = int(confusion[normal_class, hydrate_class])
    hydrate_as_normal = int(confusion[hydrate_class, normal_class])
    normal_support = int(confusion[normal_class, :].sum())
    hydrate_support = int(confusion[hydrate_class, :].sum())
    return {
        "normal_class": normal_class,
        "hydrate_class": hydrate_class,
        "normal_as_hydrate": normal_as_hydrate,
        "hydrate_as_normal": hydrate_as_normal,
        "bidirectional_errors": normal_as_hydrate + hydrate_as_normal,
        "normal_support": normal_support,
        "hydrate_support": hydrate_support,
        "normal_to_hydrate_rate": normal_as_hydrate / normal_support if normal_support else 0.0,
        "hydrate_to_normal_rate": hydrate_as_normal / hydrate_support if hydrate_support else 0.0,
    }


def confidence_summary(payload: dict[str, Any]) -> dict[str, Any]:
    probabilities = payload.get("test_probabilities")
    targets = payload.get("test_targets")
    predictions = payload.get("test_predictions")
    if probabilities is None or targets is None:
        return {"available": False, "reason": "missing test_probabilities or test_targets"}

    probs = np.asarray(probabilities, dtype=np.float64)
    y_true = np.asarray(targets, dtype=np.int64)
    if predictions is None:
        y_pred = probs.argmax(axis=1).astype(np.int64)
    else:
        y_pred = np.asarray(predictions, dtype=np.int64)

    max_prob = probs.max(axis=1)
    correct = y_pred == y_true
    incorrect_conf = max_prob[~correct]
    return {
        "available": True,
        "n_samples": int(len(y_true)),
        "accuracy_from_predictions": float(correct.mean()) if len(correct) else 0.0,
        "mean_max_probability": float(max_prob.mean()) if len(max_prob) else 0.0,
        "mean_confidence_correct": float(max_prob[correct].mean()) if correct.any() else None,
        "mean_confidence_incorrect": float(incorrect_conf.mean()) if incorrect_conf.size else None,
        "p90_confidence_incorrect": float(np.quantile(incorrect_conf, 0.9)) if incorrect_conf.size else None,
        "high_confidence_error_count_ge_0_9": int((incorrect_conf >= 0.9).sum()),
    }


def group_breakdown(payload: dict[str, Any]) -> dict[str, Any]:
    groups = payload.get("test_instance_ids") or payload.get("test_groups")
    targets = payload.get("test_targets")
    predictions = payload.get("test_predictions")
    if groups is None or targets is None or predictions is None:
        return {
            "available": False,
            "reason": "result artifact lacks test_instance_ids/test_groups metadata",
        }

    y_true = np.asarray(targets, dtype=np.int64)
    y_pred = np.asarray(predictions, dtype=np.int64)
    group_arr = np.asarray(groups)
    rows = []
    for group in np.unique(group_arr):
        mask = group_arr == group
        rows.append(
            {
                "group": str(group),
                "n_samples": int(mask.sum()),
                "accuracy": float((y_pred[mask] == y_true[mask]).mean()),
            }
        )
    rows.sort(key=lambda row: row["accuracy"])
    return {"available": True, "worst_groups": rows[:20]}


def build_diagnostics(
    payload: dict[str, Any],
    *,
    artifact_path: Path,
    normal_class: int = DEFAULT_NORMAL_CLASS,
    hydrate_class: int = DEFAULT_HYDRATE_CLASS,
) -> dict[str, Any]:
    confusion = confusion_from_payload(payload)
    metrics = parse_metric_json_object(
        json.dumps(payload.get("test_metrics", {}))
    )
    metric_summary: MetricPayload = {}
    for name in ("f1_macro", "f1_weighted", "accuracy", "auc_pr", "edr"):
        parsed = read_direct_metric(metrics, name)
        metric_summary[name] = parsed.value
        metric_summary[f"{name}_unavailable_reason"] = parsed.unavailable_reason
    return {
        "artifact_path": str(artifact_path),
        "metric_summary": metric_summary,
        "n_samples": int(confusion.sum()),
        "per_class": per_class_metrics(confusion),
        "top_confusion_pairs": top_confusion_pairs(confusion),
        "normal_hydrate_slice": binary_boundary_slice(
            confusion,
            normal_class=normal_class,
            hydrate_class=hydrate_class,
        ),
        "confidence_summary": confidence_summary(payload),
        "group_breakdown": group_breakdown(payload),
    }


def fmt_float(value: MetricContainerInput) -> str:
    return format_metric(read_direct_metric({"metric": value}, "metric"))


def write_markdown(diag: dict[str, Any], path: Path) -> None:
    typed_diag = parse_metric_json_object(json.dumps(diag))
    lines = [
        "# FK-MAD 3W Diagnostics",
        "",
        f"Artifact: `{typed_diag['artifact_path']}`",
        "",
        "## Metric summary",
        "",
    ]
    metric_summary_value = typed_diag.get("metric_summary")
    metric_summary = (
        metric_summary_value if is_json_object(metric_summary_value) else {}
    )
    for key in ("f1_macro", "f1_weighted", "accuracy", "auc_pr", "edr"):
        parsed = read_direct_metric(metric_summary, key)
        reason = metric_summary.get(f"{key}_unavailable_reason")
        if parsed.value is None and isinstance(reason, str) and reason:
            parsed = MetricAvailability(None, reason)
        lines.append(f"- {key}: {format_metric(parsed)}")
    lines.extend(
        [
            f"- n_samples: {typed_diag['n_samples']}",
            "",
            "## Worst per-class F1",
            "",
            "| Class | Support | Precision | Recall | F1 | False negatives | False positives |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    per_class_value = typed_diag.get("per_class")
    per_class = (
        [item for item in per_class_value if is_json_object(item)]
        if isinstance(per_class_value, list)
        else []
    )
    for row in sorted(
        per_class,
        key=lambda item: (
            value
            if (value := read_direct_metric(item, "f1").value) is not None
            else float("inf")
        ),
    )[:10]:
        lines.append(
            f"| {row['class_id']} | {row['support']} | {fmt_float(row['precision'])} | "
            f"{fmt_float(row['recall'])} | {fmt_float(row['f1'])} | "
            f"{row['false_negative']} | {row['false_positive']} |"
        )
    lines.extend(
        [
            "",
            "## Top confusion pairs",
            "",
            "| True class | Predicted class | Count | Share of true class |",
            "|---:|---:|---:|---:|",
        ]
    )
    top_pairs_value = typed_diag.get("top_confusion_pairs")
    top_pairs = (
        [item for item in top_pairs_value if is_json_object(item)]
        if isinstance(top_pairs_value, list)
        else []
    )
    for row in top_pairs:
        lines.append(
            f"| {row['true_class']} | {row['predicted_class']} | {row['count']} | "
            f"{fmt_float(row['share_of_true_class'])} |"
        )
    nh_value = typed_diag.get("normal_hydrate_slice")
    nh = (
        nh_value if is_json_object(nh_value) else {}
    )
    lines.extend(
        [
            "",
            "## Normal ↔ Hydrate boundary slice",
            "",
            f"- normal_class: {nh['normal_class']}",
            f"- hydrate_class: {nh['hydrate_class']}",
            f"- normal_as_hydrate: {nh['normal_as_hydrate']}",
            f"- hydrate_as_normal: {nh['hydrate_as_normal']}",
            f"- bidirectional_errors: {nh['bidirectional_errors']}",
            f"- normal_to_hydrate_rate: {fmt_float(nh['normal_to_hydrate_rate'])}",
            f"- hydrate_to_normal_rate: {fmt_float(nh['hydrate_to_normal_rate'])}",
            "",
            "## Confidence summary",
            "",
        ]
    )
    confidence_value = typed_diag.get("confidence_summary")
    confidence = confidence_value if is_json_object(confidence_value) else {}
    for key, value in confidence.items():
        lines.append(f"- {key}: {fmt_float(value) if isinstance(value, float) else value}")
    lines.extend(["", "## Per-group breakdown", ""])
    group_breakdown_value = typed_diag.get("group_breakdown")
    gb = group_breakdown_value if is_json_object(group_breakdown_value) else {}
    if gb.get("available"):
        lines.append("Worst groups are available in the JSON diagnostics.")
    else:
        lines.append(f"Unavailable: {gb.get('reason')}")
    path.write_text("\n".join(lines) + "\n")


def write_diagnostics(
    artifact: Path,
    output_dir: Path,
    *,
    normal_class: int = DEFAULT_NORMAL_CLASS,
    hydrate_class: int = DEFAULT_HYDRATE_CLASS,
    stem: str = "fkmad_feature_pre_fix_diagnostics",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = load_result(artifact)
    diag = build_diagnostics(
        payload,
        artifact_path=artifact,
        normal_class=normal_class,
        hydrate_class=hydrate_class,
    )
    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"
    json_path.write_text(json.dumps(diag, indent=2, sort_keys=True, allow_nan=False))
    write_markdown(diag, md_path)
    diag["json_path"] = str(json_path)
    diag["markdown_path"] = str(md_path)
    return diag


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--normal-class", type=int, default=DEFAULT_NORMAL_CLASS)
    parser.add_argument("--hydrate-class", type=int, default=DEFAULT_HYDRATE_CLASS)
    parser.add_argument("--stem", default="fkmad_feature_pre_fix_diagnostics")
    args = parser.parse_args(argv)

    diag = write_diagnostics(
        Path(args.artifact),
        Path(args.output_dir),
        normal_class=args.normal_class,
        hydrate_class=args.hydrate_class,
        stem=args.stem,
    )
    print(f"Diagnostics JSON: {diag['json_path']}")
    print(f"Diagnostics Markdown: {diag['markdown_path']}")
    print(
        "Normal-Hydrate bidirectional errors: "
        f"{diag['normal_hydrate_slice']['bidirectional_errors']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
