"""Confirmatory evidence aggregation for FK-MAD A0 multi-seed validation.

This module is intentionally narrow: it consumes already-produced fixed-param
FK-MAD seed artifacts and decides whether the A0 candidate is promotable under
the existing 3W classification protocol.  It does not launch training and does
not change benchmark definitions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any, Final

import numpy as np

from offshore_dl.utils.serialization import make_serializable


DEFAULT_REPORT_DIR: Final = Path("reports/fkmad_improvement")
DEFAULT_REPORT_STEM: Final = "fkmad_a0_confirmatory_multiseed"
REPORT_STEM_CHARS: Final = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)
NORMAL_LABEL = 0
HYDRATE_LABEL = 8


@dataclass(frozen=True)
class PromotionGate:
    """Thresholds for A0 confirmation."""

    minimum_seeds: int = 5
    required_wins: int = 4
    allowed_negative_outlier: float = -0.005


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON object from ``path``."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        msg = f"Expected JSON object at {path}"
        raise ValueError(msg)
    return data


def sha256_file(path: str | Path) -> str:
    """Return a SHA256 checksum for provenance."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_report_stem(report_stem: str) -> str:
    stem = report_stem.strip()
    if not stem:
        msg = "report_stem must be non-empty"
        raise ValueError(msg)
    if any(char not in REPORT_STEM_CHARS for char in stem):
        msg = "report_stem must contain only letters, numbers, hyphens, or underscores"
        raise ValueError(msg)
    return stem


def seed_result_path(output_dir: str | Path, campaign_id: str, seed: int) -> Path:
    """Return the canonical fixed-parameter result path for one seed."""
    return Path(output_dir) / "3w" / campaign_id / f"seed_{int(seed)}" / "fkmad.json"


def _nonempty_mapping(value: Any) -> bool:
    return isinstance(value, dict) and bool(value)


def _split_metadata(data: dict[str, Any]) -> dict[str, Any]:
    meta = data.get("split_metadata")
    if _nonempty_mapping(meta):
        return dict(meta)
    return {
        key: data.get(key)
        for key in ("n_train", "n_test", "n_cv_folds")
        if data.get(key) is not None
    }


def trusted_fkmad_baseline(baseline_report: str | Path) -> dict[str, Any]:
    """Return the trusted FK-MAD held-out baseline from an inventory report."""
    report = load_json(baseline_report)
    for artifact in report.get("artifacts", []):
        if (
            artifact.get("valid_direct_heldout_baseline")
            and artifact.get("name") == "fkmad_feature_pre_fix"
        ):
            return dict(artifact)
    msg = f"No trusted fkmad_feature_pre_fix baseline found in {baseline_report}"
    raise ValueError(msg)


def per_class_from_confusion(test_metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive per-class precision/recall/F1/support from a confusion matrix."""
    cm = np.asarray(test_metrics.get("confusion_matrix"), dtype=np.int64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        return []
    labels = test_metrics.get("class_labels") or list(range(cm.shape[0]))
    if len(labels) != cm.shape[0]:
        labels = list(range(cm.shape[0]))

    rows = cm.sum(axis=1)
    cols = cm.sum(axis=0)
    diag = np.diag(cm)
    out: list[dict[str, Any]] = []
    for idx, label in enumerate(labels):
        precision = float(diag[idx] / cols[idx]) if cols[idx] else 0.0
        recall = float(diag[idx] / rows[idx]) if rows[idx] else 0.0
        f1 = (
            float(2 * precision * recall / (precision + recall))
            if precision + recall
            else 0.0
        )
        out.append(
            {
                "class_id": int(label),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(rows[idx]),
            }
        )
    return out


def normal_hydrate_errors(test_metrics: dict[str, Any]) -> dict[str, Any]:
    """Return Normal↔Hydrate confusion counts from classification metrics."""
    raw_cm = test_metrics.get("confusion_matrix")
    raw_labels = test_metrics.get("class_labels")
    if raw_cm is None or not raw_labels:
        return {
            "normal_label": NORMAL_LABEL,
            "hydrate_label": HYDRATE_LABEL,
            "normal_as_hydrate": None,
            "hydrate_as_normal": None,
            "bidirectional_errors": None,
            "reason": "missing_confusion_matrix_or_labels",
        }
    try:
        cm = np.asarray(raw_cm, dtype=np.int64)
        labels = [int(value) for value in raw_labels]
    except (TypeError, ValueError):
        return {
            "normal_label": NORMAL_LABEL,
            "hydrate_label": HYDRATE_LABEL,
            "normal_as_hydrate": None,
            "hydrate_as_normal": None,
            "bidirectional_errors": None,
            "reason": "missing_confusion_matrix_or_labels",
        }
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or not labels:
        return {
            "normal_label": NORMAL_LABEL,
            "hydrate_label": HYDRATE_LABEL,
            "normal_as_hydrate": None,
            "hydrate_as_normal": None,
            "bidirectional_errors": None,
            "reason": "missing_confusion_matrix_or_labels",
        }
    if NORMAL_LABEL not in labels or HYDRATE_LABEL not in labels:
        return {
            "normal_label": NORMAL_LABEL,
            "hydrate_label": HYDRATE_LABEL,
            "normal_as_hydrate": None,
            "hydrate_as_normal": None,
            "bidirectional_errors": None,
            "reason": "normal_or_hydrate_label_absent",
        }

    normal_idx = labels.index(NORMAL_LABEL)
    hydrate_idx = labels.index(HYDRATE_LABEL)
    normal_as_hydrate = int(cm[normal_idx, hydrate_idx])
    hydrate_as_normal = int(cm[hydrate_idx, normal_idx])
    normal_support = int(cm[normal_idx].sum())
    hydrate_support = int(cm[hydrate_idx].sum())
    return {
        "normal_label": NORMAL_LABEL,
        "hydrate_label": HYDRATE_LABEL,
        "normal_as_hydrate": normal_as_hydrate,
        "hydrate_as_normal": hydrate_as_normal,
        "bidirectional_errors": normal_as_hydrate + hydrate_as_normal,
        "normal_support": normal_support,
        "hydrate_support": hydrate_support,
        "normal_to_hydrate_rate": (
            normal_as_hydrate / normal_support if normal_support else 0.0
        ),
        "hydrate_to_normal_rate": (
            hydrate_as_normal / hydrate_support if hydrate_support else 0.0
        ),
    }


def validate_seed_result(
    data: dict[str, Any] | None,
    *,
    source_result: str | Path,
    source_best_params: dict[str, Any],
    expected_seed: int | None = None,
) -> tuple[bool, list[str]]:
    """Validate one fixed-parameter seed artifact."""
    if data is None:
        return False, ["missing_or_invalid_json"]
    reasons: list[str] = []

    hpo = data.get("hpo")
    if not _nonempty_mapping(hpo):
        reasons.append("missing_hpo")
    elif hpo.get("best_params") != source_best_params:
        reasons.append("hpo.best_params_mismatch")

    fixed = data.get("fixed_param_evaluation")
    if not _nonempty_mapping(fixed):
        reasons.append("missing_fixed_param_evaluation")
    else:
        if fixed.get("source_result") != str(source_result):
            reasons.append("source_result_mismatch")
        if expected_seed is not None:
            try:
                actual_seed = int(fixed.get("seed", -1))
            except (TypeError, ValueError):
                actual_seed = -1
            if actual_seed != int(expected_seed):
                reasons.append("seed_mismatch")
        if fixed.get("mode") != "fixed_params_confirmatory":
            reasons.append("mode_not_fixed_params_confirmatory")

    test_metrics = data.get("test_metrics")
    if not _nonempty_mapping(test_metrics):
        reasons.append("missing_test_metrics")
    elif test_metrics.get("f1_macro") is None:
        reasons.append("missing_test_metrics.f1_macro")

    if not _nonempty_mapping(data.get("cv_aggregate")):
        reasons.append("missing_cv_aggregate")

    meta = _split_metadata(data)
    for key in ("n_train", "n_test", "n_cv_folds"):
        if meta.get(key) is None:
            reasons.append(f"missing_split_metadata.{key}")

    if data.get("status") == "error":
        reasons.append("status_error")

    return not reasons, reasons


def _metric_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "median": None,
        }
    return {
        "count": len(values),
        "mean": float(mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
        "median": float(median(values)),
    }


def _promotion_decision(
    *,
    f1_values: list[float],
    baseline_f1: float,
    gate: PromotionGate,
) -> dict[str, Any]:
    if not f1_values:
        return {
            "decision": "unstable_candidate",
            "reason": "no_valid_seed_metrics",
            "passes_gate": False,
        }

    deltas = [value - baseline_f1 for value in f1_values]
    win_count = sum(value > baseline_f1 for value in f1_values)
    stats = _metric_stats(f1_values)
    enough_seeds = len(f1_values) >= gate.minimum_seeds
    required_wins = gate.required_wins if enough_seeds else gate.minimum_seeds
    passes = (
        enough_seeds
        and stats["mean"] is not None
        and stats["median"] is not None
        and stats["mean"] > baseline_f1
        and stats["median"] > baseline_f1
        and win_count >= required_wins
        and min(deltas) >= gate.allowed_negative_outlier
    )
    if passes:
        decision = "promote_candidate"
        reason = "multi_seed_gate_passed"
    elif stats["mean"] is not None and stats["median"] is not None and (
        stats["mean"] < baseline_f1 and stats["median"] < baseline_f1
    ):
        decision = "reject_candidate"
        reason = "mean_and_median_below_baseline"
    else:
        decision = "unstable_candidate"
        reason = "multi_seed_gate_failed_or_insufficient_seeds"

    return {
        "decision": decision,
        "reason": reason,
        "passes_gate": passes,
        "baseline_f1_macro": baseline_f1,
        "win_count": int(win_count),
        "required_wins": int(required_wins),
        "minimum_seeds": gate.minimum_seeds,
        "allowed_negative_outlier": gate.allowed_negative_outlier,
        "deltas_vs_baseline": [float(delta) for delta in deltas],
    }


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
                "split_metadata": _split_metadata(data) if isinstance(data, dict) else {},
                "per_class": per_class_from_confusion(test_metrics),
                "normal_hydrate_errors": normal_hydrate_errors(test_metrics),
            }
        )

    baseline_f1 = float(baseline["test_f1_macro"])
    decision = _promotion_decision(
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
        "source_split_metadata": _split_metadata(source),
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
            "f1_macro": _metric_stats(f1_values),
            "accuracy": _metric_stats(accuracy_values),
            "auc_pr": _metric_stats(auc_pr_values),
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
                    report.get("source_split_metadata", {}).get("n_test"),
                    digits=0,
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
    json_path.write_text(json.dumps(make_serializable(report), indent=2, sort_keys=True))
    md_path.write_text(render_markdown(report))
    return {"json": str(json_path), "markdown": str(md_path)}
