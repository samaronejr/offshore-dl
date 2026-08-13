"""Metric derivation helpers for FK-MAD confirmatory reports."""

from __future__ import annotations

from statistics import median
from typing import Any

import numpy as np

from offshore_dl.evaluation.scalar_metric import stable_scalar_summary


NORMAL_LABEL = 0
HYDRATE_LABEL = 8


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


def _missing_normal_hydrate(reason: str) -> dict[str, Any]:
    return {
        "normal_label": NORMAL_LABEL,
        "hydrate_label": HYDRATE_LABEL,
        "normal_as_hydrate": None,
        "hydrate_as_normal": None,
        "bidirectional_errors": None,
        "reason": reason,
    }


def normal_hydrate_errors(test_metrics: dict[str, Any]) -> dict[str, Any]:
    """Return Normal↔Hydrate confusion counts from classification metrics."""
    raw_cm = test_metrics.get("confusion_matrix")
    raw_labels = test_metrics.get("class_labels")
    if raw_cm is None or not raw_labels:
        return _missing_normal_hydrate("missing_confusion_matrix_or_labels")
    try:
        cm = np.asarray(raw_cm, dtype=np.int64)
        labels = [int(value) for value in raw_labels]
    except (TypeError, ValueError):
        return _missing_normal_hydrate("missing_confusion_matrix_or_labels")
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or not labels:
        return _missing_normal_hydrate("missing_confusion_matrix_or_labels")
    if NORMAL_LABEL not in labels or HYDRATE_LABEL not in labels:
        return _missing_normal_hydrate("normal_or_hydrate_label_absent")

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


def metric_stats(values: list[float]) -> dict[str, float | int | str | None]:
    summary = stable_scalar_summary(values)
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "median": None,
            "unavailable_reason": summary.unavailable_reason,
        }
    return {
        "count": len(values),
        "mean": summary.mean,
        "std": summary.std,
        "min": float(min(values)),
        "max": float(max(values)),
        "median": float(median(values)),
        "unavailable_reason": summary.unavailable_reason,
    }
