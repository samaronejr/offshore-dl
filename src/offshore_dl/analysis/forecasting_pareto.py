"""Pareto promotion guardrails for forecasting preprocessing campaigns."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from offshore_dl.utils.campaign import VALID_EVALUATION_TRACKS

LOWER_IS_BETTER = ("mae", "rmse", "mase")
HIGHER_IS_BETTER = ("r2", "r2_prod")
REQUIRED_ALL_PERIOD_METRICS = LOWER_IS_BETTER
DEFAULT_PRESERVE_RTOL = 0.001
DEFAULT_PRESERVE_ATOL = 1e-6


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    baseline: float
    candidate: float
    preserved: bool


def validate_evaluation_track(track: str) -> str:
    """Validate and return one of the exact campaign track names."""
    if track not in VALID_EVALUATION_TRACKS:
        msg = f"evaluation_track must be one of {VALID_EVALUATION_TRACKS}, got {track!r}"
        raise ValueError(msg)
    return track


def _finite(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _tolerance(baseline: float, *, rtol: float, atol: float) -> float:
    return max(float(atol), float(rtol) * abs(float(baseline)))


def metric_preserved(
    metric: str,
    baseline,
    candidate,
    *,
    rtol: float = DEFAULT_PRESERVE_RTOL,
    atol: float = DEFAULT_PRESERVE_ATOL,
) -> bool:
    """Return whether candidate preserves/improves a baseline metric."""
    if not _finite(baseline) or not _finite(candidate):
        return False
    baseline = float(baseline)
    candidate = float(candidate)
    tol = _tolerance(baseline, rtol=rtol, atol=atol)
    if metric in LOWER_IS_BETTER:
        return candidate <= baseline + tol
    if metric in HIGHER_IS_BETTER:
        return candidate >= baseline - tol
    msg = f"Unknown forecasting Pareto metric: {metric!r}"
    raise ValueError(msg)


def _metric_comparisons(
    baseline: pd.Series,
    candidate: pd.Series,
    metrics: Iterable[str],
    *,
    rtol: float,
    atol: float,
) -> list[MetricComparison]:
    comparisons: list[MetricComparison] = []
    for metric in metrics:
        if metric not in baseline or metric not in candidate:
            continue
        if not _finite(baseline.get(metric)) or not _finite(candidate.get(metric)):
            continue
        comparisons.append(
            MetricComparison(
                metric=metric,
                baseline=float(baseline.get(metric)),
                candidate=float(candidate.get(metric)),
                preserved=metric_preserved(
                    metric,
                    baseline.get(metric),
                    candidate.get(metric),
                    rtol=rtol,
                    atol=atol,
                ),
            )
        )
    return comparisons


def _single_track_row(group: pd.DataFrame, track: str) -> tuple[pd.Series | None, bool]:
    subset = group[group["evaluation_track"] == validate_evaluation_track(track)]
    if subset.empty:
        return None, False
    if len(subset) > 1:
        return None, True
    return subset.iloc[0], False


def pareto_campaign_summary(
    rows: pd.DataFrame,
    *,
    baseline_profile: str = "A0_current_baseline",
    scenario_columns: tuple[str, ...] = ("dataset", "horizon", "mode", "well", "model"),
    rtol: float = DEFAULT_PRESERVE_RTOL,
    atol: float = DEFAULT_PRESERVE_ATOL,
) -> pd.DataFrame:
    """Classify campaign profiles without cross-track cherry-picking.

    Promotion requires an ``all_period`` candidate row that preserves/improves
    all finite required all-period metrics against the matching baseline row.
    Productive-filtered-only gains are marked ``diagnostic_only`` and never
    promoted.
    """
    if rows.empty:
        return pd.DataFrame()

    records: list[dict] = []
    rows = rows.copy()
    for column in ("campaign_id", "preprocessing_profile", "evaluation_track"):
        if column not in rows:
            rows[column] = ""
    if "well" not in rows:
        rows["well"] = ""
    rows["campaign_id"] = rows["campaign_id"].fillna("").astype(str)
    rows["well"] = rows["well"].fillna("")
    rows["evaluation_track"] = rows["evaluation_track"].fillna("").astype(str)
    rows = rows[rows["evaluation_track"].ne("")]
    if rows.empty:
        return pd.DataFrame()
    for track in rows["evaluation_track"].dropna().unique():
        validate_evaluation_track(str(track))

    baseline_rows = rows[
        (rows["preprocessing_profile"] == baseline_profile)
        & (rows["evaluation_track"] == "all_period")
    ]
    candidate_rows = rows[rows["preprocessing_profile"] != baseline_profile]

    grouped_candidates = candidate_rows.groupby(
        ["campaign_id", *scenario_columns, "preprocessing_profile"],
        dropna=False,
    )
    for key, group in grouped_candidates:
        key_values = dict(
            zip(["campaign_id", *scenario_columns, "preprocessing_profile"], key, strict=False)
        )
        scenario_filter = np.ones(len(baseline_rows), dtype=bool)
        scenario_filter &= baseline_rows["campaign_id"].fillna("").astype(str).eq(
            str(key_values["campaign_id"])
        )
        for col in scenario_columns:
            scenario_filter &= baseline_rows[col].fillna("").astype(str).eq(
                str(key_values[col])
            )
        baseline, duplicate_baseline = _single_track_row(
            baseline_rows[scenario_filter], "all_period"
        )
        candidate_all, duplicate_all = _single_track_row(group, "all_period")
        candidate_prod, duplicate_prod = _single_track_row(group, "productive_filtered")
        duplicate_tracks = [
            name
            for name, duplicate in (
                ("baseline_all_period", duplicate_baseline),
                ("candidate_all_period", duplicate_all),
                ("candidate_productive_filtered", duplicate_prod),
            )
            if duplicate
        ]

        status = "incomplete"
        reason = "missing all_period baseline or candidate"
        all_period_regressions: list[str] = []
        productive_regressions: list[str] = []

        if duplicate_tracks:
            reason = (
                "duplicate artifacts for exact campaign/scenario/profile/track; "
                "deduplicate before Pareto classification"
            )
        elif baseline is not None and candidate_all is not None:
            comparisons = _metric_comparisons(
                baseline,
                candidate_all,
                REQUIRED_ALL_PERIOD_METRICS + HIGHER_IS_BETTER,
                rtol=rtol,
                atol=atol,
            )
            all_period_regressions = [
                comparison.metric for comparison in comparisons if not comparison.preserved
            ]
            required_seen = {c.metric for c in comparisons} & set(REQUIRED_ALL_PERIOD_METRICS)
            required_ok = set(REQUIRED_ALL_PERIOD_METRICS).issubset(required_seen) and not (
                set(all_period_regressions) & set(REQUIRED_ALL_PERIOD_METRICS)
            )
            if required_ok and not all_period_regressions:
                status = "promote"
                reason = "all_period metrics preserve or improve baseline"
            elif candidate_prod is not None:
                status = "diagnostic_only"
                reason = "productive_filtered evidence cannot override all_period regression"
            else:
                status = "reject"
                reason = "all_period metrics regress or are incomplete"

        if baseline is not None and candidate_prod is not None:
            prod_comparisons = _metric_comparisons(
                baseline,
                candidate_prod,
                LOWER_IS_BETTER + HIGHER_IS_BETTER,
                rtol=rtol,
                atol=atol,
            )
            productive_regressions = [
                comparison.metric for comparison in prod_comparisons if not comparison.preserved
            ]
            if status == "promote" and productive_regressions:
                status = "reject"
                reason = "productive_filtered diagnostics materially regress"
            elif status == "incomplete":
                status = "diagnostic_only"
                reason = "productive_filtered row exists but matching all_period gate is missing"

        records.append(
            {
                **key_values,
                "status": status,
                "reason": reason,
                "all_period_regressions": ",".join(all_period_regressions),
                "productive_regressions": ",".join(productive_regressions),
                "duplicate_tracks": ",".join(duplicate_tracks),
                "preserve_rtol": float(rtol),
                "preserve_atol": float(atol),
                "has_all_period": candidate_all is not None,
                "has_productive_filtered": candidate_prod is not None,
            }
        )

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(
        ["campaign_id", *scenario_columns, "preprocessing_profile"]
    )


__all__ = [
    "DEFAULT_PRESERVE_ATOL",
    "DEFAULT_PRESERVE_RTOL",
    "HIGHER_IS_BETTER",
    "LOWER_IS_BETTER",
    "MetricComparison",
    "REQUIRED_ALL_PERIOD_METRICS",
    "metric_preserved",
    "pareto_campaign_summary",
    "validate_evaluation_track",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, required=True, help="Forecasting summary CSV")
    parser.add_argument("--output", type=str, required=True, help="Pareto summary CSV")
    parser.add_argument("--baseline-profile", default="A0_current_baseline")
    parser.add_argument(
        "--campaign-id",
        default=None,
        help="Optional exact campaign_id filter before Pareto classification.",
    )
    args = parser.parse_args(argv)

    rows = pd.read_csv(args.input)
    if args.campaign_id is not None and "campaign_id" in rows:
        rows = rows[rows["campaign_id"].fillna("").astype(str).eq(args.campaign_id)]
    summary = pareto_campaign_summary(rows, baseline_profile=args.baseline_profile)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(path, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
