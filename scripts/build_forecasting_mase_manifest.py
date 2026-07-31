#!/usr/bin/env python3
"""Build a SLURM-array manifest for forecasting MASE repair reruns.

Each manifest row is one bounded production-script invocation:
``dataset, model, horizon, modes, wells, campaign_id, preprocessing_profile,
evaluation_track, results_root, resource_hint``.
The first well chunk for a horizon includes both ``multi_well`` and that
chunk's ``per_well`` wells; later chunks are ``per_well`` only. This prevents
multi-well duplicates while keeping array tasks small enough for HPC limits.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from offshore_dl.data.forecasting_well_selection import (
    resolve_forecasting_well_selection,
)
from offshore_dl.utils.config import load_merged_config

DATASETS = ("ganymede", "spe_berg", "volve", "inner_mongolia")
MODELS = ("lstm", "deeponet", "patchtst", "tcn", "chronos", "timesfm", "tirex")
CONFIG_DIR = Path("configs/data")
DEFAULT_CAMPAIGN_ID = "forecast_preproc_202606"
DEFAULT_PREPROCESSING_PROFILES = ("A0_current_baseline",)
EVALUATION_TRACKS = ("all_period", "productive_filtered")
FIELDNAMES = [
    "dataset",
    "model",
    "horizon",
    "modes",
    "wells",
    "campaign_id",
    "preprocessing_profile",
    "evaluation_track",
    "results_root",
    "resource_hint",
]


def chunks(values: list[str], size: int) -> list[list[str]]:
    if size < 1:
        msg = "chunk size must be >= 1"
        raise ValueError(msg)
    return [values[i : i + size] for i in range(0, len(values), size)]


def build_rows(
    datasets: list[str],
    models: list[str],
    wells_per_chunk: int,
    *,
    campaign_id: str = DEFAULT_CAMPAIGN_ID,
    preprocessing_profiles: list[str] | None = None,
    evaluation_tracks: list[str] | None = None,
    results_root: str = "results/post_fix",
    resource_hint: str = "gpu",
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    profiles = preprocessing_profiles or list(DEFAULT_PREPROCESSING_PROFILES)
    tracks = evaluation_tracks or ["all_period"]
    for dataset in datasets:
        cfg = load_merged_config(
            "configs/base.yaml", CONFIG_DIR / f"{dataset}.yaml"
        )
        horizons = [int(h) for h in cfg.data.forecasting.horizons]
        wells = list(
            resolve_forecasting_well_selection(
                cfg, "multi_well", None
            ).selected_wells
        )
        well_chunks = chunks(wells, wells_per_chunk) if wells else [[]]
        for model in models:
            for horizon in horizons:
                for profile in profiles:
                    for track in tracks:
                        base_row = {
                            "dataset": dataset,
                            "model": model,
                            "horizon": str(horizon),
                            "campaign_id": campaign_id,
                            "preprocessing_profile": profile,
                            "evaluation_track": track,
                            "results_root": results_root,
                            "resource_hint": resource_hint,
                        }
                        if not wells:
                            rows.append(
                                {
                                    **base_row,
                                    "modes": "multi_well",
                                    "wells": "",
                                }
                            )
                            continue
                        for chunk_idx, well_chunk in enumerate(well_chunks):
                            modes = (
                                "multi_well,per_well" if chunk_idx == 0 else "per_well"
                            )
                            rows.append(
                                {
                                    **base_row,
                                    "modes": modes,
                                    "wells": ",".join(well_chunk),
                                }
                            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wells-per-chunk", type=int, default=10)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--campaign-id", default=DEFAULT_CAMPAIGN_ID)
    parser.add_argument(
        "--preprocessing-profiles",
        nargs="+",
        default=list(DEFAULT_PREPROCESSING_PROFILES),
    )
    parser.add_argument(
        "--evaluation-tracks",
        nargs="+",
        choices=EVALUATION_TRACKS,
        default=["all_period"],
    )
    parser.add_argument("--results-root", default="results/post_fix")
    parser.add_argument("--resource-hint", default="gpu")
    args = parser.parse_args()

    rows = build_rows(
        args.datasets,
        args.models,
        args.wells_per_chunk,
        campaign_id=args.campaign_id,
        preprocessing_profiles=args.preprocessing_profiles,
        evaluation_tracks=args.evaluation_tracks,
        results_root=args.results_root,
        resource_hint=args.resource_hint,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=FIELDNAMES,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rerun tasks to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
