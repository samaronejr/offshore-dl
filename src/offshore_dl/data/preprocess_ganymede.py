"""Ganymede (NSTA) gas production forecasting preprocessing pipeline.

Reads cleaned Ganymede CSV, applies transforms per well, and saves
processed parquets to ``data/processed/ganymede/``.

Normalization is NOT applied here — done per-fold at training time.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NotRequired, TypedDict

import pandas as pd
from omegaconf import DictConfig

from offshore_dl.data.forecasting_manifest_builder import build_forecasting_preprocessing_manifest
from offshore_dl.data.forecasting_preprocessing_manifest import (
    ManifestArtifacts,
    OutputSummary,
    OutputSummarySpec,
    digest_input_file,
    ordered_output_columns,
    prepare_forecasting_preprocessing_run,
    summarize_preprocessing_output,
    write_forecasting_preprocessing_manifest,
)
from offshore_dl.data.forecasting_target_scale import (
    restore_raw_target_and_add_log1p,
    snapshot_raw_target,
)
from offshore_dl.data.forecasting_well_selection import forecasting_well_artifact_stem
from offshore_dl.data.missingness import preserve_missingness_before_fill
from offshore_dl.data.transforms import (
    compute_derived_ratios,
    compute_ema_features,
    compute_rate_of_change,
    detect_shutdowns,
    log_transform,
)
from offshore_dl.utils.config import load_merged_config

logger = logging.getLogger(__name__)


class PreprocessingStats(TypedDict):
    wells: dict[str, dict[str, object]]
    manifest_hash: NotRequired[str]


def preprocess_ganymede(
    cfg: DictConfig | None = None,
    base_config: str = "configs/base.yaml",
    data_config: str = "configs/data/ganymede.yaml",
) -> PreprocessingStats:
    """Run the Ganymede preprocessing pipeline.

    Steps per well:
        1. Parse dates, sort chronologically
        2. Detect shutdown periods
        3. Compute EMA features
        4. Compute rate-of-change features
        5. Compute derived ratios (BHP/WHP)
        6. Log-transform gas production
        7. Preserve 100%-missing columns with explicit state indicators
        8. Save per-well parquet

    Returns:
        Dict with per-well stats.
    """
    if cfg is None:
        cfg = load_merged_config(base_config, data_config)

    run = prepare_forecasting_preprocessing_run(cfg)
    policy = run.policy
    raw_path = Path(cfg.data.paths.raw)
    input_artifact = digest_input_file(
        policy.input_logical_identity_template,
        raw_path,
    )
    out_dir = Path(cfg.data.paths.processed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read CSV
    df_all = pd.read_csv(raw_path)
    logger.info(
        "Ganymede raw data: %d rows, %d columns", len(df_all), len(df_all.columns)
    )

    time_col = cfg.data.time_column
    well_col = cfg.data.well_column
    target_col = run.contract.target.column

    df_all[time_col] = pd.to_datetime(df_all[time_col])

    # Feature columns to keep
    feature_cols = list(policy.ema_columns)

    # Preprocessing params
    shutdown_days = policy.shutdown_minimum_samples
    ema_windows = list(policy.ema_windows)
    log_cols = list(policy.legacy_log_columns)

    stats: PreprocessingStats = {"wells": {}}
    outputs: list[OutputSummary] = []

    for well_name in policy.selected_wells:
        df = df_all[df_all[well_col] == well_name].copy()
        df = df.set_index(time_col).sort_index()

        raw_target = snapshot_raw_target(df, target_col)

        # Drop metadata columns
        drop_cols = [c for c in ["WELL_UWI", "FIELD", "WELLNAME"] if c in df.columns]
        df = df.drop(columns=drop_cols)

        all_nan = [c for c in df.columns if df[c].isna().all()]

        # Keep only feature columns that exist
        avail_features = [c for c in feature_cols if c in df.columns]

        # Apply transforms
        if target_col in df.columns:
            df = detect_shutdowns(
                df,
                gas_column=target_col,
                zero_days_threshold=shutdown_days,
                shutdown_threshold=policy.shutdown_threshold,
            )

        ema_cols = [c for c in avail_features if c in df.columns]
        df = compute_ema_features(df, columns=ema_cols, windows=ema_windows)
        df = compute_rate_of_change(df, columns=ema_cols)
        df = compute_derived_ratios(df)

        log_avail = [c for c in log_cols if c in df.columns]
        if log_avail:
            df = log_transform(
                df, columns=log_avail, eps=policy.legacy_log_epsilon
            )

        target_scale = restore_raw_target_and_add_log1p(df, raw_target, policy)
        target_columns = tuple(
            column
            for column in (target_col, policy.separate_log1p_output)
            if column is not None
        )
        df = preserve_missingness_before_fill(
            target_scale.frame,
            target_columns,
            policy.bounded_causal_fill_limit,
        )

        # Save
        artifact_stem = forecasting_well_artifact_stem("ganymede", well_name)
        out_path = out_dir / f"{artifact_stem}.parquet"
        df.to_parquet(out_path)
        column_index: object = df.columns
        outputs.append(
            summarize_preprocessing_output(
                run,
                OutputSummarySpec(
                    well_name,
                    ordered_output_columns(column_index),
                    len(df),
                    raw_target.observation_count,
                    target_scale.clipping_count,
                ),
            )
        )

        stats["wells"][well_name] = {
            "rows": len(df),
            "columns": len(df.columns),
            "date_range": (str(df.index.min()), str(df.index.max())),
            "all_missing_columns": all_nan,
        }

        logger.info(
            "  Well %s: %d rows, %d cols, %s → %s",
            well_name,
            len(df),
            len(df.columns),
            df.index.min().date(),
            df.index.max().date(),
        )

    manifest = build_forecasting_preprocessing_manifest(
        run,
        ManifestArtifacts((input_artifact,), tuple(outputs)),
    )
    _ = write_forecasting_preprocessing_manifest(out_dir, manifest)
    stats["manifest_hash"] = manifest.manifest_hash
    logger.info("Ganymede preprocessing complete: %d wells", len(stats["wells"]))
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _ = preprocess_ganymede()
