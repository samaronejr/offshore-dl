"""Preprocess Inner Mongolia daily gas wells without training normalization."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from offshore_dl.data.forecasting_manifest_builder import build_forecasting_preprocessing_manifest
from offshore_dl.data.forecasting_preprocessing_manifest import (
    InputArtifact,
    ManifestArtifacts,
    OutputSummary,
    OutputSummarySpec,
    digest_input_file,
    ordered_output_columns,
    prepare_forecasting_preprocessing_run,
    summarize_preprocessing_output,
    write_forecasting_preprocessing_manifest,
)
from offshore_dl.data.forecasting_target_scale import restore_raw_target_and_add_log1p, snapshot_raw_target
from offshore_dl.data.missingness import preserve_missingness_before_fill
from offshore_dl.data.transforms import (
    compute_ema_features,
    compute_rate_of_change,
    detect_shutdowns,
    log_transform,
)
from offshore_dl.utils.config import load_merged_config

logger = logging.getLogger(__name__)


class PreprocessingStats(TypedDict):
    wells: dict[str, dict[str, object]]
    filtered_wells: list[str]
    skipped_wells: list[str]
    manifest_hash: NotRequired[str]

# ── Positional column extraction (0-based, matching 2-row header xlsx) ────────
# These are the daily production columns we keep.
# Cumulative columns (17-23) are intentionally skipped.
_EXTRACT_COLUMNS: dict[int, str] = {
    0: "date",
    7: "wellhead_pressure_mpa",
    8: "casing_pressure_mpa",
    9: "daily_methanol_injection_L",
    11: "inlet_pressure_mpa",
    12: "inlet_temperature_C",
    13: "daily_gas_volume_1e4m3",
    14: "daily_water_volume_m3",
    15: "daily_oil_volume_m3",
    16: "daily_vent_volume_1e4m3",
}

# Liquid level severity labels → integer encoding (D027)
_DEFAULT_LIQUID_LEVEL_MAP: dict[str, int] = {
    "携液生产": 0,  # Carrying liquid production (normal)
    "无液生产": 0,  # No-liquid production (normal)
    "轻度积液": 1,  # Light liquid loading
    "轻度 积液": 1,  # Light liquid loading (with space variant)
    "中度积液": 2,  # Moderate liquid loading
    "重度积液": 3,  # Severe liquid loading
    "严重积液": 3,  # Severe liquid loading (alternate phrasing)
    "积液严重": 3,  # Severe liquid loading (reversed word order)
}


def _read_production_sheet(xlsx_path: Path) -> pd.DataFrame:
    """Read Sheet 1 (日报数据), skip 2-row header, extract by column index.

    Returns:
        DataFrame with English column names and DatetimeIndex.
    """
    # Read with no header — we extract by position
    df_raw = pd.read_excel(
        xlsx_path,
        sheet_name=0,
        header=None,
        skiprows=2,  # skip the 2-row Chinese header
    )

    # Extract columns by position
    extracted: dict[str, pd.Series] = {}
    for col_idx, col_name in _EXTRACT_COLUMNS.items():
        if col_idx < len(df_raw.columns):
            extracted[col_name] = df_raw.iloc[:, col_idx]
        else:
            logger.warning(
                "Column index %d (%s) missing in %s — filling with NaN",
                col_idx,
                col_name,
                xlsx_path.name,
            )
            extracted[col_name] = pd.Series(np.nan, index=df_raw.index)

    df = pd.DataFrame(extracted)

    # Parse date column
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Set date as index
    df.index = pd.DatetimeIndex(df["date"])
    df.index.name = "date"
    df = df.drop(columns=["date"])

    # Convert all remaining columns to float64
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    return df


def _read_liquid_level_sheet(xlsx_path: Path) -> pd.DataFrame:
    """Read Sheet 2 (曲线及积液) and return sparse severity series.

    Returns:
        DataFrame with DatetimeIndex and 'liquid_level_severity' column (integer).
    """
    df_raw = pd.read_excel(
        xlsx_path,
        sheet_name=1,
        header=None,
        skiprows=1,  # skip the header row
    )

    if len(df_raw.columns) < 2:
        return pd.DataFrame(columns=["liquid_level_severity"])

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(df_raw.iloc[:, 0], errors="coerce"),
            "label": df_raw.iloc[:, 1].astype(str).str.strip(),
        }
    )
    df = df.dropna(subset=["date"])

    # Map Chinese labels to integers
    df["liquid_level_severity"] = df["label"].map(_DEFAULT_LIQUID_LEVEL_MAP)

    # Fill any unmapped labels with -1 (should not happen with known labels)
    unmapped = df["liquid_level_severity"].isna()
    if unmapped.any():
        unknown_labels = df.loc[unmapped, "label"].unique()
        logger.warning(
            "Unknown liquid level labels in %s: %s — using 0",
            xlsx_path.name,
            unknown_labels,
        )
        df.loc[unmapped, "liquid_level_severity"] = 0

    df["liquid_level_severity"] = df["liquid_level_severity"].astype(int)

    df.index = pd.DatetimeIndex(df["date"])
    df.index.name = "date"
    df = df[["liquid_level_severity"]]

    return df


def preprocess_inner_mongolia(
    cfg: DictConfig | None = None,
    base_config: str = "configs/base.yaml",
    data_config: str = "configs/data/inner_mongolia.yaml",
) -> PreprocessingStats:
    """Preprocess configured wells and return per-well statistics."""
    if cfg is None:
        cfg = load_merged_config(base_config, data_config)

    run = prepare_forecasting_preprocessing_run(cfg)
    policy = run.policy
    raw_dir = Path(cfg.data.paths.raw)
    input_files: list[tuple[str, Path, InputArtifact]] = []
    for well_name in policy.selected_wells:
        xlsx_path = raw_dir / policy.input_path_template.format(well=well_name)
        identity = policy.input_logical_identity_template.format(well=well_name)
        input_files.append(
            (well_name, xlsx_path, digest_input_file(identity, xlsx_path))
        )
    out_dir = Path(cfg.data.paths.processed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Preprocessing params from config
    shutdown_days = policy.shutdown_minimum_samples
    ema_cols_cfg = list(policy.ema_columns)
    ema_windows = list(policy.ema_windows)
    log_cols = list(policy.legacy_log_columns)
    log_eps = policy.legacy_log_epsilon
    min_days = policy.minimum_rows_per_well
    shutdown_col = run.contract.target.column

    stats: PreprocessingStats = {"wells": {}, "filtered_wells": [], "skipped_wells": []}
    outputs: list[OutputSummary] = []

    for well_name, xlsx_path, _input_artifact in input_files:
        logger.info("Processing %s ...", xlsx_path.name)

        # ── 1-2: Read production data ─────────────────────────────────────────
        df = _read_production_sheet(xlsx_path)
        raw_target = snapshot_raw_target(df, run.contract.target.column)

        n_days = len(df)
        if n_days < min_days:
            logger.warning(
                "  %s: only %d days (need %d) — skipping",
                well_name,
                n_days,
                min_days,
            )
            stats["skipped_wells"].append(well_name)
            continue

        # ── 3: Merge liquid level severity ────────────────────────────────────
        liq = _read_liquid_level_sheet(xlsx_path)
        if not liq.empty:
            liq_reindexed = liq.reindex(df.index, method="ffill")
            df["liquid_level_severity"] = (
                liq_reindexed["liquid_level_severity"].fillna(0).astype("float64")
            )
        else:
            df["liquid_level_severity"] = 0.0

        # ── 4: Detect shutdowns ───────────────────────────────────────────────
        if shutdown_col in df.columns:
            df = detect_shutdowns(
                df,
                gas_column=shutdown_col,
                zero_days_threshold=shutdown_days,
                shutdown_threshold=policy.shutdown_threshold,
            )

        # ── 5: EMA features (dynamic columns only) ───────────────────────────
        ema_cols_avail = [c for c in ema_cols_cfg if c in df.columns]
        df = compute_ema_features(df, columns=ema_cols_avail, windows=ema_windows)

        # ── 6: ROC features (dynamic columns only) ───────────────────────────
        df = compute_rate_of_change(df, columns=ema_cols_avail)

        # ── 7: Log transform ─────────────────────────────────────────────────
        log_avail = [c for c in log_cols if c in df.columns]
        if log_avail:
            df = log_transform(df, columns=log_avail, eps=log_eps)

        # ── 8: Fill remaining NaN ─────────────────────────────────────────────
        target_scale = restore_raw_target_and_add_log1p(df, raw_target, policy)
        target_columns = tuple(
            column
            for column in (run.contract.target.column, policy.separate_log1p_output)
            if column is not None
        )
        df = preserve_missingness_before_fill(
            target_scale.frame,
            target_columns,
            policy.bounded_causal_fill_limit,
        )

        # ── 9: Save parquet ───────────────────────────────────────────────────
        df.to_parquet(out_dir / f"{well_name}.parquet")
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

        date_min = df.index.min().strftime("%Y-%m-%d")
        date_max = df.index.max().strftime("%Y-%m-%d")

        stats["wells"][well_name] = {
            "rows": len(df),
            "columns": len(df.columns),
            "date_range": (date_min, date_max),
        }
        stats["filtered_wells"].append(well_name)

        logger.info(
            "  %s: %d rows, %d cols, %s to %s",
            well_name,
            len(df),
            len(df.columns),
            date_min,
            date_max,
        )

    manifest = build_forecasting_preprocessing_manifest(
        run,
        ManifestArtifacts(
            tuple(item[2] for item in input_files),
            tuple(outputs),
        ),
    )
    _ = write_forecasting_preprocessing_manifest(out_dir, manifest)
    stats["manifest_hash"] = manifest.manifest_hash
    logger.info(
        "Inner Mongolia preprocessing complete: %d wells → %s (%d skipped)",
        len(stats["filtered_wells"]),
        out_dir,
        len(stats["skipped_wells"]),
    )
    return stats


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    result = preprocess_inner_mongolia()
    n = len(result["filtered_wells"])
    print(f"\nDone: {n} wells processed, {len(result['skipped_wells'])} skipped.")
    if n > 0:
        sample = list(result["wells"].items())[0]
        print(f"  Sample ({sample[0]}): {sample[1]}")
    if result["skipped_wells"]:
        print(f"  Skipped: {result['skipped_wells']}")
