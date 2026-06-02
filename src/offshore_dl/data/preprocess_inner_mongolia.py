"""Inner Mongolia natural gas well preprocessing pipeline.

Reads 30 xlsx files (one per well) from ``data/raw/inner_mongolia/Natural Gas Dataset/``,
parses Chinese multi-row headers by positional column index, extracts daily production
features, merges liquid level severity from Sheet 2, applies EMA/ROC/shutdown/log
transforms, and saves per-well parquets to ``data/processed/inner_mongolia/``.

Inner Mongolia-specific quirks handled:
- Chinese multi-row header (Row 0 = group, Row 1 = sub-header) → skip both, read by position
- Sheet 2 (曲线及积液): Sparse liquid level severity (3-13 rows) → forward-fill to daily index
- Gas units are 10⁴ m³ (kept as-is; no conversion to MMSCF)
- Wells with < min_production_days are filtered (57-15X at 181 days is borderline for h90)
- Column 13 is daily gas (target); cols 17-23 are cumulative (skipped)

Expected output: per-well parquets with ~73 columns
    (10 base + 4 windows × 9 EMA cols = 36 + 9 ROC + 1 shutdown_flag + liquid_level_severity)

Normalization is NOT applied here — done per-fold at training time.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from offshore_dl.data.transforms import (
    compute_ema_features,
    compute_rate_of_change,
    detect_shutdowns,
    log_transform,
)
from offshore_dl.utils.config import load_merged_config

logger = logging.getLogger(__name__)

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
) -> dict:
    """Run the Inner Mongolia preprocessing pipeline.

    Steps per well:
        1. Read Sheet 1 (skip Chinese 2-row header), extract by column index
        2. Parse dates, convert numerics to float64
        3. Read Sheet 2 → sparse liquid level severity → forward-fill onto daily index
        4. Filter wells below min_production_days
        5. Detect shutdown periods on daily_gas_volume_1e4m3
        6. Apply EMA features on dynamic columns (not liquid_level_severity)
        7. Apply ROC features on dynamic columns
        8. Apply log transform on daily_gas_volume_1e4m3
        9. Forward-fill → back-fill → fillna(0.0)
       10. Save per-well parquet to data/processed/inner_mongolia/

    Returns:
        Dict with per-well stats and filtered well list.
    """
    if cfg is None:
        cfg = load_merged_config(base_config, data_config)

    raw_dir = Path(cfg.data.paths.raw)
    out_dir = Path(cfg.data.paths.processed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Preprocessing params from config
    shutdown_days = int(cfg.data.preprocessing.shutdown_zero_days)
    ema_cols_cfg = list(cfg.data.preprocessing.ema_columns)
    ema_windows = list(cfg.data.preprocessing.ema_windows)
    log_cols = list(cfg.data.preprocessing.log_transform_columns)
    log_eps = float(cfg.data.preprocessing.log_eps)
    min_days = int(cfg.data.preprocessing.min_production_days)
    shutdown_col = str(cfg.data.preprocessing.shutdown_column)

    stats: dict = {"wells": {}, "filtered_wells": [], "skipped_wells": []}

    # Discover xlsx files (exclude non-well files like 'number of samples.xls')
    xlsx_files = sorted(raw_dir.glob("*.xlsx"))
    if not xlsx_files:
        logger.error("No xlsx files found in %s", raw_dir)
        return stats

    logger.info("Found %d xlsx files in %s", len(xlsx_files), raw_dir)

    for xlsx_path in xlsx_files:
        well_name = xlsx_path.stem  # e.g. "54-16X", "60-34H"
        logger.info("Processing %s ...", xlsx_path.name)

        # ── 1-2: Read production data ─────────────────────────────────────────
        try:
            df = _read_production_sheet(xlsx_path)
        except Exception as exc:
            logger.error("Failed to read %s: %s — skipping", xlsx_path.name, exc)
            stats["skipped_wells"].append(well_name)
            continue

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
        try:
            liq = _read_liquid_level_sheet(xlsx_path)
            if not liq.empty:
                # Reindex sparse severity to daily production index, forward-fill
                liq_reindexed = liq.reindex(df.index, method="ffill")
                # Back-fill any leading NaN (before first severity entry)
                liq_reindexed = liq_reindexed.bfill()
                df["liquid_level_severity"] = (
                    liq_reindexed["liquid_level_severity"].fillna(0).astype("float64")
                )
            else:
                df["liquid_level_severity"] = 0.0
        except Exception as exc:
            logger.warning(
                "Could not read liquid levels for %s: %s — using 0",
                well_name,
                exc,
            )
            df["liquid_level_severity"] = 0.0

        # ── 4: Detect shutdowns ───────────────────────────────────────────────
        if shutdown_col in df.columns:
            df = detect_shutdowns(
                df, gas_column=shutdown_col, zero_days_threshold=shutdown_days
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
        df = df.ffill().fillna(0.0)

        # ── 9: Save parquet ───────────────────────────────────────────────────
        out_path = out_dir / f"{well_name}.parquet"
        df.to_parquet(out_path)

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

    n_wells = len(stats["filtered_wells"])
    n_skipped = len(stats["skipped_wells"])
    logger.info(
        "Inner Mongolia preprocessing complete: %d wells → %s (%d skipped)",
        n_wells,
        out_dir,
        n_skipped,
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
