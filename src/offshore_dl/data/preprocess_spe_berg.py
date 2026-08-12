"""SPE BERG shale gas well preprocessing pipeline.

Reads 53 xlsx files (one per well) from ``data/raw/spe_berg/``, extracts
Production Data + static completion features from Well Data, applies
EMA/ROC/shutdown/log transforms, and saves per-well parquets to
``data/processed/spe_berg/``.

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
from offshore_dl.data.forecasting_target_scale import (
    restore_raw_target_and_add_log1p,
    snapshot_raw_target,
)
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
    manifest_hash: NotRequired[str]

# ── Column rename map: raw xlsx name (stripped) → standardized name ──────────
COLUMN_RENAME = {
    "Time (Days)": "Day",
    "Gas Volume": "Gas_Volume_MMscf",
    "Oil Volume": "Oil_Volume_stb",
    "Water Volume": "Water_Volume_stb",
    "Gas Lift Inj Volume": "Gas_Lift_Inj_Volume_MMscf",
    "Choke Size": "Choke_Size",
    "Casing Pressure": "Casing_Pressure_psia",
    "Tubing Pressure": "Tubing_Pressure_psia",
    "Active Pressure": "Active_Pressure_psia",
    "Line Pressure": "Line_Pressure_psia",
    "Calculated Sandface Pressure": "Calculated_Sandface_Pressure_psia",
}

# Columns to drop (non-numeric metadata)
DROP_COLUMNS = {"Lease", "Pressure Source"}

# Well Data row labels → static feature names
STATIC_FEATURE_MAP = {
    "# Stages": "static_Stages",
    "Lateral Length (ft)": "static_Lateral_Length_ft",
    "TVD (ft)": "static_TVD_ft",
    "Porosity": "static_Porosity",
    "Gas Saturation": "static_Gas_Saturation",
    "Initial Pressure Estimate (psi)": "static_Initial_Pressure_psi",
}


def _read_production_data(xlsx_path: Path) -> pd.DataFrame:
    """Read 'Production Data' sheet, skip units row, rename columns.

    Row 0 in the sheet is a units row (e.g. 'MMscf', 'stb', ...).
    We skip it with skiprows=[1] (skips the first data row after the header).

    Args:
        xlsx_path: Path to the well xlsx file.

    Returns:
        DataFrame with renamed columns and no units row.
    """
    df = pd.read_excel(xlsx_path, sheet_name="Production Data", header=0, skiprows=[1])

    # Strip trailing/leading whitespace from column names
    df.columns = [str(c).strip() for c in df.columns]

    # Drop metadata columns
    cols_to_drop = [c for c in df.columns if c in DROP_COLUMNS]
    df = df.drop(columns=cols_to_drop)

    # Rename to standardized snake_case names with units
    df = df.rename(columns=COLUMN_RENAME)

    return df


def _read_static_features(xlsx_path: Path) -> dict[str, float]:
    """Read 'Well Data' sheet and extract static completion features.

    Args:
        xlsx_path: Path to the well xlsx file.

    Returns:
        Dict mapping static feature name → float value.
    """
    wd = pd.read_excel(xlsx_path, sheet_name="Well Data", header=0, index_col=0)

    static = {}
    for row_label, feature_name in STATIC_FEATURE_MAP.items():
        if row_label in wd.index:
            val = wd.loc[row_label].iloc[0]
            try:
                static[feature_name] = float(val)
            except (ValueError, TypeError):
                logger.warning(
                    "Could not convert static feature '%s' = %r to float; preserving missing state",
                    row_label,
                    val,
                )
                static[feature_name] = float("nan")
        else:
            logger.warning(
                "Static feature row '%s' not found in Well Data; preserving missing state",
                row_label,
            )
            static[feature_name] = float("nan")

    return static


def preprocess_spe_berg(
    cfg: DictConfig | None = None,
    base_config: str = "configs/base.yaml",
    data_config: str = "configs/data/spe_berg.yaml",
) -> PreprocessingStats:
    """Run the SPE BERG preprocessing pipeline.

    Steps per well:
        1. Read 'Production Data' sheet (skip units row), rename columns
        2. Drop Lease + Pressure Source columns
        3. Convert all numeric columns to float64
        4. Set Day as integer index; aggregate duplicates if any
        5. Create synthetic DatetimeIndex from day numbers
        6. Read 'Well Data' sheet → extract static completion features
        7. Broadcast static features as constant columns
        8. Detect shutdown periods on Gas_Volume_MMscf
        9. Apply EMA features on dynamic columns only (D029)
       10. Apply ROC features on dynamic columns only
       11. Apply log transform on Gas_Volume_MMscf
       12. Forward-fill → back-fill → fillna(0.0)
       13. Save per-well parquet to data/processed/spe_berg/

    Returns:
        Dict with per-well stats (rows, columns, day_range).
    """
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

    # Epoch for synthetic datetime index
    epoch = pd.Timestamp("2000-01-01")

    stats: PreprocessingStats = {"wells": {}}
    outputs: list[OutputSummary] = []

    for well_name, xlsx_path, _input_artifact in input_files:
        logger.info("Processing %s ...", xlsx_path.name)

        # ── 1–3: Read production data ─────────────────────────────────────────
        df = _read_production_data(xlsx_path)

        # ── 4: Convert numeric columns to float64 ────────────────────────────
        for col in df.columns:
            if col == "Day":
                continue
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            except Exception:
                pass

        # Drop any rows where Day is NaN (can occur if xlsx has blank rows)
        df = df.dropna(subset=["Day"])

        # Convert Day to integer and floor (handles any fractional day edge cases)
        df["Day"] = df["Day"].astype(float).astype(int)

        # If duplicate day values exist, aggregate: max for volumes, mean for pressures
        if df["Day"].duplicated().any():
            agg_dict: dict[str, str] = {}
            vol_keywords = {"Gas_Volume", "Oil_Volume", "Water_Volume", "Gas_Lift_Inj"}
            for col in df.columns:
                if col == "Day":
                    continue
                if any(kw in col for kw in vol_keywords):
                    agg_dict[col] = "max"
                else:
                    agg_dict[col] = "mean"
            df = df.groupby("Day", as_index=False).agg(agg_dict)

        # Sort by day
        df = df.sort_values("Day").reset_index(drop=True)

        # ── 5: Create synthetic DatetimeIndex ─────────────────────────────────
        df.index = epoch + pd.to_timedelta(df["Day"].values, unit="D")
        df.index.name = "date"
        df = df.drop(columns=["Day"])

        raw_target = snapshot_raw_target(df, run.contract.target.column)

        # ── 6–8: Static features ──────────────────────────────────────────────
        static = _read_static_features(xlsx_path)
        for feat_name, feat_val in static.items():
            df[feat_name] = feat_val  # broadcast constant to all rows

        # ── 9: Detect shutdowns ───────────────────────────────────────────────
        if "Gas_Volume_MMscf" in df.columns:
            df = detect_shutdowns(
                df,
                gas_column="Gas_Volume_MMscf",
                zero_days_threshold=shutdown_days,
                shutdown_threshold=policy.shutdown_threshold,
            )

        # ── 10: EMA features (dynamic columns only — D029) ────────────────────
        ema_cols_avail = [c for c in ema_cols_cfg if c in df.columns]
        df = compute_ema_features(df, columns=ema_cols_avail, windows=ema_windows)

        # ── 11: ROC features (dynamic columns only) ───────────────────────────
        df = compute_rate_of_change(df, columns=ema_cols_avail)

        # ── 12: Log transform ─────────────────────────────────────────────────
        log_avail = [c for c in log_cols if c in df.columns]
        if log_avail:
            df = log_transform(df, columns=log_avail, eps=log_eps)

        # ── 13: Fill remaining NaN ────────────────────────────────────────────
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

        # ── 14: Save parquet ──────────────────────────────────────────────────
        out_path = out_dir / f"{well_name}.parquet"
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

        day_min = (df.index.min() - epoch).days
        day_max = (df.index.max() - epoch).days

        stats["wells"][well_name] = {
            "rows": len(df),
            "columns": len(df.columns),
            "day_range": (int(day_min), int(day_max)),
        }

        logger.info(
            "  %s: %d rows, %d cols, days %d–%d",
            well_name,
            len(df),
            len(df.columns),
            day_min,
            day_max,
        )

    n_wells = len(stats["wells"])
    manifest = build_forecasting_preprocessing_manifest(
        run,
        ManifestArtifacts(
            tuple(item[2] for item in input_files),
            tuple(outputs),
        ),
    )
    _ = write_forecasting_preprocessing_manifest(out_dir, manifest)
    stats["manifest_hash"] = manifest.manifest_hash
    logger.info("SPE BERG preprocessing complete: %d wells → %s", n_wells, out_dir)
    return stats


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    result = preprocess_spe_berg()
    n = len(result["wells"])
    print(f"\nDone: {n} wells processed.")
    if n > 0:
        sample = list(result["wells"].items())[0]
        print(f"  Sample ({sample[0]}): {sample[1]}")
