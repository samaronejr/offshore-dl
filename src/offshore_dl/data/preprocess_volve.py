"""Volve field production preprocessing pipeline.

Reads the single Volve xlsx (Daily Production Data sheet), filters to
production wells only (FLOW_KIND == 'production'), excludes the F-4 AH
injection well, applies EMA/ROC/shutdown/log transforms, and saves
per-well parquets to ``data/processed/volve/``.

Volve-specific quirks handled:
- Nested raw path: ``data/raw/volve/Volve production data.xlsx/Volve production data.xlsx``
- Single xlsx with all wells (not per-well files like SPE BERG)
- Well names contain spaces and slashes → safe filenames via replace
- Date gaps in F-12 H and F-14 H → reindex to full daily range, ffill/bfill
- No static features (no completion/geological columns)
- No compute_derived_ratios (Volve lacks BHP_BARG/WHP_BARG)
- Shutdown detection on BORE_OIL_VOL (oil field, per D025)
- Log transform on BORE_OIL_VOL only

Expected output: 6 parquets, each with 73 columns
    (12 base + 4 windows × 12 EMA cols = 48 + 12 ROC + 1 shutdown_flag)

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
from offshore_dl.data.transforms import (
    compute_ema_features,
    compute_rate_of_change,
    detect_shutdowns,
    log_transform,
)
from offshore_dl.utils.config import load_merged_config

logger = logging.getLogger(__name__)


class WellStats(TypedDict):
    rows: int
    columns: int
    date_range: tuple[str, str]


class PreprocessingStats(TypedDict):
    wells: dict[str, WellStats]
    manifest_hash: NotRequired[str]

# NPD prefix columns to drop (all reference metadata, not features)
_NPD_PREFIX = "NPD_"


def _safe_well_name(well_name: str) -> str:
    """Convert raw well name to safe parquet filename stem.

    ``NO 15/9-F-12 H`` → ``NO_15_9-F-12_H``
    """
    return well_name.replace("/", "_").replace(" ", "_")


def _raw_well_name(well_name: str) -> str:
    return well_name.replace("NO_15_9-", "NO 15/9-").replace("_", " ")


def preprocess_volve(
    cfg: DictConfig | None = None,
    base_config: str = "configs/base.yaml",
    data_config: str = "configs/data/volve.yaml",
) -> PreprocessingStats:
    """Run the Volve preprocessing pipeline.

    Steps per well:
        1.  Read 'Daily Production Data' sheet from the single xlsx
        2.  Filter to FLOW_KIND == 'production'
        3.  Exclude wells declared by the validated preprocessing policy
        4.  Per well:
            a.  Slice rows for this well
            b.  Convert DATEPRD to DatetimeIndex, sort, reindex to full daily range
            c.  Forward-fill then back-fill date gaps (up to 12 days for F-12/14)
            d.  Drop metadata columns (NPD_*, FLOW_KIND, WELL_TYPE, WELL_BORE_CODE,
                AVG_CHOKE_UOM, BORE_WI_VOL)
            e.  Convert all remaining columns to float64
            f.  Detect shutdown periods on BORE_OIL_VOL
            g.  Apply EMA features on all 12 feature columns
            h.  Apply ROC features on all 12 feature columns
            i.  Apply log transform on BORE_OIL_VOL
            j.  Forward-fill → back-fill → fillna(0.0)
            k.  Save as safe-filename parquet to data/processed/volve/

    Args:
        cfg: Pre-loaded OmegaConf config. If None, loaded from base/data configs.
        base_config: Path to base YAML config (used only when cfg is None).
        data_config: Path to data YAML config (used only when cfg is None).

    Returns:
        Dict with structure::

            {
                "wells": {
                    "NO_15_9-F-1_C": {"rows": 746, "columns": 73, "date_range": ("2014-04-07", "2016-04-21")},
                    ...
                }
            }
    """
    if cfg is None:
        cfg = load_merged_config(base_config, data_config)

    run = prepare_forecasting_preprocessing_run(cfg)
    policy = run.policy
    # ── Resolve raw xlsx path ─────────────────────────────────────────────────
    # cfg.data.paths.raw resolves to data/raw/volve/Volve production data.xlsx
    # The actual xlsx lives one level deeper (nested directory)
    raw_dir = Path(cfg.data.paths.raw)
    xlsx_path = raw_dir / policy.input_path_template
    if not xlsx_path.exists():
        raise FileNotFoundError(
            f"Volve xlsx not found at expected path: {xlsx_path}\n"
            "Expected: data/raw/volve/Volve production data.xlsx/Volve production data.xlsx"
        )
    input_artifact = digest_input_file(
        policy.input_logical_identity_template,
        xlsx_path,
    )

    out_dir = Path(cfg.data.paths.processed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Preprocessing params ──────────────────────────────────────────────────
    shutdown_days = policy.shutdown_minimum_samples
    shutdown_col = run.contract.target.column
    ema_cols_cfg = list(policy.ema_columns)
    ema_windows = list(policy.ema_windows)
    log_cols = list(policy.legacy_log_columns)
    log_eps = policy.legacy_log_epsilon
    drop_cols_cfg = {column for column in policy.dropped_fields if column != "NPD_*"}

    logger.info("Reading Volve xlsx: %s", xlsx_path)

    # ── 1: Read entire Daily Production Data sheet ────────────────────────────
    raw_df = pd.read_excel(xlsx_path, sheet_name="Daily Production Data")
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    logger.info("Raw shape: %s  columns: %s", raw_df.shape, raw_df.columns.tolist())

    # ── 2: Filter to production rows only ────────────────────────────────────
    prod_df = raw_df[raw_df["FLOW_KIND"] == "production"].copy()
    logger.info("Production rows: %d (of %d total)", len(prod_df), len(raw_df))

    # ── 3: Well list (excluding injection wells) ──────────────────────────────
    wells = [_raw_well_name(well) for well in policy.selected_wells]
    logger.info(
        "Wells: %d production  (excluded: %s)",
        len(wells),
        list(policy.excluded_wells),
    )

    # ── Identify metadata columns to drop ─────────────────────────────────────
    # NPD_* columns + explicitly configured drops
    npd_cols: set[str] = {
        c
        for c in prod_df.columns
        if isinstance(c, str) and c.startswith(_NPD_PREFIX)
    }
    all_drop = drop_cols_cfg | npd_cols  # does NOT include DATEPRD at this stage

    stats: PreprocessingStats = {"wells": {}}
    outputs: list[OutputSummary] = []

    for well_raw in wells:
        safe_name = _safe_well_name(well_raw)
        logger.info("Processing well: %s → %s", well_raw, safe_name)

        # ── 4a: Slice this well ───────────────────────────────────────────────
        wdf = prod_df[prod_df["WELL_BORE_CODE"] == well_raw].copy()

        # ── 4b: DatetimeIndex ────────────────────────────────────────────────
        wdf["DATEPRD"] = pd.to_datetime(wdf["DATEPRD"])
        wdf = wdf.sort_values("DATEPRD").set_index("DATEPRD")
        wdf.index.name = "date"

        # Remove any duplicate dates (take last observation per day)
        wdf = wdf[~wdf.index.duplicated(keep="last")]

        # ── 4c: Reindex to full daily range (handles F-12/14 gaps) ───────────
        full_idx = pd.date_range(wdf.index.min(), wdf.index.max(), freq="D")
        wdf = wdf.reindex(full_idx)
        if not isinstance(wdf, pd.DataFrame):
            raise TypeError("Volve daily reindex must produce a DataFrame")
        wdf.index.name = "date"

        raw_target = snapshot_raw_target(wdf, run.contract.target.column)
        if shutdown_col in wdf.columns:
            wdf = detect_shutdowns(
                wdf,
                gas_column=shutdown_col,
                zero_days_threshold=shutdown_days,
                shutdown_threshold=policy.shutdown_threshold,
            )
        else:
            logger.warning(
                "shutdown_column '%s' not found in well %s; skipping shutdown detection",
                shutdown_col,
                safe_name,
            )
        # ffill gaps up to the max observed gap (12 days), then fill any leading NaN with 0.0
        wdf = wdf.ffill().fillna(0.0)

        # ── 4d: Drop metadata columns ─────────────────────────────────────────
        cols_to_drop = [c for c in wdf.columns if c in all_drop]
        wdf = wdf.drop(columns=cols_to_drop)

        # ── 4e: Convert all to float64 ────────────────────────────────────────
        for col in wdf.columns:
            if col == "is_shutdown":
                continue
            try:
                wdf[col] = pd.to_numeric(wdf[col], errors="coerce").astype("float64")
            except Exception:
                pass

        # ── 4g: EMA features ──────────────────────────────────────────────────
        ema_cols_avail = [c for c in ema_cols_cfg if c in wdf.columns]
        wdf = compute_ema_features(wdf, columns=ema_cols_avail, windows=ema_windows)

        # ── 4h: ROC features ──────────────────────────────────────────────────
        wdf = compute_rate_of_change(wdf, columns=ema_cols_avail)

        # ── 4i: Log transform on BORE_OIL_VOL ────────────────────────────────
        log_avail = [c for c in log_cols if c in wdf.columns]
        if log_avail:
            wdf = log_transform(wdf, columns=log_avail, eps=log_eps)

        # ── 4j: Fill remaining NaN ────────────────────────────────────────────
        wdf = wdf.ffill().fillna(0.0)
        target_scale = restore_raw_target_and_add_log1p(wdf, raw_target, policy)
        wdf = target_scale.frame

        # ── 4k: Save parquet ──────────────────────────────────────────────────
        out_path = out_dir / f"{safe_name}.parquet"
        wdf.to_parquet(out_path)
        column_index: object = wdf.columns
        outputs.append(
            summarize_preprocessing_output(
                run,
                OutputSummarySpec(
                    safe_name,
                    ordered_output_columns(column_index),
                    len(wdf),
                    raw_target.observation_count,
                    target_scale.clipping_count,
                ),
            )
        )

        date_min = wdf.index.min().strftime("%Y-%m-%d")
        date_max = wdf.index.max().strftime("%Y-%m-%d")

        stats["wells"][safe_name] = {
            "rows": len(wdf),
            "columns": len(wdf.columns),
            "date_range": (date_min, date_max),
        }

        logger.info(
            "  %s: %d rows, %d cols, %s → %s",
            safe_name,
            len(wdf),
            len(wdf.columns),
            date_min,
            date_max,
        )

    n_wells = len(stats["wells"])
    manifest = build_forecasting_preprocessing_manifest(
        run,
        ManifestArtifacts((input_artifact,), tuple(outputs)),
    )
    _ = write_forecasting_preprocessing_manifest(out_dir, manifest)
    stats["manifest_hash"] = manifest.manifest_hash
    logger.info("Volve preprocessing complete: %d wells → %s", n_wells, out_dir)
    return stats


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    result = preprocess_volve()
    n = len(result["wells"])
    print(f"\nDone: {n} wells processed.")
    for name, info in result["wells"].items():
        print(
            f"  {name}: rows={info['rows']}, cols={info['columns']}, {info['date_range'][0]} → {info['date_range'][1]}"
        )
