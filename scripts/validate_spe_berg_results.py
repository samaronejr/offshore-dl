#!/usr/bin/env python3
"""
Validate SPE BERG production sweep results.

Checks all expected result JSONs exist and contain valid metrics.
Handles gracefully:
  - status=unavailable stubs (TimesFM/TiRex Python-incompatible)
  - 53 per-well outputs (no shutdown-window prefilter in the primary benchmark)

Exit codes:
  0 — All expected files found and valid (or valid stubs for unavailable models)
  1 — Missing files, invalid metrics, or malformed JSON detected
"""

import sys
from pathlib import Path
from typing import TypeAlias

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.evaluation.aggregation import (
    JsonValue,
    format_metric,
    read_cv_metric,
    read_direct_metric,
)
from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_artifact_consumer import (
    load_forecasting_artifact_for_consumer,
)
from offshore_dl.utils.config import load_merged_config

# ─── Configuration ────────────────────────────────────────────────────────────

RESULTS_DIR = Path("results")
DATASET_CONFIG = load_merged_config("configs/base.yaml", "configs/data/spe_berg.yaml")

MODELS = ["lstm", "deeponet", "patchtst", "tcn", "chronos", "timesfm", "tirex"]
HORIZONS = [7, 14, 30, 90]

# The primary benchmark keeps all wells and evaluates shutdown periods instead
# of filtering them out ahead of time.
ACTIVE_WELL_IDS = list(range(1, 54))  # [1, 2, ..., 53]
N_ACTIVE_WELLS = len(ACTIVE_WELL_IDS)  # 53

# Models known to be unavailable in Python 3.13 — produce status=unavailable stubs.
UNAVAILABLE_MODELS = {"timesfm", "tirex"}

# ─── Expected file counts ─────────────────────────────────────────────────────
# multi_well: 7 models × 4 horizons = 28 files
# per_well:   7 models × 4 horizons × 53 wells = 1,484 files
# Total:      1,512 files
EXPECTED_MULTI_WELL = len(MODELS) * len(HORIZONS)
EXPECTED_PER_WELL = len(MODELS) * len(HORIZONS) * N_ACTIVE_WELLS
EXPECTED_TOTAL = EXPECTED_MULTI_WELL + EXPECTED_PER_WELL
JsonObject: TypeAlias = dict[str, JsonValue]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _validate_metrics(data: JsonObject, path: Path) -> list[str]:
    """
    Validate that data contains a metrics dict with finite mae and r2.

    Returns a list of error strings (empty = valid).
    Accepts both test_metrics and cv_aggregate as sources of truth.
    For status=unavailable stubs, skips metric checks.
    """
    errors: list[str] = []

    # Stubs from unavailable models: status=unavailable, metrics={}
    if data.get("status") == "unavailable":
        # Validate stub structure — should have the expected stub keys
        required_stub_keys = {"test_metrics", "cv_aggregate", "status", "reason"}
        missing = required_stub_keys - set(data.keys())
        if missing:
            errors.append(f"  INVALID_STUB: missing keys {missing}")
        reason = data.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            errors.append("  INVALID_STUB: reason must be a nonempty string")
        return errors

    test_metrics: JsonValue = data.get("test_metrics")
    cv_aggregate: JsonValue = data.get("cv_aggregate")
    if isinstance(test_metrics, dict) and test_metrics:
        mae = read_direct_metric(test_metrics, "mae")
        r2 = read_direct_metric(test_metrics, "r2")
    elif test_metrics not in (None, {}):
        errors.append("  INVALID_METRICS: test_metrics must be an object")
        return errors
    elif isinstance(cv_aggregate, dict) and cv_aggregate:
        mae = read_cv_metric(cv_aggregate, "mae")
        r2 = read_cv_metric(cv_aggregate, "r2")
    else:
        errors.append("  NO_METRICS: test_metrics and cv_aggregate both empty or absent")
        return errors

    if not mae.available:
        errors.append(f"  INVALID_MAE: {mae.unavailable_reason}")
    elif mae.value is not None and mae.value < 0:
        errors.append(f"  NEGATIVE_MAE: {mae.value!r} must be >= 0")
    if not r2.available:
        errors.append(f"  INVALID_R2: {r2.unavailable_reason}")

    return errors


validate_metrics = _validate_metrics


def load_result_json(path: Path) -> tuple[JsonObject | None, str | None]:
    """Load JSON from path. Returns (data, error_str). On failure error_str is non-empty."""
    if not path.exists():
        return None, "MISSING"
    if path.stat().st_size == 0:
        return None, "EMPTY_FILE"
    try:
        raw, _identity = load_forecasting_artifact_for_consumer(DATASET_CONFIG, path)
        return raw, None
    except (FeatureSchemaContractError, ValueError, OSError) as exc:
        return None, f"MALFORMED_JSON: {exc}"


# ─── Main validation ──────────────────────────────────────────────────────────

def main() -> int:
    print("=" * 70)
    print("SPE BERG PRODUCTION RESULTS VALIDATION")
    print(f"  Expected: {EXPECTED_MULTI_WELL} multi_well + {EXPECTED_PER_WELL} per_well = {EXPECTED_TOTAL} total")
    print(f"  Active wells: {N_ACTIVE_WELLS} (well_1..well_53; no shutdown prefilter)")
    print(f"  Unavailable model stubs: {sorted(UNAVAILABLE_MODELS)} (Python 3.13 incompatible)")
    print("=" * 70)

    n_found = 0
    n_valid = 0
    n_missing = 0
    n_invalid = 0

    missing_files: list[str] = []
    invalid_files: list[tuple[str, list[str]]] = []

    # ── Validate multi_well files ──────────────────────────────────────────────
    print("\n[1/2] Checking multi_well files ({} expected)...".format(EXPECTED_MULTI_WELL))
    for model in MODELS:
        for h in HORIZONS:
            path = RESULTS_DIR / model / f"spe_berg_h{h}_multi_well.json"
            data, err = load_result_json(path)

            if err is not None or data is None:
                n_missing += 1
                missing_files.append(str(path))
                print(f"  ✗ MISSING  {path.relative_to(RESULTS_DIR)}")
                continue

            n_found += 1
            metric_errors = _validate_metrics(data, path)
            if metric_errors:
                n_invalid += 1
                invalid_files.append((str(path), metric_errors))
                print(f"  ✗ INVALID  {path.relative_to(RESULTS_DIR)}: {metric_errors[0].strip()}")
            else:
                n_valid += 1
                status = data.get("status", "ok")
                if status == "unavailable":
                    label = f"  ✓ STUB     {path.relative_to(RESULTS_DIR)} (unavailable)"
                else:
                    tm: JsonValue = data.get("test_metrics")
                    if isinstance(tm, dict) and tm:
                        mae = read_direct_metric(tm, "mae")
                        r2 = read_direct_metric(tm, "r2")
                    else:
                        cv: JsonValue = data.get("cv_aggregate")
                        mae = read_cv_metric(cv, "mae")
                        r2 = read_cv_metric(cv, "r2")
                    label = (
                        f"  ✓ OK       {path.relative_to(RESULTS_DIR)}  "
                        f"mae={format_metric(mae, precision=4)}  "
                        f"r2={format_metric(r2, precision=4)}"
                    )
                print(label)

    # ── Validate per_well files ────────────────────────────────────────────────
    print(f"\n[2/2] Checking per_well files ({EXPECTED_PER_WELL} expected across {N_ACTIVE_WELLS} wells)...")
    per_well_ok = 0
    per_well_missing = 0
    per_well_invalid = 0

    for model in MODELS:
        for h in HORIZONS:
            for well_id in ACTIVE_WELL_IDS:
                well_name = f"well_{well_id}"
                path = RESULTS_DIR / model / f"spe_berg_h{h}_per_well_{well_name}.json"
                data, err = load_result_json(path)

                if err is not None or data is None:
                    n_missing += 1
                    per_well_missing += 1
                    missing_files.append(str(path))
                    continue

                n_found += 1
                metric_errors = _validate_metrics(data, path)
                if metric_errors:
                    n_invalid += 1
                    per_well_invalid += 1
                    invalid_files.append((str(path), metric_errors))
                else:
                    n_valid += 1
                    per_well_ok += 1

    print(f"  per_well results: {per_well_ok} valid, {per_well_missing} missing, {per_well_invalid} invalid")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print(f"  Files expected:   {EXPECTED_TOTAL}")
    print(f"  Files found:      {n_found}")
    print(f"  Files valid:      {n_valid}")
    print(f"  Files missing:    {n_missing}")
    print(f"  Files invalid:    {n_invalid}")
    print("=" * 70)

    if missing_files:
        print(f"\nMISSING ({len(missing_files)}):")
        # Show first 20 missing files to avoid flooding output
        for p in missing_files[:20]:
            print(f"  - {p}")
        if len(missing_files) > 20:
            print(f"  ... and {len(missing_files) - 20} more")

    if invalid_files:
        print(f"\nINVALID ({len(invalid_files)}):")
        for p, errs in invalid_files[:20]:
            print(f"  - {p}: {errs[0].strip()}")
        if len(invalid_files) > 20:
            print(f"  ... and {len(invalid_files) - 20} more")

    # Exit 0 only when all expected files are present and valid
    if n_missing == 0 and n_invalid == 0 and n_found == EXPECTED_TOTAL:
        print("\n✅ ALL RESULTS VALID — sweep complete")
        return 0
    else:
        print(f"\n❌ VALIDATION FAILED — {n_missing} missing, {n_invalid} invalid")
        return 1


if __name__ == "__main__":
    sys.exit(main())
