#!/usr/bin/env python3
"""Audit multi-well identity representation from real forecasting batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Final

from offshore_dl.analysis.forecasting_repair_multiwell import audit_real_dataset
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.utils.atomic_output import atomic_write_text

SUPPORTED_DATASETS: Final = ("ganymede", "volve", "spe_berg", "inner_mongolia")
DETERMINATION_KEYS: Final = (
    "training_batch", "metadata_well_identity", "tensor_well_identity",
    "one_hot_identity", "embedding_identity", "model_constructor_support",
    "input_scaling_scope", "target_scaling_scope", "input_imputation_scope",
    "per_well_target_statistics", "cross_well_target_ratios",
    "positive_control", "MULTIWELL_IDENTITY_UNREPRESENTED",
    "MULTIWELL_GLOBAL_SCALE_MISMATCH",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit multi-well identity and scaling without training.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=SUPPORTED_DATASETS,
        default=list(SUPPORTED_DATASETS),
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser


def _unavailable_result(dataset_name: str, processed: Path) -> JsonObject:
    reason = "processed_parquet_unavailable"
    configured_path = str(processed.resolve())
    determinations: JsonObject = {}
    for key in DETERMINATION_KEYS:
        determinations[key] = {
            "status": "NOT_ASSESSABLE",
            "reason": reason,
            "evidence": {
                "configured_processed_path": configured_path,
                "directory_exists": processed.exists(),
                "parquet_count": 0,
            },
        }
    return {
        "dataset": dataset_name,
        "status": "unavailable",
        "reason": reason,
        "path": configured_path,
        **determinations,
    }


def _render_markdown(document: JsonObject) -> str:
    lines = ["# Forecasting multi-well representation audit", ""]
    datasets = document["datasets"]
    if not isinstance(datasets, dict):
        msg = "audit document datasets must be an object"
        raise TypeError(msg)
    for name, result in datasets.items():
        lines.extend((f"## {name}", ""))
        if not isinstance(result, dict) or result.get("status") != "audited":
            reason = result.get("reason", "unavailable") if isinstance(result, dict) else "unavailable"
            path = result.get("path", "unknown") if isinstance(result, dict) else "unknown"
            lines.extend((
                f"Status: unavailable (`{reason}`)",
                f"Configured processed path: `{path}`",
                "",
                "| Determination | Status |",
                "| --- | --- |",
                *(f"| `{key}` | `NOT_ASSESSABLE` |" for key in DETERMINATION_KEYS),
                "",
            ))
            continue
        lines.extend((
            f"- `MULTIWELL_IDENTITY_UNREPRESENTED={str(result['MULTIWELL_IDENTITY_UNREPRESENTED']).lower()}`",
            f"- `MULTIWELL_GLOBAL_SCALE_MISMATCH={str(result['MULTIWELL_GLOBAL_SCALE_MISMATCH']).lower()}`",
            f"- Positive control: `{result['positive_control']}`",
            f"- Cross-well ratios: `{result['cross_well_target_ratios']}`",
            "", "Per-well target statistics are recorded in the JSON artifact.", "",
        ))
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    args = _parser().parse_args()
    results: JsonObject = {}
    for dataset_name in args.datasets:
        processed = Path("data/processed") / dataset_name
        if not processed.exists() or not any(processed.glob("*.parquet")):
            results[dataset_name] = _unavailable_result(dataset_name, processed)
            continue
        results[dataset_name] = audit_real_dataset(dataset_name)
    document: JsonObject = {
        "schema": "offshore_dl.forecasting_multiwell_representation_audit",
        "schema_version": 1,
        "method": "real_governed_training_pool_first_batch_no_training",
        "datasets": results,
    }
    encoded = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    atomic_write_text(args.out_json, encoded)
    atomic_write_text(args.out_md, _render_markdown(document))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
