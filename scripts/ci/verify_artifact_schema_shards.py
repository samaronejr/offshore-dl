#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[2]
ORIGINAL_SET: Final = (
    "tests/test_hpo_result_schema.py",
    "tests/test_prediction_artifacts.py",
    "tests/test_preprocessing_schema.py",
    "tests/test_forecasting_artifact_schema_r4.py",
    "tests/test_campaign_manifest.py",
)
SHARD_1_SET: Final = (
    "tests/test_hpo_result_schema.py",
    "tests/test_prediction_artifacts.py",
    "tests/test_campaign_manifest.py",
)
SHARD_2_SET: Final = (
    "tests/test_preprocessing_schema.py",
    "tests/test_forecasting_artifact_schema_r4.py",
)


def build_proof() -> dict[str, object]:
    original = set(ORIGINAL_SET)
    shard_1 = set(SHARD_1_SET)
    shard_2 = set(SHARD_2_SET)
    union = shard_1 | shard_2
    intersection = shard_1 & shard_2
    missing_paths = sorted(path for path in original if not (ROOT / path).is_file())
    dropped = original - union
    unexpected = union - original
    errors: list[str] = []
    if union != original:
        errors.append("shard union does not equal the original artifact-schema set")
    if intersection:
        errors.append("artifact-schema shards are not disjoint")
    if missing_paths:
        errors.append("one or more referenced test paths do not exist")
    return {
        "status": "fail" if errors else "pass",
        "original_set": sorted(original),
        "shard_1_set": sorted(shard_1),
        "shard_2_set": sorted(shard_2),
        "union": sorted(union),
        "intersection": sorted(intersection),
        "dropped": sorted(dropped),
        "unexpected": sorted(unexpected),
        "missing_paths": missing_paths,
        "union_equals_original": union == original,
        "intersection_is_empty": not intersection,
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prove that the artifact-schema shards exactly partition the old lane."
    )
    parser.add_argument("--format", choices=("json", "human"), default="json")
    parser.add_argument("--list-shard", choices=("1", "2"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    proof = build_proof()
    if args.list_shard == "1":
        print("\n".join(SHARD_1_SET))
    elif args.list_shard == "2":
        print("\n".join(SHARD_2_SET))
    elif args.format == "json":
        print(json.dumps(proof, indent=2, sort_keys=True))
    else:
        print(f"status={proof['status']}")
        for key in (
            "original_set",
            "shard_1_set",
            "shard_2_set",
            "union",
            "intersection",
        ):
            print(f"{key}={json.dumps(proof[key])}")
        print(f"union_equals_original={str(proof['union_equals_original']).lower()}")
        print(f"intersection_is_empty={str(proof['intersection_is_empty']).lower()}")
    return 0 if proof["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
