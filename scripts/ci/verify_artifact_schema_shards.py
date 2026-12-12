#!/usr/bin/env python3
"""Prove that the artifact-schema shards exactly partition the original lane.

The proof is computed over real collected pytest node IDs rather than over file
paths, because one shard is split *inside* a single heavily parametrized module.
A file-level argument could not show that such a split is exhaustive.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

ROOT: Final = Path(__file__).resolve().parents[2]

HPO_SCHEMA: Final = "tests/test_hpo_result_schema.py"
PREDICTION_ARTIFACTS: Final = "tests/test_prediction_artifacts.py"
PREPROCESSING_SCHEMA: Final = "tests/test_preprocessing_schema.py"
FORECASTING_SCHEMA: Final = "tests/test_forecasting_artifact_schema_r4.py"
CAMPAIGN_MANIFEST: Final = "tests/test_campaign_manifest.py"

ORIGINAL_SET: Final = (
    HPO_SCHEMA,
    PREDICTION_ARTIFACTS,
    PREPROCESSING_SCHEMA,
    FORECASTING_SCHEMA,
    CAMPAIGN_MANIFEST,
)

# The forecasting module parametrizes most of its cost by dataset. Measured
# locally: 460 nodes / 1313s, of which 368 dataset-tagged nodes carry ~3.56s
# each and the 92 untagged nodes cost 2.69s in total.
DATASET_TOKENS: Final = ("ganymede", "spe_berg", "volve", "inner_mongolia")

SHARDS: Final = (
    {
        "name": "artifact-schemas-hpo-prediction-campaign",
        "files": (HPO_SCHEMA, PREDICTION_ARTIFACTS, CAMPAIGN_MANIFEST),
        "datasets": (),
        "claims_untagged": False,
    },
    {
        "name": "artifact-schemas-preprocessing",
        "files": (PREPROCESSING_SCHEMA,),
        "datasets": (),
        "claims_untagged": False,
    },
    {
        "name": "artifact-schemas-forecasting-ganymede",
        "files": (FORECASTING_SCHEMA,),
        "datasets": ("ganymede",),
        "claims_untagged": True,
    },
    {
        "name": "artifact-schemas-forecasting-volve",
        "files": (FORECASTING_SCHEMA,),
        "datasets": ("volve",),
        "claims_untagged": False,
    },
    {
        "name": "artifact-schemas-forecasting-spe-berg",
        "files": (FORECASTING_SCHEMA,),
        "datasets": ("spe_berg",),
        "claims_untagged": False,
    },
    {
        "name": "artifact-schemas-forecasting-inner-mongolia",
        "files": (FORECASTING_SCHEMA,),
        "datasets": ("inner_mongolia",),
        "claims_untagged": False,
    },
)

SHARD_NAMES: Final = tuple(shard["name"] for shard in SHARDS)


COLLECT_TIMEOUT_SECONDS: Final = 300
EXCERPT_LIMIT: Final = 400


class ShardError(RuntimeError):
    pass


def _excerpt(stream: str) -> str:
    text = stream.strip()
    return text[:EXCERPT_LIMIT] + "…" if len(text) > EXCERPT_LIMIT else text


def node_file(node_id: str) -> str:
    return node_id.split("::", 1)[0]


def dataset_tokens_in(node_id: str) -> tuple[str, ...]:
    """Return every dataset token that appears as a distinct parameter field."""

    start = node_id.find("[")
    if start < 0:
        return ()
    parameters = node_id[start + 1 : node_id.rfind("]")]
    fields = set(parameters.split("-"))
    return tuple(token for token in DATASET_TOKENS if token in fields)


def collect_node_ids(paths: tuple[str, ...]) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "--collect-only",
        "-q",
        "-o",
        "addopts=",
        "-p",
        "no:cacheprovider",
        *paths,
    ]
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=COLLECT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as error:
        raise ShardError(
            "pytest collection timed out after "
            f"{COLLECT_TIMEOUT_SECONDS}s; the partition cannot be proved"
        ) from error
    except OSError as error:
        raise ShardError(f"pytest collection could not be started: {error}") from error

    # Healthy modules still emit node IDs when another module fails to collect,
    # so a nonzero exit must fail closed or the proof validates a truncated set.
    if result.returncode != 0:
        raise ShardError(
            f"pytest collection failed with exit code {result.returncode}; "
            "the artifact-schema set is incomplete and cannot be partitioned. "
            f"stdout={_excerpt(result.stdout)} stderr={_excerpt(result.stderr)}"
        )

    node_ids = sorted(
        line.strip()
        for line in result.stdout.splitlines()
        if "::" in line and line.strip().startswith("tests/")
    )
    if not node_ids:
        raise ShardError(
            "pytest collected no artifact-schema node IDs; "
            f"exit={result.returncode} stderr={_excerpt(result.stderr)}"
        )
    return node_ids


def assign(node_id: str) -> str:
    """Map one collected node ID to exactly one shard name."""

    path = node_file(node_id)
    candidates = [shard for shard in SHARDS if path in shard["files"]]
    if not candidates:
        raise ShardError(f"node ID belongs to no declared shard file: {node_id}")
    if len(candidates) == 1 and not candidates[0]["datasets"]:
        return str(candidates[0]["name"])

    tokens = dataset_tokens_in(node_id)
    if len(tokens) > 1:
        raise ShardError(f"node ID matches multiple dataset tokens: {node_id}")
    if tokens:
        token = tokens[0]
        for shard in candidates:
            if token in shard["datasets"]:
                return str(shard["name"])
        raise ShardError(f"dataset token {token} is claimed by no shard: {node_id}")
    for shard in candidates:
        if shard["claims_untagged"]:
            return str(shard["name"])
    raise ShardError(f"untagged node ID is claimed by no shard: {node_id}")


def partition_facts(original: list[str], membership: dict[str, list[str]]) -> dict[str, Any]:
    sets = {name: set(nodes) for name, nodes in membership.items()}
    union: set[str] = set().union(*sets.values()) if sets else set()
    original_nodes = set(original)
    pairwise = {f"{left}|{right}": sorted(sets[left] & sets[right])
                for left, right in itertools.combinations(membership, 2)}
    duplicates = sorted(node for nodes in membership.values()
                        for node in {node for node in nodes if nodes.count(node) > 1})
    return {
        "original_node_count": len(original_nodes),
        "shard_node_counts": {name: len(sets[name]) for name in membership},
        "shard_sets": {name: sorted(sets[name]) for name in membership},
        "pairwise_intersections": pairwise, "union_node_count": len(union),
        "dropped": sorted(original_nodes - union), "unexpected": sorted(union - original_nodes),
        "duplicates": duplicates, "union_equals_original": bool(original) and union == original_nodes,
        "all_pairwise_intersections_empty": not any(pairwise.values()),
        "no_duplicate_assignment": not duplicates, "no_test_missing": not original_nodes - union,
    }


def build_proof() -> dict[str, object]:
    errors: list[str] = []
    missing_paths = sorted(path for path in ORIGINAL_SET if not (ROOT / path).is_file())
    if missing_paths:
        errors.append("one or more referenced test paths do not exist")

    membership: dict[str, list[str]] = {name: [] for name in SHARD_NAMES}
    original: list[str] = []
    try:
        original = collect_node_ids(ORIGINAL_SET)
        for node_id in original:
            membership[assign(node_id)].append(node_id)
    except ShardError as error:
        errors.append(str(error))

    facts = partition_facts(original, membership)
    for pair, overlap in facts["pairwise_intersections"].items():
        if overlap:
            left, right = pair.split("|")
            errors.append(f"shards {left} and {right} are not disjoint")
    if original and not facts["union_equals_original"]:
        errors.append("shard union does not equal the original artifact-schema set")
    if facts["duplicates"]:
        errors.append("one or more node IDs are assigned more than once")
    if facts["dropped"]:
        errors.append("one or more original node IDs are missing from every shard")

    return {
        "status": "fail" if errors else "pass",
        "original_files": sorted(ORIGINAL_SET),
        "shard_names": list(SHARD_NAMES),
        **facts,
        "missing_paths": missing_paths,
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("json", "human"), default="json")
    parser.add_argument("--list-shard", choices=SHARD_NAMES)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    proof = build_proof()

    if args.list_shard:
        shard_sets = proof["shard_sets"]
        assert isinstance(shard_sets, dict)
        if proof["status"] != "pass":
            for error in proof["errors"]:
                print(f"::error::{error}", file=sys.stderr)
            return 1
        print("\n".join(shard_sets[args.list_shard]))
        return 0

    if args.format == "json":
        printable = {
            key: value for key, value in proof.items() if key != "shard_sets"
        }
        print(json.dumps(printable, indent=2, sort_keys=True))
    else:
        print(f"status={proof['status']}")
        print(f"original_node_count={proof['original_node_count']}")
        print(f"shard_node_counts={json.dumps(proof['shard_node_counts'])}")
        print(f"union_equals_original={str(proof['union_equals_original']).lower()}")
        print(
            "all_pairwise_intersections_empty="
            f"{str(proof['all_pairwise_intersections_empty']).lower()}"
        )
        print(f"no_duplicate_assignment={str(proof['no_duplicate_assignment']).lower()}")
        print(f"no_test_missing={str(proof['no_test_missing']).lower()}")
    for error in proof["errors"]:
        print(f"::error::{error}", file=sys.stderr)
    return 0 if proof["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
