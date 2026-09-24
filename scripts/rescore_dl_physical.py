#!/usr/bin/env python3
"""Rescore a DL final artifact without modifying it or retraining its model.

  python -m scripts.rescore_dl_physical --input DL_FINAL.json --output NEW.json
Use --scale log to prove exact Volve log-space metric reproduction. Requires the
same processed data/configs as the source artifact, including its train pool.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path

import numpy as np

from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.utils.serialization import JsonValue, make_serializable_mapping
from scripts.run_zero_shot_evaluation import (
    evaluator_code_version,
    load_protocol,
    metric_inputs,
    sample_identities,
    scale_transform,
    stored_to_physical,
)


def rescore_artifact(source_path: Path, output_path: Path, *, scale: str = "physical") -> dict[str, JsonValue]:
    source_path, output_path = Path(source_path), Path(output_path)
    if source_path.resolve() == output_path.resolve():
        raise ValueError("output must be a NEW file, never the source artifact")
    if output_path.exists():
        raise FileExistsError(output_path)
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    if not isinstance(source, dict) or source.get("final_eval") is not True:
        raise ValueError("source must be a completed DL final-evaluation artifact")
    evidence = source["test_metrics"]["forecasting_metric_evidence"]
    witness = evidence["productive_mask_witness"]
    points = witness["points"]
    dataset_name = points[0]["forecast_origin_id"].split(":", 1)[0]
    horizon = int(source["split_metadata"]["horizon"])
    protocol = load_protocol(dataset_name, horizon)
    indices = protocol.test_indices
    targets, kwargs = metric_inputs(protocol, indices, scale=scale)
    expected_points = kwargs["forecast_point_identity"]
    if len(points) != targets.size or expected_points is None:
        raise ValueError("source test-point population differs from DL holdout")
    for point, expected in zip(points, expected_points, strict=True):
        if any(point[key] != expected[key] for key in ("forecast_origin_id", "logical_sample_id", "horizon_offset", "position")):
            raise ValueError("source test identities differ from DL holdout")
    for key in ("data_fingerprint", "split_fingerprint"):
        if witness[key] != kwargs[key]:
            raise ValueError(f"source {key} differs from local DL data/config")
    mask = kwargs["observed_target_mask"]
    if not np.array_equal(np.asarray(evidence["observed_target_mask"]), mask.ravel()):
        raise ValueError("source observed-target mask differs from DL holdout")
    stored_targets, _, _ = protocol.runner._collect_forecasting_mase_context(indices)
    source_targets = np.full(targets.shape, np.nan, dtype=np.float64)
    source_predictions = np.full(targets.shape, np.nan, dtype=np.float64)
    source_targets[mask] = np.asarray(evidence["observed_targets"], dtype=np.float64)
    source_predictions[mask] = np.asarray(evidence["observed_predictions"], dtype=np.float64)
    if stored_targets is None or not np.array_equal(source_targets, stored_targets, equal_nan=True):
        raise ValueError("source targets differ from local stored DL targets")
    if not np.isfinite(source_predictions[mask]).all():
        raise ValueError("source observed predictions must be finite")
    if scale == "physical":
        source_predictions = stored_to_physical(source_predictions, dataset_name)
        source_targets = stored_to_physical(source_targets, dataset_name)
    metrics = MetricRegistry.compute_forecasting(source_predictions, source_targets, **kwargs)
    serialized_metrics = make_serializable_mapping(metrics)
    if scale == "log" and serialized_metrics != source["test_metrics"]:
        raise ValueError("log round-trip did not exactly reproduce source metrics")
    identities = sample_identities(protocol.dataset, indices)
    result = make_serializable_mapping({
        "schema_version": 1, "artifact_kind": "dl_scale_rescore", "dataset": dataset_name,
        "horizon": horizon, "score_scale": scale, "n_test": len(indices),
        "source_artifact": str(source_path),
        "source_artifact_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_claim_grade": source.get("claim_grade"),
        "metrics": serialized_metrics, "metric_aliases": {f"metrics_{scale}": "metrics"},
        "scale_transform": scale_transform(dataset_name),
        "scale_note": "Physical scoring converts stored predictions, test targets and train MASE targets; log mode preserves stored values exactly.",
        "test_sample_identity_sha256": hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest(),
        "evaluator_code_version": evaluator_code_version(),
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents races or symlink-based source replacement.
    with output_path.open("x") as handle:
        handle.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", choices=("physical", "log"), default="physical")
    args = parser.parse_args(argv)
    result = rescore_artifact(args.input, args.output, scale=args.scale)
    print(json.dumps({key: result[key] for key in ("dataset", "horizon", "score_scale", "n_test", "source_artifact_sha256")}))


if __name__ == "__main__":
    main()
