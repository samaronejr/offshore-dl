#!/usr/bin/env python3
"""Validate Stage-2 CPU-lane fixed-config results against their grant.

The CPU lane runs no Optuna study, so ``validate_hpo_3w_results.py
--require-segmented`` can never accept it. This is the separate, lighter
validator for the ``offshore_dl.stage2_fixed_grant`` envelope.

For every granted variant it asserts, under ``results_root[variant]``:

- ``result.json`` parses with schema ``offshore_dl.stage2_fixed_result`` v1 and
  carries the required completeness fields;
- the recorded holdout contract is exactly ``stratified_group`` over
  ``instance_id`` with ``test_ratio`` 0.2 and ``seed`` 42, and the CV contract
  is exactly 5 grouped folds at seed 42;
- every required metric in ``test_metrics``, each ``cv_fold_results`` entry and
  ``cv_aggregate`` is a finite number, or a documented unavailable marker
  (``<name>_valid: false`` + ``<name>_unavailable_reason`` + null value);
- the recorded source commit/tree, SIF, dataset fingerprint/manifest and
  base/data/model config SHA-256 match the grant's pins;
- the recorded feature-cache authorized key equals the grant's
  ``feature_cache_keys[variant]`` and a HIT consumed exactly that key;
- ``receipt.json`` is an ``offshore_dl.stage2_publication_receipt`` whose
  ``artifacts["result.json"]`` equals the SHA-256 of the result bytes on disk.

Exit 0 when every granted variant validates; exit 1 listing per-variant
``REJECTED=<code>:<detail>`` rows otherwise; exit 4 ``REFUSED=<code>`` when
the grant itself fails the offline gate. Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.lib import stage2_grant

RESULT_SCHEMA = "offshore_dl.stage2_fixed_result"
RESULT_SCHEMA_VERSION = 1
RECEIPT_SCHEMA = "offshore_dl.stage2_publication_receipt"
RECEIPT_SCHEMA_VERSION = 1

REQUIRED_METRICS = ("accuracy", "f1_macro", "f1_weighted", "auc_pr", "edr")
HOLDOUT_CONTRACT = {
    "mode": "stratified_group",
    "test_ratio": 0.2,
    "seed": 42,
    "group_key": "instance_id",
}
CV_CONTRACT = {
    "n_folds": 5,
    "seed": 42,
    "mode": "stratified_group",
    "group_key": "instance_id",
}
RESULT_REQUIRED_FIELDS = (
    "schema",
    "schema_version",
    "variant",
    "campaign_id",
    "feature_variant",
    "data_config",
    "model_config",
    "source",
    "sif_sha256",
    "dataset_fingerprint",
    "dataset_manifest_sha256",
    "config_sha256",
    "feature_cache",
    "holdout",
    "cv",
    "n_cv_folds",
    "n_train",
    "n_test",
    "test_metrics",
    "cv_fold_results",
    "cv_aggregate",
    "test_predictions",
    "test_targets",
    "test_instance_ids",
    "test_probability_columns",
)


def _finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _metric_issues(metrics: object, where: str) -> list[str]:
    """Required metrics must be finite or a documented unavailable marker."""
    issues: list[str] = []
    if not isinstance(metrics, dict):
        return [f"result_incomplete:{where} must be a mapping"]
    for name in REQUIRED_METRICS:
        if name not in metrics:
            issues.append(f"result_incomplete:{where}.{name} missing")
            continue
        value = metrics[name]
        valid = metrics.get(f"{name}_valid")
        reason = metrics.get(f"{name}_unavailable_reason")
        if valid is not None and not isinstance(valid, bool):
            issues.append(f"non_finite_metric:{where}.{name} invalid validity flag")
            continue
        if valid is False:
            if not (isinstance(reason, str) and reason.strip()) or value is not None:
                issues.append(
                    f"non_finite_metric:{where}.{name} invalid unavailable marker"
                )
            continue
        if reason is not None and valid is not True:
            issues.append(f"non_finite_metric:{where}.{name} orphan reason")
            continue
        if not _finite(value):
            issues.append(f"non_finite_metric:{where}.{name}")
    return issues


def _aggregate_issues(aggregate: object) -> list[str]:
    issues: list[str] = []
    if not isinstance(aggregate, dict):
        return ["result_incomplete:cv_aggregate must be a mapping"]
    for name in REQUIRED_METRICS:
        mean_key = f"{name}_mean"
        if mean_key not in aggregate:
            issues.append(f"result_incomplete:cv_aggregate.{mean_key} missing")
            continue
        mean = aggregate[mean_key]
        reason = aggregate.get(f"{name}_unavailable_reason")
        if mean is None:
            if not (isinstance(reason, str) and reason.strip()):
                issues.append(f"non_finite_metric:cv_aggregate.{mean_key}")
        elif not _finite(mean):
            issues.append(f"non_finite_metric:cv_aggregate.{mean_key}")
        expected = aggregate.get(f"{name}_expected_count")
        if expected is not None and expected != 5:
            issues.append(f"cv_folds:cv_aggregate.{name}_expected_count != 5")
    return issues


def _load_json(path: Path) -> object | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def validate_variant(grant: stage2_grant.FixedGrant, variant: str) -> list[str]:
    """Return the typed rejection issues for one variant ([] = accepted)."""
    issues: list[str] = []
    root = Path(grant["results_root"][variant])
    result_path = root / "result.json"
    if not result_path.is_file():
        return ["result_missing:result.json"]
    result = _load_json(result_path)
    if not isinstance(result, dict):
        return ["result_schema:result.json is not a JSON object"]

    if result.get("schema") != RESULT_SCHEMA or result.get("schema_version") != RESULT_SCHEMA_VERSION:
        issues.append("result_schema:unsupported result schema")
    for field in RESULT_REQUIRED_FIELDS:
        if field not in result:
            issues.append(f"result_incomplete:{field} missing")
    if issues:
        return issues

    if result["variant"] != variant:
        issues.append("result_identity:variant differs")
    if result["campaign_id"] != grant["campaign_ids"][variant]:
        issues.append("result_identity:campaign_id differs")
    if result["feature_variant"] != stage2_grant.VARIANT_FEATURE_VARIANT[variant]:
        issues.append("result_identity:feature_variant differs")
    if result["data_config"] != stage2_grant.VARIANT_DATA_CONFIG[variant]:
        issues.append("result_identity:data_config differs")
    if result["model_config"] != stage2_grant.MODEL_CONFIG:
        issues.append("result_identity:model_config differs")

    source = result["source"]
    if not isinstance(source, dict):
        issues.append("result_incomplete:source must be a mapping")
    else:
        for key in ("commit", "tree"):
            if source.get(key) != grant["source"][key]:
                issues.append(f"pin_mismatch:source.{key}")
    for field, pinned in (
        ("sif_sha256", grant["sif_sha256"]),
        ("dataset_fingerprint", grant["dataset_fingerprint"]),
        ("dataset_manifest_sha256", grant["dataset_manifest_sha256"]),
    ):
        if result[field] != pinned:
            issues.append(f"pin_mismatch:{field}")
    config = result["config_sha256"]
    if not isinstance(config, dict):
        issues.append("result_incomplete:config_sha256 must be a mapping")
    else:
        for key, pinned in (
            ("base", grant["config_sha256"]["base"]),
            ("data", grant["config_sha256"]["data"][variant]),
            ("model", grant["config_sha256"]["model"][variant]),
        ):
            if config.get(key) != pinned:
                issues.append(f"pin_mismatch:config_sha256.{key}")

    cache = result["feature_cache"]
    if not isinstance(cache, dict):
        issues.append("result_incomplete:feature_cache must be a mapping")
    else:
        if cache.get("authorized_key") != grant["feature_cache_keys"][variant]:
            issues.append("pin_mismatch:feature_cache.authorized_key")
        outcome = cache.get("outcome")
        if outcome not in ("HIT", "MISS(integrity)", "ABSENT", "RECOMPUTED"):
            issues.append("result_incomplete:feature_cache.outcome")
        consumed = cache.get("consumed_key")
        if outcome == "HIT":
            if consumed != grant["feature_cache_keys"][variant]:
                issues.append("pin_mismatch:feature_cache.consumed_key")
        elif consumed is not None:
            issues.append("result_incomplete:feature_cache.consumed_key without HIT")

    holdout = result["holdout"]
    if not isinstance(holdout, dict):
        issues.append("result_incomplete:holdout must be a mapping")
    else:
        for key, want in HOLDOUT_CONTRACT.items():
            if holdout.get(key) != want:
                issues.append(f"holdout_contract:{key}")

    cv = result["cv"]
    if not isinstance(cv, dict):
        issues.append("result_incomplete:cv must be a mapping")
    else:
        for key, want in CV_CONTRACT.items():
            if cv.get(key) != want:
                issues.append(f"cv_folds:{key}")

    folds = result["cv_fold_results"]
    if not isinstance(folds, list) or len(folds) != 5:
        issues.append("cv_folds:expected exactly 5 fold results")
    else:
        for index, fold in enumerate(folds):
            if not isinstance(fold, dict):
                issues.append(f"cv_folds:fold {index} is not a mapping")
                continue
            if fold.get("fold_idx") != index:
                issues.append(f"cv_folds:fold_idx[{index}] != {index}")
            issues.extend(_metric_issues(fold.get("metrics"), f"cv_fold_results[{index}]"))
    if result["n_cv_folds"] != 5:
        issues.append("cv_folds:n_cv_folds != 5")

    issues.extend(_metric_issues(result["test_metrics"], "test_metrics"))
    issues.extend(_aggregate_issues(result["cv_aggregate"]))

    for key in ("n_train", "n_test"):
        if type(result[key]) is not int or result[key] <= 0:
            issues.append(f"result_incomplete:{key}")
    for key in ("test_predictions", "test_targets", "test_instance_ids"):
        if not isinstance(result[key], list):
            issues.append(f"result_incomplete:{key}")
        elif type(result["n_test"]) is int and len(result[key]) != result["n_test"]:
            issues.append(f"result_incomplete:{key} length != n_test")
    if not isinstance(result["test_probability_columns"], list):
        issues.append("result_incomplete:test_probability_columns")

    receipt_path = root / "receipt.json"
    if not receipt_path.is_file():
        issues.append("publication_binding:receipt.json missing")
    else:
        receipt = _load_json(receipt_path)
        if not isinstance(receipt, dict):
            issues.append("publication_binding:receipt.json is not a JSON object")
        else:
            if (
                receipt.get("schema") != RECEIPT_SCHEMA
                or receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION
            ):
                issues.append("publication_binding:unsupported receipt schema")
            if receipt.get("variant") != variant:
                issues.append("publication_binding:variant differs")
            if receipt.get("campaign_id") != grant["campaign_ids"][variant]:
                issues.append("publication_binding:campaign_id differs")
            artifacts = receipt.get("artifacts")
            if not isinstance(artifacts, dict):
                issues.append("publication_binding:missing artifacts mapping")
            else:
                recorded = artifacts.get("result.json")
                observed = hashlib.sha256(result_path.read_bytes()).hexdigest()
                if recorded != observed:
                    issues.append("publication_binding:result.json digest differs")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grant", required=True, help="Filled stage2_fixed_grant JSON")
    args = parser.parse_args()

    try:
        grant = stage2_grant.load_grant(args.grant, purpose="audit")
    except stage2_grant.GrantError as error:
        print(f"REFUSED={error.code}: {error.detail}", file=sys.stderr)
        return 4

    print(f"{'variant':<16} {'status':<9} issues")
    print("-" * 72)
    all_valid = True
    for variant in grant["variants"]:
        issues = validate_variant(grant, variant)
        if issues:
            all_valid = False
            print(f"{variant:<16} REJECTED  {';'.join(issues)}")
        else:
            print(f"{variant:<16} ok")
    return 0 if all_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
