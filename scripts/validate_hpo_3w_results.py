#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import TypeGuard

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.evaluation.aggregation import format_metric, read_direct_metric
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object, parse_json_value
from offshore_dl.training.hpo_artifact_writer import existing_claim_grade_path
from offshore_dl.training.hpo_result_schema import (
    IncompleteHpoResult,
    assess_hpo_model_result,
)

DEFAULT_OUTPUT_DIR = Path("results/hpo")
DEFAULT_MANIFEST = Path("scripts/hpo_3w_models.txt")
REQUIRED_SPLIT_KEYS = ("n_train", "n_test", "n_cv_folds")


class _Args(argparse.Namespace):
    campaign_id: str = ""
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    manifest: str = str(DEFAULT_MANIFEST)
    models: list[str] | None = None
    preprocessing_profile: str | None = None
    require_best_param: list[str] = []
    require_best_kwargs_model_shape: bool = False
    write_summary: bool = False
    allow_incomplete: bool = False


def load_manifest(path: Path) -> list[str]:
    models: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            models.append(line)
    return models


def load_json(path: Path) -> JsonObject | None:
    try:
        raw = parse_json_value(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return raw if is_json_object(raw) else None


def nonempty_mapping(value: JsonValue) -> TypeGuard[JsonObject]:
    return is_json_object(value) and bool(value)


def split_metadata(data: JsonObject) -> JsonObject:
    meta = data.get("split_metadata")
    if meta is not None:
        if not nonempty_mapping(meta):
            return {}
        return dict(meta)
    return {k: data.get(k) for k in REQUIRED_SPLIT_KEYS if data.get(k) is not None}


def validate_result(
    data: JsonValue | None,
    required_best_params: tuple[str, ...] = (),
    require_best_kwargs_model_shape: bool = False,
) -> tuple[bool, list[str]]:
    assessment = assess_hpo_model_result(data, dataset="3w")
    if isinstance(assessment, IncompleteHpoResult):
        return False, [
            f"{issue.code}:{issue.field}" for issue in assessment.issues
        ]
    payload = assessment.payload
    reasons: list[str] = []
    hpo_value = payload.get("hpo")
    hpo = hpo_value if is_json_object(hpo_value) else {}
    best_params_value = hpo.get("best_params")
    best_params = best_params_value if is_json_object(best_params_value) else {}
    for param in required_best_params:
        if best_params.get(param) in (None, ""):
            reasons.append(f"missing_hpo.best_params.{param}")

    if require_best_kwargs_model_shape:
        best_kwargs = payload.get("best_kwargs")
        model_shape_metadata = payload.get("model_shape_metadata")
        if not nonempty_mapping(best_kwargs):
            reasons.append("missing_best_kwargs")
        if not nonempty_mapping(model_shape_metadata):
            reasons.append("missing_model_shape_metadata")
        if nonempty_mapping(best_kwargs) and nonempty_mapping(model_shape_metadata):
            for key in ("branch_mode", "n_vars", "raw_n_vars", "profile_n_vars"):
                expected = model_shape_metadata.get(key)
                observed = best_kwargs.get(key)
                if expected is None:
                    reasons.append(f"missing_model_shape_metadata.{key}")
                elif observed != expected:
                    reasons.append(f"mismatch_best_kwargs.{key}_model_shape_metadata.{key}")

    return not reasons, reasons


def result_path(
    output_dir: Path,
    campaign_id: str,
    model: str,
    preprocessing_profile: str | None = None,
) -> Path:
    path = output_dir / "3w" / campaign_id
    if preprocessing_profile:
        path = path / preprocessing_profile
    return path / f"{model}.json"


def build_summary(
    *,
    output_dir: Path,
    campaign_id: str,
    models: list[str],
    allow_incomplete: bool,
    preprocessing_profile: str | None = None,
    required_best_params: tuple[str, ...] = (),
    require_best_kwargs_model_shape: bool = False,
) -> tuple[dict[str, JsonObject], bool]:
    _ = allow_incomplete
    summary: dict[str, JsonObject] = {}
    all_valid = True
    for model in models:
        source_path = result_path(output_dir, campaign_id, model, preprocessing_profile)
        claim_path = existing_claim_grade_path(source_path, "3w")
        path = claim_path if claim_path is not None else source_path
        data = load_json(path)
        valid, reasons = validate_result(
            data,
            required_best_params=required_best_params,
            require_best_kwargs_model_shape=require_best_kwargs_model_shape,
        )
        if not valid:
            all_valid = False
        hpo_value: JsonValue = data.get("hpo", {}) if data is not None else {}
        test_value: JsonValue = data.get("test_metrics", {}) if data is not None else {}
        hpo = hpo_value if is_json_object(hpo_value) else {}
        test_metrics = test_value if is_json_object(test_value) else {}
        best_value = read_direct_metric(hpo, "best_value")
        test_f1 = read_direct_metric(test_metrics, "f1_macro")
        test_accuracy = read_direct_metric(test_metrics, "accuracy")
        summary[model] = {
            "status": "ok" if valid else "invalid",
            "path": str(path),
            "reasons": [reason for reason in reasons],
            "best_value": best_value.value,
            "best_value_reason": best_value.unavailable_reason,
            "n_trials": hpo.get("n_trials"),
            "test_f1_macro": test_f1.value,
            "test_f1_macro_reason": test_f1.unavailable_reason,
            "test_accuracy": test_accuracy.value,
            "test_accuracy_reason": test_accuracy.unavailable_reason,
            "hpo": hpo,
            "test_metrics": test_metrics,
            "cv_aggregate": data.get("cv_aggregate", {}) if data is not None else {},
            "split_metadata": split_metadata(data) if data is not None else {},
        }
    return summary, all_valid


def print_table(summary: dict[str, JsonObject]) -> None:
    print("model             status   best_value   test_f1    trials  path/reasons")
    print("-" * 100)
    for model, row in summary.items():
        best = read_direct_metric(row, "best_value")
        f1 = read_direct_metric(row, "test_f1_macro")
        trials = row.get("n_trials")
        reason_values = row.get("reasons")
        reasons = [reason for reason in reason_values if isinstance(reason, str)] if isinstance(reason_values, list) else []
        detail = str(row.get("path", "")) if row.get("status") == "ok" else ",".join(reasons)
        print(
            f"{model:<17} {row['status']:<8} "
            f"{format_metric(best):>10} "
            f"{format_metric(f1):>9} "
            f"{trials if trials is not None else '-':>7}  {detail}"
        )


def _atomic_write_summary(path: Path, summary: dict[str, JsonObject]) -> None:
    encoded = json.dumps(summary, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            _ = stream.write(encoded)
        _ = temporary.replace(path)
    except OSError:
        if temporary is not None:
            _ = temporary.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-id", required=True, help="Campaign id under results/hpo/3w/")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="HPO output root")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Model manifest path")
    parser.add_argument("--models", nargs="+", default=None, help="Validate only these models")
    parser.add_argument(
        "--preprocessing-profile",
        default=None,
        help="Optional 3W classification preprocessing profile path segment",
    )
    parser.add_argument(
        "--require-best-param",
        action="append",
        default=[],
        help="Require hpo.best_params.<name> before accepting a result; repeat for multiple keys",
    )
    parser.add_argument(
        "--require-best-kwargs-model-shape",
        action="store_true",
        help=(
            "Require best_kwargs branch/shape fields to match model_shape_metadata; "
            "useful for shape-changing preprocessing profiles."
        ),
    )
    parser.add_argument("--write-summary", action="store_true", help="Write summary.json if validation passes")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        default=os.environ.get("ALLOW_INCOMPLETE") == "1",
        help="Print incomplete diagnostics without changing validation, writes, or exit status",
    )
    args = _Args()
    _ = parser.parse_args(namespace=args)

    output_dir = Path(args.output_dir)
    models = args.models or load_manifest(Path(args.manifest))
    if not models:
        parser.error("no models supplied and manifest is empty/missing")

    summary, all_valid = build_summary(
        output_dir=output_dir,
        campaign_id=args.campaign_id,
        models=models,
        allow_incomplete=args.allow_incomplete,
        preprocessing_profile=args.preprocessing_profile,
        required_best_params=tuple(args.require_best_param),
        require_best_kwargs_model_shape=args.require_best_kwargs_model_shape,
    )
    print_table(summary)

    if args.write_summary:
        if not all_valid:
            print(
                "\nRefusing to write final summary: validation failed", file=sys.stderr
            )
        else:
            summary_dir = output_dir / "3w" / args.campaign_id
            if args.preprocessing_profile:
                summary_dir = summary_dir / args.preprocessing_profile
            summary_path = summary_dir / "summary.json"
            _atomic_write_summary(summary_path, summary)
            print(f"\nSummary written: {summary_path}")

    if all_valid:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
