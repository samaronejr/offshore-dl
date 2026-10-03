#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import ClassVar, TypeGuard

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.evaluation.aggregation import format_metric, read_direct_metric
from offshore_dl.evaluation.artifact_purpose_guard import (
    ArtifactPurposeError,
    reject_non_claim_artifact,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.hpo_artifact_writer import (
    current_artifact_path,
    path_component,
    result_dir,
)
from offshore_dl.training.hpo_result_schema import (
    IncompleteHpoResult,
    ResultContractError,
    ValidationStatus,
    assess_hpo_model_result,
)
from offshore_dl.training.hpo_source_state import assess_current_hpo_source
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_summary_publication import (
    SummaryPublication,
    complete_summary_row,
    diagnostic_summary_row,
    publish_summary,
)

DEFAULT_OUTPUT_DIR = Path("results/hpo")
DEFAULT_MANIFEST = Path("scripts/hpo_3w_models.txt")


class _Args(argparse.Namespace):
    campaign_id: str = ""
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    manifest: str = str(DEFAULT_MANIFEST)
    models: list[str] | None = None
    preprocessing_profile: str | None = None
    require_best_param: ClassVar[list[str]] = []
    require_best_kwargs_model_shape: bool = False
    write_summary: bool = False
    allow_incomplete: bool = False
    require_segmented: bool = False
    campaign_root: str | None = None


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


def validate_result(
    data: JsonValue | None,
    required_best_params: tuple[str, ...] = (),
    require_best_kwargs_model_shape: bool = False,
) -> tuple[bool, list[str]]:
    assessment = assess_hpo_model_result(data, dataset="3w")
    if isinstance(assessment, IncompleteHpoResult):
        return False, [f"{issue.code}:{issue.field}" for issue in assessment.issues]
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


def _campaign_dir(
    output_dir: Path, campaign_id: str, preprocessing_profile: str | None
) -> Path:
    return result_dir(
        output_dir,
        "3w",
        campaign_id,
        preprocessing_profile=preprocessing_profile,
    )


def result_path(
    output_dir: Path, campaign_id: str, model: str, preprocessing_profile: str | None = None
) -> Path:
    model_name = path_component(model, "model")
    return _campaign_dir(output_dir, campaign_id, preprocessing_profile) / f"{model_name}.json"


def summary_path(
    output_dir: Path, campaign_id: str, preprocessing_profile: str | None = None
) -> Path:
    return _campaign_dir(output_dir, campaign_id, preprocessing_profile) / "summary.json"


def current_result_path(
    output_dir: Path, campaign_id: str, model: str, preprocessing_profile: str | None = None
) -> Path:
    source = result_path(output_dir, campaign_id, model, preprocessing_profile)
    return current_artifact_path(source)


def build_summary(
    *,
    output_dir: Path,
    campaign_id: str,
    models: list[str],
    allow_incomplete: bool,
    preprocessing_profile: str | None = None,
    required_best_params: tuple[str, ...] = (),
    require_best_kwargs_model_shape: bool = False,
    require_segmented: bool = False,
    campaign_root: Path | None = None,
) -> tuple[dict[str, JsonObject], bool]:
    _ = allow_incomplete
    summary: dict[str, JsonObject] = {}
    all_valid = True
    destination = summary_path(output_dir, campaign_id, preprocessing_profile)
    for model in models:
        source = result_path(
            output_dir,
            campaign_id,
            model,
            preprocessing_profile,
        )
        state = assess_current_hpo_source(source, "3w")
        artifact = SummaryArtifact(model, "3w", destination, state.path)
        reasons = list(state.reasons)
        status = state.status
        if state.payload is not None:
            try:
                reject_non_claim_artifact(
                    state.payload,
                    "hpo_summary",
                    {"source_path": state.path, "campaign_id": campaign_id},
                    legacy_pre_smoke=True,
                )
            except ArtifactPurposeError as error:
                reasons.append(f"artifact_purpose:{error}")
                status = ValidationStatus.INVALID
        if require_segmented:
            from offshore_dl.training.stage1_segment_lineage import (
                validate_segment_lineage,
            )
            assert campaign_root is not None
            # An authority-digest failure can hide the payload from source-state
            # assessment. Read it only for additive diagnostics; never clear the
            # existing invalid status or its claim-grade rejection reasons.
            lineage_payload = state.payload if state.payload is not None else load_json(state.path)
            if lineage_payload is not None:
                try:
                    validate_segment_lineage(lineage_payload, campaign_root, campaign_id)
                except ResultContractError as error:
                    reasons.append(f"{error.code}:{error.detail}")
                    status = ValidationStatus.INVALID
        if status is ValidationStatus.COMPLETE:
            valid, reasons = validate_result(
                state.payload,
                required_best_params=required_best_params,
                require_best_kwargs_model_shape=require_best_kwargs_model_shape,
            )
            try:
                if valid:
                    summary[model] = complete_summary_row(artifact)
                    continue
            except ResultContractError as error:
                reasons.append(f"{error.code}:{error.field}")
            status = ValidationStatus.INVALID
        all_valid = False
        row = diagnostic_summary_row(artifact, status)
        row["reasons"] = list[JsonValue](reasons)
        summary[model] = row
    return summary, all_valid


def print_table(summary: dict[str, JsonObject]) -> None:
    print("model             status   best_value   test_f1    trials  path/reasons")
    print("-" * 100)
    for model, row in summary.items():
        best = read_direct_metric(row, "best_value")
        test_metrics = row.get("test_metrics")
        f1 = read_direct_metric(
            test_metrics if is_json_object(test_metrics) else None,
            "f1_macro",
        )
        trials = row.get("n_trials")
        reasons = _row_reasons(row)
        detail = str(row.get("path", "")) if row.get("status") == "ok" else ",".join(reasons)
        print(
            f"{model:<17} {row['status']:<8} "
            f"{format_metric(best):>10} "
            f"{format_metric(f1):>9} "
            f"{trials if trials is not None else '-':>7}  {detail}"
        )


def _row_reasons(row: JsonObject) -> list[str]:
    values = row.get("reasons")
    return [value for value in values if isinstance(value, str)] if isinstance(values, list) else []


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
    parser.add_argument("--require-segmented", action="store_true", help="Require publication-time lineage and reconcile campaign receipts")
    parser.add_argument("--campaign-root", help="Segmented campaign root containing checkpoints, receipts and STATE.json")
    parser.add_argument("--write-summary", action="store_true", help="Write summary.json if validation passes")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        default=os.environ.get("ALLOW_INCOMPLETE") == "1",
        help="Print incomplete diagnostics without changing validation, writes, or exit status",
    )
    args = _Args()
    _ = parser.parse_args(namespace=args)

    if args.require_segmented and args.campaign_root is None:
        parser.error("--require-segmented requires --campaign-root")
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
        require_segmented=args.require_segmented,
        campaign_root=Path(args.campaign_root) if args.campaign_root is not None else None,
    )
    print_table(summary)

    if args.write_summary:
        if not all_valid:
            details = ";".join(reason for row in summary.values() for reason in _row_reasons(row))
            print(f"\nRefusing to write final summary: validation failed: {details}", file=sys.stderr)
        else:
            destination = summary_path(
                output_dir,
                args.campaign_id,
                args.preprocessing_profile,
            )
            expected_sources = {
                model: current_result_path(
                    output_dir,
                    args.campaign_id,
                    model,
                    args.preprocessing_profile,
                )
                for model in models
            }
            publish_summary(
                SummaryPublication(destination, "3w", expected_sources),
                summary,
            )
            print(f"\nSummary written: {destination}")

    if all_valid:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
