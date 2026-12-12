"""Read-only validation and edit preparation for exact 3W HPO application."""

import ast
from pathlib import Path

from offshore_dl.evaluation.artifact_purpose_guard import (
    ArtifactPurposeError,
    reject_non_claim_artifact,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    json_values_equal,
)
from offshore_dl.evaluation.three_w_effective_execution import parse_effective_execution
from offshore_dl.evaluation.three_w_prediction_contract import PredictionContractError
from offshore_dl.training.hpo_result_schema import (
    ClaimGradeHpoResult,
    ResultContractError,
)

_INTEGER_PARAMS = {
    "fkmad": frozenset({
        "d_model", "d_state", "n_fourier_freqs", "fourier_rank", "n_mamba_layers",
    }),
    "mambasl": frozenset({"d_model", "d_state", "d_ff", "d_conv", "expand", "n_heads"}),
}
_APPLICABLE_PARAMS = {
    "fkmad": _INTEGER_PARAMS["fkmad"] | {"dropout", "gamma_z_init", "lr", "input_norm_mode"},
    "mambasl": _INTEGER_PARAMS["mambasl"] | {"dropout", "lr"},
}


def _require(value: JsonValue, expected: JsonValue, field: str) -> None:
    if not json_values_equal(value, expected):
        raise ResultContractError(
            "incompatible_exact_input", field, f"expected {expected!r}, got {value!r}"
        )


def _object(value: JsonValue, field: str) -> JsonObject:
    if not is_json_object(value):
        raise ResultContractError("missing_exact_identity", field, "expected object")
    return value


def prepare_exact_model_overrides(script: str, model: str, overrides: str) -> str:
    """Replace one literal model override dictionary without executing source."""
    field = f"MODELS[{model!r}].overrides"
    try:
        tree = ast.parse(script)
    except SyntaxError as error:
        raise ResultContractError("invalid_exact_target", field, error.msg) from error
    assignments = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and len(node.targets) == 1
        if isinstance(target := node.targets[0], ast.Subscript)
        if isinstance(target.value, ast.Name) and target.value.id == "MODELS"
        if isinstance(target.slice, ast.Constant) and target.slice.value == model
    ]
    if len(assignments) != 1:
        raise ResultContractError(
            "invalid_exact_target", field, "expected one model assignment"
        )
    definition = assignments[0]
    if not isinstance(definition, ast.Dict) or None in definition.keys:
        raise ResultContractError(
            "invalid_exact_target", field, "expected a literal model dictionary without unpacking"
        )
    targets = [
        value
        for key, value in zip(definition.keys, definition.values, strict=True)
        if isinstance(key, ast.Constant) and key.value == "overrides"
    ]
    if len(targets) != 1 or not isinstance(targets[0], ast.Dict):
        raise ResultContractError(
            "invalid_exact_target", field, "expected one literal override dictionary"
        )
    replacement = targets[0]
    # CPython AST columns are UTF-8 byte offsets, not string character offsets.
    assert replacement.end_lineno is not None
    assert replacement.end_col_offset is not None
    source = script.encode("utf-8")
    lines = source.splitlines(keepends=True)
    start = sum(map(len, lines[:replacement.lineno - 1])) + replacement.col_offset
    end = sum(map(len, lines[:replacement.end_lineno - 1])) + replacement.end_col_offset
    return (source[:start] + overrides.encode("utf-8") + source[end:]).decode("utf-8")


def validate_exact_apply_result(
    result: ClaimGradeHpoResult, model: str, source_path: Path,
) -> None:
    """Validate only the parsed named bytes; never consult sibling authority.

    Current deep 3W writers bind names via the hashed effective execution.
    Identity-free legacy payloads remain usable only via omitted-flag resolution.
    These apply scripts route the baseline feature path, not profile transforms.
    Purpose compatibility follows the runtime guard, including its closed-schema
    legacy exception; no envelope fields are added to the named input.
    """
    payload = result.payload
    campaigns: list[tuple[str, JsonValue]] = [("campaign_id", payload.get("campaign_id"))]
    if "campaign" in payload:
        campaign = _object(payload["campaign"], "campaign")
        campaigns.append(("campaign.campaign_id", campaign.get("campaign_id")))
    # Aliases and additive campaign metadata cannot erase smoke provenance.
    provenance_paths = dict.fromkeys((source_path, source_path.resolve()))
    try:
        for field, campaign_id in campaigns:
            if campaign_id is not None and not isinstance(campaign_id, str):
                raise ResultContractError(
                    "invalid_exact_provenance", field, "expected string or null"
                )
            for provenance_path in provenance_paths:
                reject_non_claim_artifact(
                    payload,
                    "hpo_summary",
                    {"source_path": provenance_path, "campaign_id": campaign_id},
                    legacy_pre_smoke=True,
                )
    except ArtifactPurposeError as error:
        raise ResultContractError(
            "non_claim_artifact", "artifact_purpose", str(error)
        ) from error
    try:
        execution = parse_effective_execution(payload.get("effective_execution"))
    except PredictionContractError as error:
        raise ResultContractError(error.code, error.field, error.detail) from error
    config = execution.effective_config
    model_config = _object(config.get("model"), "effective_execution.effective_config.model")
    data_config = _object(config.get("data"), "effective_execution.effective_config.data")
    _require(model_config.get("name"), model, "effective_execution.effective_config.model.name")
    _require(data_config.get("name"), "3w", "effective_execution.effective_config.data.name")
    _require(data_config.get("task"), "classification", "effective_execution.effective_config.data.task")
    sources: list[JsonValue] = [source.relative_path for source in execution.source_files]
    _require(sources, ["configs/base.yaml", "configs/data/3w.yaml", f"configs/models/{model}.yaml"],
             "effective_execution.source_files")
    _require(execution.selected_hpo_kwargs, result.best_params,
             "effective_execution.selected_hpo_kwargs")
    unsupported = result.best_params.keys() - _APPLICABLE_PARAMS[model]
    if unsupported:
        raise ResultContractError(
            "unsupported_exact_param", "hpo.best_params", ",".join(sorted(unsupported))
        )
    for name, value in result.best_params.items():
        if name == "input_norm_mode":
            if value not in ("instance", "gated"):
                raise ResultContractError(
                    "invalid_exact_param", f"hpo.best_params.{name}", "expected instance or gated"
                )
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (name in _INTEGER_PARAMS[model] and not isinstance(value, int))
        ):
            raise ResultContractError(
                "invalid_exact_param", f"hpo.best_params.{name}", "incompatible numeric type"
            )
        _require(
            execution.final_model_kwargs.get(name), value,
            f"effective_execution.final_model_kwargs.{name}",
        )
    # Do not infer identity from a filename or accept contradictory additive fields.
    for field, expected in (("model", model), ("dataset", "3w")):
        if field in payload:
            _require(payload[field], expected, field)
    _require(payload.get("checkpoint_metric"), "f1_macro", "checkpoint_metric")
    _require(payload.get("preprocessing_profile"), "A0_current_baseline", "preprocessing_profile")
    if "evaluation_track" in payload:
        _require(payload["evaluation_track"], "all_period", "evaluation_track")
    if "campaign" in payload:
        campaign = _object(payload["campaign"], "campaign")
        for field, expected in (
            ("preprocessing_profile", "A0_current_baseline"),
            ("evaluation_track", "all_period"),
        ):
            if field in campaign:
                _require(campaign[field], expected, f"campaign.{field}")
    # Final evaluation is five-fold; trial_folds is independently configurable.
    split = _object(payload.get("split_metadata"), "split_metadata")
    _require(split.get("n_cv_folds"), 5, "split_metadata.n_cv_folds")
    kwargs = execution.final_model_kwargs
    for field, expected in (
        ("task", "classification"), ("window_size", 14), ("n_classes", 10),
    ):
        _require(kwargs.get(field), expected, f"effective_execution.final_model_kwargs.{field}")
    if "branch_mode" in kwargs:
        _require(kwargs["branch_mode"], "single", "effective_execution.final_model_kwargs.branch_mode")
    if kwargs.get("profile_name") is not None:
        _require(kwargs["profile_name"], "A0_current_baseline",
                 "effective_execution.final_model_kwargs.profile_name")
