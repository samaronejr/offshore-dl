from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Final

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, parse_json_value

SCENARIOS: Final = (
    ("S1", "ganymede", 7, "multi_well", ""),
    ("S2", "ganymede", 30, "multi_well", ""),
    ("S3", "ganymede", 7, "per_well", "49/22-Z01Z"),
    ("S4", "volve", 7, "multi_well", ""),
    ("S5", "volve", 30, "multi_well", ""),
)
MODELS: Final = ("lstm", "patchtst")
PROFILES: Final = ("F0", "F1", "F2", "F3")
PROFILE_MAP: Final = {
    "F0": "A0_current_baseline",
    "F1": "A1_missing_robust",
    "F2": "A2_per_well_robust",
    "F3": "A3_log_target",
}


def _column_stats() -> JsonObject:
    return {
        "center": 0.0,
        "scale": 1.0,
        "lower": -6.0,
        "upper": 6.0,
        "mean": 0.0,
        "std": 1.0,
        "median": 0.0,
        "iqr": 1.0,
    }


def _preprocessing(profile: str, selected: list[str]) -> JsonObject:
    metadata: JsonObject = {"preprocessing_profile": PROFILE_MAP[profile]}
    if profile == "F2":
        scaler: JsonObject = {
            "scale_mode": "robust",
            "clip_iqr": 6.0,
            "columns": {"feature": _column_stats()},
        }
        metadata.update({
            "well_order": list(selected),
            "scalers_by_well": {well: scaler for well in selected},
            "scaled_feature_names": ["feature"],
            "input_feature_names": ["feature"],
        })
    elif profile == "F3":
        metadata["target_transform"] = {
            "formula": "log1p(max(raw,0))",
            "inverse_formula": "expm1(log_prediction)",
            "negative_reconstruction_policy": "clamp_zero",
            "nonfinite_reconstruction_policy": "reject",
            "raw_negative_target_count": 0,
            "fit_indices_count": 3,
            "fit_indices_fingerprint": "b" * 64,
            "transform_fit_scope": "train_only",
        }
    return metadata


def artifact(
    profile: str,
    scenario: tuple[str, str, int, str, str],
    model: str,
) -> JsonObject:
    scenario_id, dataset, horizon, mode, well = scenario
    mase = 0.75 if profile == "F2" else (1.0 if profile == "F0" else 0.95)
    selected = [well] if well else (
        ["gan-a", "gan-b"] if dataset == "ganymede" else ["vol-a"]
    )
    metrics: JsonObject = {
        "mae": 1.0,
        "rmse": 1.2,
        "mase": mase,
        "mase_denominator_source": "grouped_train",
        "mase_valid": True,
        "mase_uses_y_train": True,
        "effective_mase_provenance": "stored_grouped_train",
    }
    payload: JsonObject = {
        "status": "ok",
        "dataset": dataset,
        "horizon": horizon,
        "mode": mode,
        "well": well,
        "selected_wells": list(selected),
        "model": model,
        "preprocessing_profile": PROFILE_MAP[profile],
        "campaign": {"preprocessing_profile": PROFILE_MAP[profile]},
        "preprocessing_metadata": _preprocessing(profile, selected),
        "evaluation_track": "all_period",
        "test_metrics": metrics,
        "test_predictions": [[1.0, 2.0]],
        "test_targets": [[1.0, 2.0]],
        "raw_test_targets": [[1.0, 2.0]],
        "test_indices": [10],
        "train_indices": [0, 1, 2],
        "transform_fit_indices": [0, 2],
        "transform_fit_scope": "train_only",
        "selection_fingerprint": f"selection-{scenario_id}",
        "data_fingerprint": f"data-{dataset}",
        "preprocessing_fingerprint": f"raw-{dataset}",
        "split_contract": {"gap": horizon, "policy": "causal_horizon"},
        "split_fingerprint": f"split-{scenario_id}",
        "source_commit": "a" * 40,
        "screening_only": True,
        "claim_grade": False,
        "promotion_allowed": False,
    }
    if profile == "F3":
        payload["prediction_governance"] = {"negative_before_policy_count": 0}
    return payload


def tree(root: Path) -> None:
    for profile in PROFILES:
        for scenario in SCENARIOS:
            for model in MODELS:
                path = root / profile / scenario[0] / f"{model}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                _ = path.write_text(
                    json.dumps(artifact(profile, scenario, model)),
                    encoding="utf-8",
                )


def sd_tree(root: Path, *, disagree: bool = False, receipts: bool = True) -> None:
    for profile in ("F0", "F2"):
        for scenario in (SCENARIOS[0], SCENARIOS[4]):
            for model in MODELS:
                payload = artifact(profile, scenario, model)
                if disagree and profile == "F2" and scenario[0] == "S1":
                    node(payload, "test_metrics")["mase"] = 1.2
                path = root / profile / scenario[0] / f"{model}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                document_text = json.dumps(payload)
                _ = path.write_text(document_text, encoding="utf-8")
                if receipts:
                    receipt: JsonObject = {
                        "artifact_path": str(path.resolve()),
                        "artifact_sha256": hashlib.sha256(document_text.encode()).hexdigest(),
                        "exit_code": 0,
                        "preprocessing_profile": PROFILE_MAP[profile],
                        "split_fingerprint": payload["split_fingerprint"],
                        "source_commit": payload["source_commit"],
                        "screening_only": True,
                        "claim_grade": False,
                        "promotion_allowed": False,
                    }
                    receipt_path = root / "receipts" / profile / scenario[0] / f"{model}.receipt.json"
                    receipt_path.parent.mkdir(parents=True, exist_ok=True)
                    _ = receipt_path.write_text(json.dumps(receipt), encoding="utf-8")


def spec(tmp_path: Path, *, median_min: float = 0.10) -> Path:
    payload = document(Path("reports/forecasting_repair/forecasting_audit_spec.json"))
    rule = node(payload, "selection_rule")
    node(rule, "improvement_gates")["G_0.50_min"] = median_min
    rule["median_mase_improvement_min"] = median_min
    target = tmp_path / "spec.json"
    _ = target.write_text(json.dumps(payload), encoding="utf-8")
    return target


def mutate(
    root: Path,
    profile: str,
    scenario: str,
    model: str,
    key: str,
    value: JsonValue,
) -> None:
    path = root / profile / scenario / f"{model}.json"
    payload = document(path)
    if key.startswith("metric:"):
        node(payload, "test_metrics")[key.removeprefix("metric:")] = value
    else:
        payload[key] = value
    _ = path.write_text(json.dumps(payload), encoding="utf-8")


def document(path: Path) -> JsonObject:
    value = parse_json_value(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def node(payload: JsonObject, key: str) -> JsonObject:
    value = payload[key]
    assert isinstance(value, dict)
    return value
