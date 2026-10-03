"""Structural test matrix for the M4 canary result validators.

Every fixture here is synthetic. No dataset, launcher, model, GPU or container is
loaded, so this suite runs in the hosted CPU partition.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from offshore_dl.evaluation.m4_canary_validation import (
    CanaryArtifactValidationError,
    validate_cdf_canary_artifact,
    validate_three_w_canary_artifact,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import MetricPayload
from tests.m4_historical_source import CANDIDATE, HPO_REBIND, source_bytes

MODULE_PATH = Path("src/offshore_dl/evaluation/m4_canary_validation.py")


def _write(tmp_path: Path, payload: object, name: str = "artifact.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_text(tmp_path: Path, text: str, name: str = "artifact.json") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def three_w_artifact(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "status": "ok",
        "test_metrics": {"accuracy": 0.968972, "f1_macro": 0.9612},
        "test_predictions": [0, 1, 2, 1],
        "test_targets": [0, 1, 2, 2],
        "test_instance_ids": ["w1", "w2", "w3", "w4"],
        "test_probabilities": [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.2, 0.5, 0.3],
        ],
        "test_probability_columns": ["class_0", "class_1", "class_2"],
        "cv_aggregate": {"f1_macro_mean": 0.95, "f1_macro_std": 0.01},
        "cv_fold_results": [
            {"fold_idx": 0, "metrics": {"f1_macro": 0.95}},
            {"fold_idx": 1, "metrics": {"f1_macro": 0.94}},
            {"fold_idx": 2, "metrics": {"f1_macro": 0.96}},
        ],
        "n_train": 120,
        "n_test": 4,
        "n_cv_folds": 3,
    }
    payload.update(overrides)
    return payload


def cdf_predictions() -> list[list[float]]:
    return [[0.10, 0.20], [0.30, 0.40], [0.50, 0.60], [0.70, 0.80]]


def cdf_targets() -> list[list[float]]:
    return [[0.11, 0.19], [0.29, 0.41], [0.52, 0.58], [0.69, 0.83]]


def cdf_metrics() -> MetricPayload:
    return MetricRegistry.compute(
        "anomaly",
        np.asarray(cdf_predictions(), dtype=np.float64),
        np.asarray(cdf_targets(), dtype=np.float64),
    )


def cdf_artifact(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "status": "ok",
        "test_metrics": cdf_metrics(),
        "cv_aggregate": {"error_mean": 0.012},
        "cv_fold_results": [
            {"fold_idx": 0, "metrics": {"error_mean": 0.012}},
            {"fold_idx": 1, "metrics": {"error_mean": 0.013}},
        ],
        "n_train": 200,
        "n_test": 4,
        "n_cv_folds": 2,
        "test_predictions": cdf_predictions(),
        "test_targets": cdf_targets(),
        "split_metadata": {
            "n_train": 200,
            "n_test": 4,
            "n_cv_folds": 2,
            "cv_gap": 5,
            "outer_gap": 5,
            "inner_gap": 5,
            "window_size": 24,
        },
    }
    payload.update(overrides)
    return payload


def test_random_forest_shaped_artifact_passes(tmp_path: Path) -> None:
    evidence = validate_three_w_canary_artifact(_write(tmp_path, three_w_artifact()))
    assert evidence["status"] == "complete"
    assert evidence["artifact_family"] == "three_w_canary_classification_result"
    assert evidence["errors"] == []


def test_convtimenet_nested_shaped_artifact_passes(tmp_path: Path) -> None:
    nested = three_w_artifact(
        test_metrics={"accuracy": 0.91, "f1_macro": 0.88, "auc_pr": 0.9},
        cv_fold_results=[
            {"fold_idx": 0, "metrics": {"f1_macro": 0.87}, "epochs_run": 3},
            {"fold_idx": 1, "metrics": {"f1_macro": 0.88}, "epochs_run": 3},
            {"fold_idx": 2, "metrics": {"f1_macro": 0.89}, "epochs_run": 3},
        ],
    )
    assert validate_three_w_canary_artifact(_write(tmp_path, nested))["status"] == "complete"


def test_cdf_trained_anomaly_artifact_passes(tmp_path: Path) -> None:
    evidence = validate_cdf_canary_artifact(_write(tmp_path, cdf_artifact()))
    assert evidence["status"] == "complete"
    assert evidence["artifact_family"] == "cdf_canary_trained_anomaly_result"
    assert evidence["recomputed_metric_keys"] == sorted(cdf_metrics())


def test_module_qualified_callables_import() -> None:
    module = importlib.import_module("offshore_dl.evaluation.m4_canary_validation")
    assert callable(module.validate_three_w_canary_artifact)
    assert callable(module.validate_cdf_canary_artifact)


def test_evidence_is_deterministic_across_repeated_calls(tmp_path: Path) -> None:
    three_w = _write(tmp_path, three_w_artifact(), "a.json")
    cdf = _write(tmp_path, cdf_artifact(), "b.json")
    for validator, path in (
        (validate_three_w_canary_artifact, three_w),
        (validate_cdf_canary_artifact, cdf),
    ):
        runs = [
            json.dumps(validator(path), sort_keys=True, separators=(",", ":"))
            for _ in range(3)
        ]
        assert len(set(runs)) == 1, runs


def test_evidence_serializes_with_allow_nan_false(tmp_path: Path) -> None:
    for evidence in (
        validate_three_w_canary_artifact(_write(tmp_path, three_w_artifact(), "a.json")),
        validate_cdf_canary_artifact(_write(tmp_path, cdf_artifact(), "b.json")),
    ):
        json.dumps(
            evidence,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )


def test_artifact_sha256_matches_exact_input_bytes(tmp_path: Path) -> None:
    path = _write(tmp_path, three_w_artifact())
    expected = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    assert validate_three_w_canary_artifact(path)["artifact_sha256"] == expected


STRICT_JSON_CASES = {
    "duplicate_key": '{"status": "ok", "status": "ok"}',
    "nan": '{"status": "ok", "value": NaN}',
    "infinity": '{"status": "ok", "value": Infinity}',
    "non_object_root": "[1, 2, 3]",
}


@pytest.mark.parametrize("case", sorted(STRICT_JSON_CASES))
@pytest.mark.parametrize(
    "validator", [validate_three_w_canary_artifact, validate_cdf_canary_artifact]
)
def test_strict_json_rejections(tmp_path: Path, case: str, validator) -> None:
    path = _write_text(tmp_path, STRICT_JSON_CASES[case], f"{case}.json")
    with pytest.raises(CanaryArtifactValidationError):
        validator(path)


@pytest.mark.parametrize(
    "validator", [validate_three_w_canary_artifact, validate_cdf_canary_artifact]
)
def test_malformed_utf8_rejected(tmp_path: Path, validator) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(b'{"status": "\xff\xfe"}')
    with pytest.raises(CanaryArtifactValidationError):
        validator(path)


THREE_W_NEGATIVES: dict[str, dict[str, object]] = {
    "status_error": {"status": "error"},
    "missing_test_metrics": {"test_metrics": {}},
    "missing_accuracy": {"test_metrics": {"f1_macro": 0.9}},
    "missing_f1_macro": {"test_metrics": {"accuracy": 0.9}},
    "bool_accuracy": {"test_metrics": {"accuracy": True, "f1_macro": 0.9}},
    "empty_cv_aggregate": {"cv_aggregate": {}},
    "empty_cv_fold_results": {"cv_fold_results": []},
    "nonpositive_n_test": {"n_test": 0},
    "bool_n_train": {"n_train": True},
    "fold_count_mismatch": {"n_cv_folds": 5},
    "duplicate_fold_idx": {
        "cv_fold_results": [
            {"fold_idx": 0, "metrics": {"f1_macro": 0.9}},
            {"fold_idx": 0, "metrics": {"f1_macro": 0.9}},
            {"fold_idx": 2, "metrics": {"f1_macro": 0.9}},
        ]
    },
    "missing_fold_metrics": {
        "cv_fold_results": [
            {"fold_idx": 0, "metrics": {}},
            {"fold_idx": 1, "metrics": {"f1_macro": 0.9}},
            {"fold_idx": 2, "metrics": {"f1_macro": 0.9}},
        ]
    },
    "prediction_count_mismatch": {"test_predictions": [0, 1]},
    "target_count_mismatch": {"test_targets": [0, 1]},
    "instance_count_mismatch": {"test_instance_ids": ["w1"]},
    "probability_row_count_mismatch": {"test_probabilities": [[0.5, 0.3, 0.2]]},
    "ragged_probabilities": {
        "test_probabilities": [
            [0.8, 0.1, 0.1],
            [0.1, 0.8],
            [0.1, 0.1, 0.8],
            [0.2, 0.5, 0.3],
        ]
    },
    "probability_width_mismatch": {"test_probability_columns": ["class_0", "class_1"]},
    "boolean_class_label": {"test_predictions": [True, 1, 2, 1]},
    "float_class_label": {"test_predictions": [0.5, 1, 2, 1]},
}


@pytest.mark.parametrize("case", sorted(THREE_W_NEGATIVES))
def test_three_w_negative_cases_reject(tmp_path: Path, case: str) -> None:
    payload = three_w_artifact(**THREE_W_NEGATIVES[case])
    with pytest.raises(CanaryArtifactValidationError):
        validate_three_w_canary_artifact(_write(tmp_path, payload, f"{case}.json"))


def test_three_w_nonfinite_probability_rejected(tmp_path: Path) -> None:
    payload = three_w_artifact()
    path = tmp_path / "nonfinite.json"
    path.write_text(
        json.dumps(payload).replace("[0.2, 0.5, 0.3]", "[0.2, 0.5, 1e999]"),
        encoding="utf-8",
    )
    with pytest.raises(CanaryArtifactValidationError):
        validate_three_w_canary_artifact(path)


CDF_NEGATIVES: dict[str, dict[str, object]] = {
    "status_error": {"status": "error"},
    "missing_test_metrics": {"test_metrics": {}},
    "empty_cv_aggregate": {"cv_aggregate": {}},
    "empty_cv_fold_results": {"cv_fold_results": []},
    "fold_count_mismatch": {"n_cv_folds": 7},
    "duplicate_fold_idx": {
        "cv_fold_results": [
            {"fold_idx": 0, "metrics": {"error_mean": 0.01}},
            {"fold_idx": 0, "metrics": {"error_mean": 0.01}},
        ]
    },
    "prediction_target_shape_mismatch": {
        "test_targets": [[0.1], [0.2], [0.3], [0.4]]
    },
    "n_test_mismatch": {"n_test": 9},
    "missing_split_metadata": {"split_metadata": None},
    "split_count_mismatch": {
        "split_metadata": {
            "n_train": 999,
            "n_test": 4,
            "n_cv_folds": 2,
            "cv_gap": 5,
            "outer_gap": 5,
            "inner_gap": 5,
            "window_size": 24,
        }
    },
    "missing_gap_field": {
        "split_metadata": {
            "n_train": 200,
            "n_test": 4,
            "n_cv_folds": 2,
            "cv_gap": 5,
            "outer_gap": 5,
            "window_size": 24,
        }
    },
    "gap_mismatch": {
        "split_metadata": {
            "n_train": 200,
            "n_test": 4,
            "n_cv_folds": 2,
            "cv_gap": 5,
            "outer_gap": 6,
            "inner_gap": 5,
            "window_size": 24,
        }
    },
    "nonpositive_window_size": {
        "split_metadata": {
            "n_train": 200,
            "n_test": 4,
            "n_cv_folds": 2,
            "cv_gap": 5,
            "outer_gap": 5,
            "inner_gap": 5,
            "window_size": 0,
        }
    },
    "metrics_differ_from_recomputation": {
        "test_metrics": {
            "error_mean": 0.5,
            "error_std": 0.5,
            "error_p50": 0.5,
            "error_p95": 0.5,
            "error_p99": 0.5,
        }
    },
}


@pytest.mark.parametrize("case", sorted(CDF_NEGATIVES))
def test_cdf_negative_cases_reject(tmp_path: Path, case: str) -> None:
    payload = cdf_artifact(**CDF_NEGATIVES[case])
    with pytest.raises(CanaryArtifactValidationError):
        validate_cdf_canary_artifact(_write(tmp_path, payload, f"{case}.json"))


@pytest.mark.parametrize("field", ["test_predictions", "test_targets"])
def test_cdf_nonfinite_values_rejected(tmp_path: Path, field: str) -> None:
    payload = cdf_artifact()
    path = tmp_path / f"{field}.json"
    text = json.dumps(payload)
    marker = "[0.7, 0.8]" if field == "test_predictions" else "[0.69, 0.83]"
    path.write_text(text.replace(marker, "[0.7, 1e999]"), encoding="utf-8")
    with pytest.raises(CanaryArtifactValidationError):
        validate_cdf_canary_artifact(path)


def _module_source() -> str:
    return MODULE_PATH.read_text(encoding="utf-8")


def _imported_module_names() -> set[str]:
    tree = ast.parse(_module_source(), filename=str(MODULE_PATH))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_validator_module_imports_no_production_launcher() -> None:
    assert not [name for name in _imported_module_names() if "run_production_" in name]


def test_validator_module_imports_no_dataset_module() -> None:
    offenders = [
        name
        for name in _imported_module_names()
        if name == "offshore_dl.data" or name.startswith("offshore_dl.data.")
    ]
    assert not offenders, offenders


def test_validator_module_contains_no_scientific_threshold() -> None:
    source = _module_source()
    for forbidden in (
        "promote_candidate",
        "accuracy >",
        "accuracy <",
        "f1_macro >",
        "f1_macro <",
        "performance_pass",
    ):
        assert forbidden not in source, forbidden


@pytest.mark.parametrize(
    ("tracked", "revision"),
    [
        (
            "scripts/validate_hpo_3w_results.py",
            "575e4686936c5fc3335d126a042e95548817e79d",
        ),
        (
            "src/offshore_dl/data/forecasting_artifact_validation.py",
            "c14939b5d28db26ceed456b6c66a38cb988e57a3",
        ),
        (
            "scripts/run_production_3w_features.py",
            "c14939b5d28db26ceed456b6c66a38cb988e57a3",
        ),
        (
            "scripts/run_production_cdf.py",
            "c14939b5d28db26ceed456b6c66a38cb988e57a3",
        ),
        (
            "src/offshore_dl/training/experiment.py",
            "c14939b5d28db26ceed456b6c66a38cb988e57a3",
        ),
        (
            "src/offshore_dl/evaluation/metrics.py",
            "c14939b5d28db26ceed456b6c66a38cb988e57a3",
        ),
    ],
)
def test_historical_protected_sources_unchanged_from_merged_base(
    tracked: str, revision: str
) -> None:
    committed = source_bytes(revision, tracked, expected_revision=revision)
    # These guards recorded the reviewed M4 changes' scope, not a permanent
    # prohibition on evolving maintained launchers and validators.
    producer = HPO_REBIND if tracked == "scripts/validate_hpo_3w_results.py" else CANDIDATE
    historical = source_bytes(producer, tracked, expected_revision=producer)
    assert hashlib.sha256(committed).hexdigest() == hashlib.sha256(
        historical
    ).hexdigest(), tracked
