from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from offshore_dl.analysis.fkmad_confirmatory_evidence import seed_result_path
from tests.fkmad_canonical_fixtures import canonical_cv


def source_result(path: Path) -> dict[str, Any]:
    data = {
        "hpo": {
            "best_params": {
                "d_model": 256,
                "d_state": 32,
                "dropout": 0.1,
                "lr": 0.001,
                "input_norm_mode": "gated",
            },
            "best_value": 0.954,
            "n_trials": 30,
        },
        "test_metrics": {
            "f1_macro": 0.959,
            "accuracy": 0.964,
            "auc_pr": 0.949,
        },
        "cv_aggregate": canonical_cv({"f1_macro": [0.952] * 5}),
        "split_metadata": {
            "n_train": 80,
            "n_test": 20,
            "n_cv_folds": 5,
        },
        "preprocessing_profile": "A0_current_baseline",
    }
    path.write_text(json.dumps(data, allow_nan=False))
    return data


def baseline_report(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "artifacts": [
                    {
                        "name": "fkmad_feature_pre_fix",
                        "path": "results/pre_fix/fkmad/3w.json",
                        "valid_direct_heldout_baseline": True,
                        "test_f1_macro": 0.95,
                        "test_accuracy": 0.96,
                        "test_auc_pr": 0.97,
                        "cv_f1_macro_mean": 0.93,
                        "cv_f1_macro_std": 0.02,
                        "n_test": 20,
                    }
                ]
            },
            allow_nan=False,
        )
    )


def confusion(normal_as_hydrate: int = 3, hydrate_as_normal: int = 1) -> list[list[int]]:
    matrix = [[0 for _ in range(10)] for _ in range(10)]
    for i in range(10):
        matrix[i][i] = 10
    matrix[0][0] = 50
    matrix[0][8] = normal_as_hydrate
    matrix[8][8] = 20
    matrix[8][0] = hydrate_as_normal
    return matrix


def seed_result(
    *,
    output_dir: Path,
    campaign_id: str,
    seed: int,
    source_path: Path,
    source: dict[str, Any],
    f1_macro: float,
) -> Path:
    path = seed_result_path(output_dir, campaign_id, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "hpo": source["hpo"],
                "fixed_param_evaluation": {
                    "mode": "fixed_params_confirmatory",
                    "campaign_id": campaign_id,
                    "source_result": str(source_path),
                    "seed": seed,
                    "split_seed": 42,
                    "model": "fkmad",
                    "dataset": "3w",
                },
                "test_metrics": {
                    "f1_macro": f1_macro,
                    "accuracy": 0.962 + seed * 0.00001,
                    "auc_pr": 0.94,
                    "confusion_matrix": confusion(),
                    "class_labels": list(range(10)),
                },
                "cv_aggregate": canonical_cv(
                    {"f1_macro": [f1_macro - 0.002] * 5}
                ),
                "split_metadata": {
                    "n_train": 80,
                    "n_test": 20,
                    "n_cv_folds": 5,
                },
                "baseline_kwargs": {},
                "best_kwargs": {"input_norm_mode": source["hpo"]["best_params"]["input_norm_mode"]},
            },
            allow_nan=False,
        )
    )
    return path
