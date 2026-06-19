from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from offshore_dl.analysis.fkmad_confirmatory_evidence import (
    build_confirmatory_report,
    normal_hydrate_errors,
    per_class_from_confusion,
    seed_result_path,
    write_confirmatory_report,
)


def _source_result(path: Path) -> dict:
    data = {
        "hpo": {
            "best_params": {
                "d_model": 256,
                "d_state": 32,
                "dropout": 0.1,
                "lr": 0.001,
            },
            "best_value": 0.954,
            "n_trials": 30,
        },
        "test_metrics": {
            "f1_macro": 0.959,
            "accuracy": 0.964,
            "auc_pr": 0.949,
        },
        "cv_aggregate": {
            "f1_macro_mean": 0.952,
            "f1_macro_std": 0.013,
        },
        "split_metadata": {
            "n_train": 80,
            "n_test": 20,
            "n_cv_folds": 5,
        },
        "preprocessing_profile": "A0_current_baseline",
    }
    path.write_text(json.dumps(data))
    return data


def _baseline_report(path: Path) -> None:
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
            }
        )
    )


def _confusion(normal_as_hydrate: int = 3, hydrate_as_normal: int = 1) -> list[list[int]]:
    matrix = [[0 for _ in range(10)] for _ in range(10)]
    for i in range(10):
        matrix[i][i] = 10
    matrix[0][0] = 50
    matrix[0][8] = normal_as_hydrate
    matrix[8][8] = 20
    matrix[8][0] = hydrate_as_normal
    return matrix


def _seed_result(
    *,
    output_dir: Path,
    campaign_id: str,
    seed: int,
    source_path: Path,
    source: dict,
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
                    "confusion_matrix": _confusion(),
                    "class_labels": list(range(10)),
                },
                "cv_aggregate": {
                    "f1_macro_mean": f1_macro - 0.002,
                    "f1_macro_std": 0.01,
                },
                "split_metadata": {
                    "n_train": 80,
                    "n_test": 20,
                    "n_cv_folds": 5,
                },
                "baseline_kwargs": {},
                "best_kwargs": {},
            }
        )
    )
    return path


def test_confusion_helpers_derive_per_class_and_normal_hydrate_counts() -> None:
    metrics = {"confusion_matrix": _confusion(4, 2), "class_labels": list(range(10))}

    per_class = per_class_from_confusion(metrics)
    nh = normal_hydrate_errors(metrics)

    assert per_class[0]["class_id"] == 0
    assert per_class[0]["support"] == 54
    assert nh["normal_as_hydrate"] == 4
    assert nh["hydrate_as_normal"] == 2
    assert nh["bidirectional_errors"] == 6


def test_confirmatory_report_promotes_stable_five_seed_candidate(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    baseline_path = tmp_path / "baseline.json"
    source = _source_result(source_path)
    _baseline_report(baseline_path)
    campaign = "confirm"
    seeds = [41, 42, 73, 104, 137]
    for seed, f1 in zip(seeds, [0.956, 0.957, 0.958, 0.9565, 0.9575], strict=True):
        _seed_result(
            output_dir=tmp_path / "hpo",
            campaign_id=campaign,
            seed=seed,
            source_path=source_path,
            source=source,
            f1_macro=f1,
        )

    report = build_confirmatory_report(
        campaign_id=campaign,
        output_dir=tmp_path / "hpo",
        source_result=source_path,
        baseline_report=baseline_path,
        seeds=seeds,
    )

    assert report["gate"]["decision"] == "promote_candidate"
    assert report["gate"]["win_count"] == 5
    assert report["aggregate"]["f1_macro"]["count"] == 5
    assert all(row["status"] == "ok" for row in report["seeds"])


def test_confirmatory_report_rejects_mismatched_best_params(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    baseline_path = tmp_path / "baseline.json"
    source = _source_result(source_path)
    _baseline_report(baseline_path)
    path = _seed_result(
        output_dir=tmp_path / "hpo",
        campaign_id="confirm",
        seed=42,
        source_path=source_path,
        source=source,
        f1_macro=0.96,
    )
    data = json.loads(path.read_text())
    data["hpo"]["best_params"]["d_model"] = 128
    path.write_text(json.dumps(data))

    report = build_confirmatory_report(
        campaign_id="confirm",
        output_dir=tmp_path / "hpo",
        source_result=source_path,
        baseline_report=baseline_path,
        seeds=[42],
    )

    assert report["seeds"][0]["status"] == "invalid"
    assert "hpo.best_params_mismatch" in report["seeds"][0]["reasons"]


def test_confirmatory_report_marks_unstable_when_not_enough_seeds(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    baseline_path = tmp_path / "baseline.json"
    source = _source_result(source_path)
    _baseline_report(baseline_path)
    campaign = "confirm"
    for seed, f1 in zip([41, 42, 73], [0.956, 0.957, 0.958], strict=True):
        _seed_result(
            output_dir=tmp_path / "hpo",
            campaign_id=campaign,
            seed=seed,
            source_path=source_path,
            source=source,
            f1_macro=f1,
        )

    report = build_confirmatory_report(
        campaign_id=campaign,
        output_dir=tmp_path / "hpo",
        source_result=source_path,
        baseline_report=baseline_path,
        seeds=[41, 42, 73],
    )

    assert report["gate"]["decision"] == "unstable_candidate"
    assert report["gate"]["reason"] == "multi_seed_gate_failed_or_insufficient_seeds"
    assert report["gate"]["win_count"] == 3


def test_confirmatory_report_rejects_when_mean_and_median_trail_baseline(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.json"
    baseline_path = tmp_path / "baseline.json"
    source = _source_result(source_path)
    _baseline_report(baseline_path)
    campaign = "confirm"
    seeds = [41, 42, 73, 104, 137]
    for seed, f1 in zip(seeds, [0.94, 0.941, 0.942, 0.943, 0.944], strict=True):
        _seed_result(
            output_dir=tmp_path / "hpo",
            campaign_id=campaign,
            seed=seed,
            source_path=source_path,
            source=source,
            f1_macro=f1,
        )

    report = build_confirmatory_report(
        campaign_id=campaign,
        output_dir=tmp_path / "hpo",
        source_result=source_path,
        baseline_report=baseline_path,
        seeds=seeds,
    )

    assert report["gate"]["decision"] == "reject_candidate"
    assert report["gate"]["reason"] == "mean_and_median_below_baseline"
    assert report["gate"]["win_count"] == 0


def test_confirmatory_report_writes_json_and_markdown(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    baseline_path = tmp_path / "baseline.json"
    source = _source_result(source_path)
    _baseline_report(baseline_path)
    _seed_result(
        output_dir=tmp_path / "hpo",
        campaign_id="confirm",
        seed=42,
        source_path=source_path,
        source=source,
        f1_macro=0.96,
    )
    report = build_confirmatory_report(
        campaign_id="confirm",
        output_dir=tmp_path / "hpo",
        source_result=source_path,
        baseline_report=baseline_path,
        seeds=[42],
    )

    paths = write_confirmatory_report(report, output_dir=tmp_path / "reports")

    assert Path(paths["json"]).exists()
    assert paths["json"] == str(
        tmp_path / "reports" / "fkmad_a0_confirmatory_multiseed.json"
    )
    assert paths["markdown"] == str(
        tmp_path / "reports" / "fkmad_a0_confirmatory_multiseed.md"
    )
    assert "FK-MAD A0 confirmatory" in Path(paths["markdown"]).read_text()


def test_confirmatory_report_writes_custom_report_stem_without_a0_overwrite(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.json"
    baseline_path = tmp_path / "baseline.json"
    source = _source_result(source_path)
    _baseline_report(baseline_path)
    _seed_result(
        output_dir=tmp_path / "hpo",
        campaign_id="confirm",
        seed=42,
        source_path=source_path,
        source=source,
        f1_macro=0.96,
    )
    report = build_confirmatory_report(
        campaign_id="confirm",
        output_dir=tmp_path / "hpo",
        source_result=source_path,
        baseline_report=baseline_path,
        seeds=[42],
    )

    paths = write_confirmatory_report(
        report,
        output_dir=tmp_path / "reports",
        report_stem="fkmad_a1_norm_gate_multiseed",
    )

    assert paths["json"] == str(
        tmp_path / "reports" / "fkmad_a1_norm_gate_multiseed.json"
    )
    assert paths["markdown"] == str(
        tmp_path / "reports" / "fkmad_a1_norm_gate_multiseed.md"
    )
    assert Path(paths["json"]).exists()
    assert Path(paths["markdown"]).exists()
    assert not (tmp_path / "reports" / "fkmad_a0_confirmatory_multiseed.json").exists()
    assert not (tmp_path / "reports" / "fkmad_a0_confirmatory_multiseed.md").exists()


def test_confirmatory_report_rejects_invalid_report_stem(tmp_path: Path) -> None:
    report = {
        "gate": {},
        "aggregate": {},
        "baseline": {},
        "source_metrics": {},
        "seeds": [],
    }

    for report_stem in ["", "   ", "../escape", "bad/name"]:
        with pytest.raises(ValueError, match="report_stem"):
            write_confirmatory_report(
                report,
                output_dir=tmp_path / "reports",
                report_stem=report_stem,
            )


def test_confirmatory_report_cli_rejects_malformed_report_stem() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/validate_fkmad_confirmatory_results.py",
            "--campaign-id",
            "confirm",
            "--source-result",
            "missing.json",
            "--report-stem",
            "bad/name",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 2
    assert "report_stem" in proc.stderr


def test_fixed_param_eval_dry_run_does_not_train(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    _source_result(source_path)

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_fkmad_fixed_params_eval.py",
            "--source-result",
            str(source_path),
            "--campaign-id",
            "dry",
            "--output-dir",
            str(tmp_path / "hpo"),
            "--seeds",
            "42",
            "--dry-run",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        text=True,
        capture_output=True,
    )

    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["best_params"]["d_model"] == 256
    assert payload["planned_outputs"] == [
        str(tmp_path / "hpo" / "3w" / "dry" / "seed_42" / "fkmad.json")
    ]


def test_submit_fkmad_fixed_params_seeds_dry_run(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    _source_result(source_path)
    env = {
        **os.environ,
        "DRY_RUN": "1",
        "USE_CONTAINER": "0",
        "CAMPAIGN_ID": "dry-submit",
        "SOURCE_RESULT": str(source_path),
        "OUTPUT_DIR": str(tmp_path / "hpo"),
        "LOG_DIR": str(tmp_path / "logs"),
        "SEEDS": "1 2",
        "MAX_PARALLEL": "1",
    }

    proc = subprocess.run(
        ["bash", "scripts/submit_fkmad_fixed_params_seeds.sh"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )

    assert "FK-MAD fixed-param confirmatory seed submission" in proc.stdout
    assert "Command: sbatch" in proc.stdout
    assert "--array=0-1%1" in proc.stdout
