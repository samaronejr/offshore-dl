from __future__ import annotations

import json
from pathlib import Path

import pytest

from offshore_dl.analysis.fkmad_confirmatory_evidence import (
    build_confirmatory_report,
    write_confirmatory_report,
)
from tests.fkmad_confirmatory_fixtures import (
    baseline_report,
    seed_result,
    source_result,
)


def test_confirmatory_report_promotes_stable_five_seed_candidate(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    baseline_path = tmp_path / "baseline.json"
    source = source_result(source_path)
    baseline_report(baseline_path)
    campaign = "confirm"
    seeds = [41, 42, 73, 104, 137]
    for seed, f1 in zip(seeds, [0.956, 0.957, 0.958, 0.9565, 0.9575], strict=True):
        seed_result(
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
    assert report["aggregate"]["f1_macro_valid_count"] == 5
    assert all(row["status"] == "ok" for row in report["seeds"])


def test_confirmatory_report_rejects_mismatched_best_params(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    baseline_path = tmp_path / "baseline.json"
    source = source_result(source_path)
    baseline_report(baseline_path)
    path = seed_result(
        output_dir=tmp_path / "hpo",
        campaign_id="confirm",
        seed=42,
        source_path=source_path,
        source=source,
        f1_macro=0.96,
    )
    data = json.loads(path.read_text())
    data["hpo"]["best_params"]["d_model"] = 128
    _ = path.write_text(json.dumps(data))

    report = build_confirmatory_report(
        campaign_id="confirm",
        output_dir=tmp_path / "hpo",
        source_result=source_path,
        baseline_report=baseline_path,
        seeds=[42],
    )

    assert report["seeds"][0]["status"] == "invalid"
    assert "hpo.best_params_mismatch" in report["seeds"][0]["reasons"]


def test_confirmatory_report_rejects_legacy_source_before_using_best_params(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "legacy-source.json"
    baseline_path = tmp_path / "baseline.json"
    source_path.write_text(
        json.dumps(
            {
                "hpo": {
                    "best_params": {"input_norm_mode": "gated"},
                    "best_value": 0.99,
                    "n_trials": 30,
                },
                "test_metrics": {"f1_macro": 0.99},
            }
        )
    )
    baseline_report(baseline_path)

    with pytest.raises(ValueError, match="invalid claim-grade HPO source"):
        _ = build_confirmatory_report(
            campaign_id="confirm",
            output_dir=tmp_path / "hpo",
            source_result=source_path,
            baseline_report=baseline_path,
            seeds=[],
        )


def test_confirmatory_report_marks_unstable_when_not_enough_seeds(tmp_path: Path) -> None:
    source_path = tmp_path / "source.json"
    baseline_path = tmp_path / "baseline.json"
    source = source_result(source_path)
    baseline_report(baseline_path)
    campaign = "confirm"
    for seed, f1 in zip([41, 42, 73], [0.956, 0.957, 0.958], strict=True):
        seed_result(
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
    source = source_result(source_path)
    baseline_report(baseline_path)
    campaign = "confirm"
    seeds = [41, 42, 73, 104, 137]
    for seed, f1 in zip(seeds, [0.94, 0.941, 0.942, 0.943, 0.944], strict=True):
        seed_result(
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
    source = source_result(source_path)
    baseline_report(baseline_path)
    seed_result(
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
    source = source_result(source_path)
    baseline_report(baseline_path)
    seed_result(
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
