from __future__ import annotations

import json
from pathlib import Path

import pytest

from offshore_dl.analysis.fkmad_hpc_campaign import (
    build_campaign,
    main,
    render_markdown,
    write_campaign_files,
)


A1_ARGS = [
    "--campaign-id",
    "fkmad-a1-norm-gate-20260619",
    "--smoke-campaign-id",
    "fkmad-a1-norm-gate-smoke-20260619",
    "--full-campaign-id",
    "fkmad-a1-norm-gate-full-20260619",
    "--confirm-campaign-id",
    "fkmad-a1-norm-gate-confirm-20260619",
    "--model",
    "fkmad",
    "--profiles",
    "A0_current_baseline",
    "--smoke-trials",
    "2",
    "--full-trials",
    "30",
    "--smoke-final-eval",
    "1",
]


def test_a1_campaign_cli_writes_exact_smoke_and_full_manifests(
    tmp_path, capsys
) -> None:
    output_dir = tmp_path / "reports"
    log_dir = tmp_path / "logs"

    main([*A1_ARGS, "--output-dir", str(output_dir), "--log-dir", str(log_dir)])

    captured = json.loads(capsys.readouterr().out)
    report = json.loads(Path(captured["json"]).read_text())
    smoke_manifest = (
        log_dir / "fkmad-a1-norm-gate-smoke-20260619_A0_current_baseline_fkmad.txt"
    )
    full_manifest = (
        log_dir / "fkmad-a1-norm-gate-full-20260619_A0_current_baseline_fkmad.txt"
    )

    assert report["campaign_id"] == "fkmad-a1-norm-gate-20260619"
    assert report["smoke_campaign_id"] == "fkmad-a1-norm-gate-smoke-20260619"
    assert report["full_campaign_id"] == "fkmad-a1-norm-gate-full-20260619"
    assert report["confirm_campaign_id"] == "fkmad-a1-norm-gate-confirm-20260619"
    assert report["model"] == "fkmad"
    assert report["profiles"] == ["A0_current_baseline"]
    assert "HPO search" in report["a1_note"]
    assert "input_norm_mode" in report["a1_note"]
    assert smoke_manifest.read_text() == "fkmad\n"
    assert full_manifest.read_text() == "fkmad\n"
    assert Path(captured["tsv"]).exists()
    assert Path(captured["markdown"]).exists()
    assert Path(captured["latest_pointer"]).read_text() == captured["tsv"]
    assert {task["campaign_id"] for task in report["tasks"]} == {
        "fkmad-a1-norm-gate-smoke-20260619",
        "fkmad-a1-norm-gate-full-20260619",
    }
    assert all("DRY_RUN=1" in task["dry_run_command"] for task in report["tasks"])
    assert all("sbatch" not in task["dry_run_command"] for task in report["tasks"])
    assert all(
        "--require-best-param input_norm_mode" in task["validation_command"]
        for task in report["tasks"]
    )


def test_a1_campaign_builds_separate_stage_tasks() -> None:
    campaign = build_campaign(
        campaign_id="base",
        smoke_campaign_id="smoke",
        full_campaign_id="full",
        confirm_campaign_id="confirm",
        model="fkmad",
        profiles=("A0_current_baseline",),
        smoke_trials=2,
        full_trials=30,
        smoke_final_eval=True,
    )

    assert campaign["confirm_campaign_id"] == "confirm"
    assert [
        (task["stage"], task["campaign_id"], task["n_trials"], task["final_eval"])
        for task in campaign["tasks"]
    ] == [
        ("smoke", "smoke", 2, True),
        ("full_validation", "full", 30, True),
    ]
    assert (
        "MANIFEST=logs/smoke_A0_current_baseline_fkmad.txt"
        in campaign["tasks"][0]["dry_run_command"]
    )
    assert (
        "MANIFEST=logs/full_A0_current_baseline_fkmad.txt"
        in campaign["tasks"][1]["dry_run_command"]
    )
    assert (
        "--require-best-param input_norm_mode"
        in campaign["tasks"][0]["validation_command"]
    )
    assert (
        "--require-best-param input_norm_mode"
        in campaign["tasks"][1]["validation_command"]
    )


def test_hpc_campaign_rejects_prior_robust_profile(capsys) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--campaign-id",
                "bad",
                "--profiles",
                "robust_clip_scale",
                "--output-dir",
                ".omo/tmp/task-5-reports",
                "--log-dir",
                ".omo/tmp/task-5-logs",
            ]
        )

    captured = capsys.readouterr()

    assert exc_info.value.code == 2
    assert "rejected_prior_candidate" in captured.err
    assert "robust_clip_scale" in captured.err


def test_hpc_campaign_writes_tsv_and_model_manifests(tmp_path) -> None:
    campaign = build_campaign(
        campaign_id="base",
        smoke_campaign_id="smoke",
        full_campaign_id="full",
        profiles=("A0_current_baseline",),
    )

    paths = write_campaign_files(
        campaign,
        output_dir=tmp_path / "reports",
        log_dir=tmp_path / "logs",
    )

    assert Path(paths["json"]).exists()
    assert Path(paths["markdown"]).exists()
    assert (
        Path(paths["tsv"])
        .read_text()
        .startswith("stage\tcampaign_id\tmodel\tpreprocessing_profile")
    )
    assert Path(paths["manifest_smoke_A0_current_baseline"]).read_text() == "fkmad\n"
    assert (
        Path(paths["manifest_full_validation_A0_current_baseline"]).read_text()
        == "fkmad\n"
    )
    assert Path(paths["latest_pointer"]).read_text() == paths["tsv"]


def test_hpc_campaign_markdown_records_a1_note_and_no_remote_submission() -> None:
    markdown = render_markdown(build_campaign(campaign_id="campaign"))

    assert "Remote submission: `not_performed`" in markdown
    assert "validate_hpo_3w_results.py" in markdown
    assert "input_norm_mode" in markdown
    assert "HPO search" in markdown
