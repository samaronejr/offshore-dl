from __future__ import annotations

import json
from pathlib import Path

import pytest

from offshore_dl.analysis.fkmad_improvement_evidence_report import (
    REPORT_FILENAMES,
    build_evidence_report,
    render_markdown,
    write_evidence_report,
)


def _write_inputs(report_dir: Path) -> None:
    payloads = {
        "baseline_inventory": {
            "artifacts": [
                {
                    "claim_scope": "trusted_local_historical_feature_path",
                    "cv_f1_macro_mean": 0.93,
                    "cv_f1_macro_std": 0.02,
                    "name": "fkmad_feature_pre_fix",
                    "n_test": 100,
                    "n_train": 400,
                    "path": "results/pre_fix/fkmad/3w.json",
                    "test_accuracy": 0.96,
                    "test_auc_pr": 0.97,
                    "test_f1_macro": 0.95,
                    "valid_direct_heldout_baseline": True,
                }
            ]
        },
        "diagnostics": {
            "confidence_summary": {
                "high_confidence_error_count_ge_0_9": 7,
            },
            "group_breakdown": {
                "available": False,
                "reason": "result artifact lacks metadata",
            },
            "normal_hydrate_slice": {
                "hydrate_as_normal": 1,
                "hydrate_support": 20,
                "hydrate_to_normal_rate": 0.05,
                "normal_as_hydrate": 3,
                "normal_support": 50,
                "normal_to_hydrate_rate": 0.06,
            },
            "per_class": [
                {
                    "class_id": 2,
                    "f1": 0.8,
                    "precision": 0.75,
                    "recall": 0.86,
                    "support": 10,
                },
                {
                    "class_id": 0,
                    "f1": 0.9,
                    "precision": 0.91,
                    "recall": 0.89,
                    "support": 50,
                },
            ],
            "top_confusion_pairs": [{"true_class": 0, "predicted_class": 8, "count": 3}],
        },
        "feature_families": {
            "report": "feature_family_variants",
            "stage_policy": {
                "feature_family_followups": "Feature families are Stage-2/follow-up evidence.",
            },
        },
        "hpo_refinement": {
            "config_path": "configs/models/fkmad.yaml",
            "stages": [{"stage": "control"}, {"stage": "optimizer"}],
        },
        "ensemble": {
            "ensembles": [
                {
                    "claim_scope": "fk_mad_containing_ensemble_not_fk_mad_alone",
                    "delta_vs_fkmad": {"f1_macro": 0.01},
                    "members": ["fkmad", "random_forest"],
                    "metrics": {"accuracy": 0.97, "f1_macro": 0.96},
                }
            ]
        },
        "aggressive_research": {
            "candidates": [
                {
                    "dependencies": "none",
                    "gate": "validate held-out metrics",
                    "name": "dual_branch_fk_mad_raw_plus_preprocessed",
                    "rank": 1,
                    "risk": "medium",
                }
            ],
            "next_action": "Run dependency-free dual branch first",
            "sources": [
                {
                    "relevance": "architecture reference",
                    "title": "FK-MAD reference",
                    "url": "https://arxiv.org/abs/2511.15083",
                }
            ],
        },
        "hpc_campaign": {
            "campaign_id": "campaign",
            "submission_policy": {
                "remote_submission": "not_performed",
                "result_acceptance": "validator-passed held-out metrics required",
            },
            "tasks": [{"stage": "smoke"}, {"stage": "full_validation"}],
        },
    }
    for key, filename in REPORT_FILENAMES.items():
        (report_dir / filename).write_text(json.dumps(payloads[key]))


def test_evidence_report_separates_claim_scopes(tmp_path: Path) -> None:
    _write_inputs(tmp_path)

    report = build_evidence_report(report_dir=tmp_path)

    assert report["baseline"]["test_f1_macro"] == 0.95
    assert report["implemented_assets"]["remote_submission"] == "not_performed"
    assert report["ensemble_signal"]["claim_scope"] == "fk_mad_containing_ensemble_not_fk_mad_alone"
    assert report["ensemble_signal"]["headline_export_allowed"] is False
    assert report["promotability_matrix"][1]["decision"].startswith("Promote only after")


def test_evidence_report_markdown_keeps_no_claim_guard(tmp_path: Path) -> None:
    _write_inputs(tmp_path)

    markdown = render_markdown(build_evidence_report(report_dir=tmp_path))

    assert "headline claims before held-out validation" in markdown
    assert "Headline export allowed: `false`" in markdown
    assert "not as an FK-MAD-alone headline" in markdown
    assert "validator-passed held-out metrics" in markdown


def test_evidence_report_writes_json_and_markdown(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    output_dir = tmp_path / "out"

    paths = write_evidence_report(build_evidence_report(report_dir=tmp_path), output_dir=output_dir)

    assert Path(paths["json"]).exists()
    assert Path(paths["markdown"]).read_text().startswith("# FK-MAD improvement evidence report")


def test_evidence_report_fails_when_input_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing inputs"):
        build_evidence_report(report_dir=tmp_path)
