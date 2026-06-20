from __future__ import annotations

from offshore_dl.analysis.fkmad_aggressive_research import build_report, render_markdown


def test_aggressive_research_prioritizes_no_dependency_dual_branch() -> None:
    report = build_report()
    first = report["candidates"][0]

    assert first["name"] == "dual_branch_fk_mad_raw_plus_preprocessed"
    assert first["recommended_first"] is True
    assert first["dependencies"] == "none"
    assert report["local_trigger"]["ensemble_delta_vs_fkmad"] > 0.0


def test_aggressive_research_dependency_gates_ts2vec() -> None:
    report = build_report()
    by_name = {candidate["name"]: candidate for candidate in report["candidates"]}

    ts2vec = by_name["ts2vec_or_ts_tcc_pretraining"]
    assert ts2vec["risk"] == "high"
    assert "license" in ts2vec["gate"].lower()
    assert "ts2vec" in ts2vec["source_ids"]


def test_aggressive_research_markdown_includes_sources_and_rejections() -> None:
    markdown = render_markdown(build_report())

    assert "Supervised Contrastive Learning" in markdown
    assert "TS2Vec" in markdown
    assert "focal_loss_as_default" in markdown
    assert "no forecasting fork" in markdown
