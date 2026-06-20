from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from offshore_dl.analysis.fkmad_ensemble_evaluation import (
    build_report,
    evaluate_ensemble,
    load_prediction_artifact,
    render_markdown,
)


def _write_prediction_artifact(
    path: Path,
    *,
    targets: list[int],
    probabilities: list[list[float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions = np.asarray(probabilities).argmax(axis=1).tolist()
    path.write_text(
        json.dumps(
            {
                "test_targets": targets,
                "test_probabilities": probabilities,
                "test_predictions": predictions,
                "test_metrics": {"f1_macro": 0.5},
            }
        )
    )


def test_evaluate_ensemble_requires_target_alignment(tmp_path) -> None:
    _write_prediction_artifact(
        tmp_path / "a.json",
        targets=[0, 1],
        probabilities=[[0.7, 0.3], [0.4, 0.6]],
    )
    _write_prediction_artifact(
        tmp_path / "b.json",
        targets=[1, 0],
        probabilities=[[0.7, 0.3], [0.4, 0.6]],
    )

    with pytest.raises(ValueError, match="Targets are not split-aligned"):
        evaluate_ensemble(
            [
                load_prediction_artifact("a", tmp_path / "a.json"),
                load_prediction_artifact("b", tmp_path / "b.json"),
            ]
        )


def test_build_report_labels_fkmad_ensemble_scope(tmp_path) -> None:
    results_root = tmp_path / "results"
    targets = [0, 1, 0, 1]
    _write_prediction_artifact(
        results_root / "fkmad/3w.json",
        targets=targets,
        probabilities=[[0.9, 0.1], [0.4, 0.6], [0.4, 0.6], [0.6, 0.4]],
    )
    _write_prediction_artifact(
        results_root / "wavelet_rf/3w.json",
        targets=targets,
        probabilities=[[0.7, 0.3], [0.2, 0.8], [0.8, 0.2], [0.3, 0.7]],
    )

    report = build_report(
        results_root=results_root,
        ensemble_specs=(("fkmad", "wavelet_rf"),),
    )

    assert report["baseline"]["claim_scope"] == "fk_mad_alone_baseline"
    assert report["ensembles"][0]["claim_scope"].endswith("not_fk_mad_alone")
    assert report["ensembles"][0]["members"] == ["fkmad", "wavelet_rf"]
    assert report["ensembles"][0]["delta_vs_fkmad"]["f1_macro"] > 0


def test_ensemble_markdown_states_not_fkmad_alone(tmp_path) -> None:
    results_root = tmp_path / "results"
    targets = [0, 1]
    _write_prediction_artifact(
        results_root / "fkmad/3w.json",
        targets=targets,
        probabilities=[[0.9, 0.1], [0.6, 0.4]],
    )
    _write_prediction_artifact(
        results_root / "physics_rf/3w.json",
        targets=targets,
        probabilities=[[0.8, 0.2], [0.1, 0.9]],
    )

    markdown = render_markdown(
        build_report(results_root=results_root, ensemble_specs=(("fkmad", "physics_rf"),))
    )

    assert "not FK-MAD-alone claims" in markdown
    assert "fkmad + physics_rf" in markdown
