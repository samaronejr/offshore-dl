"""Tests for comparative analysis module."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
from offshore_dl.data.forecasting_artifact_contract import ForecastingSplitIdentity
from offshore_dl.data.forecasting_well_selection import resolve_forecasting_well_selection
from offshore_dl.utils.config import load_merged_config

from offshore_dl.analysis.fkmad_a1_common import JsonObject, JsonValue
from offshore_dl.analysis.compare import (
    build_comparison_table,
    format_comparison_table,
    generate_latex_table,
    generate_multihorizon_table,
    generate_perwell_table,
    get_fold_values,
    get_metric_value,
    load_all_results,
    load_baseline_mae,
    load_multihorizon_results,
    load_perwell_results,
    run_statistical_tests,
)
from tests.fkmad_canonical_fixtures import canonical_cv


class StatisticResult(NamedTuple):
    statistic: float
    pvalue: float


def _write_json(path: Path, data: JsonObject) -> None:
    """Write a compact result fixture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(data, allow_nan=False))


def _folds(metric: str, values: list[float]) -> list[JsonValue]:
    """Build minimal fold metrics for statistical-test fixtures."""
    return [
        {"fold_idx": fold_idx, "metrics": {metric: value}}
        for fold_idx, value in enumerate(values)
    ]


def _aggregate(means: dict[str, float], *, count: int = 2) -> JsonObject:
    return canonical_cv({name: [value] * count for name, value in means.items()})


def _forecast_matrix(value: float, horizon: int) -> list[JsonValue]:
    row: list[JsonValue] = [value for _ in range(horizon)]
    return [row]


def _ganymede_result(
    horizon: int,
    mode: str,
    well: str | None,
    aggregate: JsonObject,
) -> JsonObject:
    cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
    selection = resolve_forecasting_well_selection(cfg, mode, well)
    split_identity = ForecastingSplitIdentity(
        selection.dataset_name,
        selection.selection_fingerprint,
        selection.well_mode,
        selection.selected_wells,
        "a" * 64,
        "b" * 64,
        tuple((name, "c" * 64) for name in selection.selected_wells),
        90,
        horizon,
        0,
        False,
    )
    raw_mae = aggregate.get("mae_mean")
    mae = float(raw_mae) if isinstance(raw_mae, (int, float)) else 1.0
    return {
        "status": "ok",
        "dataset": "ganymede",
        "horizon": horizon,
        **selection.metadata(),
        **split_identity.metadata(),
        "test_metrics": {"mae": mae},
        "n_train": 3,
        "n_test": 1,
        "test_indices": [0],
        "test_predictions": _forecast_matrix(0.0, horizon),
        "test_targets": _forecast_matrix(mae, horizon),
        "n_cv_folds": 1,
        "cv_fold_results": [
            {
                "fold_idx": 0,
                "metrics": {"mae": mae},
                "n_train": 2,
                "n_val": 1,
            }
        ],
        "aggregate": aggregate,
    }


@pytest.fixture()
def analysis_results_dir(tmp_path: Path) -> Path:
    """Minimal result tree for analysis tests.

    The real ``results/post_fix`` tree is intentionally incomplete in ordinary
    checkouts because the large JSON artifacts live outside Git. These unit
    tests exercise the loader/table contracts with tiny synthetic artifacts so
    they do not depend on synced HPC outputs.
    """
    root = tmp_path / "results"

    _write_json(
        root / "lstm" / "3w.json",
        {
            "aggregate": _aggregate(
                {"f1_macro": 0.91, "accuracy": 0.92, "auc_pr": 0.93}, count=3
            ),
            "cv_fold_results": _folds("f1_macro", [0.90, 0.91, 0.92]),
            "n_folds": 3,
        },
    )
    _write_json(
        root / "tirex_3w_nested.json",
        {
            "aggregate": _aggregate(
                {"f1_macro": 0.95, "accuracy": 0.96, "auc_pr": 0.97}, count=3
            ),
            "cv_fold_results": _folds("f1_macro", [0.94, 0.95, 0.96]),
            "n_folds": 3,
        },
    )

    for model, mae_values in {
        "lstm": [1.0, 1.1, 0.9],
        "deeponet": [1.5, 1.4, 1.6],
    }.items():
        mean_mae = float(np.mean(mae_values))
        _write_json(
            root / model / "ganymede.json",
            {
                "aggregate": _aggregate(
                    {
                        "mae": mean_mae,
                        "rmse": mean_mae + 0.4,
                        "r2": 0.2,
                        "mase": 0.05,
                    },
                    count=3,
                ),
                "cv_fold_results": _folds("mae", mae_values),
                "n_folds": 3,
            },
        )

    _write_json(
        root / "lstm" / "cdf.json",
        {
            "aggregate": _aggregate(
                {"error_mean": 0.10, "error_p50": 0.08, "error_p95": 0.20},
                count=1,
            ),
            "cv_fold_results": _folds("error_mean", [0.10]),
            "n_folds": 1,
        },
    )

    for horizon, mae in {7: 0.70, 14: 0.80, 30: 0.90, 90: 1.00}.items():
        _write_json(
            root / "lstm" / f"ganymede_h{horizon}_multi_well.json",
            _ganymede_result(
                horizon,
                "multi_well",
                None,
                _aggregate({"mae": mae}),
            ),
        )

    cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
    wells = resolve_forecasting_well_selection(
        cfg, "multi_well", None
    ).selected_wells
    for idx, well in enumerate(wells, start=1):
        per_well_selection = resolve_forecasting_well_selection(
            cfg, "per_well", well
        )
        canonical_name = f"ganymede_h30_{per_well_selection.filename_token}.json"
        _write_json(
            root / "lstm" / canonical_name,
            _ganymede_result(
                30,
                "per_well",
                well,
                _aggregate({"mae": 0.5 + idx / 100}),
            ),
        )
        _write_json(
            root / "deeponet" / canonical_name,
            _ganymede_result(
                30,
                "per_well",
                well,
                _aggregate({"mae": 0.7 + idx / 100}),
            ),
        )

    _write_json(root / "baselines" / "3w_majority_baseline.json", {"f1_macro": 0.50})
    _write_json(
        root / "baselines" / "ganymede_seasonal_naive_baseline.json",
        {
            "folds": [{"mae": 1.75}, {"mae": 1.75}],
            "aggregate": _aggregate({"mae": 1.75}),
            "elapsed": 0.01,
        },
    )
    _write_json(
        root / "baselines" / "cdf_mean_reconstruction_baseline.json",
        {"error_mean": 0.30},
    )

    return root


class TestLoadResults:
    """Test result loading from disk."""

    def test_load_all_results(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        assert "lstm" in results
        assert "deeponet" in results
        assert "patchtst" in results
        assert "chronos" in results
        assert "timesfm" in results
        assert "tirex" in results

    def test_generic_loader_excludes_raw_forecasting_track(
        self, analysis_results_dir: Path
    ) -> None:
        results = load_all_results(analysis_results_dir)
        assert "3w" in results["lstm"]
        assert "ganymede" not in results["lstm"]
        assert "cdf" in results["lstm"]

    def test_chronos_missing_3w(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        assert "3w" not in results.get("chronos", {})

    def test_timesfm_missing_3w(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        assert "3w" not in results.get("timesfm", {})

    def test_tirex_has_3w(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        assert "3w" in results.get("tirex", {})


class TestMetricExtraction:
    """Test metric value extraction."""

    def test_get_metric_from_aggregate(self) -> None:
        result = {"aggregate": _aggregate({"mae": 2.5})}
        assert get_metric_value(result, "mae") == 2.5

    def test_get_metric_does_not_recompute_from_fold_results(self) -> None:
        result = {"fold_results": [
            {"metrics": {"mae": 1.0}},
            {"metrics": {"mae": 3.0}},
        ]}
        assert get_metric_value(result, "mae") is None

    def test_get_fold_values(self) -> None:
        result: JsonObject = {
            "fold_results": _folds("mae", [1.0, 2.0, 3.0])
        }
        values = get_fold_values(result, "mae")
        assert values == [1.0, 2.0, 3.0]

    def test_missing_metric_returns_none(self) -> None:
        result = {"aggregate": _aggregate({"f1": 0.5})}
        assert get_metric_value(result, "nonexistent") is None


class TestComparisonTable:
    """Test comparison table building."""

    def test_build_tables(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        tables = build_comparison_table(results)
        assert "3w" in tables
        assert "ganymede" in tables
        assert "cdf" in tables

    def test_entries_are_ranked(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        tables = build_comparison_table(results)
        ganymede = tables["ganymede"]
        # Should be sorted by MAE ascending (lower is better)
        for i in range(len(ganymede) - 1):
            assert ganymede[i]["primary_value"] <= ganymede[i + 1]["primary_value"]

    def test_3w_sorted_descending(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        tables = build_comparison_table(results)
        entries_3w = tables["3w"]
        # F1-macro: higher is better → descending
        for i in range(len(entries_3w) - 1):
            assert entries_3w[i]["primary_value"] >= entries_3w[i + 1]["primary_value"]

    def test_format_table_string(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        tables = build_comparison_table(results)
        table_str = format_comparison_table("ganymede", tables["ganymede"])
        assert "Ganymede" in table_str
        assert "mae" in table_str


class TestStatisticalTests:
    """Test Wilcoxon and Friedman statistical tests."""

    def test_ganymede_has_tests(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        test_results = run_statistical_tests(results)
        # Ganymede has 3 folds for trained models
        ganymede_tests = test_results.get("ganymede", {})
        # Should have pairwise tests
        assert "wilcoxon_pairwise" in ganymede_tests or ganymede_tests.get("status") == "insufficient_folds"

    def test_cdf_insufficient_folds(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        test_results = run_statistical_tests(results)
        # CDF has only 1 fold — should report insufficient
        cdf_tests = test_results.get("cdf", {})
        assert cdf_tests.get("status") == "insufficient_folds" or "wilcoxon_pairwise" in cdf_tests

    def test_significant_is_bool(self, analysis_results_dir: Path) -> None:
        """Verify that 'significant' fields survive JSON round-trip as bool, not str."""
        results = load_all_results(analysis_results_dir)
        test_results = run_statistical_tests(results)
        # Round-trip through JSON (no default=str)
        serialized = json.dumps(test_results, indent=2)
        deserialized = json.loads(serialized)
        for track, track_tests in deserialized.items():
            for pw in track_tests.get("wilcoxon_pairwise", []):
                assert isinstance(pw["significant"], bool), (
                    f"{track} wilcoxon {pw['model_a']} vs {pw['model_b']}: "
                    f"significant is {type(pw['significant'])}, expected bool"
                )
            friedman = track_tests.get("friedman", {})
            if "significant" in friedman:
                assert isinstance(friedman["significant"], bool), (
                    f"{track} friedman: significant is {type(friedman['significant'])}, expected bool"
                )

    def test_wilcoxon_pairs_only_shared_fold_indices(self) -> None:
        # Given: two models with only one shared fold index.
        results: dict[str, dict[str, JsonObject]] = {
            "lstm": {
                "ganymede": {
                    "cv_fold_results": [
                        {"fold_idx": 1, "metrics": {"mae": 1.0}},
                        {"fold_idx": 3, "metrics": {"mae": 3.0}},
                    ],
                }
            },
            "deeponet": {
                "ganymede": {
                    "cv_fold_results": [
                        {"fold_idx": 1, "metrics": {"mae": 1.5}},
                        {"fold_idx": 2, "metrics": {"mae": 2.5}},
                    ],
                }
            },
        }

        # When: statistical tests are run.
        test_results = run_statistical_tests(results)

        # Then: fold 3 from LSTM is not paired with fold 2 from DeepONet.
        assert test_results["ganymede"].get("wilcoxon_pairwise") == []

    def test_friedman_reports_models_in_matrix_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured_matrix: list[list[float]] = []

        def capture_friedman(*groups: list[float]) -> StatisticResult:
            captured_matrix.extend([list(group) for group in groups])
            return StatisticResult(0.0, 1.0)

        # Given: three models whose insertion order differs from alphabetical order.
        results = {
            "lstm": {
                "ganymede": {
                    "cv_fold_results": _folds("mae", [1.0, 1.1, 1.2]),
                }
            },
            "deeponet": {
                "ganymede": {
                    "cv_fold_results": _folds("mae", [2.0, 2.1, 2.2]),
                }
            },
            "patchtst": {
                "ganymede": {
                    "cv_fold_results": _folds("mae", [3.0, 3.1, 3.2]),
                }
            },
        }
        monkeypatch.setattr("scipy.stats.friedmanchisquare", capture_friedman)

        # When: statistical tests are run.
        test_results = run_statistical_tests(results)

        # Then: reported model names match the matrix passed to Friedman.
        assert captured_matrix == [
            [1.0, 1.1, 1.2],
            [2.0, 2.1, 2.2],
            [3.0, 3.1, 3.2],
        ]
        ganymede = test_results["ganymede"]
        friedman = ganymede.get("friedman")
        assert isinstance(friedman, dict)
        assert friedman.get("models") == [
            "lstm",
            "deeponet",
            "patchtst",
        ]


class TestLatexGeneration:
    """Test LaTeX table generation."""

    def test_ganymede_latex(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        tables = build_comparison_table(results)
        latex = generate_latex_table("ganymede", tables["ganymede"])
        assert r"\begin{table}" in latex
        assert r"\end{table}" in latex
        assert "mae" in latex.lower() or "MAE" in latex

    def test_3w_latex(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        tables = build_comparison_table(results)
        latex = generate_latex_table("3w", tables["3w"])
        assert r"\textbf{" in latex  # Best value bolded

    def test_cdf_latex(self, analysis_results_dir: Path) -> None:
        results = load_all_results(analysis_results_dir)
        tables = build_comparison_table(results)
        latex = generate_latex_table("cdf", tables["cdf"])
        assert "error" in latex.lower()


class TestMultiHorizon:
    """Test multi-horizon loading and table generation."""

    def test_load_multihorizon_results(self, analysis_results_dir: Path) -> None:
        mh = load_multihorizon_results(analysis_results_dir)
        assert "lstm" in mh
        # LSTM has all 4 horizons from the smoke test
        assert set(mh["lstm"].keys()) == {7, 14, 30, 90}

    def test_load_multihorizon_graceful_missing(self, analysis_results_dir: Path) -> None:
        """Baselines without h* files return no entries (not crash)."""
        mh = load_multihorizon_results(analysis_results_dir)
        # Baselines don't have h* files — they should simply be absent
        assert "baselines" not in mh

    def test_generate_multihorizon_table(self, analysis_results_dir: Path) -> None:
        mh = load_multihorizon_results(analysis_results_dir)
        baseline_mae = load_baseline_mae(analysis_results_dir)
        latex = generate_multihorizon_table(mh, baseline_mae)
        assert r"\begin{table}" in latex
        assert r"\end{table}" in latex
        assert "7d" in latex and "14d" in latex and "30d" in latex and "90d" in latex
        assert r"\toprule" in latex
        assert r"\bottomrule" in latex
        assert "lstm" in latex

    def test_generate_multihorizon_with_baseline(self, analysis_results_dir: Path) -> None:
        mh = load_multihorizon_results(analysis_results_dir)
        baseline_mae = load_baseline_mae(analysis_results_dir)
        latex = generate_multihorizon_table(mh, baseline_mae)
        assert "Seasonal Naive" in latex

    def test_generate_multihorizon_no_baseline(self, analysis_results_dir: Path) -> None:
        mh = load_multihorizon_results(analysis_results_dir)
        latex = generate_multihorizon_table(mh, None)
        assert "Seasonal Naive" not in latex

    def test_load_baseline_mae(self, analysis_results_dir: Path) -> None:
        mae = load_baseline_mae(analysis_results_dir)
        assert mae is not None
        assert mae > 0


class TestPerWell:
    """Test per-well loading and table generation."""

    def test_load_perwell_results(self, analysis_results_dir: Path) -> None:
        pw, mw = load_perwell_results(analysis_results_dir)
        assert "lstm" in pw
        # LSTM has 7 wells
        assert len(pw["lstm"]) == 7

    def test_load_perwell_graceful_missing(self, analysis_results_dir: Path) -> None:
        """Baselines without per_well files return no entries."""
        pw, mw = load_perwell_results(analysis_results_dir)
        assert "baselines" not in pw

    def test_load_perwell_rejects_flat_multiwell_fallback(
        self, analysis_results_dir: Path
    ) -> None:
        _, mw = load_perwell_results(analysis_results_dir)
        assert "deeponet" not in mw

    def test_generate_perwell_table(self, analysis_results_dir: Path) -> None:
        pw, mw = load_perwell_results(analysis_results_dir)
        latex = generate_perwell_table(pw, mw)
        assert r"\begin{table}" in latex
        assert r"\end{table}" in latex
        assert r"\toprule" in latex
        assert "Well" in latex
        assert "MW" in latex
        assert "PW" in latex

    def test_generate_perwell_table_has_wells(self, analysis_results_dir: Path) -> None:
        pw, mw = load_perwell_results(analysis_results_dir)
        latex = generate_perwell_table(pw, mw)
        # Well names contain Z0x patterns
        assert "Z01Z" in latex or "Z02Z" in latex

    def test_generate_perwell_table_empty(self) -> None:
        latex = generate_perwell_table({}, {})
        assert "No per-well results" in latex
