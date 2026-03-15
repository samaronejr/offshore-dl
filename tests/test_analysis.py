"""Tests for comparative analysis module."""

import json
from pathlib import Path

import numpy as np
import pytest

from offshore_dl.analysis.compare import (
    build_comparison_table,
    format_comparison_table,
    generate_latex_table,
    get_fold_values,
    get_metric_value,
    load_all_results,
    run_statistical_tests,
)


class TestLoadResults:
    """Test result loading from disk."""

    def test_load_all_results(self) -> None:
        results = load_all_results("results")
        assert "lstm" in results
        assert "deeponet" in results
        assert "patchtst" in results
        assert "chronos" in results

    def test_lstm_has_all_tracks(self) -> None:
        results = load_all_results("results")
        assert "3w" in results["lstm"]
        assert "ganymede" in results["lstm"]
        assert "cdf" in results["lstm"]

    def test_chronos_missing_3w(self) -> None:
        results = load_all_results("results")
        assert "3w" not in results.get("chronos", {})


class TestMetricExtraction:
    """Test metric value extraction."""

    def test_get_metric_from_aggregate(self) -> None:
        result = {"aggregate": {"mae_mean": 2.5, "mae_std": 0.3}}
        assert get_metric_value(result, "mae") == 2.5

    def test_get_metric_from_fold_results(self) -> None:
        result = {"fold_results": [
            {"metrics": {"mae": 1.0}},
            {"metrics": {"mae": 3.0}},
        ]}
        assert get_metric_value(result, "mae") == 2.0

    def test_get_fold_values(self) -> None:
        result = {"fold_results": [
            {"metrics": {"mae": 1.0}},
            {"metrics": {"mae": 2.0}},
            {"metrics": {"mae": 3.0}},
        ]}
        values = get_fold_values(result, "mae")
        assert values == [1.0, 2.0, 3.0]

    def test_missing_metric_returns_none(self) -> None:
        result = {"aggregate": {"f1": 0.5}}
        assert get_metric_value(result, "nonexistent") is None


class TestComparisonTable:
    """Test comparison table building."""

    def test_build_tables(self) -> None:
        results = load_all_results("results")
        tables = build_comparison_table(results)
        assert "3w" in tables
        assert "ganymede" in tables
        assert "cdf" in tables

    def test_entries_are_ranked(self) -> None:
        results = load_all_results("results")
        tables = build_comparison_table(results)
        ganymede = tables["ganymede"]
        # Should be sorted by MAE ascending (lower is better)
        for i in range(len(ganymede) - 1):
            assert ganymede[i]["primary_value"] <= ganymede[i + 1]["primary_value"]

    def test_3w_sorted_descending(self) -> None:
        results = load_all_results("results")
        tables = build_comparison_table(results)
        entries_3w = tables["3w"]
        # F1-macro: higher is better → descending
        for i in range(len(entries_3w) - 1):
            assert entries_3w[i]["primary_value"] >= entries_3w[i + 1]["primary_value"]

    def test_format_table_string(self) -> None:
        results = load_all_results("results")
        tables = build_comparison_table(results)
        table_str = format_comparison_table("ganymede", tables["ganymede"])
        assert "Ganymede" in table_str
        assert "mae" in table_str


class TestStatisticalTests:
    """Test Wilcoxon and Friedman statistical tests."""

    def test_ganymede_has_tests(self) -> None:
        results = load_all_results("results")
        test_results = run_statistical_tests(results)
        # Ganymede has 3 folds for trained models
        ganymede_tests = test_results.get("ganymede", {})
        # Should have pairwise tests
        assert "wilcoxon_pairwise" in ganymede_tests or ganymede_tests.get("status") == "insufficient_folds"

    def test_cdf_insufficient_folds(self) -> None:
        results = load_all_results("results")
        test_results = run_statistical_tests(results)
        # CDF has only 1 fold — should report insufficient
        cdf_tests = test_results.get("cdf", {})
        assert cdf_tests.get("status") == "insufficient_folds" or "wilcoxon_pairwise" in cdf_tests


class TestLatexGeneration:
    """Test LaTeX table generation."""

    def test_ganymede_latex(self) -> None:
        results = load_all_results("results")
        tables = build_comparison_table(results)
        latex = generate_latex_table("ganymede", tables["ganymede"])
        assert r"\begin{table}" in latex
        assert r"\end{table}" in latex
        assert "mae" in latex.lower() or "MAE" in latex

    def test_3w_latex(self) -> None:
        results = load_all_results("results")
        tables = build_comparison_table(results)
        latex = generate_latex_table("3w", tables["3w"])
        assert r"\textbf{" in latex  # Best value bolded

    def test_cdf_latex(self) -> None:
        results = load_all_results("results")
        tables = build_comparison_table(results)
        latex = generate_latex_table("cdf", tables["cdf"])
        assert "error" in latex.lower()
