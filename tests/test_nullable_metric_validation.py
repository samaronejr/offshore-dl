from __future__ import annotations

import math
from pathlib import Path

import pytest

from offshore_dl.analysis.fkmad_3w_inventory import validate_direct_heldout
from offshore_dl.analysis.fkmad_confirmatory_markdown import render_markdown
from offshore_dl.analysis.fkmad_a1_common import JsonObject
from offshore_dl.analysis.forecasting_audit import collect_result_records
from offshore_dl.evaluation.aggregation import CvAggregate, aggregate_scalar_fold_metrics
from offshore_dl.evaluation.scalar_metric import JsonValue
from scripts.run_optuna_hpo import is_complete_hpo_result
from scripts.validate_hpo_3w_results import validate_result
from scripts.validate_spe_berg_results import validate_metrics
from tests.fkmad_canonical_fixtures import canonical_hpo_result


def _aggregate(metric: str, values: list[float | None]) -> CvAggregate:
    return aggregate_scalar_fold_metrics(
        [{"metrics": {metric: value}} for value in values]
    )


def _hpo_payload(dataset: str = "3w") -> JsonObject:
    metric = "f1_macro" if dataset == "3w" else "mae"
    return canonical_hpo_result(
        metric,
        trial_values=(0.7, 0.9),
        final_cv_values=(0.7, 0.9),
        best_params={"learning_rate": 0.001},
        test_metrics={metric: 0.8},
        n_train=8,
        n_test=2,
    )


def test_hpo_completeness_accepts_valid_classification_and_forecasting() -> None:
    assert is_complete_hpo_result(_hpo_payload("3w"), dataset="3w") is True
    assert is_complete_hpo_result(_hpo_payload("ganymede"), dataset="ganymede") is True


@pytest.mark.parametrize("value", [True, "0.8", {"value": 0.8}, math.nan, math.inf])
def test_hpo_completeness_rejects_malformed_hpo_best_value(value: JsonValue) -> None:
    payload = _hpo_payload()
    hpo = payload["hpo"]
    assert isinstance(hpo, dict)
    hpo["best_value"] = value

    assert is_complete_hpo_result(payload) is False


@pytest.mark.parametrize("value", [True, "0.8", {"value": 0.8}, math.nan, math.inf])
def test_hpo_completeness_rejects_malformed_forecasting_metric(value: JsonValue) -> None:
    payload = _hpo_payload("ganymede")
    metrics = payload["test_metrics"]
    assert isinstance(metrics, dict)
    metrics["mae"] = value

    assert is_complete_hpo_result(payload, dataset="ganymede") is False


def test_hpo_completeness_rejects_partial_cv_population() -> None:
    payload = _hpo_payload()
    payload["cv_aggregate"] = _aggregate("f1_macro", [0.8, None])

    assert is_complete_hpo_result(payload) is False


@pytest.mark.parametrize("value", [True, "0.8", {"value": 0.8}, math.nan, math.inf])
def test_hpo_completeness_rejects_malformed_cv_metric(value: JsonValue) -> None:
    payload = _hpo_payload()
    aggregate = payload["cv_aggregate"]
    assert isinstance(aggregate, dict)
    aggregate["f1_macro_mean"] = value

    assert is_complete_hpo_result(payload) is False


@pytest.mark.parametrize("value", [True, "2", 2.0, {"count": 2}, None])
def test_hpo_completeness_rejects_untyped_fold_metadata(value: JsonValue) -> None:
    payload = _hpo_payload()
    metadata = payload["split_metadata"]
    assert isinstance(metadata, dict)
    metadata["n_cv_folds"] = value

    assert is_complete_hpo_result(payload) is False


def test_validators_reject_non_object_json_roots_without_exception() -> None:
    hpo_valid, hpo_reasons = validate_result([])
    inventory_valid, inventory_reasons = validate_direct_heldout([])

    assert hpo_valid is False
    assert hpo_reasons == ["invalid_json_root:artifact"]
    assert inventory_valid is False
    assert inventory_reasons == ["invalid_json_root"]


def test_forecasting_audit_classifies_non_object_json_root(tmp_path: Path) -> None:
    model_dir = tmp_path / "results" / "lstm"
    model_dir.mkdir(parents=True)
    _ = (model_dir / "ganymede_h7_multi_well.json").write_text("[]")

    rows = collect_result_records(tmp_path / "results")

    assert len(rows) == 1
    assert rows[0]["status"] == "malformed"
    reason = rows[0]["reason"]
    assert isinstance(reason, str)
    assert reason.startswith(
        "FeatureSchemaContractError: invalid_result_payload:"
    )
    assert "mae_unavailable_reason" not in rows[0]


def test_hpo_validator_rejects_string_declared_fold_count() -> None:
    payload = _hpo_payload()
    metadata = payload["split_metadata"]
    assert isinstance(metadata, dict)
    metadata["n_cv_folds"] = "2"

    valid, reasons = validate_result(payload)

    assert valid is False
    assert reasons == ["invalid_type:split_metadata.n_cv_folds"]


@pytest.mark.parametrize("declared", [None, 5])
def test_inventory_requires_exact_declared_fold_population(
    declared: int | None,
) -> None:
    payload = _hpo_payload()
    metadata = payload["split_metadata"]
    assert isinstance(metadata, dict)
    if declared is None:
        del metadata["n_cv_folds"]
    else:
        metadata["n_cv_folds"] = declared

    valid, reasons = validate_direct_heldout(payload)

    assert valid is False
    assert any("n_cv_folds" in reason or "fold_population" in reason for reason in reasons)


def test_spe_unavailable_stub_requires_nonempty_reason(tmp_path: Path) -> None:
    stub: JsonObject = {
        "status": "unavailable",
        "reason": "",
        "test_metrics": {},
        "cv_aggregate": {},
    }

    errors = validate_metrics(stub, tmp_path / "stub.json")

    assert errors == ["  INVALID_STUB: reason must be a nonempty string"]


def test_confirmatory_markdown_hides_rejected_family_siblings() -> None:
    aggregate = _aggregate("f1_macro", [0.8, 0.9])
    aggregate["f1_macro_valid_count"] = True
    report: JsonObject = {
        "campaign_id": "campaign",
        "source_result": "source.json",
        "source_result_sha256": "abc",
        "gate": {"decision": "blocked", "reason": "invalid aggregate"},
        "baseline": {},
        "source_metrics": {},
        "source_split_metadata": {},
        "aggregate": aggregate,
        "seeds": [],
    }

    line = next(
        row for row in render_markdown(report).splitlines() if row.startswith("| f1_macro |")
    )

    assert "True /" not in line
    assert "1.000000" not in line
    assert line.count("N/A (boolean_metric:f1_macro_valid_count)") == 4
