from pathlib import Path

from offshore_dl.analysis import fkmad_3w_inventory as inv
from offshore_dl.evaluation.scalar_metric import JsonObject
from tests.fkmad_canonical_fixtures import canonical_cv


def _valid_payload() -> JsonObject:
    return {
        "test_metrics": {"f1_macro": 0.9, "accuracy": 0.91},
        "cv_aggregate": canonical_cv({"f1_macro": (0.87, 0.89)}),
        "n_train": 8,
        "n_test": 2,
        "n_cv_folds": 2,
        "test_predictions": [0, 1],
        "test_targets": [0, 1],
    }


def test_validate_direct_heldout_accepts_complete_artifact():
    valid, reasons = inv.validate_direct_heldout(_valid_payload())

    assert valid is True
    assert reasons == []


def test_validate_direct_heldout_rejects_partial_hpo_artifact():
    payload: JsonObject = {
        "hpo": {"best_params": {"lr": 1e-3}, "best_value": 0.95, "n_trials": 30},
        "test_metrics": {},
        "cv_aggregate": {},
    }

    valid, reasons = inv.validate_direct_heldout(payload)

    assert valid is False
    assert "missing_test_metrics" in reasons
    assert "missing_cv_aggregate" in reasons
    assert "missing_split_metadata.n_test" in reasons


def test_evaluate_candidate_supports_nested_summary_key(tmp_path: Path):
    path = tmp_path / "summary.json"
    path.write_text('{"fkmad": ' + __import__("json").dumps(_valid_payload()) + "}")
    candidate = inv.ArtifactCandidate(
        name="fkmad_summary",
        path=path,
        family="summary",
        claim_scope="summary_mirror",
        nested_key="fkmad",
    )

    row = inv.evaluate_candidate(candidate)

    assert row["valid_direct_heldout_baseline"] is True
    assert row["test_f1_macro"] == 0.9
    assert row["n_test"] == 2
