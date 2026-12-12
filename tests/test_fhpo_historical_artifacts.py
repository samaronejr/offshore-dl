"""Exercise the real CLI on immutable historical inputs (task 16).

Run with ``.venv/bin/python -m pytest -q -s tests/test_fhpo_historical_artifacts.py``
for a JSON-lines verdict table. No historical payload is normalized or repaired.
Legacy ``n_trials`` is evidence of an old schema, never an attempted-trial alias.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import optuna
import pytest

from tests import test_fhpo_tools as support

ROOT = support.ROOT
HISTORY = ROOT / "results/pre_fix/hpo"
REFERENCE = (
    ROOT / "results/fsd2-20260914T120704Z/receipts/cell-00.attempt-1.json"
)
HISTORICAL_FILES = tuple(sorted(path for path in HISTORY.rglob("*") if path.is_file()))
REQUIRED_FILES = {
    HISTORY / "volve/lstm_h7.json",
    HISTORY / "3w/deeponet.json",
    HISTORY / "3w/deeponet_30trial_backup.json",
    support.EMPTY_DB,
}


class Verdict(TypedDict):
    status: str
    reason: str | None
    artifact_sha256: str
    details: dict[str, object]


def _snapshot() -> dict[str, str]:
    paths = [*HISTORY.rglob("*"), REFERENCE]
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths if path.is_file()
    }


@pytest.fixture(scope="module", autouse=True)
def preserve_inputs():
    assert REQUIRED_FILES <= set(HISTORICAL_FILES)
    before = _snapshot()
    yield
    assert _snapshot() == before, "historical inputs changed during validation"
    print(json.dumps({"preservation": "PASS", "sha256": before}, sort_keys=True))


@pytest.fixture(scope="module")
def evidence_bundle():
    # All CLI outputs and synthetic inputs live outside the repository.
    with TemporaryDirectory(prefix="fhpo-task16-") as directory:
        evid = Path(directory)
        campaign = support.load_json(support.REAL_CAMPAIGN)
        campaign["campaign"] = support.CAMPAIGN_ID
        campaign["remote"]["root"] = (
            "/scratch/hubdigital_coppe/samarone.lima/" + support.CAMPAIGN_ID
        )
        manifest = support.load_json(support.REAL_MANIFEST)
        manifest["campaign"] = support.CAMPAIGN_ID
        manifest_path = support.save_json(evid / "manifest.json", manifest)
        campaign["manifest"]["sha256"] = support.tools.sha256_file(manifest_path)
        _ = support.save_json(evid / "campaign.json", campaign)
        yield evid


@pytest.fixture(scope="module")
def valid_artifact(evidence_bundle: Path) -> Path:
    payload = support.make_artifact("lstm", "volve")
    hpo = payload["hpo"]
    # Keep all 30 configurations in the pinned numeric ranges, with exact
    # best-trial linkage and zero per-invocation counts for finalization.
    for number, trial in enumerate(hpo["trials"]):
        trial["params"]["lr"] = 0.0001 + number * 0.0001
    hpo["best_params"] = dict(hpo["trials"][0]["params"])
    for state in ("complete", "pruned", "failed", "running", "waiting"):
        hpo["n_trials_" + state + "_this_run"] = 0
    return support.save_json(evidence_bundle / "synthetic-valid.json", payload)


def _validate(evid: Path, artifact: Path, *, cell: int = 0,
              db: Path | None = None, label: str | None = None) -> Verdict:
    args = ["validate", "--evid", str(evid), "--cell", str(cell),
            "--artifact", str(artifact)]
    if db is not None:
        args.extend(["--db", str(db)])
    process = support.run_cli(*args)
    assert process.returncode == 0, process.stdout + process.stderr
    raw = support.verdict(evid, cell)
    status, reason = raw["status"], raw["reason"]
    artifact_sha256, details = raw["artifact_sha256"], raw["details"]
    assert isinstance(status, str)
    assert reason is None or isinstance(reason, str)
    assert isinstance(artifact_sha256, str) and isinstance(details, dict)
    result: Verdict = {
        "status": status, "reason": reason,
        "artifact_sha256": artifact_sha256, "details": details,
    }
    # CLI exit 0 means the command ran, NOT that science was accepted.
    print(json.dumps({
        "artifact": label or str(artifact.relative_to(ROOT)),
        "verdict": "ACCEPT" if result["status"] == "validated" else "REJECT",
        "reason_code": "accepted" if reason is None else reason.split(":", 1)[0],
        "reason": reason,
        "cell": cell,
        "artifact_sha256": result["artifact_sha256"],
    }, sort_keys=True))
    assert result["artifact_sha256"] == support.tools.sha256_file(artifact)
    return result


@pytest.mark.parametrize("artifact", HISTORICAL_FILES,
                         ids=[str(path.relative_to(HISTORY)) for path in HISTORICAL_FILES])
def test_historical_artifact_verdict(artifact: Path, evidence_bundle: Path,
                                     valid_artifact: Path) -> None:
    if artifact.suffix == ".db":
        # A valid envelope is essential: otherwise an earlier JSON rejection
        # would hide the empty database bug this real fixture is meant to test.
        assert artifact == support.EMPTY_DB
        assert artifact.stat().st_size == 0
        result = _validate(evidence_bundle, valid_artifact, db=artifact,
                           label=str(artifact.relative_to(ROOT)))
        assert result["status"] == "failed_execution"
        reason = result["reason"]
        assert isinstance(reason, str)
        assert reason.split(":", 1)[0] == "study_db_corrupt"
        return

    model = artifact.stem.split("_", 1)[0]
    # Unplanned models and summary containers are deliberately presented to
    # the LSTM cell: they still must never be accepted as forecasting science.
    cell = {"lstm": 0, "deeponet": 1, "patchtst": 3}.get(model, 0)
    result = _validate(evidence_bundle, artifact, cell=cell)
    assert result["status"] == "failed_execution"
    reason = result["reason"]
    assert isinstance(reason, str) and reason
    if artifact == HISTORY / "volve/lstm_h7.json":
        assert support.load_json(artifact)["hpo"]["n_trials"] == 3
        assert "trial" in reason.split(":", 1)[0], reason
        assert "3!=30" in reason.replace(" ", ""), reason
    elif artifact in {HISTORY / "3w/deeponet.json",
                      HISTORY / "3w/deeponet_30trial_backup.json"}:
        assert "branch_width" in support.load_json(artifact)["hpo"]["best_params"]
        assert reason.split(":", 1)[0] in {
            "stale_search_space", "wrong_dataset", "dataset_mismatch",
        }, reason


def test_reference_screening_receipt_is_not_hpo(evidence_bundle: Path) -> None:
    receipt = support.load_json(REFERENCE)
    assert receipt["screening_only"] is True
    assert receipt["claim_grade"] is False
    result = _validate(evidence_bundle, REFERENCE, cell=4)
    assert result["status"] == "failed_execution"
    assert result["reason"]


def test_well_formed_artifact_is_accepted(evidence_bundle: Path,
                                        valid_artifact: Path) -> None:
    payload = support.load_json(valid_artifact)
    manifest = support.load_json(evidence_bundle / "manifest.json")
    study_name = manifest["cells"][0]["study_name"].replace(
        "<campaign-id>", support.CAMPAIGN_ID
    )
    db = evidence_bundle / "synthetic-valid.db"
    study = optuna.create_study(storage="sqlite:///" + str(db), study_name=study_name)
    distributions: dict[str, optuna.distributions.BaseDistribution] = {}
    for name, spec in payload["hpo"]["search_space"].items():
        if spec["type"] == "categorical":
            distribution = optuna.distributions.CategoricalDistribution(spec["choices"])
        elif spec["type"] == "int":
            distribution = optuna.distributions.IntDistribution(spec["low"], spec["high"])
        else:
            distribution = optuna.distributions.FloatDistribution(
                spec["low"], spec["high"], log=spec.get("log", False)
            )
        distributions[name] = distribution
    for trial in payload["hpo"]["trials"]:
        study.add_trial(optuna.trial.create_trial(
            value=trial["value"], params=trial["params"], distributions=distributions,
        ))
    result = _validate(evidence_bundle, valid_artifact, db=db,
                       label="synthetic:well-formed-hpo-with-30-trial-optuna-study")
    assert result["status"] == "validated", result["reason"]
    assert result["reason"] is None
    assert result["details"]["n_trials_total"] == 30
    assert result["details"]["n_trials_distinct"] == 30
    assert result["details"]["study_db_sha256"] == support.tools.sha256_file(db)
