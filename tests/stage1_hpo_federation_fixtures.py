from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal

from offshore_dl.evaluation.prediction_artifact_io import (
    load_prediction_artifact,
    write_prediction_artifact,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.evaluation.three_w_identity import canonical_json_bytes
from offshore_dl.evaluation.three_w_prediction_contract import REQUIRED_MEMBER_NAMES
from offshore_dl.evaluation.three_w_summary_receipt import build_selection_receipt
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from tests.fkmad_canonical_fixtures import canonical_hpo_result
from tests.three_w_codec_fixture import write_synthetic_codec_campaign

MODELS: Final = (
    "lstm",
    "patchtst",
    "deeponet",
    "fkmad",
    "mambasl",
    "convtimenet",
    "random_forest",
)
COMMIT: Final = "1" * 40
TREE: Final = "2" * 40
CAMPAIGN_ID: Final = "fixture-stage1-governed"
PROTOCOL: Final[JsonObject] = {
    "trials": 30,
    "trial_folds": 5,
    "final_folds": 5,
    "seed": 42,
    "final_evaluation": True,
}
ReceiptKind = Literal["authority", "validator", "start", "finish"]


@dataclass(frozen=True, slots=True)
class ReceiptMutation:
    model: str
    kind: ReceiptKind
    field: str
    value: JsonValue


ArtifactMutation = Literal[
    "29_trials",
    "31_trials",
    "four_trial_folds",
    "six_trial_folds",
    "four_final_folds",
    "six_final_folds",
    "running",
    "waiting",
    "foreign",
    "diagnostic",
    "seed_7",
    "final_evaluation_false",
]
IDENTITIES: Final[JsonObject] = {
    "config": "config-v1",
    "preprocessing": "A0_current_baseline",
    "search_space": "search-v1",
    "split": "split-v1",
    "dataset": "dataset-v1",
    "environment": "environment-v1",
}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(commit: str = COMMIT, tree: str = TREE) -> str:
    return hashlib.sha256(
        canonical_json_bytes({"source_commit": commit, "source_tree": tree})
    ).hexdigest()


def _expand_claim(payload: JsonObject, model: str) -> JsonObject:
    hpo = payload.get("hpo")
    if not is_json_object(hpo):
        raise AssertionError("fixture HPO section is missing")
    trials = hpo.get("trials")
    if not isinstance(trials, list) or not trials or not is_json_object(trials[0]):
        raise AssertionError("fixture trial is missing")
    template = trials[0]
    expanded: list[JsonValue] = []
    for number in range(30):
        trial = copy.deepcopy(template)
        trial["number"] = number
        expanded.append(trial)
    hpo["best_trial"] = 0
    hpo["n_trials"] = 30
    hpo["trials"] = expanded
    payload.update(
        {
            "artifact_purpose": "benchmark_evaluation",
            "source_commit": COMMIT,
            "repository_snapshot_sha256": _snapshot(),
            "campaign_id": CAMPAIGN_ID,
            "preprocessing_profile": "A0_current_baseline",
            "seed": 42,
            "final_evaluation": True,
            "federation_identity": {
                "model": model,
                "campaign_id": CAMPAIGN_ID,
                "attempt_id": f"attempt-{model}-17",
                "source": {"commit": COMMIT, "tree": TREE},
                "identities": copy.deepcopy(IDENTITIES),
                "protocol": copy.deepcopy(PROTOCOL),
            },
        }
    )
    return payload


def _ordinary_claim(model: str) -> JsonObject:
    return _expand_claim(
        canonical_hpo_result(
            "f1_macro",
            trial_values=(0.80, 0.81, 0.82, 0.83, 0.84),
            final_cv_values=(0.80, 0.81, 0.82, 0.83, 0.84),
            best_params={"depth": 2},
            test_metrics={"f1_macro": 0.82, "accuracy": 0.83},
            n_train=80,
            n_test=20,
        ),
        model,
    )


def _file_ref(path: Path) -> JsonObject:
    return {"path": str(path), "sha256": _digest(path)}


def _receipt_set(root: Path, model: str, artifact: Path) -> JsonObject:
    result: JsonObject = {}
    statuses = {
        "authority": ("authorized", False),
        "validator": ("valid", True),
        "start": ("started", False),
        "finish": ("succeeded", True),
    }
    for name, (status, terminal) in statuses.items():
        path = root / f"{name}.json"
        body: JsonObject = {
            "schema_version": 1,
            "receipt_kind": name,
            "model": model,
            "campaign_id": CAMPAIGN_ID,
            "attempt_id": f"attempt-{model}-17",
            "artifact": _file_ref(artifact),
            "source": {"commit": COMMIT, "tree": TREE},
            "identities": copy.deepcopy(IDENTITIES),
            "protocol": copy.deepcopy(PROTOCOL),
            "status": status,
            "terminal": terminal,
        }
        _ = path.write_bytes(canonical_json_bytes(body))
        result[name] = _file_ref(path)
    return result


def build_federated_fixture(tmp_path: Path) -> tuple[Path, JsonObject]:
    campaign_root = tmp_path / "derived"
    campaign_root.mkdir()
    codec_root = tmp_path / "codec"
    codec = write_synthetic_codec_campaign(codec_root)
    witness = _file_ref(codec.witness_path)
    references: list[JsonValue] = []
    for model in MODELS:
        root = tmp_path / f"source-{model}"
        root.mkdir()
        artifact = root / f"{model}.json"
        prediction: JsonObject | None = None
        if model in REQUIRED_MEMBER_NAMES:
            codec_artifact = codec_root / f"{model}.json"
            payload = parse_json_value(codec_artifact.read_text(encoding="utf-8"))
            if not is_json_object(payload):
                raise AssertionError("codec source is malformed")
            _ = artifact.write_bytes(
                canonical_json_bytes(_expand_claim(payload, model))
            )
            old_sidecar = (
                codec_root / f"prediction_artifacts/{model}.prediction.v4.json"
            )
            evidence, _ = load_prediction_artifact(old_sidecar)
            selection = build_selection_receipt(
                SummaryArtifact(model, "3w", root / "summary.json", artifact)
            )
            updated = replace(evidence, selection=selection)
            sidecar = root / f"prediction_artifacts/{model}.prediction.v4.json"
            _ = write_prediction_artifact(
                root, sidecar.relative_to(root).as_posix(), updated
            )
            prediction = {"sidecar": _file_ref(sidecar), "witness": witness}
        else:
            _ = artifact.write_bytes(canonical_json_bytes(_ordinary_claim(model)))
        reference: JsonObject = {
            "model": model,
            "source_root": str(root),
            "artifact": _file_ref(artifact),
            "attempt_id": f"attempt-{model}-17",
            "receipts": _receipt_set(root, model, artifact),
            "source": {"commit": COMMIT, "tree": TREE},
            "identities": copy.deepcopy(IDENTITIES),
        }
        if prediction is not None:
            reference["prediction"] = prediction
        references.append(reference)
    manifest: JsonObject = {
        "schema_version": 1,
        "campaign_id": CAMPAIGN_ID,
        "campaign_root": str(campaign_root),
        "campaign_status": "frozen",
        "validation_status": "valid",
        "promotion_allowed": False,
        "protocol": copy.deepcopy(PROTOCOL),
        "identities": copy.deepcopy(IDENTITIES),
        "artifacts": references,
    }
    path = tmp_path / "manifest.json"
    _ = path.write_bytes(canonical_json_bytes(manifest))
    return path, manifest


def rewrite_manifest(path: Path, manifest: JsonObject) -> None:
    _ = path.write_bytes(canonical_json_bytes(manifest))


def add_valid_source_equivalence(manifest: JsonObject, model: str) -> None:
    references = manifest.get("artifacts")
    assert isinstance(references, list), "fixture references are missing"
    reference = next(
        row for row in references if is_json_object(row) and row.get("model") == model
    )
    artifact = reference.get("artifact")
    if not is_json_object(artifact):
        raise AssertionError("fixture artifact ref is missing")
    root = Path(str(reference["source_root"]))
    path = root / "source-equivalence.json"
    receipt: JsonObject = {
        "schema_version": 1,
        "receipt_kind": "source_equivalence",
        "model": model,
        "artifact_path": str(artifact["path"]),
        "from_source": {"commit": COMMIT, "tree": TREE},
        "to_source": {"commit": "4" * 40, "tree": "5" * 40},
        "paths": [
            f"configs/models/{model}.yaml",
            f"src/offshore_dl/models/{model}.py",
        ],
        "verdict": "equivalent",
    }
    _ = path.write_bytes(canonical_json_bytes(receipt))
    reference["source_equivalence"] = _file_ref(path)
