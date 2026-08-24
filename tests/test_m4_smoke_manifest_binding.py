from __future__ import annotations

import copy
import hashlib
import json
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest

from offshore_dl.campaigns import CampaignManifest, ManifestIntegrityError
from offshore_dl.data.smoke_slice import (
    SmokeSliceError,
    cdf_examples,
    forecasting_examples,
    three_w_examples,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_ROOT = PROJECT_ROOT / "reports"
PUSH1_HEAD = "9f4ecde6605a092ce65aef9fa0890ce347095cd2"
PUSH1_SHORT = PUSH1_HEAD[:12]
PUSH1_TREE = "34d39f33a5a47fd83a413cb722bb3fff0b21c3b5"
DEFAULT_MANIFEST_OPTION = (
    PROJECT_ROOT / "reports/rrv1/m4-final-manifest-canary-fc-e4b03de0.json"
)
AUTHORITY_NAMES = frozenset(
    {
        "manifest.json",
        "events.jsonl",
        "state.json",
        "controller.json",
        ".controller.lock",
    }
)
FAMILY_ORDER = ("fc", "3w", "cdf")
SMOKE_MANIFESTS = {
    family: PROJECT_ROOT
    / f"reports/rrv1/m4-smoke-manifest-{family}-{PUSH1_SHORT}.json"
    for family in FAMILY_ORDER
}
CANARY_MANIFESTS = {
    family: PROJECT_ROOT
    / f"reports/rrv1/m4-final-manifest-canary-{family}-e4b03de0.json"
    for family in FAMILY_ORDER
}
CANARY_CONTENT_HASHES = {
    "fc": "sha256:e23f45c9a611bf8c4cca79e01572b569ac4129d064f4b459bdc2c9c9f0ea756a",
    "3w": "sha256:d6e7ab2de9bdbee476a48c97578cbc2e953c2672df81c9ed92ce1ab8696bea1e",
    "cdf": "sha256:4fca254f8ecae944e538f144a4c0b2d28edca67f43368d3a06f6b1775e52aeba",
}
CELL_COUNTS = {"fc": 3, "3w": 2, "cdf": 1}
ARTIFACT_RELPATHS = (
    "ganymede_lstm_multi_well.smoke.json",
    "ganymede_lstm_per_well.smoke.json",
    "volve_lstm_multi_well.smoke.json",
    "three_w_convtimenet.smoke.json",
    "three_w_random_forest.smoke.json",
    "cdf_lstm.smoke.json",
)
CANARY_CORRESPONDENCE_FIELDS = (
    "dataset",
    "dataset_fingerprint",
    "model",
    "task",
    "horizon",
    "well_mode",
    "selected_well",
    "selected_well_token",
    "seed",
    "preprocessing_profile",
    "config_hash",
)
DATASET_FINGERPRINTS = {
    "3w": "ee6062d1bfab678bccb5c4af789096a0376822b7fce3b17717eed5e8bf3e82c3",
    "ganymede": "1dbea9c4ff779354f2382e52a46ee0ab7e04549e67857e5a56aa73843d440de0",
    "volve": "d510bada6d4c36720821af61d76ec3142c9a4631ecb6829f8f92722ab2c58416",
    "cdf": "7fa2433888051a6461421ccf9a8270d06fb86281033461b17c80d078d5343028",
}
DATASET_ROOTS = {
    "3w": Path(
        "/home/samarone/rrv1/datasets/3w/"
        "84204f0ca85d3ec305889855119171da9989a69857170ff41005a666f39b0418"
    ),
    "ganymede": Path(
        "/home/samarone/rrv1/datasets/ganymede/"
        "628364b160a0dea0152af45ab354dfa378cf381b5df55883eaed32d3bdf4187d"
    ),
    "volve": Path(
        "/home/samarone/rrv1/datasets/volve/"
        "89aa052cae7c4af0b16ee85652d46c59a857f66f2dfce0769b4ffb30d9f238a8"
    ),
    "cdf": Path(
        "/home/samarone/rrv1/datasets/cdf/"
        "247cee06fd67543cbc1f35258409290b0ac7cf4ac7c09a2d73eabe6d5e941136"
    ),
}
SLICE_FINGERPRINTS: dict[tuple[str, str, str | None], str] = {
    ("3w", "na", None): (
        "sha256:635e33c1c8b5ea8ebf98fcf21be5aa5e98f4000177d9184a8f651caecdc8dedc"
    ),
    ("ganymede", "multi_well", None): (
        "sha256:cf1f0b7bbbd120915f27cc2e32dda6644df1f920ad20822eaa60c298fd46d06c"
    ),
    ("ganymede", "per_well", "49/22-Z01Z"): (
        "sha256:ba7593684a867856058800dad22f1658951c0fe7fab167ad3860446d9c606585"
    ),
    ("volve", "multi_well", None): (
        "sha256:d15b9b5b17c2b6c39fba95deee7656b327a434be1c710fc430ee7f23eabc7d56"
    ),
    ("cdf", "na", None): (
        "sha256:30abc83fcfdb66d41e8ce16fab1332123a7daadb2cbf7ef7541fb0cf9b215547"
    ),
}

JsonObject = dict[str, Any]


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _identity(value: object) -> str:
    digest = hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _load_json(path: Path) -> JsonObject:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict), f"JSON root is not an object: {path}"
    return payload


def _manifest_identity(payload: Mapping[str, object]) -> str:
    return _identity({"header": payload["header"], "cells": payload["cells"]})


def _reconstruct(path: Path) -> JsonObject:
    with TemporaryDirectory(prefix="m4-smoke-reconstruct-") as raw_temp:
        authority_dir = Path(raw_temp)
        shutil.copyfile(path, authority_dir / "manifest.json")
        return CampaignManifest.load(authority_dir).manifest()


def _selected_manifest_paths(pytestconfig: pytest.Config) -> tuple[Path, ...]:
    configured = Path(str(pytestconfig.getoption("manifest")))
    configured = (
        configured if configured.is_absolute() else (PROJECT_ROOT / configured).resolve()
    )
    if configured == DEFAULT_MANIFEST_OPTION:
        return tuple(SMOKE_MANIFESTS[family] for family in FAMILY_ORDER)
    return (configured,)


def _cell(payload: JsonObject, model: str) -> JsonObject:
    cells = payload["cells"]
    assert isinstance(cells, list)
    matches = [row for row in cells if isinstance(row, dict) and row.get("model") == model]
    assert matches, f"expected at least one {model} cell"
    return matches[0]


def _policy(payload: JsonObject) -> JsonObject:
    header = payload["header"]
    assert isinstance(header, dict)
    policy = header["smoke_policy"]
    assert isinstance(policy, dict)
    return policy


def _budget(payload: JsonObject, model: str) -> JsonObject:
    budget = _cell(payload, model)["smoke_budget"]
    assert isinstance(budget, dict)
    return budget


def _flip_sha256(value: object) -> str:
    assert isinstance(value, str)
    prefix, hexpart = value.split(":", maxsplit=1)
    replacement = "0" if hexpart[0] != "0" else "1"
    return f"{prefix}:{replacement}{hexpart[1:]}"


@lru_cache(maxsize=None)
def _live_slice_fingerprint(
    dataset: str, well_mode: str, selected_well: str | None
) -> str:
    root = DATASET_ROOTS[dataset]
    if not root.is_dir():
        pytest.skip(f"frozen dataset root is unavailable: {root}")
    expected = SLICE_FINGERPRINTS[(dataset, well_mode, selected_well)]
    if dataset == "3w":
        result = three_w_examples(root, 100, expected_fingerprint=expected)
    elif dataset == "cdf":
        result = cdf_examples(root, 100, expected_fingerprint=expected)
    else:
        result = forecasting_examples(
            root,
            100,
            well_mode,
            selected_well,
            expected_fingerprint=expected,
        )
    assert result.dataset_fingerprint == DATASET_FINGERPRINTS[dataset]
    return result.slice_fingerprint


def _assert_dataset_backed_slice(cell: Mapping[str, object]) -> None:
    dataset = cell["dataset"]
    well_mode = cell["well_mode"]
    selected_well = cell["selected_well"]
    assert isinstance(dataset, str)
    assert isinstance(well_mode, str)
    assert selected_well is None or isinstance(selected_well, str)
    budget = cell["smoke_budget"]
    assert isinstance(budget, dict)
    declared = budget["slice_fingerprint"]
    live = _live_slice_fingerprint(dataset, well_mode, selected_well)
    if declared != live:
        raise SmokeSliceError(
            f"slice fingerprint mismatch: expected={declared} actual={live}"
        )


def test_reconstruct_pins_live(pytestconfig: pytest.Config) -> None:
    for path in _selected_manifest_paths(pytestconfig):
        stored = _load_json(path)
        reconstructed = _reconstruct(path)
        assert reconstructed == stored
        assert reconstructed["content_hash"] == _manifest_identity(reconstructed)


def test_canary_canonical_pins_and_cell_intentions_are_live() -> None:
    for family in FAMILY_ORDER:
        canary = _load_json(CANARY_MANIFESTS[family])
        assert canary["content_hash"] == CANARY_CONTENT_HASHES[family]
        assert _manifest_identity(canary) == CANARY_CONTENT_HASHES[family]

        smoke = _load_json(SMOKE_MANIFESTS[family])
        smoke_cells = smoke["cells"]
        canary_cells = canary["cells"]
        assert isinstance(smoke_cells, list)
        assert isinstance(canary_cells, list)
        assert len(smoke_cells) == len(canary_cells) == CELL_COUNTS[family]
        for smoke_cell, canary_cell in zip(smoke_cells, canary_cells, strict=True):
            assert isinstance(smoke_cell, dict)
            assert isinstance(canary_cell, dict)
            assert {
                field: smoke_cell[field] for field in CANARY_CORRESPONDENCE_FIELDS
            } == {
                field: canary_cell[field] for field in CANARY_CORRESPONDENCE_FIELDS
            }


def test_stored_smoke_manifest_policy_paths_and_budgets_are_exact() -> None:
    artifact_relpaths: list[str] = []
    observed_datasets: dict[str, str] = {}
    for family in FAMILY_ORDER:
        manifest = _load_json(SMOKE_MANIFESTS[family])
        assert set(manifest) == {"header", "cells", "content_hash"}
        assert "attempts" not in manifest
        header = manifest["header"]
        cells = manifest["cells"]
        assert isinstance(header, dict)
        assert isinstance(cells, list)
        assert header["family"] == f"smoke_{family}"
        assert header["source_commit"] == PUSH1_HEAD
        assert header["repository_tree_hash"] == PUSH1_TREE
        assert header["smoke_policy"] == {
            "functional_smoke_test_only": True,
            "claim_grade": False,
            "timeout_seconds": 300,
            "max_attempts": 1,
        }
        for field in ("effective", "m4_authorized", "promotion_allowed"):
            assert header[field] is False
        fingerprints = header["dataset_fingerprints"]
        assert isinstance(fingerprints, dict)
        observed_datasets.update(fingerprints)
        assert len(cells) == CELL_COUNTS[family]
        cell_ids = [str(cell["cell_id"]) for cell in cells]
        assert cell_ids == sorted(cell_ids)
        for cell in cells:
            assert isinstance(cell, dict)
            artifact_relpaths.append(str(cell["artifact_relpath"]))
            budget = cell["smoke_budget"]
            assert isinstance(budget, dict)
            assert budget["sample_cap"] == 100
            key = (cell["dataset"], cell["well_mode"], cell["selected_well"])
            assert budget["slice_fingerprint"] == SLICE_FINGERPRINTS[key]
            if cell["model"] == "random_forest":
                assert budget == {
                    "sample_cap": 100,
                    "slice_fingerprint": SLICE_FINGERPRINTS[key],
                    "estimator_cap": 20,
                    "estimator_max_depth": 8,
                    "estimator_n_jobs": 1,
                }
            else:
                assert budget == {
                    "sample_cap": 100,
                    "slice_fingerprint": SLICE_FINGERPRINTS[key],
                    "max_epochs": 3,
                    "max_batches_per_epoch": 2,
                }

    assert observed_datasets == DATASET_FINGERPRINTS
    assert tuple(artifact_relpaths) == ARTIFACT_RELPATHS


def test_all_slice_fingerprints_reconstruct_from_frozen_datasets() -> None:
    for family in FAMILY_ORDER:
        manifest = _load_json(SMOKE_MANIFESTS[family])
        cells = manifest["cells"]
        assert isinstance(cells, list)
        for cell in cells:
            assert isinstance(cell, dict)
            _assert_dataset_backed_slice(cell)


def _set_neural_fields_on_rf(payload: JsonObject) -> None:
    _budget(payload, "random_forest").update(
        {"max_epochs": 3, "max_batches_per_epoch": 2}
    )


def _set_rf_fields_on_neural(payload: JsonObject) -> None:
    _budget(payload, "lstm").update(
        {"estimator_cap": 20, "estimator_max_depth": 8, "estimator_n_jobs": 1}
    )


def _delete_smoke_budget(payload: JsonObject) -> None:
    del _cell(payload, "lstm")["smoke_budget"]


def _delete_smoke_policy(payload: JsonObject) -> None:
    header = payload["header"]
    assert isinstance(header, dict)
    del header["smoke_policy"]


def _alter_slice_fingerprint(payload: JsonObject) -> None:
    budget = _budget(payload, "lstm")
    budget["slice_fingerprint"] = _flip_sha256(budget["slice_fingerprint"])


def _rename_to_canary_family(payload: JsonObject) -> None:
    header = payload["header"]
    assert isinstance(header, dict)
    header["campaign_id"] = "rrv1-canary_fc-20260824T001300Z"


def _tamper_content_hash(payload: JsonObject) -> None:
    payload["content_hash"] = _flip_sha256(payload["content_hash"])


@dataclass(frozen=True)
class NegativeProbe:
    name: str
    family: str
    mutate: Callable[[JsonObject], None]
    expected_message: str
    dataset_backed: bool = False
    stale_hash: bool = False


NEGATIVE_PROBES = (
    NegativeProbe(
        "sample_cap_zero",
        "fc",
        lambda payload: _budget(payload, "lstm").__setitem__("sample_cap", 0),
        "smoke_budget.sample_cap must be an integer from 1 through 100",
    ),
    NegativeProbe(
        "sample_cap_101",
        "fc",
        lambda payload: _budget(payload, "lstm").__setitem__("sample_cap", 101),
        "smoke_budget.sample_cap must be an integer from 1 through 100",
    ),
    NegativeProbe(
        "sample_cap_bool",
        "fc",
        lambda payload: _budget(payload, "lstm").__setitem__("sample_cap", True),
        "smoke_budget.sample_cap must be an integer from 1 through 100",
    ),
    NegativeProbe(
        "timeout_zero",
        "fc",
        lambda payload: _policy(payload).__setitem__("timeout_seconds", 0),
        "smoke_policy.timeout_seconds must be an integer from 1 through 300",
    ),
    NegativeProbe(
        "timeout_301",
        "fc",
        lambda payload: _policy(payload).__setitem__("timeout_seconds", 301),
        "smoke_policy.timeout_seconds must be an integer from 1 through 300",
    ),
    NegativeProbe(
        "second_attempt",
        "fc",
        lambda payload: _policy(payload).__setitem__("max_attempts", 2),
        "smoke_policy.max_attempts must be an integer from 1 through 1",
    ),
    NegativeProbe(
        "functional_only_false",
        "fc",
        lambda payload: _policy(payload).__setitem__(
            "functional_smoke_test_only", False
        ),
        "smoke_policy.functional_smoke_test_only must be true",
    ),
    NegativeProbe(
        "claim_grade_true",
        "fc",
        lambda payload: _policy(payload).__setitem__("claim_grade", True),
        "smoke_policy.claim_grade must be false",
    ),
    NegativeProbe(
        "max_epochs_four",
        "fc",
        lambda payload: _budget(payload, "lstm").__setitem__("max_epochs", 4),
        "smoke_budget.max_epochs must be an integer from 1 through 3",
    ),
    NegativeProbe(
        "max_batches_three",
        "fc",
        lambda payload: _budget(payload, "lstm").__setitem__(
            "max_batches_per_epoch", 3
        ),
        "smoke_budget.max_batches_per_epoch must be an integer from 1 through 2",
    ),
    NegativeProbe(
        "estimator_cap_21",
        "3w",
        lambda payload: _budget(payload, "random_forest").__setitem__(
            "estimator_cap", 21
        ),
        "smoke_budget.estimator_cap must be an integer from 1 through 20",
    ),
    NegativeProbe(
        "estimator_n_jobs_two",
        "3w",
        lambda payload: _budget(payload, "random_forest").__setitem__(
            "estimator_n_jobs", 2
        ),
        "smoke_budget.estimator_n_jobs must be an integer from 1 through 1",
    ),
    NegativeProbe(
        "estimator_max_depth_nine",
        "3w",
        lambda payload: _budget(payload, "random_forest").__setitem__(
            "estimator_max_depth", 9
        ),
        "smoke_budget.estimator_max_depth must be an integer from 1 through 8",
    ),
    NegativeProbe(
        "neural_fields_on_rf",
        "3w",
        _set_neural_fields_on_rf,
        "smoke_budget has additional fields: max_batches_per_epoch,max_epochs",
    ),
    NegativeProbe(
        "rf_fields_on_neural",
        "fc",
        _set_rf_fields_on_neural,
        (
            "smoke_budget has additional fields: "
            "estimator_cap,estimator_max_depth,estimator_n_jobs"
        ),
    ),
    NegativeProbe(
        "smoke_budget_deleted",
        "fc",
        _delete_smoke_budget,
        "manifest cell 0 has an invalid shape",
    ),
    NegativeProbe(
        "smoke_policy_deleted",
        "fc",
        _delete_smoke_policy,
        "header missing fields: smoke_policy",
    ),
    NegativeProbe(
        "slice_fingerprint_altered",
        "fc",
        _alter_slice_fingerprint,
        "slice fingerprint mismatch",
        dataset_backed=True,
    ),
    NegativeProbe(
        "canary_family_with_smoke_objects",
        "fc",
        _rename_to_canary_family,
        "campaign_id family must match family",
    ),
    NegativeProbe(
        "content_hash_tampered",
        "fc",
        _tamper_content_hash,
        "manifest content hash mismatch",
        stale_hash=True,
    ),
)


def test_twenty_non_vacuous_negative_probes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert len(NEGATIVE_PROBES) == 20
    assert len({probe.name for probe in NEGATIVE_PROBES}) == 20
    rejected = 0
    for number, probe in enumerate(NEGATIVE_PROBES, start=1):
        payload = copy.deepcopy(_load_json(SMOKE_MANIFESTS[probe.family]))
        original_hash = payload["content_hash"]
        probe.mutate(payload)
        if probe.stale_hash:
            assert number == 20
            assert payload["content_hash"] != _manifest_identity(payload)
        else:
            assert number <= 19
            payload["content_hash"] = _manifest_identity(payload)
            assert payload["content_hash"] != original_hash
            assert payload["content_hash"] == _manifest_identity(payload)

        mutation_path = tmp_path / f"probe-{number:02d}-{probe.name}.json"
        mutation_path.write_text(f"{_canonical(payload)}\n", encoding="utf-8")
        expected_error: type[Exception] = (
            SmokeSliceError if probe.dataset_backed else ManifestIntegrityError
        )
        with pytest.raises(expected_error, match=probe.expected_message) as captured:
            reconstructed = _reconstruct(mutation_path)
            if probe.dataset_backed:
                _assert_dataset_backed_slice(_cell(reconstructed, "lstm"))
        if not probe.stale_hash:
            assert "manifest content hash mismatch" not in str(captured.value)
        rejected += 1

    with capsys.disabled():
        print(f"\nprobes={len(NEGATIVE_PROBES)} rejected={rejected}")


def test_no_campaign_authority_markers_survive_under_reports() -> None:
    offending_paths = sorted(
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in REPORTS_ROOT.rglob("*")
        if path.is_file() and path.name in AUTHORITY_NAMES
    )

    assert not offending_paths, (
        "campaign authority marker files survive under reports: "
        + ", ".join(offending_paths)
    )
