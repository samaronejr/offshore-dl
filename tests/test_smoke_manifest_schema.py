from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from offshore_dl.campaigns import (
    CampaignManifest,
    IllegalTransitionError,
    ManifestIntegrityError,
    SchemaValidationError,
    WorkerPathError,
    validate_manifest_header,
)
from offshore_dl.campaigns.execution_identity import EXECUTION_IDENTITY_FIELDS
from offshore_dl.campaigns.receipt_v3 import (
    build_v3_identity_sections,
    environment_contract_sha256,
)
from tests.test_campaign_manifest_schema_dispatch import synthetic_v3_header
from tests.test_campaign_manifest_v2_golden import golden_v2_header, golden_v2_job

_FAMILY_SPECS = {
    "smoke_fc": ("ganymede", "forecasting", 7, "multi_well", ("lstm", "patchtst", "deeponet")),
    "smoke_3w": ("3w", "classification", None, "na", ("random_forest", "convtimenet")),
    "smoke_cdf": ("cdf", "anomaly", None, "na", ("lstm",)),
}
_SLICE_FINGERPRINT = f"sha256:{'f' * 64}"
_SMOKE_HEADER_POLICY_FIELDS = ("effective", "m4_authorized", "promotion_allowed")
_TASKF_CAMPAIGN_ID = "rrv1-smoke_cdf-20260822T120000Z"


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


def _smoke_policy() -> dict[str, object]:
    return {
        "functional_smoke_test_only": True,
        "claim_grade": False,
        "timeout_seconds": 300,
        "max_attempts": 1,
    }


def _smoke_header(family: str) -> dict[str, object]:
    dataset = _FAMILY_SPECS[family][0]
    return synthetic_v3_header(
        campaign_id=f"rrv1-{family}-20260822T120000Z",
        family=family,
        dataset_fingerprints={dataset: f"sha256:{dataset}"},
        smoke_policy=_smoke_policy(),
        effective=False,
        m4_authorized=False,
        promotion_allowed=False,
    )


def _smoke_budget(model: str) -> dict[str, object]:
    budget: dict[str, object] = {
        "sample_cap": 100,
        "slice_fingerprint": _SLICE_FINGERPRINT,
    }
    if model == "random_forest":
        budget.update(
            {
                "estimator_cap": 20,
                "estimator_max_depth": 8,
                "estimator_n_jobs": 1,
            }
        )
    else:
        budget.update({"max_epochs": 3, "max_batches_per_epoch": 2})
    return budget


def _smoke_jobs(family: str) -> list[dict[str, object]]:
    dataset, task, horizon, well_mode, models = _FAMILY_SPECS[family]
    return [
        golden_v2_job(
            dataset=dataset,
            dataset_fingerprint=f"sha256:{dataset}",
            model=model,
            task=task,
            horizon=horizon,
            well_mode=well_mode,
            seed=index,
            artifact_relpath=f"{model}.json",
            smoke_budget=_smoke_budget(model),
        )
        for index, model in enumerate(models, start=1)
    ]


def _write_manifest(authority: CampaignManifest, payload: dict[str, object]) -> None:
    plan = {key: value for key, value in payload.items() if key != "content_hash"}
    payload["content_hash"] = _identity(plan)
    authority.manifest_path.write_text(f"{_canonical(payload)}\n", encoding="utf-8")


def _write_smoke_execution_receipt(
    authority: CampaignManifest, attempt_id: str
) -> None:
    attempt = authority.attempt(attempt_id)
    header = authority.manifest()["header"]
    environment = header["environment_contract"]
    execution_contract = header["execution_contract"]
    observed_identity = {
        field: execution_contract[field] for field in EXECUTION_IDENTITY_FIELDS
    }
    signed_identity = {
        "identity_token_sha256": f"sha256:{'9' * 64}",
        "identity_token_audience": "synthetic-smoke-retry-test",
        "identity_token_verified_issuer": "https://accounts.google.com",
        "identity_token_verified_claims": {
            field: observed_identity[field]
            for field in ("project_id", "zone", "instance_id", "instance_name")
        },
        "identity_token_verification_utc": "2026-08-22T12:00:00Z",
        "identity_token_verification_status": "verified",
    }
    identity_sections = build_v3_identity_sections(
        execution_contract=execution_contract,
        observed_identity=observed_identity,
        signed_identity=signed_identity,
        expected_environment=environment,
        observed_environment=environment,
    )
    authority.worker(
        attempt_id, results_root=authority.results_root
    ).write_execution_receipt(
        {
            "manifest_hash": authority.content_hash,
            "cell_id": attempt["cell_id"],
            "attempt_id": attempt["attempt_id"],
            "attempt_number": attempt["attempt_number"],
            "results_root": str(authority.results_root),
            "receipt_schema_version": 3,
            "source_commit": header["source_commit"],
            "repository_tree_hash": header["repository_tree_hash"],
            "worktree_status_clean": True,
            "venue": "gcp",
            "slurm_job_id": None,
            "slurm_partition": None,
            "slurm_array_task_id": None,
            **environment,
            "environment_contract_sha256": environment_contract_sha256(environment),
            "finished_utc": None,
            "exit_code": None,
            **identity_sections,
        }
    )


def _write_legacy_execution_receipt(
    authority: CampaignManifest, attempt_id: str
) -> None:
    attempt = authority.attempt(attempt_id)
    environment = authority.manifest()["header"]["environment_contract"]
    authority.worker(
        attempt_id, results_root=authority.results_root
    ).write_execution_receipt(
        {
            "manifest_hash": authority.content_hash,
            "cell_id": attempt["cell_id"],
            "attempt_id": attempt["attempt_id"],
            "attempt_number": attempt["attempt_number"],
            "results_root": str(authority.results_root),
            **environment,
            "environment_contract_sha256": environment_contract_sha256(environment),
        }
    )


@pytest.mark.parametrize(
    ("case", "parts"),
    [
        ("generic", ("results",)),
        (
            "mismatched-campaign",
            ("taskf-smoke", "rrv1-smoke_cdf-20260822T120001Z", "results"),
        ),
        ("wrong-taskf-parent", ("task-f-smoke", _TASKF_CAMPAIGN_ID, "results")),
        (
            "quarantined-pre-fix",
            ("taskf-smoke", _TASKF_CAMPAIGN_ID, "results", "pre_fix"),
        ),
        (
            "quarantined-post-fix",
            ("taskf-smoke", _TASKF_CAMPAIGN_ID, "results", "post_fix"),
        ),
        (
            "quarantined-hpo",
            ("taskf-smoke", _TASKF_CAMPAIGN_ID, "results", "hpo"),
        ),
    ],
)
def test_taskf_results_root_opt_in_rejects_every_other_shape(
    tmp_path: Path,
    case: str,
    parts: tuple[str, ...],
) -> None:
    header = _smoke_header("smoke_cdf")
    header["results_root"] = str(tmp_path.joinpath(*parts))

    with pytest.raises(
        SchemaValidationError,
        match="generic or quarantined historical root",
    ):
        CampaignManifest.create(
            tmp_path / f"authority-{case}", header, _smoke_jobs("smoke_cdf")
        )


@pytest.mark.parametrize("schema_version", [2, 3])
def test_taskf_results_root_opt_in_rejects_non_smoke_manifests(
    tmp_path: Path,
    schema_version: int,
) -> None:
    header = (
        golden_v2_header()
        if schema_version == 2
        else synthetic_v3_header()
    )
    campaign_id = str(header["campaign_id"])
    header["results_root"] = str(
        tmp_path / "taskf-smoke" / campaign_id / "results"
    )

    with pytest.raises(
        SchemaValidationError,
        match="generic or quarantined historical root",
    ):
        CampaignManifest.create(
            tmp_path / f"authority-v{schema_version}", header, [golden_v2_job()]
        )


def test_taskf_worker_still_rejects_root_different_from_manifest(
    tmp_path: Path,
) -> None:
    header = _smoke_header("smoke_cdf")
    results_root = tmp_path / "taskf-smoke" / _TASKF_CAMPAIGN_ID / "results"
    header["results_root"] = str(results_root)
    authority = CampaignManifest.create(
        tmp_path / "authority", header, _smoke_jobs("smoke_cdf")
    )
    cells = authority.manifest()["cells"]
    assert isinstance(cells, list)
    assert len(cells) == 1
    cell = cells[0]
    assert isinstance(cell, dict)
    attempt_id = f"{cell['cell_id']}/attempt-1"

    with pytest.raises(
        WorkerPathError,
        match="does not match the manifest-declared root",
    ):
        authority.worker(attempt_id, results_root=results_root.parent / "artifacts")


def test_retry_above_max_attempts_rejected(tmp_path: Path) -> None:
    header = _smoke_header("smoke_cdf")
    header["results_root"] = str(tmp_path / "artifacts")
    authority = CampaignManifest.create(
        tmp_path / "campaign", header, _smoke_jobs("smoke_cdf")
    )
    cell_id = str(authority.manifest()["cells"][0]["cell_id"])
    attempt_id = f"{cell_id}/attempt-1"
    environment = authority.manifest()["header"]["environment_contract"]
    _write_smoke_execution_receipt(authority, attempt_id)

    with authority.acquire_controller("controller-a") as lease:
        authority.transition(
            attempt_id,
            "submitted",
            lease=lease,
            reason={"code": "submitted", "text": "submit smoke attempt"},
            environment_contract=environment,
            ts="2026-08-22T12:01:00Z",
        )
        authority.transition(
            attempt_id,
            "failed_environment",
            lease=lease,
            reason={"code": "environment(cuda_probe)", "text": "retryable failure"},
            ts="2026-08-22T12:02:00Z",
        )

        with pytest.raises(IllegalTransitionError, match="max_attempts"):
            authority.retry(
                attempt_id,
                lease=lease,
                reason={"code": "retry_authorized", "text": "second attempt"},
                environment_contract=environment,
                ts="2026-08-22T12:03:00Z",
            )


def test_legacy_retry_unchanged(tmp_path: Path) -> None:
    header = golden_v2_header()
    header["results_root"] = str(tmp_path / "artifacts")
    authority = CampaignManifest.create(
        tmp_path / "campaign", header, [golden_v2_job()]
    )
    cell_id = str(authority.manifest()["cells"][0]["cell_id"])
    attempt_id = f"{cell_id}/attempt-1"
    environment = authority.manifest()["header"]["environment_contract"]
    _write_legacy_execution_receipt(authority, attempt_id)

    with authority.acquire_controller("controller-a") as lease:
        authority.transition(
            attempt_id,
            "submitted",
            lease=lease,
            reason={"code": "submitted", "text": "submit legacy attempt"},
            environment_contract=environment,
            ts="2026-08-22T12:01:00Z",
        )
        authority.transition(
            attempt_id,
            "failed_environment",
            lease=lease,
            reason={"code": "environment(cuda_probe)", "text": "retryable failure"},
            ts="2026-08-22T12:02:00Z",
        )
        retried = authority.retry(
            attempt_id,
            lease=lease,
            reason={"code": "retry_authorized", "text": "second attempt"},
            environment_contract=environment,
            ts="2026-08-22T12:03:00Z",
        )

    assert retried["attempt_id"] == f"{cell_id}/attempt-2"
    assert retried["attempt_number"] == 2
    assert retried["execution_state"] == "planned"


def test_valid_smoke_header_schema() -> None:
    validated = validate_manifest_header(_smoke_header("smoke_cdf"))

    assert validated["family"] == "smoke_cdf"
    assert validated["smoke_policy"] == _smoke_policy()


@pytest.mark.parametrize("family", sorted(_FAMILY_SPECS))
def test_valid_smoke_manifest_create_and_load(tmp_path: Path, family: str) -> None:
    authority = CampaignManifest.create(
        tmp_path / family, _smoke_header(family), _smoke_jobs(family)
    )

    loaded = CampaignManifest.load(authority.campaign_dir).manifest()
    assert loaded["header"]["family"] == family
    assert len(loaded["cells"]) == len(_FAMILY_SPECS[family][4])


@pytest.mark.parametrize("value", [0, 101, True])
def test_sample_cap_bounds_rejected(tmp_path: Path, value: object) -> None:
    jobs = _smoke_jobs("smoke_cdf")
    jobs[0]["smoke_budget"]["sample_cap"] = value

    with pytest.raises(SchemaValidationError, match="sample_cap"):
        CampaignManifest.create(
            tmp_path / "campaign", _smoke_header("smoke_cdf"), jobs
        )


@pytest.mark.parametrize("value", [0, 301, True])
def test_timeout_seconds_bounds_rejected(value: object) -> None:
    header = _smoke_header("smoke_cdf")
    header["smoke_policy"]["timeout_seconds"] = value

    with pytest.raises(SchemaValidationError, match="timeout_seconds"):
        validate_manifest_header(header)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_epochs", 4),
        ("max_epochs", True),
        ("max_batches_per_epoch", 3),
        ("max_batches_per_epoch", True),
    ],
)
def test_neural_budget_bounds_rejected(
    tmp_path: Path, field: str, value: object
) -> None:
    jobs = _smoke_jobs("smoke_cdf")
    jobs[0]["smoke_budget"][field] = value

    with pytest.raises(SchemaValidationError, match=field):
        CampaignManifest.create(
            tmp_path / "campaign", _smoke_header("smoke_cdf"), jobs
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("estimator_cap", 21),
        ("estimator_cap", True),
        ("estimator_max_depth", 0),
        ("estimator_max_depth", 9),
        ("estimator_max_depth", True),
        ("estimator_n_jobs", 2),
        ("estimator_n_jobs", True),
    ],
)
def test_estimator_budget_bounds_rejected(
    tmp_path: Path, field: str, value: object
) -> None:
    jobs = _smoke_jobs("smoke_3w")
    jobs[0]["smoke_budget"][field] = value

    with pytest.raises(SchemaValidationError, match=field):
        CampaignManifest.create(
            tmp_path / "campaign", _smoke_header("smoke_3w"), jobs
        )


@pytest.mark.parametrize("value", [2, True])
def test_max_attempts_literal_one_required(value: object) -> None:
    header = _smoke_header("smoke_cdf")
    header["smoke_policy"]["max_attempts"] = value

    with pytest.raises(SchemaValidationError, match="max_attempts"):
        validate_manifest_header(header)


def test_timeout_seconds_required() -> None:
    header = _smoke_header("smoke_cdf")
    del header["smoke_policy"]["timeout_seconds"]

    with pytest.raises(SchemaValidationError, match="timeout_seconds"):
        validate_manifest_header(header)


@pytest.mark.parametrize(
    ("field", "value"),
    [("functional_smoke_test_only", False), ("claim_grade", True)],
)
def test_smoke_policy_literals_required(field: str, value: object) -> None:
    header = _smoke_header("smoke_cdf")
    header["smoke_policy"][field] = value

    with pytest.raises(SchemaValidationError, match=field):
        validate_manifest_header(header)


def test_smoke_policy_required_on_smoke_family() -> None:
    header = _smoke_header("smoke_cdf")
    del header["smoke_policy"]

    with pytest.raises(SchemaValidationError, match="smoke_policy"):
        validate_manifest_header(header)


@pytest.mark.parametrize("field", _SMOKE_HEADER_POLICY_FIELDS)
def test_smoke_header_policy_fields_must_be_false(field: str) -> None:
    header = _smoke_header("smoke_cdf")
    header[field] = True

    with pytest.raises(SchemaValidationError, match=field):
        validate_manifest_header(header)


@pytest.mark.parametrize("field", _SMOKE_HEADER_POLICY_FIELDS)
def test_smoke_header_policy_fields_required(field: str) -> None:
    header = _smoke_header("smoke_cdf")
    del header[field]

    with pytest.raises(SchemaValidationError, match=field):
        validate_manifest_header(header)


@pytest.mark.parametrize("field", _SMOKE_HEADER_POLICY_FIELDS)
def test_smoke_header_policy_fields_forbidden_on_legacy_family(field: str) -> None:
    header = synthetic_v3_header()
    header[field] = False

    with pytest.raises(SchemaValidationError, match=field):
        validate_manifest_header(header)


def test_smoke_budget_required_on_smoke_family(tmp_path: Path) -> None:
    jobs = _smoke_jobs("smoke_cdf")
    del jobs[0]["smoke_budget"]

    with pytest.raises(SchemaValidationError, match="smoke_budget"):
        CampaignManifest.create(
            tmp_path / "campaign", _smoke_header("smoke_cdf"), jobs
        )


@pytest.mark.parametrize("location", ["header", "cell"])
def test_smoke_objects_forbidden_on_legacy_family(
    tmp_path: Path, location: str
) -> None:
    header = synthetic_v3_header(
        campaign_id="rrv1-canary_cdf-20260822T120000Z", family="canary_cdf"
    )
    jobs = [golden_v2_job()]
    if location == "header":
        header.update(
            {
                "smoke_policy": _smoke_policy(),
                "effective": False,
                "m4_authorized": False,
                "promotion_allowed": False,
            }
        )
    else:
        jobs[0]["smoke_budget"] = _smoke_budget("lstm")

    with pytest.raises(SchemaValidationError):
        CampaignManifest.create(tmp_path / "campaign", header, jobs)


@pytest.mark.parametrize("model", ["random_forest", "lstm"])
def test_wrong_branch_fields_rejected(tmp_path: Path, model: str) -> None:
    family = "smoke_3w" if model == "random_forest" else "smoke_cdf"
    jobs = _smoke_jobs(family)
    index = 0
    budget = jobs[index]["smoke_budget"]
    if model == "random_forest":
        for field in (
            "estimator_cap",
            "estimator_max_depth",
            "estimator_n_jobs",
        ):
            del budget[field]
        budget.update({"max_epochs": 1, "max_batches_per_epoch": 1})
    else:
        del budget["max_epochs"]
        del budget["max_batches_per_epoch"]
        budget.update(
            {
                "estimator_cap": 1,
                "estimator_max_depth": 1,
                "estimator_n_jobs": 1,
            }
        )

    with pytest.raises(SchemaValidationError, match="smoke_budget"):
        CampaignManifest.create(tmp_path / "campaign", _smoke_header(family), jobs)


@pytest.mark.parametrize("model", ["random_forest", "lstm"])
def test_mixed_budget_branches_rejected(tmp_path: Path, model: str) -> None:
    family = "smoke_3w" if model == "random_forest" else "smoke_cdf"
    jobs = _smoke_jobs(family)
    budget = jobs[0]["smoke_budget"]
    if model == "random_forest":
        budget.update({"max_epochs": 1, "max_batches_per_epoch": 1})
    else:
        budget.update(
            {
                "estimator_cap": 1,
                "estimator_max_depth": 1,
                "estimator_n_jobs": 1,
            }
        )

    with pytest.raises(SchemaValidationError, match="additional fields"):
        CampaignManifest.create(tmp_path / "campaign", _smoke_header(family), jobs)


def test_slice_fingerprint_must_be_sha256(tmp_path: Path) -> None:
    jobs = _smoke_jobs("smoke_cdf")
    jobs[0]["smoke_budget"]["slice_fingerprint"] = "not-a-fingerprint"

    with pytest.raises(SchemaValidationError, match="slice_fingerprint"):
        CampaignManifest.create(
            tmp_path / "campaign", _smoke_header("smoke_cdf"), jobs
        )


def test_seventh_smoke_cell_rejected(tmp_path: Path) -> None:
    jobs = [
        golden_v2_job(
            dataset_fingerprint="sha256:ganymede",
            model=f"model_{index}",
            seed=index,
            artifact_relpath=f"model_{index}.json",
            smoke_budget=_smoke_budget(f"model_{index}"),
        )
        for index in range(7)
    ]

    with pytest.raises(SchemaValidationError, match="exactly 3"):
        CampaignManifest.create(
            tmp_path / "campaign", _smoke_header("smoke_fc"), jobs
        )


def test_load_path_rejects_hand_written_smoke_policy_on_legacy_family(
    tmp_path: Path,
) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign", synthetic_v3_header(), [golden_v2_job()]
    )
    payload = json.loads(authority.manifest_path.read_text(encoding="utf-8"))
    payload["header"].update(
        {
            "smoke_policy": _smoke_policy(),
            "effective": False,
            "m4_authorized": False,
            "promotion_allowed": False,
        }
    )
    _write_manifest(authority, payload)

    with pytest.raises(ManifestIntegrityError, match="manifest schema invalid"):
        CampaignManifest.load(authority.campaign_dir)


def test_load_path_rejects_hand_written_invalid_smoke_budget(tmp_path: Path) -> None:
    authority = CampaignManifest.create(
        tmp_path / "campaign",
        _smoke_header("smoke_cdf"),
        _smoke_jobs("smoke_cdf"),
    )
    payload = json.loads(authority.manifest_path.read_text(encoding="utf-8"))
    payload["cells"][0]["smoke_budget"]["sample_cap"] = True
    _write_manifest(authority, payload)

    with pytest.raises(ManifestIntegrityError, match="manifest schema invalid"):
        CampaignManifest.load(authority.campaign_dir)
