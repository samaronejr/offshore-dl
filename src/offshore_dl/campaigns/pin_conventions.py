"""Canonical identity conventions for governed rrv1 pins.

Three conventions live here so that a governed identity has exactly one
definition. Where a convention already exists elsewhere it is re-bound rather
than reimplemented: a second implementation of a governed hash is how two
venues silently disagree about the same artifact.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any, Final

from offshore_dl.campaigns.sif_runtime_probe import (
    PIP_FREEZE_IDENTITY_ALGORITHM,
    SIF_INTERPRETER,
    canonical_pip_freeze_sha256,
)

__all__ = [
    "CANONICAL_DIGEST_PATTERN",
    "PIP_FREEZE_IDENTITY_ALGORITHM",
    "PIP_FREEZE_IDENTITY_COMMAND",
    "SIF_INTERPRETER",
    "STAGE1_PARAM_IDENTITY_FORBIDDEN_FIELDS",
    "STAGE1_PARAM_IDENTITY_OWNED_FIELDS",
    "STAGE1_PARAM_IDENTITY_SCHEMA",
    "STAGE1_PARAM_IDENTITY_SCHEMA_VERSION",
    "PinConventionError",
    "canonical_digest",
    "canonical_pip_freeze_sha256",
    "digest_of_bytes",
    "digest_of_text",
    "normalize_historical_digest",
    "stage1_hpo_param_identity",
]

CANONICAL_DIGEST_PATTERN: Final = re.compile(r"^sha256:[0-9a-f]{64}$")
_BARE_DIGEST_PATTERN: Final = re.compile(r"^[0-9a-f]{64}$")

PIP_FREEZE_IDENTITY_COMMAND: Final = (
    SIF_INTERPRETER,
    "-s",
    "-m",
    "pip",
    "freeze",
    "--all",
)

STAGE1_PARAM_IDENTITY_SCHEMA: Final = "offshore_dl.rrv1.stage1_hpo_param_identity"
STAGE1_PARAM_IDENTITY_SCHEMA_VERSION: Final = 1

STAGE1_PARAM_IDENTITY_OWNED_FIELDS: Final = frozenset(
    {
        "dataset",
        "task",
        "model",
        "seed",
        "n_trials",
        "trial_folds",
        "final_eval",
        "objective_metric",
        "objective_direction",
        "sampler",
        "pruner",
        "search_space",
        "fixed_model_params",
        "fixed_training_params",
        "split_protocol_sha256",
        "feature_schema_hash",
        "preprocessing_profile",
        "imputation_policy",
    }
)

STAGE1_PARAM_IDENTITY_FORBIDDEN_FIELDS: Final = frozenset(
    {
        "artifact_relpath",
        "artifact_path",
        "campaign_id",
        "created_utc",
        "dataset_fingerprint",
        "environment_contract",
        "environment_contract_sha256",
        "execution_contract",
        "execution_contract_sha256",
        "finished_utc",
        "hostname",
        "job_id",
        "repository_tree_hash",
        "result_path",
        "results_root",
        "slurm_array_task_id",
        "slurm_job_id",
        "source_commit",
        "source_tree",
        "started_utc",
        "timestamp",
    }
)


class PinConventionError(Exception):
    """Fail-closed violation of a canonical pin convention."""


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def digest_of_bytes(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def digest_of_text(text: str) -> str:
    return digest_of_bytes(text.encode("utf-8"))


def canonical_digest(value: object, *, field: str) -> str:
    """Require an already-canonical ``sha256:<64 lowercase hex>`` digest.

    Bare digests are refused here on purpose. Every NEW governed identity must
    be written in canonical form; accepting bare input at a general-purpose
    entry point is how the two forms leak into new artifacts.
    """
    if isinstance(value, str) and CANONICAL_DIGEST_PATTERN.fullmatch(value):
        return value
    raise PinConventionError(
        f"{field} must be a canonical sha256:<64 lowercase hex> digest"
    )


def normalize_historical_digest(value: object, *, field: str) -> str:
    """Accept a bare 64-hex digest at an explicitly historical boundary.

    Only call this where a historical artifact is being READ. It normalizes the
    value immediately so nothing downstream sees the bare form. It never writes
    to the historical artifact: the recorded bytes stay exactly as produced.
    """
    if isinstance(value, str):
        if CANONICAL_DIGEST_PATTERN.fullmatch(value):
            return value
        if _BARE_DIGEST_PATTERN.fullmatch(value):
            return f"sha256:{value}"
    raise PinConventionError(
        f"{field} must be a lowercase sha256 digest, canonical or bare historical"
    )


def _reject_forbidden(payload: Mapping[str, Any]) -> None:
    present = sorted(STAGE1_PARAM_IDENTITY_FORBIDDEN_FIELDS & set(payload))
    if present:
        raise PinConventionError(
            "stage1 param identity must not own campaign-authority fields: "
            + ", ".join(present)
        )


def stage1_hpo_param_identity(payload: Mapping[str, Any]) -> str:
    """Return the canonical Stage-1 HPO parameter identity for one model cell.

    The identity owns the scientific protocol and nothing else. Execution
    identity, dataset identity and result location stay bound by the campaign
    authority, so re-running the same protocol on a different node or at a
    different commit does not change this value.
    """
    _reject_forbidden(payload)
    keys = set(payload)
    missing = sorted(STAGE1_PARAM_IDENTITY_OWNED_FIELDS - keys)
    if missing:
        raise PinConventionError(
            "stage1 param identity is missing owned fields: " + ", ".join(missing)
        )
    extra = sorted(keys - STAGE1_PARAM_IDENTITY_OWNED_FIELDS)
    if extra:
        raise PinConventionError(
            "stage1 param identity has undeclared fields: " + ", ".join(extra)
        )
    canonical_digest(payload["feature_schema_hash"], field="feature_schema_hash")
    canonical_digest(payload["split_protocol_sha256"], field="split_protocol_sha256")
    body = {
        "schema": STAGE1_PARAM_IDENTITY_SCHEMA,
        "schema_version": STAGE1_PARAM_IDENTITY_SCHEMA_VERSION,
        **dict(payload),
    }
    return digest_of_text(_canonical_json(body))
