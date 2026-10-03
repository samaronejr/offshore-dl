"""Immutable identity contract for one Stage-1 Optuna study."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import optuna
import torch

from offshore_dl.campaigns.pin_conventions import canonical_digest
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.training.stage1_contract_primitives import (
    Stage1ClaimError as Stage1ClaimError,
)
from offshore_dl.training.stage1_contract_primitives import (
    stage1_contract_payload_sha256 as stage1_contract_payload_sha256,
)

if TYPE_CHECKING:
    from offshore_dl.training.stage1_segment_contract import FreshStage1SegmentContract

STAGE1_GLOBAL_TARGET: Final = 30
STAGE1_TRIAL_FOLDS: Final = 5
STAGE1_SEED: Final = 42
STAGE1_FINAL_EVALUATION: Final = True
STAGE1_OPTUNA_VERSION: Final = "4.9.0"
STAGE1_CONTRACT_ATTR: Final = "offshore_dl.stage1_claim.contract"
STAGE1_CONTRACT_SHA256_ATTR: Final = "offshore_dl.stage1_claim.contract_sha256"
STAGE1_TRIAL_CONTRACT_ATTR: Final = "offshore_dl.stage1_claim.trial_contract_sha256"
_SCHEMA: Final = "offshore_dl.stage1_claim"
_SCHEMA_VERSION: Final = 1


@dataclass(frozen=True, slots=True)
class Stage1ProtocolRequest:
    requested_global_target: int
    trial_folds: int | None
    final_evaluation: bool
    resume: bool
    force: bool


def require_stage1_protocol(request: Stage1ProtocolRequest) -> None:
    """Reject protocol or route drift before data or trial allocation."""
    if request.requested_global_target != STAGE1_GLOBAL_TARGET:
        raise Stage1ClaimError(
            "global_target",
            (
                f"expected {STAGE1_GLOBAL_TARGET}, "
                f"got {request.requested_global_target}"
            ),
        )
    folds = STAGE1_TRIAL_FOLDS if request.trial_folds is None else request.trial_folds
    if folds != STAGE1_TRIAL_FOLDS:
        raise Stage1ClaimError("trial_folds", f"expected 5, got {folds}")
    if not request.final_evaluation:
        raise Stage1ClaimError("final_evaluation", "final evaluation is required")
    if request.force and request.resume:
        raise Stage1ClaimError("force_resume", "force and resume are incompatible")
    if request.force:
        raise Stage1ClaimError("force_forbidden", "claim storage is immutable")
    if request.resume:
        raise Stage1ClaimError(
            "resume_route_unavailable",
            "exact trial-boundary resume requires an owner-authorized route",
        )


@dataclass(frozen=True, slots=True)
class Stage1StudyContract:
    study_name: str
    config_sha256: str
    identity_sha256: str
    rng_sha256: str
    environment_sha256: str

    @classmethod
    def create(
        cls,
        study_name: str,
        config_sha256: str,
    ) -> Stage1StudyContract:
        if not study_name:
            raise Stage1ClaimError("identity", "study name must be nonempty")
        _ = canonical_digest(config_sha256, field="config_sha256")
        if optuna.__version__ != STAGE1_OPTUNA_VERSION:
            raise Stage1ClaimError(
                "environment_drift",
                f"expected Optuna {STAGE1_OPTUNA_VERSION}, got {optuna.__version__}",
            )
        environment: JsonObject = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "optuna": optuna.__version__,
            "torch": str(torch.__version__),
        }
        identity: JsonObject = {
            "config_sha256": config_sha256,
            "study_name": study_name,
        }
        rng: JsonObject = {
            "numpy_generator": "legacy-MT19937",
            "optuna_sampler": "TPESampler",
            "optuna_version": optuna.__version__,
            "python_generator": "MT19937",
            "seed": STAGE1_SEED,
            "torch_generator": "default",
        }
        return cls(
            study_name=study_name,
            config_sha256=config_sha256,
            identity_sha256=stage1_contract_payload_sha256(identity),
            rng_sha256=stage1_contract_payload_sha256(rng),
            environment_sha256=stage1_contract_payload_sha256(environment),
        )

    def payload(self) -> JsonObject:
        return {
            "schema": _SCHEMA,
            "schema_version": _SCHEMA_VERSION,
            "study_name": self.study_name,
            "config_sha256": self.config_sha256,
            "identity_sha256": self.identity_sha256,
            "rng_sha256": self.rng_sha256,
            "environment_sha256": self.environment_sha256,
            "global_target": STAGE1_GLOBAL_TARGET,
            "trial_folds": STAGE1_TRIAL_FOLDS,
            "seed": STAGE1_SEED,
            "final_evaluation": STAGE1_FINAL_EVALUATION,
        }

    @property
    def sha256(self) -> str:
        return stage1_contract_payload_sha256(self.payload())


def parse_stage1_segment_contract(
    payload: JsonObject,
    *,
    authority: JsonObject | None,
) -> FreshStage1SegmentContract:
    """Parse a fresh diagnostic contract against independent caller authority."""
    from offshore_dl.training.stage1_segment_contract import (
        parse_stage1_segment_contract as parse_fresh_contract,
    )

    return parse_fresh_contract(payload, authority=authority)
