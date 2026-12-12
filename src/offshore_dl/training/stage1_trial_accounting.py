"""Fail-closed trial allocation for explicit Stage-1 HPO claims."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from optuna import Study, Trial
from optuna.trial import TrialState

if TYPE_CHECKING:
    from offshore_dl.training.stage1_segments import (
        SegmentObjective,
        SegmentRequest,
        SegmentResult,
    )

from offshore_dl.campaigns.pin_conventions import digest_of_text
from offshore_dl.evaluation.scalar_metric import is_json_object, parse_json_value
from offshore_dl.training.optuna_invocation import (
    HpoTrialStateFields,
    attribute_objective_to_invocation,
    start_optuna_invocation,
    trial_state_accounting,
)
from offshore_dl.training.stage1_claim_contract import (
    STAGE1_CONTRACT_ATTR,
    STAGE1_CONTRACT_SHA256_ATTR,
    STAGE1_GLOBAL_TARGET,
    STAGE1_TRIAL_CONTRACT_ATTR,
    Stage1ClaimError,
    Stage1StudyContract,
    stage1_contract_payload_sha256,
)

_SQLITE_PREFIX: Final = "sqlite:///"


@dataclass(frozen=True, slots=True)
class Stage1ClaimRun:
    storage_path: Path
    requested_global_target: int
    resume: bool
    contract: Stage1StudyContract

    @classmethod
    def parse(
        cls,
        request: Stage1OptimizationRequest,
        contract: Stage1StudyContract,
    ) -> Stage1ClaimRun:
        if request.storage is None or not request.storage.startswith(_SQLITE_PREFIX):
            raise Stage1ClaimError(
                "sqlite_required",
                "Stage-1 claim mode requires persistent SQLite storage",
            )
        path = Path(request.storage.removeprefix(_SQLITE_PREFIX)).absolute()
        return cls(
            path,
            request.requested_global_target,
            request.resume,
            contract,
        )


@dataclass(frozen=True, slots=True)
class Stage1OptimizationRequest:
    storage: str | None
    config_yaml: str
    requested_global_target: int
    resume: bool


def stage1_claim_run(
    study: Study,
    request: Stage1OptimizationRequest,
) -> Stage1ClaimRun:
    contract = Stage1StudyContract.create(
        study.study_name,
        digest_of_text(request.config_yaml),
    )
    return Stage1ClaimRun.parse(request, contract)


@dataclass(frozen=True, slots=True)
class Stage1TrialPlan:
    terminal_global_count: int
    remaining: int
    initialized: bool


def inspect_stage1_study(
    study: Study,
    expected: Stage1StudyContract,
    *,
    authenticated_running_trial_id: int | None = None,
) -> Stage1TrialPlan:
    """Inspect persisted state without allocating or repairing a trial."""
    trials = study.get_trials(deepcopy=False)
    terminal_count = 0
    authenticated_count = 0
    for trial in trials:
        # FrozenTrial._trial_id is the storage identifier, not its study-local
        # number. Optuna exposes no public accessor for this id; it is the same
        # identifier the public Trial.__init__(study, trial_id) accepts.
        if trial.state.is_finished():
            terminal_count += 1
        elif trial.state == TrialState.RUNNING and trial._trial_id == authenticated_running_trial_id:
            authenticated_count += 1
        else:
            raise Stage1ClaimError(
                "transient_trial",
                f"trial {trial.number} is {trial.state.name}",
            )
    if terminal_count > STAGE1_GLOBAL_TARGET:
        raise Stage1ClaimError(
            "over_budget",
            f"terminal_global_count={terminal_count}",
        )

    if terminal_count + authenticated_count > STAGE1_GLOBAL_TARGET:
        raise Stage1ClaimError('global_target', 'Authenticated trial exceeds global target')
    if authenticated_running_trial_id is not None and authenticated_count != 1:
        raise Stage1ClaimError('transient_trial', 'Authenticated RUNNING trial is absent')

    raw_contract = study.user_attrs.get(STAGE1_CONTRACT_ATTR)
    raw_digest = study.user_attrs.get(STAGE1_CONTRACT_SHA256_ATTR)
    initialized = raw_contract is not None or raw_digest is not None
    if not initialized:
        if trials:
            raise Stage1ClaimError("torn_state", "study contract is absent")
        return Stage1TrialPlan(0, STAGE1_GLOBAL_TARGET, False)
    if raw_contract is None or raw_digest is None:
        raise Stage1ClaimError("torn_state", "study contract is incomplete")
    try:
        parsed = parse_json_value(json.dumps(raw_contract, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise Stage1ClaimError("torn_state", "study contract is not JSON") from error
    if not is_json_object(parsed):
        raise Stage1ClaimError("torn_state", "study contract must be an object")
    if raw_digest != stage1_contract_payload_sha256(parsed):
        raise Stage1ClaimError("hash_drift", "study contract digest differs")
    if parsed.get("identity_sha256") != expected.identity_sha256:
        raise Stage1ClaimError("identity_drift", "study identity differs")
    if parsed.get("rng_sha256") != expected.rng_sha256:
        raise Stage1ClaimError("rng_drift", "study RNG identity differs")
    if parsed.get("environment_sha256") != expected.environment_sha256:
        raise Stage1ClaimError("environment_drift", "study environment differs")
    if parsed != expected.payload():
        raise Stage1ClaimError("protocol_drift", "Stage-1 protocol differs")

    numbers = [trial.number for trial in trials]
    if numbers != list(range(terminal_count + authenticated_count)) or any(
        trial.user_attrs.get(STAGE1_TRIAL_CONTRACT_ATTR) != expected.sha256
        for trial in trials
    ):
        raise Stage1ClaimError("foreign_trial", "trial ownership differs")
    return Stage1TrialPlan(
        terminal_global_count=terminal_count,
        remaining=STAGE1_GLOBAL_TARGET - terminal_count,
        initialized=True,
    )


@contextmanager
def stage1_writer_lease(run: Stage1ClaimRun) -> Generator[None, None, None]:
    lock_path = run.storage_path.with_name(f"{run.storage_path.name}.stage1.lock")
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise Stage1ClaimError(
                "writer_exists",
                "another writer holds the Stage-1 study lease",
            ) from error
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def run_segmented_stage1_optimization(
    study: Study | None,
    objective: SegmentObjective,
    run: Stage1ClaimRun,
    request: SegmentRequest,
    *,
    direction: str = 'minimize',
) -> SegmentResult:
    """Own one stable lease before opening/restoring any segmented database.

    Unlike the plain route, callers pass no pre-opened study: the driver must
    replace the working DB before constructing an RDBStorage connection pool.
    The result carries that newly opened study along with serialized accounting.
    """
    from offshore_dl.training.stage1_segments import run_segmented_stage1

    if study is not None:
        raise Stage1ClaimError('segment_study', 'Segmented storage must not be pre-opened')
    if run.requested_global_target != STAGE1_GLOBAL_TARGET:
        raise Stage1ClaimError('global_target', f'expected {STAGE1_GLOBAL_TARGET}')
    with stage1_writer_lease(run):
        return run_segmented_stage1(
            run.contract.study_name, run.storage_path, objective.base_cfg,
            objective, run.contract, request, direction=direction,
        )


def run_stage1_optimization(
    study: Study,
    objective: Callable[..., float],
    run: Stage1ClaimRun,
) -> HpoTrialStateFields:
    """Allocate exactly the fresh global budget with no convergence callback."""
    if run.requested_global_target != STAGE1_GLOBAL_TARGET:
        raise Stage1ClaimError(
            "global_target",
            f"expected {STAGE1_GLOBAL_TARGET}, got {run.requested_global_target}",
        )
    with stage1_writer_lease(run):
        plan = inspect_stage1_study(study, run.contract)
        if run.resume:
            raise Stage1ClaimError(
                "resume_route_unavailable",
                (
                    "exact trial-boundary resume requires an owner-authorized "
                    f"route; remaining={plan.remaining}"
                ),
            )
        if plan.initialized:
            raise Stage1ClaimError(
                "stale_study",
                f"fresh Stage-1 claim found {plan.terminal_global_count} trials",
            )
        study.set_user_attr(STAGE1_CONTRACT_ATTR, run.contract.payload())
        study.set_user_attr(STAGE1_CONTRACT_SHA256_ATTR, run.contract.sha256)
        invocation = start_optuna_invocation(study)
        attributed = attribute_objective_to_invocation(objective, invocation)

        def governed_objective(trial: Trial) -> float:
            trial.set_user_attr(STAGE1_TRIAL_CONTRACT_ATTR, run.contract.sha256)
            return attributed(trial)

        study.optimize(governed_objective, n_trials=plan.remaining)
        accounting = trial_state_accounting(study, invocation)
        _ = inspect_stage1_study(study, run.contract)

    states = accounting.global_states
    if (
        states.total != STAGE1_GLOBAL_TARGET
        or states.running != 0
        or states.waiting != 0
        or accounting.trial_numbers_foreign_started_during_run
    ):
        raise Stage1ClaimError(
            "final_accounting",
            (
                f"total={states.total}, running={states.running}, "
                f"waiting={states.waiting}, "
                "foreign="
                f"{len(accounting.trial_numbers_foreign_started_during_run)}"
            ),
        )
    return accounting.serialized_fields()
