from __future__ import annotations

import os
from typing import Final, NoReturn, Protocol, TypeVar

import pytest

POLICY_ENV: Final = "OFFSHORE_DL_TEST_EXECUTION_POLICY"
POLICY: Final = "synthetic-cpu"
REAL_MODEL_FIXTURES: Final = frozenset({"real_model", "fidelity_model", "direct_upstream"})
_FixtureT = TypeVar("_FixtureT")
RESTRICTED: Final = (
    os.environ.get("GITHUB_ACTIONS") == "true"
    or os.environ.get(POLICY_ENV) == POLICY
)


class FixtureContext(Protocol):
    @property
    def node(self) -> pytest.Item | pytest.Collector: ...


class ExecutionPolicyRefusal(RuntimeError):
    node_id: str
    reason: str

    def __init__(self, node_id: str, reason: str) -> None:
        self.node_id = node_id
        self.reason = reason
        super().__init__(
            f"execution_policy_refusal: {node_id}: {reason}; "
            + "automatic synthetic-cpu verification does not authorize real weights, "
            + "including cached weights"
        )


if RESTRICTED:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _refuse(node_id: str, reason: str) -> NoReturn:
    raise ExecutionPolicyRefusal(node_id, reason)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    if not RESTRICTED:
        return
    if item.get_closest_marker("real_weights") is not None:
        item.user_properties.append(("execution_policy_refusal", "real_weights"))
        _refuse(item.nodeid, "real_weights marker")
    if isinstance(item, pytest.Function):
        fixtures = REAL_MODEL_FIXTURES.intersection(item.fixturenames)
        if fixtures:
            reason = "real-model fixture dependency: " + ", ".join(sorted(fixtures))
            item.user_properties.append(("execution_policy_refusal", reason))
            _refuse(item.nodeid, reason)


@pytest.hookimpl(tryfirst=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef[_FixtureT], request: FixtureContext
) -> None:
    if RESTRICTED and fixturedef.argname in REAL_MODEL_FIXTURES:
        reason = f"real-model fixture request: {fixturedef.argname}"
        if isinstance(request.node, pytest.Item):
            request.node.user_properties.append(("execution_policy_refusal", reason))
        _refuse(request.node.nodeid, reason)
