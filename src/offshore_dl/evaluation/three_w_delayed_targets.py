from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Never, Protocol

from offshore_dl.evaluation.scalar_metric import JsonValue
from offshore_dl.evaluation.three_w_identity import (
    canonical_json_bytes,
    partition_alignment,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    REQUIRED_MEMBER_NAMES,
    DelayedTargets,
    fail_contract,
)


class _StrictJsonLoader(Protocol):
    def __call__(
        self,
        document: str,
        /,
        *,
        parse_constant: Callable[[str], Never],
    ) -> JsonValue: ...


_strict_json_loader: _StrictJsonLoader = json.loads


def _reject_constant(constant: str) -> Never:
    fail_contract("target_json", "constant", constant)


def _decode_one(
    document: str,
    expected_sha256: str,
    class_labels: tuple[int, ...],
    expected_count: int,
) -> tuple[int, ...]:
    if hashlib.sha256(document.encode()).hexdigest() != expected_sha256:
        fail_contract("target_digest", "targets_sha256", "payload changed")
    try:
        value = _strict_json_loader(document, parse_constant=_reject_constant)
    except json.JSONDecodeError as error:
        fail_contract("target_json", "targets_canonical_json", str(error))
    if not isinstance(value, list):
        fail_contract("target_json", "targets_canonical_json", "expected array")
    targets: list[int] = []
    for index, target in enumerate(value):
        if isinstance(target, bool) or not isinstance(target, int):
            fail_contract("target_type", f"targets[{index}]", "expected integer")
        if target not in class_labels:
            fail_contract("target_class", f"targets[{index}]", str(target))
        targets.append(target)
    result = tuple(targets)
    if len(result) != expected_count:
        fail_contract("target_count", "targets", "heldout count differs")
    if canonical_json_bytes(list(result)).decode() != document:
        fail_contract("target_json", "targets_canonical_json", "noncanonical")
    return result


def decode_delayed_targets(delayed: DelayedTargets) -> tuple[int, ...]:
    if tuple(member.member_name for member in delayed.members) != REQUIRED_MEMBER_NAMES:
        fail_contract("member", "delayed_targets", "exact ordered members required")
    expected_targets: tuple[int, ...] | None = None
    expected_alignment: str | None = None
    for member in delayed.members:
        targets = _decode_one(
            member.targets_canonical_json,
            member.targets_sha256,
            delayed.class_labels,
            len(delayed.heldout_ids),
        )
        alignment = partition_alignment(
            "test",
            delayed.dataset_fingerprint,
            delayed.split_fingerprint,
            delayed.class_labels,
            delayed.heldout_ids,
            targets,
        )
        if alignment != member.test_alignment_fingerprint:
            fail_contract("alignment", member.member_name, "test targets differ")
        if expected_targets is None:
            expected_targets = targets
            expected_alignment = alignment
        elif targets != expected_targets or alignment != expected_alignment:
            fail_contract("alignment", member.member_name, "member target drift")
    if expected_targets is None:
        fail_contract("target_count", "targets", "no members")
    return expected_targets
