"""Shared Stage-1 contract error and canonical payload hashing."""

from __future__ import annotations

import hashlib
import json
from typing import final

from offshore_dl.evaluation.scalar_metric import JsonObject


@final
class Stage1ClaimError(Exception):
    __slots__ = ("code", "detail")

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


def stage1_contract_payload_sha256(payload: JsonObject) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"
