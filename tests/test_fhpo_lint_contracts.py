from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.forecasting_hpo_sd2_launch import amend_campaign
from tests.test_fhpo_tools import tools


class FormatSentinel:
    def __str__(self) -> str:
        return "sentinel text"

    def __repr__(self) -> str:
        return "sentinel repr"

    def __format__(self, _spec: str) -> str:
        raise AssertionError("diagnostics must use the existing str/repr protocol")


class ReturnedString(str):
    def __format__(self, _spec: str) -> str:
        raise RuntimeError("returned-string-format-called")


class ReturnedStringSentinel:
    def __str__(self) -> str:
        return ReturnedString("sentinel text")

    def __repr__(self) -> str:
        return ReturnedString("sentinel repr")


@pytest.mark.parametrize(
    "validator,invalid,message",
    [
        ("_req_str", 1, "FIELD_TYPE sentinel text.key expected string"),
        ("_req_int", True, "FIELD_TYPE sentinel text.key expected integer"),
        ("_req_number", "1", "FIELD_TYPE sentinel text.key expected number"),
        ("_req_obj", [], "FIELD_TYPE sentinel text.key expected object"),
        ("_req_list", {}, "FIELD_TYPE sentinel text.key expected array"),
    ],
)
def test_field_refusals_preserve_exception_and_string_protocol(
    validator: str, invalid: object, message: str
) -> None:
    with pytest.raises(tools.ToolError) as caught:
        getattr(tools, validator)({"key": invalid}, "key", FormatSentinel())
    assert caught.value.code == 2
    assert caught.value.message == message
    assert str(caught.value) == message


def test_amendment_refusal_preserves_repr_and_class() -> None:
    with pytest.raises(amend_campaign.AmendmentError) as caught:
        amend_campaign.walltime_seconds(FormatSentinel())
    assert str(caught.value) == "WALLTIME_INVALID=sentinel repr"


def test_cpython_311_field_refusal_keeps_returned_string_subclass_behavior() -> None:
    with pytest.raises(RuntimeError, match="returned-string-format-called"):
        tools._req_str({"key": 1}, "key", ReturnedStringSentinel())


def test_cpython_311_amendment_refusal_keeps_returned_string_subclass_behavior() -> None:
    with pytest.raises(RuntimeError, match="returned-string-format-called"):
        amend_campaign.walltime_seconds(ReturnedStringSentinel())


@pytest.mark.parametrize("label,message", [(("missing",), "UNKNOWN_STAGE missing"), ((), "not enough arguments for format string"), (("a", "b"), "not all arguments converted during string formatting")])
def test_public_stage_lookup_keeps_tuple_sensitive_refusals(
    tmp_path: Path, label: tuple[str, ...], message: str
) -> None:
    bundle = tools.Bundle(tmp_path, SimpleNamespace(stages=()), ())
    exception = tools.ToolError if len(label) == 1 else TypeError
    with pytest.raises(exception) as caught:
        bundle.stage(label)
    assert str(caught.value) == message


def test_public_receipt_paths_keep_existing_float_coercion(tmp_path: Path) -> None:
    bundle = tools.Bundle(tmp_path, SimpleNamespace(stages=()), ())
    assert bundle.receipt(2.9, 3.7, 4.9) == tmp_path / "receipts/cell-02.chunk-03.attempt-4.json"
    assert bundle.preflight_receipt(2.9, 3.7, 4.9) == tmp_path / "receipts/preflight/cell-02.chunk-03.attempt-4.json"
    assert bundle.validated(2.9) == tmp_path / "receipts/cell-02.validated.json"
    assert bundle.preflight_validated(2.9) == tmp_path / "receipts/preflight/cell-02.validated.json"
