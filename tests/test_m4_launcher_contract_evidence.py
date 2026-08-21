"""Prove every recorded launcher argument is actually declared by its launcher.

The previous evidence recorded ``--seed``, ``--well-mode`` and ``--well``, none of
which any canary launcher declares. That defect survived because the earlier check
tested a fixed candidate list instead of validating the recorded arguments against
the launcher's own argparse declarations. These tests close that gap by parsing
each launcher with AST.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

EVIDENCE = Path("reports/rrv1/m4-schema-v3-dry-run-candidate.json")
FORBIDDEN = ("--seed", "--well-mode", "--well")
CELL_REFS = ("3W-1", "3W-2", "CDF-1", "FC-1", "FC-2", "FC-3")
FORECASTING = ("FC-1", "FC-2", "FC-3")


def declared_options(launcher: str) -> set[str]:
    tree = ast.parse(Path(launcher).read_text(encoding="utf-8"), filename=launcher)
    options: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("--")
                ):
                    options.add(arg.value)
    return options


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def cell_contract(evidence: dict, ref: str) -> dict:
    return evidence["launcher_contract"]["cells"][ref]


def option_tokens(arguments: list[str]) -> list[str]:
    return [token for token in arguments if token.startswith("--")]


@pytest.mark.parametrize("ref", CELL_REFS)
def test_every_recorded_option_is_declared(evidence: dict, ref: str) -> None:
    contract = cell_contract(evidence, ref)
    declared = declared_options(contract["launcher"])
    undeclared = [t for t in option_tokens(contract["launcher_arguments"]) if t not in declared]
    assert not undeclared, f"{ref} -> {undeclared}"


@pytest.mark.parametrize("ref", CELL_REFS)
def test_no_forbidden_option_present(evidence: dict, ref: str) -> None:
    tokens = option_tokens(cell_contract(evidence, ref)["launcher_arguments"])
    assert not [t for t in tokens if t in FORBIDDEN], f"{ref} -> {tokens}"


@pytest.mark.parametrize("ref", FORECASTING)
def test_forecasting_cells_use_plural_modes(evidence: dict, ref: str) -> None:
    assert "--modes" in cell_contract(evidence, ref)["launcher_arguments"]


def test_fc2_selects_the_ratified_well(evidence: dict) -> None:
    arguments = cell_contract(evidence, "FC-2")["launcher_arguments"]
    assert "--wells" in arguments
    assert arguments[arguments.index("--wells") + 1] == "49/22-Z01Z"


@pytest.mark.parametrize("ref", ["FC-1", "FC-3"])
def test_multi_well_cells_do_not_pass_wells(evidence: dict, ref: str) -> None:
    assert "--wells" not in cell_contract(evidence, ref)["launcher_arguments"]


@pytest.mark.parametrize(
    "launcher,required",
    [
        (
            "scripts/run_production_ganymede.py",
            ["--horizons", "--modes", "--wells", "--preprocessing-profile",
             "--evaluation-track", "--results-dir"],
        ),
        (
            "scripts/run_production_volve.py",
            ["--horizons", "--modes", "--wells", "--preprocessing-profile",
             "--evaluation-track", "--results-dir"],
        ),
        (
            "scripts/run_production_3w_features.py",
            ["--models", "--max-epochs", "--batch-size", "--device", "--no-mlflow",
             "--results-dir"],
        ),
        (
            "scripts/run_production_cdf.py",
            ["--models", "--max-epochs", "--device", "--no-mlflow", "--results-dir"],
        ),
    ],
)
def test_launchers_expose_required_options(launcher: str, required: list[str]) -> None:
    declared = declared_options(launcher)
    assert not [option for option in required if option not in declared]


def test_no_canary_launcher_declares_seed(evidence: dict) -> None:
    for ref in CELL_REFS:
        launcher = cell_contract(evidence, ref)["launcher"]
        assert "--seed" not in declared_options(launcher), launcher


def _contains_call(source: str, needle: str) -> bool:
    return needle in Path(source).read_text(encoding="utf-8")


def test_forecasting_seed_binds_through_build_experiment(evidence: dict) -> None:
    assert _contains_call("src/offshore_dl/run_experiment.py", "set_global_seed(cfg.seed)")
    for ref in FORECASTING:
        assert cell_contract(evidence, ref)["seed_source"] == "config_seed_via_build_experiment"
        assert cell_contract(evidence, ref)["seed"] == 42


@pytest.mark.parametrize(
    "ref,source",
    [
        ("3W-1", "scripts/run_production_3w_features.py"),
        ("3W-2", "scripts/run_production_3w_features.py"),
        ("CDF-1", "scripts/run_production_cdf.py"),
    ],
)
def test_internal_seed_binding(evidence: dict, ref: str, source: str) -> None:
    assert _contains_call(source, "set_global_seed(42)")
    assert cell_contract(evidence, ref)["seed_source"] == "internal_set_global_seed"
    assert cell_contract(evidence, ref)["seed"] == 42


def test_three_w_effective_batch_and_scheduler() -> None:
    source = Path("scripts/run_production_3w_features.py").read_text(encoding="utf-8")
    assert "batch_size: int = 256" in source
    assert '"training.scheduler", "cosine"' in source


def test_cdf_effective_batch_and_scheduler() -> None:
    source = Path("scripts/run_production_cdf.py").read_text(encoding="utf-8")
    assert "cfg.training.batch_size = 32" in source
    assert 'cfg.training.scheduler = "cosine"' in source


def test_hash_governed_overrides_record_batch_and_scheduler(evidence: dict) -> None:
    for ref, batch, scheduler in (
        ("3W-2", 256, "cosine"),
        ("CDF-1", 32, "cosine"),
    ):
        overrides = evidence["cells"][ref]["config_payload"]["canary_overrides"]
        assert overrides["batch_size"] == batch
        assert overrides["scheduler"] == scheduler


def test_seed_source_is_not_hash_governed(evidence: dict) -> None:
    """seed stays inside the identity payloads; seed_source must not leak into them."""
    for ref in CELL_REFS:
        param = evidence["cells"][ref]["param_payload"]
        config = evidence["cells"][ref]["config_payload"]
        assert param["seed"] == 42
        assert "seed_source" not in json.dumps(param)
        assert "seed_source" not in json.dumps(config)


def test_results_dir_excluded_from_identity_payloads(evidence: dict) -> None:
    for ref in CELL_REFS:
        for payload in (
            evidence["cells"][ref]["param_payload"],
            evidence["cells"][ref]["config_payload"],
        ):
            assert "--results-dir" not in json.dumps(payload), ref
        assert (
            cell_contract(evidence, ref)["results_dir_routing_template"]
            == "--results-dir <ATTEMPT_ARTIFACT_ROOT>"
        )


def test_planted_invalid_option_is_detected(evidence: dict) -> None:
    """Non-vacuity: a copied payload carrying one invalid flag must be rejected."""
    contract = dict(cell_contract(evidence, "FC-1"))
    contract["launcher_arguments"] = [*contract["launcher_arguments"], "--seed", "42"]
    declared = declared_options(contract["launcher"])
    undeclared = [t for t in option_tokens(contract["launcher_arguments"]) if t not in declared]
    assert undeclared == ["--seed"]


def test_superseded_hashes_are_recorded(evidence: dict) -> None:
    superseded = evidence["superseded_manifest_content_hashes"]
    assert len(superseded) == 3
    current = {campaign["content_hash"] for campaign in evidence["campaigns"]}
    assert not current.intersection(superseded)
