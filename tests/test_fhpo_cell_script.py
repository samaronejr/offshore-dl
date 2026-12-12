"""Chunk-loop and contract tests for slurm_hpo_cell.sh.

The chunk-loop arithmetic, study state guard, and argv-contract builder are
extracted verbatim from the script's PY_PLAN heredoc and driven as pure
functions; the planner entry point and the script's out-of-range refusal are
exercised end-to-end against fixture roots.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/forecasting_hpo_sd2_launch"
SCRIPT = LAUNCH / "slurm_hpo_cell.sh"
CAMPAIGN = LAUNCH / "campaign.json"
MANIFEST = LAUNCH / "manifest.json"
MARGIN_S = 1020
REVIEWED_PLANNER_SHA256 = "1fc4123c44d3b4c204c0e4842cbfff22509f74c198d107b570f63a21ab43dba3"


def heredoc(marker: str) -> str:
    match = re.search(
        # Preserve the original delimiter conversion and captured planner text.
        r"<<'%s'[^\n]*\n(.*?)\n%s\n" % (marker, marker),  # noqa: UP031
        SCRIPT.read_text(),
        re.DOTALL,
    )
    assert match is not None, marker
    return match.group(1)


def planner_namespace() -> dict[str, Any]:
    """Exec the planner block minus its __main__ driver."""
    assert SCRIPT.resolve() == (LAUNCH / "slurm_hpo_cell.sh").resolve(), "CONTROLLED_PLANNER_PATH_REQUIRED"
    source = heredoc("PY_PLAN")
    driver = "\ntry:\n    main()"
    assert source.count(driver) == 1, "CONTROLLED_PLANNER_DRIVER_REQUIRED"
    head = source.split(driver, 1)[0]
    assert hashlib.sha256(head.encode()).hexdigest() == REVIEWED_PLANNER_SHA256, "UNREVIEWED_PLANNER_DEFINITIONS"
    namespace: dict[str, Any] = {}
    # Only the hash-reviewed repository definitions execute; the driver is excluded.
    exec(compile(head, str(SCRIPT), "exec"), namespace)  # noqa: S102
    return namespace


NS = planner_namespace()
plan_chunk = NS["plan_chunk"]
state_guard = NS["state_guard"]
build_argv = NS["build_argv"]
study_trial_counts = NS["study_trial_counts"]
# .get() so a pre-fix planner (which lacks these names) fails the new tests
# individually instead of erroring the whole module at collection.
derive_max_chunk = NS.get("derive_max_chunk")
assumed_per_trial_s = NS.get("assumed_per_trial_s")
campaign_preflight_target = NS.get("campaign_preflight_target")
ContractError = NS["ContractError"]
ASSUMED_TRIAL_S = NS.get("ASSUMED_TRIAL_S", 54031.0)
ASSUMED_FINAL_EVAL_S = NS.get("ASSUMED_FINAL_EVAL_S", 81046.5)
CHUNK_HARD_MAX = NS.get("CHUNK_HARD_MAX", 64)


@pytest.mark.parametrize("alteration", ["definitions", "missing-driver", "duplicate-driver", "path"])
def test_planner_namespace_refuses_uncontrolled_input_before_exec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, alteration: str,
) -> None:
    source = heredoc("PY_PLAN")
    driver = "\ntry:\n    main()"
    if alteration == "definitions":
        source = "raise RuntimeError('unreviewed code')\n" + source
        message = "UNREVIEWED_PLANNER_DEFINITIONS"
    elif alteration == "missing-driver":
        source = source.replace(driver, "\ntry:\n    unexpected_main()")
        message = "CONTROLLED_PLANNER_DRIVER_REQUIRED"
    elif alteration == "duplicate-driver":
        source += driver
        message = "CONTROLLED_PLANNER_DRIVER_REQUIRED"
    else:
        monkeypatch.setattr(sys.modules[__name__], "SCRIPT", tmp_path / "untrusted.sh")
        message = "CONTROLLED_PLANNER_PATH_REQUIRED"

    executions: list[str] = []

    def refuse_exec(*_args: object) -> None:
        executions.append("called")
        raise AssertionError("uncontrolled input reached execution")

    monkeypatch.setattr(sys.modules[__name__], "heredoc", lambda _marker: source)
    monkeypatch.setattr(sys.modules[__name__], "exec", refuse_exec, raising=False)
    with pytest.raises(AssertionError, match=message):
        planner_namespace()
    assert executions == []


def make_db(path: Path, study_name: str, states: list[str]) -> None:
    """Minimal Optuna RDB schema: studies + trials (+ trial_params)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    try:
        connection.execute(
            "CREATE TABLE studies (study_id INTEGER PRIMARY KEY, "
            "study_name VARCHAR(512))")
        connection.execute(
            "CREATE TABLE trials (trial_id INTEGER PRIMARY KEY, "
            "study_id INTEGER, state VARCHAR(20))")
        connection.execute(
            "CREATE TABLE trial_params (param_id INTEGER PRIMARY KEY, "
            "trial_id INTEGER, param_name VARCHAR(512), param_value FLOAT, "
            "distribution_json TEXT)")
        connection.execute(
            "INSERT INTO studies (study_id, study_name) VALUES (1, ?)",
            (study_name,))
        for index, state in enumerate(states):
            connection.execute(
                "INSERT INTO trials (trial_id, study_id, state) "
                "VALUES (?, 1, ?)", (index + 1, state))
        connection.commit()
    finally:
        connection.close()


def cost(per_trial_s: float, final_eval_s: float = 0.0,
         overhead_s: float = 0.0) -> dict[str, float]:
    return {"per_trial_s": per_trial_s, "final_eval_s": final_eval_s,
            "overhead_s": overhead_s}


# --- pure chunk-loop arithmetic -------------------------------------------


def test_bootstrap_uses_explicit_n_trials_and_runs_once() -> None:
    plan = plan_chunk(attempted=0, target=30, is_resume=False, preflight=False,
                      measured_cost=None, remaining_walltime_s=64800,
                      complete=0, pruned=0, explicit_n_trials=30)
    assert plan["kind"] == "run"
    assert plan["mode"] == "bootstrap"
    assert plan["cost_driven"] is False
    assert plan["n_trials"] == 30
    assert plan["chunk_trials"] == 30
    assert plan["remaining_trials"] == 30
    assert plan["resume"] is False and plan["final_eval"] is False


def test_cost_driven_chunk_is_capped_below_remaining() -> None:
    measured = cost(per_trial_s=1800, final_eval_s=10800, overhead_s=600)
    plan = plan_chunk(attempted=0, target=30, is_resume=False, preflight=False,
                      measured_cost=measured, remaining_walltime_s=55000,
                      complete=0, pruned=0)
    assert plan["kind"] == "run" and plan["cost_driven"] is True
    assert plan["remaining_trials"] == 30
    assert 0 < plan["chunk_trials"] < 30
    # D11: a TRIAL chunk reserves only overhead + margin; the final
    # evaluation gets its own dedicated chunk, so final_eval_s is NOT
    # reserved inside trial work.
    reserve = measured["overhead_s"] + MARGIN_S
    assert plan["reserve_s"] == reserve
    assert plan["chunk_trials"] * 1800 + reserve <= 55000
    assert (plan["chunk_trials"] + 1) * 1800 + reserve > 55000


def test_attempted_28_runs_exactly_the_remaining_two() -> None:
    plan = plan_chunk(attempted=28, target=30, is_resume=True, preflight=False,
                      measured_cost=cost(1800), remaining_walltime_s=64800,
                      complete=28, pruned=0)
    assert plan["kind"] == "run"
    assert plan["remaining_trials"] == 2
    assert plan["chunk_trials"] == 2 and plan["n_trials"] == 2
    assert plan["resume"] is True


def test_attempted_30_finalizes_with_zero_trials() -> None:
    plan = plan_chunk(attempted=30, target=30, is_resume=True, preflight=False,
                      measured_cost=cost(1800), remaining_walltime_s=64800,
                      complete=30, pruned=0)
    assert plan["kind"] == "finalize"
    assert plan["n_trials"] == 0 and plan["chunk_trials"] == 0
    assert plan["resume"] is True and plan["final_eval"] is True


def test_walltime_below_one_trial_is_chunk_exhausted() -> None:
    measured = cost(per_trial_s=1800, final_eval_s=600)
    # D11: the trial reserve is overhead + margin only; one second short of
    # one trial on top of it is still chunk_exhausted.
    reserve = measured["overhead_s"] + MARGIN_S
    plan = plan_chunk(attempted=5, target=30, is_resume=True, preflight=False,
                      measured_cost=measured,
                      remaining_walltime_s=reserve + 1799,
                      complete=5, pruned=0)
    assert plan["kind"] == "chunk_exhausted"
    assert plan["reason"] == "NO_TRIAL_FITS"
    assert plan["chunk_trials"] == 0


def test_finalize_without_walltime_for_the_eval_is_chunk_exhausted() -> None:
    plan = plan_chunk(attempted=30, target=30, is_resume=True, preflight=False,
                      measured_cost=cost(1800, final_eval_s=7200),
                      remaining_walltime_s=MARGIN_S + 100,
                      complete=30, pruned=0)
    assert plan["kind"] == "chunk_exhausted"
    assert plan["reason"] == "FINALIZE_NO_WALLTIME"


def test_pruned_trials_count_as_attempted() -> None:
    # 24 COMPLETE + 6 PRUNED is a full 30-trial budget: K=0 and finalize, not
    # six more trials that would overrun the cell to 36 attempts.
    plan = plan_chunk(attempted=24 + 6, target=30, is_resume=True,
                      preflight=False, measured_cost=cost(1800),
                      remaining_walltime_s=64800, complete=24, pruned=6)
    assert plan["kind"] == "finalize" and plan["n_trials"] == 0


def test_preflight_namespace_is_parameterised_not_hardcoded() -> None:
    first = plan_chunk(attempted=0, target=3, is_resume=False, preflight=True,
                       measured_cost=None, remaining_walltime_s=28800,
                       complete=0, pruned=0)
    assert (first["kind"], first["n_trials"], first["final_eval"],
            first["resume"]) == ("run", 2, True, False)
    resumed = plan_chunk(attempted=2, target=3, is_resume=True, preflight=True,
                         measured_cost=None, remaining_walltime_s=28800,
                         complete=2, pruned=0)
    assert (resumed["kind"], resumed["n_trials"], resumed["final_eval"],
            resumed["resume"]) == ("run", 1, False, True)
    # D10: finalize feasibility is checked against the final-eval cost, so the
    # walltime must cover MARGIN_S + the measured (or assumed) eval cost.
    done = plan_chunk(attempted=3, target=3, is_resume=True, preflight=True,
                      measured_cost=cost(1800, final_eval_s=3600),
                      remaining_walltime_s=28800, complete=3, pruned=0)
    assert (done["kind"], done["n_trials"], done["final_eval"]) == (
        "finalize", 0, True)


def test_measured_cost_missing_cell_is_a_contract_error() -> None:
    with pytest.raises(ContractError):
        NS["measured_cost_for"]({"cells": {}}, "fhpo-v1/A1_missing_robust/S4/lstm")


# --- D6: finalize requires genuinely evaluated trials -----------------------


def test_finalize_blocked_when_stale_running_inflates_attempted() -> None:
    # D6: 24 COMPLETE + 6 stale RUNNING satisfies attempted := n_trials_total
    # (30) but must NOT authorize finalize - the evaluated floor is 25.
    plan = plan_chunk(attempted=30, target=30, is_resume=True, preflight=False,
                      measured_cost=cost(1800), remaining_walltime_s=64800,
                      complete=24, pruned=0)
    assert plan["kind"] == "finalize_blocked"
    assert plan["reason"] == "INSUFFICIENT_EVALUATED=24<25"
    assert plan["evaluated"] == 24 and plan["evaluated_floor"] == 25


def test_finalize_blocked_with_zero_complete_trials() -> None:
    # A study of only PRUNED trials has no best_trial; finalize is blocked.
    plan = plan_chunk(attempted=30, target=30, is_resume=True, preflight=False,
                      measured_cost=cost(1800), remaining_walltime_s=64800,
                      complete=0, pruned=30)
    assert plan["kind"] == "finalize_blocked"
    assert plan["reason"] == "NO_COMPLETE_TRIALS"


def test_finalize_allowed_at_the_evaluated_floor() -> None:
    # 25 evaluated (24 COMPLETE + 1 PRUNED) + 5 stale RUNNING: the floor is
    # met, so finalize is authorized - the floor bounds RUNNING inflation, it
    # does not demand an all-COMPLETE study.
    plan = plan_chunk(attempted=30, target=30, is_resume=True, preflight=False,
                      measured_cost=cost(1800, final_eval_s=3600),
                      remaining_walltime_s=64800, complete=24, pruned=1)
    assert plan["kind"] == "finalize" and plan["n_trials"] == 0


def test_preflight_finalize_blocked_on_one_complete_two_running() -> None:
    # The R8 defect case: a pre-flight study with 1 COMPLETE + 2 stale RUNNING
    # reaches attempted=3 but must not finalize over a single trial.
    plan = plan_chunk(attempted=3, target=3, is_resume=True, preflight=True,
                      measured_cost=None, remaining_walltime_s=28800,
                      complete=1, pruned=0)
    assert plan["kind"] == "finalize_blocked"
    assert plan["reason"] == "INSUFFICIENT_EVALUATED=1<2"


# --- D7: pre-flight target is campaign-sourced ------------------------------


def test_campaign_preflight_target_is_sourced_from_campaign() -> None:
    # D7: the pre-flight target comes from campaign.json, not a constant.
    assert campaign_preflight_target({"preflight": {"n_trials": 3}}) == 3
    assert campaign_preflight_target({"preflight": {"n_trials": 5}}) == 5
    for bad in ({"preflight": {}}, {}, {"preflight": {"n_trials": "3"}},
                {"preflight": {"n_trials": 0}},
                {"preflight": {"n_trials": True}}):
        with pytest.raises(ContractError):
            campaign_preflight_target(bad)


# --- D9: derived chunk ceiling ----------------------------------------------


def test_derive_max_chunk_covers_worst_case_and_hard_ceiling() -> None:
    # The pinned 30-trial target is unreachable under the old MAX_CHUNK=12: a
    # volve trial (~15 h) completes roughly one per 19.75 h usable chunk, so
    # the ceiling must cover 30 one-trial chunks + finalize + slack.
    derived = derive_max_chunk(target=30, per_trial_s=ASSUMED_TRIAL_S,
                               walltime_s=72000)
    assert derived == 30 + 1 + 8 == 39
    assert derived <= CHUNK_HARD_MAX
    # A trial longer than one chunk prices the one-trial-per-chunk crawl.
    assert derive_max_chunk(target=30, per_trial_s=80000.0,
                            walltime_s=72000) == max(
        math.ceil(30 * 80000.0 / (72000 - MARGIN_S)), 30) + 9
    # The pre-flight target derives the historical 12.
    assert derive_max_chunk(target=3, per_trial_s=ASSUMED_TRIAL_S,
                            walltime_s=72000) == 12
    # Measured cost feeds the same derivation; partial models are tolerated.
    assert assumed_per_trial_s({"cells": {"a": {"per_trial_s": 100.0},
                                          "b": {"per_trial_s": 200.0}}}) == 200.0
    assert assumed_per_trial_s({"per_trial_s": 150.0}) == 150.0
    assert assumed_per_trial_s(None) == ASSUMED_TRIAL_S
    assert assumed_per_trial_s(
        {"cells": {"a": {"per_trial_s": "x"}}}) == ASSUMED_TRIAL_S


# --- D10: finalize feasibility ----------------------------------------------


def test_finalize_refuses_when_assumed_eval_cannot_fit() -> None:
    # D10: with no measured cost the feasibility check uses the documented
    # assumption (1.5x the volve trial mean = 81046.5 s), which exceeds a
    # fresh 20 h chunk's usable walltime - finalize is refused, not started.
    plan = plan_chunk(attempted=30, target=30, is_resume=True, preflight=False,
                      measured_cost=None, remaining_walltime_s=70980,
                      complete=30, pruned=0)
    assert plan["kind"] == "chunk_exhausted"
    assert plan["reason"] == "FINALIZE_NO_WALLTIME"
    assert plan["final_eval_cost_source"] == "assumed_proxy_1.5x_trial"
    assert plan["final_eval_s"] == ASSUMED_FINAL_EVAL_S


def test_finalize_proceeds_when_measured_eval_fits() -> None:
    plan = plan_chunk(attempted=30, target=30, is_resume=True, preflight=False,
                      measured_cost=cost(1800, final_eval_s=3600),
                      remaining_walltime_s=MARGIN_S + 3600,
                      complete=30, pruned=0)
    assert plan["kind"] == "finalize"


def test_preflight_finalize_also_checks_feasibility() -> None:
    # D10 applies to the pre-flight finalize too: the assumed eval cost
    # exceeds the usable walltime, so even a complete study is refused.
    plan = plan_chunk(attempted=3, target=3, is_resume=True, preflight=True,
                      measured_cost=None, remaining_walltime_s=70980,
                      complete=3, pruned=0)
    assert plan["kind"] == "chunk_exhausted"
    assert plan["reason"] == "FINALIZE_NO_WALLTIME"


# --- R10: campaign.json measured_cost wiring --------------------------------

CAMPAIGN_MEASURED = json.loads(CAMPAIGN.read_text())["budget"]["measured_cost"]
measured_cost_for = NS["measured_cost_for"]


def test_campaign_measured_cost_is_populated_for_every_cell() -> None:
    # todo 22: budget.measured_cost must carry a strict-schema entry for all
    # eight manifest cells so the chunk arithmetic uses real data.
    manifest = json.loads(MANIFEST.read_text())
    cells = CAMPAIGN_MEASURED["cells"]
    assert set(cells) == {c["cell_id"] for c in manifest["cells"]}
    for cell in manifest["cells"]:
        parsed = measured_cost_for(CAMPAIGN_MEASURED, cell["cell_id"])
        assert parsed["per_trial_s"] > 0
        assert parsed["final_eval_s"] > 0
        assert parsed["overhead_s"] >= 0


def test_campaign_measured_cost_values_match_r8_measurements() -> None:
    # The per-trial costs are the task-r8 measured values: completed trial-0
    # durations for volve cells 1-3, right-censored exposure lower bounds for
    # cell 0 and the ganymede cells.
    cells = CAMPAIGN_MEASURED["cells"]
    assert cells["fhpo-v1/A1_missing_robust/S4/deeponet"]["per_trial_s"] == 50925.551
    assert cells["fhpo-v1/A1_missing_robust/S4/tcn"]["per_trial_s"] == 54017.442
    assert cells["fhpo-v1/A1_missing_robust/S4/patchtst"]["per_trial_s"] == 57148.558
    assert cells["fhpo-v1/A1_missing_robust/S4/lstm"]["per_trial_s"] == 70966.07
    assert cells["fhpo-v1/A1_missing_robust/S1/lstm"]["per_trial_s"] == 69539.943
    assert cells["fhpo-v1/A1_missing_robust/S1/deeponet"]["per_trial_s"] == 70015.925
    assert cells["fhpo-v1/A1_missing_robust/S1/tcn"]["per_trial_s"] == 68635.22
    assert cells["fhpo-v1/A1_missing_robust/S1/patchtst"]["per_trial_s"] == 69312.92


def test_measured_finalize_feasible_for_volve_deeponet_tcn_patchtst() -> None:
    # With the measured/extrapolated costs, a dedicated finalize chunk
    # (n_trials=0 --resume --final-eval) fits inside one 20 h allocation for
    # the three volve cells with completed trials.
    for cid in ("fhpo-v1/A1_missing_robust/S4/deeponet",
                "fhpo-v1/A1_missing_robust/S4/tcn",
                "fhpo-v1/A1_missing_robust/S4/patchtst"):
        entry = measured_cost_for(CAMPAIGN_MEASURED, cid)
        plan = plan_chunk(attempted=30, target=30, is_resume=True,
                          preflight=False, measured_cost=entry,
                          remaining_walltime_s=72000 - MARGIN_S,
                          complete=30, pruned=0)
        assert plan["kind"] == "finalize", (cid, plan)
        assert plan["n_trials"] == 0 and plan["final_eval"] is True


def test_measured_finalize_still_refused_for_lstm_and_ganymede() -> None:
    # Honest negative: volve/lstm (censored trial > 19.7 h) and every
    # ganymede cell still cannot fit a final evaluation in one chunk even
    # under the measured-cost model - the check must keep refusing them.
    for cid in ("fhpo-v1/A1_missing_robust/S4/lstm",
                "fhpo-v1/A1_missing_robust/S1/lstm",
                "fhpo-v1/A1_missing_robust/S1/deeponet",
                "fhpo-v1/A1_missing_robust/S1/tcn",
                "fhpo-v1/A1_missing_robust/S1/patchtst"):
        entry = measured_cost_for(CAMPAIGN_MEASURED, cid)
        plan = plan_chunk(attempted=30, target=30, is_resume=True,
                          preflight=False, measured_cost=entry,
                          remaining_walltime_s=72000 - MARGIN_S,
                          complete=30, pruned=0)
        assert plan["kind"] == "chunk_exhausted", (cid, plan)
        assert plan["reason"] == "FINALIZE_NO_WALLTIME"
        assert plan["final_eval_cost_source"] == "measured"


def test_measured_preflight_finalize_feasible_for_volve_deeponet() -> None:
    # The same measured cost governs the pre-flight finalize row.
    entry = measured_cost_for(
        CAMPAIGN_MEASURED, "fhpo-v1/A1_missing_robust/S4/deeponet")
    plan = plan_chunk(attempted=3, target=3, is_resume=True, preflight=True,
                      measured_cost=entry,
                      remaining_walltime_s=72000 - MARGIN_S,
                      complete=3, pruned=0)
    assert plan["kind"] == "finalize"


def test_measured_cost_trial_chunks_fit_one_trial_per_chunk() -> None:
    # D11 regression pin (was test_measured_cost_run_chunks_report_no_trial_
    # fits, which pinned the defect): a TRIAL chunk reserves only
    # overhead_s + MARGIN_S, so at the measured costs every cell except
    # volve/lstm starts exactly one trial per 20 h chunk. The ganymede
    # per_trial_s values are right-censored lower bounds - the planner
    # honestly plans one trial on the bound; the true trial still cannot
    # complete (D8, open).
    for cid in CAMPAIGN_MEASURED["cells"]:
        entry = measured_cost_for(CAMPAIGN_MEASURED, cid)
        plan = plan_chunk(attempted=0, target=30, is_resume=False,
                          preflight=False, measured_cost=entry,
                          remaining_walltime_s=71900, complete=0, pruned=0)
        if cid == "fhpo-v1/A1_missing_robust/S4/lstm":
            # The censored lower bound alone exceeds usable walltime minus
            # the trial reserve: no trial fits, honestly reported.
            assert plan["kind"] == "chunk_exhausted", (cid, plan)
            assert plan["reason"] == "NO_TRIAL_FITS"
            continue
        assert plan["kind"] == "run", (cid, plan)
        assert plan["role"] == "trial"
        assert plan["n_trials"] == plan["chunk_trials"] == 1
        assert plan["final_eval"] is False
        assert plan["reserve_s"] == entry["overhead_s"] + MARGIN_S


# --- R11: explicit TRIAL / FINALIZE chunk roles ------------------------------


def test_trial_chunk_reserves_only_overhead_and_margin() -> None:
    # D11: a TRIAL chunk must not reserve the final evaluation. With a
    # final_eval_s far larger than the whole chunk, trials still run - the
    # finalize gets its own dedicated allocation.
    measured = cost(per_trial_s=1800, final_eval_s=10 ** 9, overhead_s=600)
    walltime = 600 + MARGIN_S + 1800 * 3 + 100
    plan = plan_chunk(attempted=0, target=30, is_resume=False, preflight=False,
                      measured_cost=measured, remaining_walltime_s=walltime,
                      complete=0, pruned=0)
    assert plan["kind"] == "run"
    assert plan["role"] == "trial"
    assert plan["reserve_s"] == 600 + MARGIN_S
    assert plan["chunk_trials"] == 3
    assert plan["final_eval"] is False


def test_trial_chunk_no_trial_fits_boundary() -> None:
    # One second short of one trial on top of the trial reserve is
    # chunk_exhausted NO_TRIAL_FITS (resubmittable), not a doomed start.
    measured = cost(per_trial_s=1800, final_eval_s=10 ** 9, overhead_s=600)
    plan = plan_chunk(attempted=0, target=30, is_resume=False, preflight=False,
                      measured_cost=measured,
                      remaining_walltime_s=600 + MARGIN_S + 1800 - 1,
                      complete=0, pruned=0)
    assert plan["kind"] == "chunk_exhausted"
    assert plan["reason"] == "NO_TRIAL_FITS"
    assert plan["role"] == "trial"


def test_finalize_chunk_reserves_eval_overhead_and_margin() -> None:
    # D11: a FINALIZE chunk reserves final_eval_s + overhead_s + MARGIN_S.
    # One second short is refused (resubmittable); exactly enough proceeds.
    measured = cost(per_trial_s=1800, final_eval_s=3600, overhead_s=600)
    need = 3600 + 600 + MARGIN_S
    short = plan_chunk(attempted=30, target=30, is_resume=True, preflight=False,
                       measured_cost=measured, remaining_walltime_s=need - 1,
                       complete=30, pruned=0)
    assert short["kind"] == "chunk_exhausted"
    assert short["reason"] == "FINALIZE_NO_WALLTIME"
    assert short["role"] == "finalize"
    assert short["need_s"] == need
    fits = plan_chunk(attempted=30, target=30, is_resume=True, preflight=False,
                      measured_cost=measured, remaining_walltime_s=need,
                      complete=30, pruned=0)
    assert fits["kind"] == "finalize"
    assert fits["role"] == "finalize"
    assert fits["final_eval"] is True and fits["n_trials"] == 0


def test_finalize_blocked_is_terminal_not_a_trial_chunk() -> None:
    # D6 stays distinct from D10: attempted met but the evaluated floor unmet
    # is finalize_blocked (terminal, exit 74) under the finalize role - never
    # a TRIAL chunk (which could not run zero trials) and never the
    # resubmittable FINALIZE_NO_WALLTIME.
    plan = plan_chunk(attempted=30, target=30, is_resume=True, preflight=False,
                      measured_cost=cost(1800, final_eval_s=3600,
                                         overhead_s=600),
                      remaining_walltime_s=64800, complete=24, pruned=0)
    assert plan["kind"] == "finalize_blocked"
    assert plan["role"] == "finalize"
    assert plan["reason"] == "INSUFFICIENT_EVALUATED=24<25"


# --- argv contract ---------------------------------------------------------

CELL = {"dataset": "volve", "model": "lstm"}


def argv_row(**kwargs: Any) -> list[str]:
    return build_argv(CELL, "fhpo-20260916T000000Z", "/root/optuna",
                      "/root/results/cell-00/chunk-01", **kwargs)


def test_argv_contract_rows_match_the_literal_contract() -> None:
    prefix = ["scripts/run_optuna_hpo.py", "--dataset", "volve", "--models",
              "lstm", "--horizon", "h7", "--preprocessing-profile",
              "A1_missing_robust", "--evaluation-track", "all_period",
              "--device", "cuda", "--campaign-id", "fhpo-20260916T000000Z",
              "--no-summary", "--no-convergence-stop"]
    first = argv_row(n_trials=12, is_resume=False, final_eval=False)
    assert first[:len(prefix)] == prefix
    assert first[len(prefix):] == [
        "--storage-dir", "/root/optuna", "--output-dir",
        "/root/results/cell-00/chunk-01", "--n-trials", "12",
        "--trial-folds", "3", "--no-final-eval"]
    resumed = argv_row(n_trials=6, is_resume=True, final_eval=False)
    assert resumed[-2:] == ["--resume", "--no-final-eval"]
    finalize = argv_row(n_trials=0, is_resume=True, final_eval=True)
    assert finalize[-2:] == ["--resume", "--final-eval"]
    for row in (first, resumed, finalize):
        assert "--force" not in row
        assert "--storage-dir" in row and "--campaign-id" in row


# --- study state guard ------------------------------------------------------


def test_state_guard_missing_db_on_resume_is_lost(tmp_path: Path) -> None:
    lost, counts, is_resume = state_guard(
        db_path=str(tmp_path / "optuna/x.db"), study_name="s",
        chunk_index=2, attempt=1, prev_receipt_required=True,
        prev_attempted_cumulative=12)
    assert lost == "STUDY_DB_MISSING" and counts is None and is_resume is False


def test_state_guard_corrupt_db_is_lost(tmp_path: Path) -> None:
    db = tmp_path / "x.db"
    db.write_bytes(b"not a sqlite database" * 8)
    lost, counts, is_resume = state_guard(
        db_path=str(db), study_name="s", chunk_index=2, attempt=1,
        prev_receipt_required=True, prev_attempted_cumulative=12)
    assert lost == "INTEGRITY_CHECK_FAILED" and counts is None
    assert is_resume is True


def test_state_guard_regressed_attempted_is_lost(tmp_path: Path) -> None:
    db = tmp_path / "x.db"
    make_db(db, "s", ["COMPLETE"] * 5)
    lost, counts, is_resume = state_guard(
        db_path=str(db), study_name="s", chunk_index=2, attempt=1,
        prev_receipt_required=True, prev_attempted_cumulative=12)
    assert lost == "ATTEMPTED_REGRESSED"
    assert counts is not None and counts["total"] == 5
    assert is_resume is True


def test_state_guard_accepts_and_counts_all_states(tmp_path: Path) -> None:
    db = tmp_path / "x.db"
    make_db(db, "s", ["COMPLETE"] * 24 + ["PRUNED"] * 5 + ["RUNNING"])
    lost, counts, is_resume = state_guard(
        db_path=str(db), study_name="s", chunk_index=2, attempt=1,
        prev_receipt_required=True, prev_attempted_cumulative=30)
    assert lost is None and is_resume is True
    assert counts is not None
    # A stale RUNNING trial still counts as attempted.
    assert counts["total"] == 30 and counts["running"] == 1
    assert counts["complete"] == 24 and counts["pruned"] == 5


def test_state_guard_populated_db_on_first_chunk_is_lost(tmp_path: Path) -> None:
    db = tmp_path / "x.db"
    make_db(db, "s", ["COMPLETE"] * 3)
    lost, _, _ = state_guard(
        db_path=str(db), study_name="s", chunk_index=1, attempt=1,
        prev_receipt_required=False, prev_attempted_cumulative=None)
    assert lost == "UNEXPECTED_STUDY_DB"


def test_state_guard_fresh_first_chunk(tmp_path: Path) -> None:
    lost, counts, is_resume = state_guard(
        db_path=str(tmp_path / "x.db"), study_name="s", chunk_index=1,
        attempt=1, prev_receipt_required=False, prev_attempted_cumulative=None)
    assert lost is None and is_resume is False
    assert counts is not None and counts["total"] == 0


# --- planner entry point ----------------------------------------------------


def planner_env(tmp_path: Path, stage: str, chunk: int, attempt: int,
                index: int = 0, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update({"FHPO_ROOT": str(tmp_path), "FHPO_STAGE": stage,
                "FHPO_CHUNK": str(chunk), "FHPO_ATTEMPT": str(attempt),
                "SLURM_ARRAY_TASK_ID": str(index)})
    env.pop("FHPO_N_TRIALS", None)
    if extra:
        env.update(extra)
    return env


def run_planner(tmp_path: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-", str(tmp_path), str(tmp_path / "run"),
         str(int(time.time()))],
        input=heredoc("PY_PLAN"), capture_output=True, text=True, env=env,
        timeout=30, check=False)


def planner_fixture(tmp_path: Path, *, stage: str = "s1",
                    measured_cost: Any = None, index: int = 0) -> Path:
    campaign = json.loads(CAMPAIGN.read_text())
    campaign["campaign"] = "fhpo-20260916T000000Z"
    campaign["remote"]["root"] = str(tmp_path)
    campaign["budget"]["measured_cost"] = measured_cost
    manifest = json.loads(MANIFEST.read_text())
    manifest["campaign"] = "fhpo-20260916T000000Z"
    cell = manifest["cells"][index]
    run = tmp_path / "run"
    run.mkdir(parents=True)
    (run / "cell.json").write_text(json.dumps(cell))
    (run / "campaign.snapshot.json").write_text(json.dumps(campaign))
    root = str(tmp_path)
    cid = "fhpo-20260916T000000Z"
    if stage == "s0":
        paths = {
            "output_dir": cell["preflight_output_path"].replace(
                "${ROOT}", root).replace("<campaign-id>", cid),
            "artifact_base": cell["preflight_artifact_path"].replace(
                "${ROOT}", root).replace("<campaign-id>", cid)
            .replace("chunk-CC", "chunk-01"),
            "study_db": cell["preflight_study_db_path"].replace(
                "${ROOT}", root).replace("<campaign-id>", cid),
            "study_db_backup": cell["preflight_study_backup_template"].replace(
                "${ROOT}", root).replace("chunk-CC", "chunk-01"),
            "campaign_id": cid,
            "study_name": cell["study_name"].replace("<campaign-id>", cid)}
    else:
        paths = {
            "output_dir": cell["chunk_output_template"].replace(
                "${ROOT}", root).replace("chunk-CC", "chunk-01"),
            "artifact_base": cell["chunk_artifact_template"].replace(
                "${ROOT}", root).replace("<campaign-id>", cid)
            .replace("chunk-CC", "chunk-01"),
            "study_db": cell["expected_study_db_path"].replace(
                "${ROOT}", root).replace("<campaign-id>", cid),
            "study_db_backup": cell["study_backup_template"].replace(
                "${ROOT}", root).replace("chunk-CC", "chunk-01"),
            "campaign_id": cid,
            "study_name": cell["study_name"].replace("<campaign-id>", cid)}
    (run / "paths.json").write_text(json.dumps(paths))
    return run


def test_planner_main_emits_bootstrap_science_plan(tmp_path: Path) -> None:
    run = planner_fixture(tmp_path)
    result = run_planner(tmp_path, planner_env(tmp_path, "s1", 1, 1))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["kind"] == "run" and plan["mode"] == "bootstrap"
    assert plan["n_trials"] == 30 and plan["trials_at_chunk_start"] == 0
    argv = json.loads((run / "argv.json").read_text())
    assert argv[-1] == "--no-final-eval" and "--resume" not in argv
    assert "--force" not in argv
    storage = argv[argv.index("--storage-dir") + 1]
    assert storage == str(tmp_path / "optuna")


def test_planner_main_resume_against_study(tmp_path: Path) -> None:
    run = planner_fixture(tmp_path)
    paths = json.loads((run / "paths.json").read_text())
    # Plan: Literal argv contract / Chunk path topology require the resolved
    # study identity; STATE GUARD must reject counts from a different study.
    make_db(Path(paths["study_db"]), paths["study_name"], ["COMPLETE"] * 28)
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/cell-00.chunk-01.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 28}))
    measured = {"cells": {json.loads((run / "cell.json").read_text())
                          ["cell_id"]: cost(1800, final_eval_s=3600)}}
    snapshot = json.loads((run / "campaign.snapshot.json").read_text())
    snapshot["budget"]["measured_cost"] = measured
    (run / "campaign.snapshot.json").write_text(json.dumps(snapshot))
    result = run_planner(tmp_path, planner_env(tmp_path, "s1", 2, 1))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["kind"] == "run" and plan["n_trials"] == 2
    argv = json.loads((run / "argv.json").read_text())
    assert argv[-2:] == ["--resume", "--no-final-eval"]


def test_planner_main_study_state_lost(tmp_path: Path) -> None:
    run = planner_fixture(tmp_path)
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/cell-00.chunk-01.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 12}))
    result = run_planner(tmp_path, planner_env(tmp_path, "s1", 2, 1))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["kind"] == "study_state_lost"
    assert plan["reason"] == "STUDY_DB_MISSING"
    assert not (run / "argv.json").exists()


def test_planner_main_chunk1_retry_without_db_or_receipt_runs_fresh(
        tmp_path: Path) -> None:
    # Attempt 1 died before creating the study DB and left no receipt: there
    # is nothing to resume, so attempt 2 is a fresh first-chunk invocation.
    run = planner_fixture(tmp_path)
    result = run_planner(tmp_path, planner_env(tmp_path, "s1", 1, 2))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["kind"] == "run" and plan["resume"] is False


def test_planner_main_chunk1_retry_with_orphan_db_is_lost(
        tmp_path: Path) -> None:
    # A DB exists but no receipt proves who created it: provenance cannot be
    # verified, so the chunk is lost rather than silently resumed.
    run = planner_fixture(tmp_path)
    paths = json.loads((run / "paths.json").read_text())
    make_db(Path(paths["study_db"]), paths["study_name"], ["COMPLETE"] * 4)
    result = run_planner(tmp_path, planner_env(tmp_path, "s1", 1, 2))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["kind"] == "study_state_lost"
    assert plan["reason"] == "PRIOR_RECEIPT_MISSING"


def test_planner_main_preflight_finalize_row(tmp_path: Path) -> None:
    # A measured final-eval cost is supplied so the D10 feasibility check
    # passes at the 20 h walltime; the unmeasured assumption (1.5x the volve
    # trial mean) exceeds one chunk and would refuse finalize. s0 covers
    # cells 1-3, so the fixture cell is index 1.
    run = planner_fixture(tmp_path, stage="s0", index=1,
                          measured_cost=cost(1800, final_eval_s=3600))
    paths = json.loads((run / "paths.json").read_text())
    # Plan: Literal argv contract (pre-flight finalize) resumes the resolved
    # pre-flight study, not a hardcoded campaign's differently named study.
    make_db(Path(paths["study_db"]), paths["study_name"], ["COMPLETE"] * 3)
    (tmp_path / "receipts/preflight").mkdir(parents=True)
    (tmp_path / "receipts/preflight/cell-01.chunk-02.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 3}))
    result = run_planner(tmp_path, planner_env(tmp_path, "s0", 3, 1, index=1))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["kind"] == "finalize" and plan["n_trials"] == 0
    argv = json.loads((run / "argv.json").read_text())
    assert argv[-2:] == ["--resume", "--final-eval"]
    assert argv[argv.index("--storage-dir") + 1] == str(
        tmp_path / "preflight/optuna")


def test_planner_main_preflight_target_is_campaign_sourced(
        tmp_path: Path) -> None:
    # D7: with campaign.json preflight.n_trials = 4, attempted=3 is NOT the
    # target - the planner emits a resume run, not a finalize. s0 covers
    # cells 1-3, so the fixture cell is index 1.
    run = planner_fixture(tmp_path, stage="s0", index=1,
                          measured_cost=cost(1800, final_eval_s=3600))
    paths = json.loads((run / "paths.json").read_text())
    make_db(Path(paths["study_db"]), paths["study_name"], ["COMPLETE"] * 3)
    (tmp_path / "receipts/preflight").mkdir(parents=True)
    (tmp_path / "receipts/preflight/cell-01.chunk-02.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 3}))
    snapshot = json.loads((run / "campaign.snapshot.json").read_text())
    snapshot["preflight"]["n_trials"] = 4
    (run / "campaign.snapshot.json").write_text(json.dumps(snapshot))
    result = run_planner(tmp_path, planner_env(tmp_path, "s0", 3, 1, index=1))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["kind"] == "run" and plan["n_trials"] == 1
    assert plan["target"] == 4


def test_planner_main_chunk_beyond_derived_ceiling_fails(tmp_path: Path) -> None:
    # D9: the derived science ceiling is 39; chunk 40 is refused by the
    # planner with a receiptable PLAN_FAILED, not silently clamped.
    run = planner_fixture(tmp_path)
    paths = json.loads((run / "paths.json").read_text())
    make_db(Path(paths["study_db"]), paths["study_name"], ["COMPLETE"] * 30)
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/cell-00.chunk-39.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 30}))
    result = run_planner(tmp_path, planner_env(tmp_path, "s1", 40, 1))
    assert result.returncode == 65
    assert "CHUNK_BEYOND_DERIVED_MAX=40>39" in result.stderr
    assert not (run / "plan.json").exists()


def test_planner_main_records_trial_and_finalize_roles(tmp_path: Path) -> None:
    # D11 end-to-end at the planner: a mid-study chunk plans the trial role
    # (cost-driven K, no final-eval reserve) and a complete study plans the
    # finalize role (zero trials, --final-eval).
    trial_root = tmp_path / "trial"
    run = planner_fixture(trial_root, measured_cost=cost(1800, final_eval_s=3600))
    paths = json.loads((run / "paths.json").read_text())
    make_db(Path(paths["study_db"]), paths["study_name"], ["COMPLETE"] * 5)
    (trial_root / "receipts").mkdir(parents=True)
    (trial_root / "receipts/cell-00.chunk-01.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 5}))
    result = run_planner(trial_root, planner_env(trial_root, "s1", 2, 1))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["kind"] == "run" and plan["role"] == "trial"
    assert plan["cost_driven"] is True and plan["final_eval"] is False
    argv = json.loads((run / "argv.json").read_text())
    assert argv[-2:] == ["--resume", "--no-final-eval"]

    finalize_root = tmp_path / "finalize"
    run = planner_fixture(finalize_root,
                          measured_cost=cost(1800, final_eval_s=3600))
    paths = json.loads((run / "paths.json").read_text())
    make_db(Path(paths["study_db"]), paths["study_name"], ["COMPLETE"] * 30)
    (finalize_root / "receipts").mkdir(parents=True)
    (finalize_root / "receipts/cell-00.chunk-30.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 30}))
    result = run_planner(finalize_root, planner_env(finalize_root, "s1", 31, 1))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["kind"] == "finalize" and plan["role"] == "finalize"
    assert plan["n_trials"] == 0 and plan["final_eval"] is True
    argv = json.loads((run / "argv.json").read_text())
    assert argv[-2:] == ["--resume", "--final-eval"]


def test_planner_main_finalize_blocked(tmp_path: Path) -> None:
    # D6 end-to-end at the planner: 24 COMPLETE + 6 stale RUNNING reaches
    # attempted=30 but the evaluated floor (25) is unmet, so the plan is
    # finalize_blocked and no argv is emitted.
    run = planner_fixture(tmp_path)
    paths = json.loads((run / "paths.json").read_text())
    make_db(Path(paths["study_db"]), paths["study_name"],
            ["COMPLETE"] * 24 + ["RUNNING"] * 6)
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/cell-00.chunk-01.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 30}))
    result = run_planner(tmp_path, planner_env(tmp_path, "s1", 2, 1))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["kind"] == "finalize_blocked"
    assert plan["reason"] == "INSUFFICIENT_EVALUATED=24<25"
    assert not (run / "argv.json").exists()


# --- script-level behaviour -------------------------------------------------


def script_env(tmp_path: Path, index: int) -> dict[str, str]:
    env = dict(os.environ)
    env.update({"FHPO_ROOT": str(tmp_path), "FHPO_STAGE": "s1",
                "FHPO_CHUNK": "1", "FHPO_ATTEMPT": "1",
                "SLURM_ARRAY_TASK_ID": str(index), "SLURM_JOB_ID": "100",
                "SLURM_ARRAY_JOB_ID": "99", "SLURMD_NODENAME": "testnode",
                "SLURM_JOB_NAME": "fhpo-test"})
    env.pop("FHPO_N_TRIALS", None)
    env.pop("DRY_RUN", None)
    return env


def stage_root(tmp_path: Path) -> None:
    campaign = json.loads(CAMPAIGN.read_text())
    campaign["campaign"] = "fhpo-20260916T000000Z"
    campaign["remote"]["root"] = str(tmp_path)
    manifest_bytes = MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest["campaign"] = "fhpo-20260916T000000Z"
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
    (tmp_path / "manifest.json").write_bytes(manifest_bytes)
    campaign["manifest"]["sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    (tmp_path / "campaign.json").write_text(json.dumps(campaign))


def test_array_index_out_of_range_refuses_and_still_receipts(
        tmp_path: Path) -> None:
    stage_root(tmp_path)
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=script_env(tmp_path, 8),
        capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 65
    assert "ARRAY_INDEX_OUT_OF_RANGE" in result.stderr
    receipt = tmp_path / "receipts/cell-08.chunk-01.attempt-1.json"
    assert receipt.is_file()
    row = json.loads(receipt.read_text())
    assert row["schema"] == "fhpo-cell-receipt-v1"
    assert row["disposition"] == "failed_setup"
    assert row["exit_code"] == 65
    assert row["array_index"] == 8
    assert any("ARRAY_INDEX_OUT_OF_RANGE" in line for line in row["failures"])


def test_existing_receipt_is_never_overwritten(tmp_path: Path) -> None:
    stage_root(tmp_path)
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    receipt = receipts / "cell-00.chunk-01.attempt-1.json"
    receipt.write_text('{"schema":"fhpo-cell-receipt-v1","kept":true}\n')
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=script_env(tmp_path, 0),
        capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 65
    assert "RECEIPT_EXISTS" in result.stderr
    assert json.loads(receipt.read_text())["kept"] is True


def test_chunk_13_reaches_the_planner_and_receipts(tmp_path: Path) -> None:
    # D9: chunk 13 was refused outright under MAX_CHUNK=12; under the derived
    # ceiling (39 for science) it reaches the planner, which reports the
    # missing study DB honestly and still writes a receipt.
    stage_root(tmp_path)
    env = script_env(tmp_path, 0)
    env["FHPO_CHUNK"] = "13"
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True,
        timeout=60, check=False)
    assert result.returncode == 74
    assert "STUDY_STATE_LOST" in result.stderr
    receipt = tmp_path / "receipts/cell-00.chunk-13.attempt-1.json"
    assert receipt.is_file()
    row = json.loads(receipt.read_text())
    assert row["disposition"] == "STUDY_STATE_LOST"
    assert row["chunk_index"] == 13


def test_chunk_beyond_hard_ceiling_refuses_at_setup(tmp_path: Path) -> None:
    # The hard ceiling (64) bounds runaway resubmission even before the
    # planner's derived ceiling is consulted.
    stage_root(tmp_path)
    env = script_env(tmp_path, 0)
    env["FHPO_CHUNK"] = "65"
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True,
        timeout=60, check=False)
    assert result.returncode == 64
    assert "CHUNK_OUT_OF_RANGE=65" in result.stderr
    assert not (tmp_path / "receipts/cell-00.chunk-65.attempt-1.json").exists()


def test_script_trial_role_chunk_reaches_the_gates(tmp_path: Path) -> None:
    # D11 end-to-end through the script at the REAL campaign costs: a cell-1
    # (volve/deeponet) resume chunk plans the trial role and proceeds past
    # the planner instead of exiting 0 with chunk_exhausted/NO_TRIAL_FITS.
    # Offline it then fails the SIF gate (no image), which proves the trial
    # role reached the gate sequence. DISPOSITION stays failed_setup for a
    # gate failure (the script never clears it after setup); the exit code
    # and failures log carry the gate identity.
    stage_root(tmp_path)
    cell = json.loads((tmp_path / "manifest.json").read_text())["cells"][1]
    cid = "fhpo-20260916T000000Z"
    db = Path(cell["expected_study_db_path"].replace("${ROOT}", str(tmp_path))
              .replace("<campaign-id>", cid))
    study = cell["study_name"].replace("<campaign-id>", cid)
    make_db(db, study, ["COMPLETE"] * 5)
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/cell-01.chunk-01.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 5}))
    env = script_env(tmp_path, 1)
    env["FHPO_CHUNK"] = "2"
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True,
        timeout=60, check=False)
    assert result.returncode == 66
    assert "SIF_GATE" in result.stderr
    receipt = tmp_path / "receipts/cell-01.chunk-02.attempt-1.json"
    assert receipt.is_file()
    row = json.loads(receipt.read_text())
    assert row["disposition"] == "failed_setup"
    assert row["exit_code"] == 66
    assert any("SIF_GATE" in line for line in row["failures"])
    assert row["chunk_role"] == "trial"
    assert row["final_eval"] is False
    assert row["n_trials_total"] == 5
    argv = row["argv"]
    assert argv[-2:] == ["--resume", "--no-final-eval"]
    assert argv[argv.index("--n-trials") + 1] == "1"


def test_script_finalize_role_chunk_reaches_the_gates(tmp_path: Path) -> None:
    # D11 end-to-end through the script at the REAL campaign costs: a
    # complete cell-1 study plans the finalize role (zero trials,
    # --final-eval) and proceeds past the planner to the gate sequence.
    stage_root(tmp_path)
    cell = json.loads((tmp_path / "manifest.json").read_text())["cells"][1]
    cid = "fhpo-20260916T000000Z"
    db = Path(cell["expected_study_db_path"].replace("${ROOT}", str(tmp_path))
              .replace("<campaign-id>", cid))
    study = cell["study_name"].replace("<campaign-id>", cid)
    make_db(db, study, ["COMPLETE"] * 30)
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/cell-01.chunk-30.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 30}))
    env = script_env(tmp_path, 1)
    env["FHPO_CHUNK"] = "31"
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True,
        timeout=60, check=False)
    assert result.returncode == 66
    assert "SIF_GATE" in result.stderr
    receipt = tmp_path / "receipts/cell-01.chunk-31.attempt-1.json"
    assert receipt.is_file()
    row = json.loads(receipt.read_text())
    assert row["disposition"] == "failed_setup"
    assert row["exit_code"] == 66
    assert any("SIF_GATE" in line for line in row["failures"])
    assert row["chunk_role"] == "finalize"
    assert row["final_eval"] is True
    argv = row["argv"]
    assert argv[-2:] == ["--resume", "--final-eval"]
    assert argv[argv.index("--n-trials") + 1] == "0"


def test_script_finalize_blocked_disposition(tmp_path: Path) -> None:
    # D6 end-to-end through the script: a study at attempted=30 with only 24
    # evaluated trials exits 74 with disposition finalize_blocked - terminal,
    # not artifact_ready and not a resubmittable chunk_exhausted.
    stage_root(tmp_path)
    cell = json.loads((tmp_path / "manifest.json").read_text())["cells"][0]
    cid = "fhpo-20260916T000000Z"
    db = Path(cell["expected_study_db_path"].replace("${ROOT}", str(tmp_path))
              .replace("<campaign-id>", cid))
    study = cell["study_name"].replace("<campaign-id>", cid)
    make_db(db, study, ["COMPLETE"] * 24 + ["RUNNING"] * 6)
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/cell-00.chunk-01.attempt-1.json").write_text(
        json.dumps({"attempted_cumulative": 30}))
    env = script_env(tmp_path, 0)
    env["FHPO_CHUNK"] = "2"
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True,
        timeout=60, check=False)
    assert result.returncode == 74
    assert "FINALIZE_BLOCKED=INSUFFICIENT_EVALUATED=24<25" in result.stderr
    receipt = tmp_path / "receipts/cell-00.chunk-02.attempt-1.json"
    assert receipt.is_file()
    row = json.loads(receipt.read_text())
    assert row["disposition"] == "finalize_blocked"
    assert row["plan_reason"] == "INSUFFICIENT_EVALUATED=24<25"
    assert row["n_trials_total"] == 30 and row["n_trials_complete"] == 24


def test_script_has_no_forbidden_scheduler_or_destructive_flags() -> None:
    text = SCRIPT.read_text()
    assert not re.search(r"\bscancel\b|--requeue|\bsudo\b", text)
    import shlex
    for number, line in enumerate(text.replace("\\\n", " ").splitlines(), 1):
        if "run_optuna_hpo.py" not in line:
            continue
        tokens = shlex.split(line, comments=True)
        if any("run_optuna_hpo.py" in token for token in tokens):
            assert not any(token.split("=", 1)[0] == "--force"
                           for token in tokens), number
    assert 'MLFLOW_TRACKING_URI=file://$FHPO_ROOT/mlruns' in text
    assert "sqlite:///optuna.db" not in text


def test_bash_syntax() -> None:
    result = subprocess.run(["bash", "-n", str(SCRIPT)],
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
