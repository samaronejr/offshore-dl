"""Closure report generator for the fhpo campaign evidence bundle.

Reads ONLY the local evidence root (``--evid``): campaign.json, manifest.json,
receipts, validated verdicts, canonical artifacts, accounting JSONs, the
submissions journal, and (when present) classification.json. Emits:

    matrix.csv            one cell_outcomes row for EVERY manifest cell plus a
                          data section for accepted cells only
    campaign-summary.md   the mechanical sections of the closure summary
    MANIFEST.sha256       sha256 over every bundle file except itself
                          (``--emit manifest`` only; written LAST)

Cell statuses (from fhpo_tools.cell_closure_status): accepted_with_artifact,
attempted_but_rejected, expected_refusal, excluded_infeasible,
attempted_open, not_attempted. An excluded cell is never reported as a
failure and never silently dropped: its scope reason and evidence pointers
are carried verbatim. A declared expected refusal becomes expected_refusal
only when a NO_TRIAL_FITS/finalize_blocked receipt is observed.

Budget reporting is two-scoped: the campaign-scoped figure (same scope the
production gate's total_hours uses) and the cumulative cross-campaign figure
(campaign + every --prior-accounting source), each labelled, with the
per-source breakdown and sha256s. The gate itself is untouched.

Usage:
    closure_report.py --evid ROOT [--emit matrix,summary,manifest]
                      [--prior-accounting PATH ...] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_LAUNCH_DIR = Path(__file__).resolve().parent

# Load the sibling fhpo_tools module by path: identical module identity to
# the test suite's importlib load (ToolError stays the same class), and no
# dependence on sys.path when this file is imported rather than executed.
if "fhpo_tools" in sys.modules:
    tools = sys.modules["fhpo_tools"]
else:
    _spec = importlib.util.spec_from_file_location(
        "fhpo_tools", _LAUNCH_DIR / "fhpo_tools.py"
    )
    assert _spec is not None and _spec.loader is not None
    tools = importlib.util.module_from_spec(_spec)
    sys.modules["fhpo_tools"] = tools
    _spec.loader.exec_module(tools)

# Type aliases for annotations (tools is a runtime-loaded module object, so
# tools.X is not a valid type expression).
Bundle = tools.Bundle
Cell = tools.Cell
ToolError = tools.ToolError

# CLOSED-campaign data schema, kept verbatim from the sealed Tier-B matrix so
# a scoped campaign's matrix stays comparable. Data rows are emitted ONLY for
# accepted_with_artifact cells; every other cell lives in cell_outcomes.
DATA_HEADER = [
    "array_index", "cell_id", "model", "dataset", "scenario", "horizon",
    "preprocessing_profile", "evaluation_track", "status",
    "best_params", "best_value",
    "test_mae", "test_rmse", "test_r2", "test_r2_prod", "test_mase",
    "cv_aggregate_mean", "cv_aggregate_std",
    "n_trials_attempted", "n_trials_complete", "n_trials_pruned",
    "n_trials_failed", "n_trials_running", "n_trials_waiting",
    "n_trials_distinct", "converged_early",
    "elapsed_hours", "chunked", "n_chunks",
    "source_commit", "artifact_sha256",
]

OUTCOME_HEADER = [
    "array_index", "cell_id", "model", "dataset", "scenario", "horizon",
    "preprocessing_profile", "manifest_stage", "status", "terminal",
    "declared_scope", "scope_consistent", "reason",
    "science_verdict", "science_verdict_reason", "preflight_verdict",
    "latest_disposition", "latest_plan_reason", "latest_exit_code",
    "latest_chunk_role",
    "n_receipts", "n_trials_attempted", "n_trials_complete",
    "n_trials_running", "n_trials_distinct",
    "chunk_progression", "db_consistent", "elapsed_s",
    "source_commit", "artifact_sha256", "anomalies",
]


def _elapsed_by_index(bundle: Bundle) -> dict:
    """Allocated seconds per array index over non-active accounting rows."""
    elapsed: dict = {}
    for path in tools.accounting_files(bundle):
        for row in tools.load_accounting(path):
            if row.active or row.elapsed_s is None:
                continue
            elapsed[row.array_index] = (
                elapsed.get(row.array_index, 0) + row.elapsed_s
            )
    return elapsed


def _progression_text(progression: dict) -> str:
    """Compact per-chunk series: ns:chunk.attempt=total/complete/running."""
    parts: list = []
    for namespace in ("preflight", "science"):
        for row in progression[namespace]["chunks"]:
            parts.append(
                # Keep integer coercion and raw receipt-value conversion in progression text.
                "%s:%02d.%d=%s/%s/%s"  # noqa: UP031
                % (
                    namespace,
                    row["chunk"],
                    row["attempt"],
                    row["n_trials_total"],
                    row["n_trials_complete"],
                    row["n_trials_running"],
                )
            )
    return ";".join(parts)


def _artifact_metrics(bundle: Bundle, cell: Cell) -> dict:
    """Metric fields for an accepted cell, copied from its canonical artifact."""
    artifact = tools._read_json(bundle.canonical_artifact(cell))
    hpo_raw = artifact.get("hpo")
    hpo = hpo_raw if isinstance(hpo_raw, dict) else {}
    test_raw = artifact.get("test_metrics")
    test = test_raw if isinstance(test_raw, dict) else {}
    cv_raw = artifact.get("cv_aggregate")
    cv = cv_raw if isinstance(cv_raw, dict) else {}
    return {
        "best_params": json.dumps(
            hpo.get("best_params"), sort_keys=True, separators=(",", ":")
        ),
        "best_value": hpo.get("best_value"),
        "test_mae": test.get("mae"),
        "test_rmse": test.get("rmse"),
        "test_r2": test.get("r2"),
        "test_r2_prod": test.get("r2_prod"),
        "test_mase": test.get("mase"),
        "cv_aggregate_mean": cv.get("mae_mean"),
        "cv_aggregate_std": cv.get("mae_std"),
        "n_trials_pruned": hpo.get("n_trials_pruned"),
        "n_trials_failed": hpo.get("n_trials_failed"),
        "n_trials_waiting": hpo.get("n_trials_waiting"),
        "converged_early": hpo.get("converged_early"),
    }


def build_matrix(bundle: Bundle, outcomes: dict) -> str:
    """matrix.csv: DATA_HEADER, accepted data rows, then cell_outcomes."""
    elapsed = _elapsed_by_index(bundle)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(DATA_HEADER)
    accepted = 0
    for index in sorted(outcomes):
        outcome = outcomes[index]
        if outcome["status"] != "accepted_with_artifact":
            continue
        accepted += 1
        cell = bundle.cell(index)
        metrics = _artifact_metrics(bundle, cell)
        n_chunks = len(
            outcome["chunk_progression"]["science"]["chunks"]
        ) + len(outcome["chunk_progression"]["preflight"]["chunks"])
        writer.writerow([
            index,
            outcome["cell_id"],
            outcome["model"],
            outcome["dataset"],
            outcome["scenario"],
            outcome["horizon"],
            outcome["preprocessing_profile"],
            outcome["evaluation_track"],
            outcome["status"],
            metrics["best_params"],
            metrics["best_value"],
            metrics["test_mae"],
            metrics["test_rmse"],
            metrics["test_r2"],
            metrics["test_r2_prod"],
            metrics["test_mase"],
            metrics["cv_aggregate_mean"],
            metrics["cv_aggregate_std"],
            outcome["n_trials_attempted"],
            outcome["n_trials_complete"],
            metrics["n_trials_pruned"],
            metrics["n_trials_failed"],
            outcome["n_trials_running"],
            metrics["n_trials_waiting"],
            outcome["n_trials_distinct"],
            metrics["converged_early"],
            round(elapsed.get(index, 0) / 3600.0, 6),
            "true" if n_chunks > 1 else "false",
            n_chunks,
            outcome["source_commit"] or "",
            outcome["artifact_sha256"] or "",
        ])
    writer.writerow(["cell_outcomes"])
    writer.writerow(OUTCOME_HEADER)
    for index in sorted(outcomes):
        outcome = outcomes[index]
        writer.writerow([
            index,
            outcome["cell_id"],
            outcome["model"],
            outcome["dataset"],
            outcome["scenario"],
            outcome["horizon"],
            outcome["preprocessing_profile"],
            outcome["manifest_stage"],
            outcome["status"],
            "true" if outcome["terminal"] else "false",
            outcome["declared_scope"],
            outcome["scope_consistent"],
            outcome["reason"] or "",
            outcome["science_verdict"] or "",
            outcome["science_verdict_reason"] or "",
            outcome["preflight_verdict"] or "",
            outcome["latest_disposition"] or "",
            outcome["latest_plan_reason"] or "",
            outcome["latest_exit_code"] if outcome["latest_exit_code"] is not None else "",
            outcome["latest_chunk_role"] or "",
            outcome["n_receipts"],
            outcome["n_trials_attempted"] if outcome["n_trials_attempted"] is not None else "",
            outcome["n_trials_complete"] if outcome["n_trials_complete"] is not None else "",
            outcome["n_trials_running"] if outcome["n_trials_running"] is not None else "",
            outcome["n_trials_distinct"] if outcome["n_trials_distinct"] is not None else "",
            _progression_text(outcome["chunk_progression"]),
            outcome["db_consistent"] if outcome["db_consistent"] is not None else "",
            elapsed.get(index, ""),
            outcome["source_commit"] or "",
            outcome["artifact_sha256"] or "",
            ";".join(outcome["anomalies"]),
        ])
    return buf.getvalue()


def _journal_rows(path: Path) -> list:
    if not path.is_file():
        return []
    rows: list = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _gate_status(bundle: Bundle, stage_label: str) -> str:
    number = stage_label[1:]
    for prefix in ("GO-stage-", "NO_GO-stage-"):
        # Preserve conversion order for the public stage-derived filename.
        path = bundle.evid / ("%s%s.json" % (prefix, number))  # noqa: UP031
        if path.is_file():
            try:
                payload = tools._read_json(path)
            except tools.ToolError:
                # Retain percent-string conversion of the supplied path's name.
                return "%s (unreadable)" % path.name  # noqa: UP031
            # Keep raw JSON value conversion and its Python-version-specific order.
            return "%s (%s, %s)" % (  # noqa: UP031
                path.name,
                payload.get("decision"),
                payload.get("reason"),
            )
    return "not emitted"


def build_summary(
    bundle: Bundle,
    outcomes: dict,
    *,
    consumed_s: int,
    prior_s: int,
    accounting_sources: Sequence,
    classification: dict | None,
) -> str:
    """campaign-summary.md: mechanical sections only.

    Incident narratives and defect findings are NOT generated; they are the
    closure operator's job and belong in the evidence bundle. Everything
    below is copied from artifacts and re-checkable.
    """
    campaign = bundle.campaign
    elapsed = _elapsed_by_index(bundle)
    cumulative_s = consumed_s + prior_s
    lines: list = []
    add = lines.append
    add("# Campaign summary - %s" % (campaign.name or "<unbound>"))
    add("")
    # Preserve the sibling module's returned-value percent conversion.
    add("- written_utc: %s" % tools._utc_now())  # noqa: UP031
    add(
        '- generated_by: scripts/forecasting_hpo_sd2_launch/closure_report.py (mechanical sections only; incident narrative is recorded separately by the closure operator)'
    )
    if classification is not None:
        # Preserve tuple-sensitive conversion of unnormalized classification values.
        add("- classification: %s" % classification.get("classification"))  # noqa: UP031
        # Preserve tuple-sensitive conversion of the unnormalized stop reason.
        add("- stop_reason: %s" % classification.get("stop_reason"))  # noqa: UP031
        # Preserve tuple-sensitive conversion of the unnormalized todo value.
        add("- stopping_todo: %s" % classification.get("stopping_todo"))  # noqa: UP031
    else:
        add("- classification: (classification.json not present; run "
            "fhpo_tools.py close first)")
    add("- remote_root: %s" % (campaign.remote_root or ""))
    add(f"- cells: {len(bundle.cells):d}")
    status_counts: dict = {}
    for outcome in outcomes.values():
        status_counts[outcome["status"]] = (
            status_counts.get(outcome["status"], 0) + 1
        )
    add(
        # Keep percent integer coercion of caller-supplied status counts.
        f"- cell outcomes: {'; '.join('%s=%d' % (status, status_counts[status]) for status in tools.CELL_STATUSES if status_counts.get(status))!s}"  # noqa: UP031
    )
    add(
        # Keep float formatting and percent integer truncation of supplied seconds.
        "- consumed_hours (campaign scope): %.6f allocated GPU-hours "  # noqa: UP031
        "(%d s)" % (consumed_s / 3600.0, consumed_s)
    )
    add(
        # Keep numeric coercion of campaign and prior-source accounting totals.
        "- cumulative_consumed_hours (cross-campaign): %.6f allocated "  # noqa: UP031
        "GPU-hours (%d s = %d s this campaign + %d s prior campaigns)"
        % (cumulative_s / 3600.0, cumulative_s, consumed_s, prior_s)
    )
    add(
        # Preserve numeric coercion and flag conversion from the public campaign.
        "- gate_hours: %.3f (halt_on_exceed=%s; the production gate's "  # noqa: UP031
        "total_hours is campaign-scoped - the cumulative figure above is "
        "the honest cross-campaign spend)"
        % (campaign.gate_hours, campaign.halt_on_exceed)
    )
    add("")

    scope = campaign.scope if isinstance(campaign.scope, dict) else {}
    if scope:
        add("## Declared scope (campaign.json scope block)")
        add("")
        for key in ("science_stage_cells", "preflight_cells"):
            if key in scope:
                # Preserve raw scope-value conversion and evaluation order.
                add("- %s: %s" % (key, scope[key]))  # noqa: UP031
        excluded = scope.get("excluded_cells")
        if isinstance(excluded, dict) and excluded:
            add("- excluded_cells:")
            for key in sorted(excluded, key=int):
                entry = excluded[key]
                add(
                    # Preserve conversion order for unnormalized exclusion fields.
                    "  - cell %s (%s): %s"  # noqa: UP031
                    % (
                        key,
                        entry.get("cell_id")
                        if isinstance(entry, dict)
                        else "",
                        entry.get("reason")
                        if isinstance(entry, dict)
                        else entry,
                    )
                )
                if isinstance(entry, dict) and entry.get("evidence"):
                    # Preserve tuple-sensitive conversion of the raw evidence value.
                    add("    evidence: %s" % entry["evidence"])  # noqa: UP031
        refusals = scope.get("expected_refusals")
        if isinstance(refusals, dict) and refusals:
            add("- expected_refusals:")
            for key in sorted(refusals, key=int):
                entry = refusals[key]
                add(
                    # Preserve conversion order for unnormalized expected-refusal fields.
                    "  - cell %s (%s): %s"  # noqa: UP031
                    % (
                        key,
                        entry.get("cell_id")
                        if isinstance(entry, dict)
                        else "",
                        entry.get("reason")
                        if isinstance(entry, dict)
                        else entry,
                    )
                )
                if isinstance(entry, dict) and entry.get("evidence"):
                    # Preserve tuple-sensitive conversion of the raw evidence value.
                    add("    evidence: %s" % entry["evidence"])  # noqa: UP031
        add("")

    add("## Budget accounting (allocated GPU-hours, one GPU per array task)")
    add("")
    add("| source | scope | rows | elapsed_s | gpu_hours | sha256 |")
    add("| --- | --- | --- | --- | --- | --- |")
    for source in accounting_sources:
        add(
            # Preserve accounting-row string protocols and numeric coercions.
            "| %s | %s | %s | %d | %.6f | %s |"  # noqa: UP031
            % (
                source["path"],
                source["scope"],
                source["rows"],
                source["elapsed_seconds"],
                source["gpu_hours"],
                source["sha256"][:16],
            )
        )
    add(
        # Keep percent integer truncation of caller-supplied campaign seconds.
        "| **campaign total** | campaign | | %d | %.6f | |"  # noqa: UP031
        % (consumed_s, consumed_s / 3600.0)
    )
    add(
        # Keep percent integer truncation of caller-supplied cumulative seconds.
        "| **cumulative total** | cross-campaign | | %d | %.6f | |"  # noqa: UP031
        % (cumulative_s, cumulative_s / 3600.0)
    )
    add("")

    journal = _journal_rows(bundle.evid / "submissions.jsonl")
    journal += _journal_rows(bundle.evid / "journal-local.jsonl")
    add("## Job ledger (submissions.jsonl)")
    add("")
    if journal:
        add("| kind | stage | job_name | job_id | dry_run | utc |")
        add("| --- | --- | --- | --- | --- | --- |")
        for row in journal:
            add(
                # Retain raw journal-row conversion and its evaluation order.
                "| %s | %s | %s | %s | %s | %s |"  # noqa: UP031
                % (
                    row.get("kind", ""),
                    row.get("stage", ""),
                    row.get("job_name", ""),
                    row.get("job_id", "-"),
                    row.get("dry_run", ""),
                    row.get("utc", ""),
                )
            )
    else:
        add("(no submissions journal)")
    add("")

    add("## Stage status")
    add("")
    add("| stage | array | gate |")
    add("| --- | --- | --- |")
    for stage in campaign.stages:
        add(
            # Preserve stage-field conversion order around the gate-status read.
            "| %s | %s | %s |"  # noqa: UP031
            % (stage.label, stage.array, _gate_status(bundle, stage.label))
        )
    add("")

    add("## Per-cell outcomes")
    add("")
    add(
        "| index | cell_id | status | terminal | declared_scope | "
        "scope_consistent | latest_disposition | plan_reason | exit | "
        "attempted | complete | running | elapsed_s |"
    )
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for index in sorted(outcomes):
        outcome = outcomes[index]
        add(
            # Keep index coercion and raw outcome-field conversion in table rows.
            "| %02d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"  # noqa: UP031
            % (
                index,
                outcome["cell_id"],
                outcome["status"],
                outcome["terminal"],
                outcome["declared_scope"],
                outcome["scope_consistent"],
                outcome["latest_disposition"] or "",
                outcome["latest_plan_reason"] or "",
                outcome["latest_exit_code"]
                if outcome["latest_exit_code"] is not None
                else "",
                outcome["n_trials_attempted"]
                if outcome["n_trials_attempted"] is not None
                else "",
                outcome["n_trials_complete"]
                if outcome["n_trials_complete"] is not None
                else "",
                outcome["n_trials_running"]
                if outcome["n_trials_running"] is not None
                else "",
                elapsed.get(index, ""),
            )
        )
    add("")
    for index in sorted(outcomes):
        outcome = outcomes[index]
        if outcome["reason"]:
            # Keep index coercion and the raw refusal reason's string protocol.
            add("- cell %02d: %s" % (index, outcome["reason"]))  # noqa: UP031
        for anomaly in outcome["anomalies"]:
            # Keep index coercion and the raw anomaly's string protocol.
            add("- cell %02d ANOMALY: %s" % (index, anomaly))  # noqa: UP031
    add("")

    add("## Per-chunk resume progression")
    add("")
    add(
        "attempted := n_trials_total (all five Optuna states, including "
        "stale RUNNING rows a walltime kill leaves behind); COMPLETE is "
        "reported separately - a stale RUNNING row is never completed work."
    )
    add("")
    add(
        "| index | namespace | chunk | attempted | complete | running | "
        "disposition | role |"
    )
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for index in sorted(outcomes):
        outcome = outcomes[index]
        for namespace in ("preflight", "science"):
            for row in outcome["chunk_progression"][namespace]["chunks"]:
                add(
                    # Preserve chunk integer coercion and raw receipt-value conversions.
                    "| %02d | %s | %02d | %s | %s | %s | %s | %s |"  # noqa: UP031
                    % (
                        index,
                        namespace,
                        row["chunk"],
                        row["n_trials_total"],
                        row["n_trials_complete"],
                        row["n_trials_running"],
                        row["disposition"] or "",
                        row["chunk_role"] or "",
                    )
                )
    add("")
    for index in sorted(outcomes):
        outcome = outcomes[index]
        for namespace in ("preflight", "science"):
            progression = outcome["chunk_progression"][namespace]
            if not progression["chunks"]:
                continue
            add(
                # Preserve index coercion and raw progression flag conversions.
                "- cell %02d %s: attempted_monotonic=%s "  # noqa: UP031
                "complete_monotonic=%s complete_strictly_increasing=%s "
                "db_consistent=%s"
                % (
                    index,
                    namespace,
                    progression["attempted_monotonic"],
                    progression["complete_monotonic"],
                    progression["complete_strictly_increasing"],
                    outcome["db_consistent"],
                )
            )
    add("")

    add("## Declared limitations (mechanical)")
    add("")
    add(
        "(a) ATTEMPTED-trial semantics. attempted := n_trials_total counts "
        "all five Optuna states; a stale RUNNING row counts as attempted "
        "but is never completed work. COMPLETE is reported separately in "
        "the per-chunk progression above."
    )
    add(
        "(b) Chunked-resume caveat. Cells searched over multiple chunks "
        "were resumed segments on the same attempted-trial budget; the "
        "per-chunk progression above is the resume evidence."
    )
    add(
        # Keep percent conversion of the public campaign's halt flag.
        "(c) Budget scope. The production gate's total_hours is "  # noqa: UP031
        "campaign-scoped; the cumulative cross-campaign figure in this "
        "file is the honest spend against the gate. halt_on_exceed=%s "
        "means the gate reports, never halts." % campaign.halt_on_exceed
    )
    add(
        "(d) Scope. Cells declared in campaign.json scope.excluded_cells "
        "were never scheduled (structurally infeasible at this "
        "allocation); scope.expected_refusals cells stay in the array to "
        "document a refusal receipt. Neither is a failure and neither is "
        "silently dropped."
    )
    add(
        "(e) This file is generated from artifacts only. Incident "
        "narratives, defect findings, and scientific interpretation are "
        "recorded separately by the closure operator."
    )
    add("")
    return "\n".join(lines)


def write_manifest(root: Path) -> Path:
    """MANIFEST.sha256 over every file in the bundle except itself.

    Written LAST; verifies with ``sha256sum -c MANIFEST.sha256`` from the
    bundle root. Paths are bundle-relative, sorted, portable.
    """
    root = root.resolve()
    entries: list = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(root)
        if str(relative) == "MANIFEST.sha256":
            continue
        entries.append(
            # Preserve hash/path conversion order around the sibling helper call.
            "%s  %s" % (tools.sha256_file(path), relative.as_posix())  # noqa: UP031
        )
    target = root / "MANIFEST.sha256"
    target.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return target


def _load_classification(evid: Path) -> dict | None:
    path = evid / "classification.json"
    if not path.is_file():
        return None
    try:
        return tools._read_json(path)
    except tools.ToolError:
        return None


def _campaign_sources(bundle: Bundle) -> tuple:
    consumed_s = 0
    sources: list = []
    for path in tools.accounting_files(bundle):
        rows = tools.load_accounting(path)
        seconds = tools._sum_elapsed_seconds(rows, str(path))
        consumed_s += seconds
        sources.append({
            "path": str(path),
            "scope": "campaign",
            "sha256": tools.sha256_file(path),
            "rows": len(rows),
            "elapsed_seconds": seconds,
            "gpu_hours": round(seconds / 3600.0, 6),
        })
    return consumed_s, sources


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="closure_report.py",
        description=(
            "Closure report generator: matrix.csv, campaign-summary.md, "
            "MANIFEST.sha256 for an fhpo evidence bundle."
        ),
    )
    parser.add_argument("--evid", required=True, type=Path,
                        help="campaign evidence root")
    parser.add_argument(
        "--emit",
        default="matrix,summary",
        help="comma list: matrix,summary,manifest (default matrix,summary)",
    )
    parser.add_argument(
        "--prior-accounting",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "prior-campaign accounting source (canonical JSON, an object "
            "carrying rows, a canonical .sacct.txt, or a directory of "
            "JSONs); repeatable"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="write outputs here instead of inside --evid (for fixtures "
        "over read-only evidence)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(None if argv is None else list(argv))
    try:
        bundle = tools.load_bundle(args.evid)
        emit = {part.strip() for part in args.emit.split(",") if part.strip()}
        unknown = emit - {"matrix", "summary", "manifest"}
        if unknown:
            raise tools.ToolError(
                tools.EXIT_EVIDENCE, f"UNKNOWN_EMIT {sorted(unknown)!s}"
            )
        out_dir = args.out_dir.resolve() if args.out_dir else bundle.evid
        outcomes = {
            cell.array_index: tools.cell_closure_status(
                bundle, cell.array_index
            )
            for cell in bundle.cells
        }
        consumed_s, campaign_sources = _campaign_sources(bundle)
        prior_sources = tools.expand_accounting_sources(
            args.prior_accounting
        )
        prior_s = sum(source["elapsed_seconds"] for source in prior_sources)
        accounting_sources = campaign_sources + prior_sources
        classification = _load_classification(bundle.evid)

        written: list = []
        if "matrix" in emit:
            target = out_dir / "matrix.csv"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(build_matrix(bundle, outcomes), encoding="utf-8")
            written.append(target)
        if "summary" in emit:
            target = out_dir / "campaign-summary.md"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                build_summary(
                    bundle,
                    outcomes,
                    consumed_s=consumed_s,
                    prior_s=prior_s,
                    accounting_sources=accounting_sources,
                    classification=classification,
                ),
                encoding="utf-8",
            )
            written.append(target)
        if "manifest" in emit:
            # The manifest seals the bundle: it is always written inside the
            # bundle root, never to --out-dir.
            written.append(write_manifest(bundle.evid))
        for path in written:
            # Preserve the returned output path's percent-string protocol.
            print("WROTE %s" % path)  # noqa: UP031
        counts: dict = {}
        for outcome in outcomes.values():
            counts[outcome["status"]] = counts.get(outcome["status"], 0) + 1
        print(
            # Keep accounting integer coercions and conversion order in the CLI summary.
            "CLOSURE_REPORT cells=%d outcomes=%s consumed_s=%d prior_s=%d "  # noqa: UP031
            "cumulative_s=%d"
            % (
                len(outcomes),
                json.dumps(counts, sort_keys=True),
                consumed_s,
                prior_s,
                consumed_s + prior_s,
            )
        )
        return 0
    except tools.ToolError as error:
        # Preserve tuple-sensitive conversion of the original ToolError message.
        print("closure_report: %s" % error.message, file=sys.stderr)  # noqa: UP031
        return error.code
    except (OSError, UnicodeError) as error:
        # Preserve the caught exception's percent-string protocol and error text.
        print("closure_report: EVIDENCE_UNREADABLE %s" % error, file=sys.stderr)  # noqa: UP031
        return tools.EXIT_EVIDENCE


if __name__ == "__main__":
    raise SystemExit(main())
