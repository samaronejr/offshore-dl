#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.campaigns.manifest import (
    CampaignManifest,
    CampaignManifestError,
    FreezeError,
    load_validator_receipt,
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _print_json(value: object) -> None:
    print(_canonical(value))


def _read_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(payload, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return payload


def _parse_object(text: str, field: str) -> dict[str, object]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{field} must be a JSON object: {error}") from error
    if not isinstance(payload, dict):
        raise TypeError(f"{field} must be a JSON object")
    return payload


def _receipt_hash(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"sha256:{digest}"


def _load_authority(args: argparse.Namespace) -> CampaignManifest:
    return CampaignManifest.load(args.campaign_dir)


def _header(authority: CampaignManifest) -> dict[str, Any]:
    header = authority.manifest().get("header")
    if not isinstance(header, dict):
        raise TypeError("manifest header must be an object")
    return header


def _controller_id(authority: CampaignManifest, args: argparse.Namespace) -> str:
    value = args.controller_id or _header(authority).get("controller_id")
    if not isinstance(value, str) or not value:
        raise ValueError("controller_id must be a non-empty string")
    return value


def _environment_contract(authority: CampaignManifest) -> dict[str, object]:
    value = _header(authority).get("environment_contract")
    if not isinstance(value, dict):
        raise TypeError("manifest environment_contract must be an object")
    return value


def _plan(args: argparse.Namespace) -> int:
    spec = _read_object(args.spec)
    header = spec.get("header")
    cells = spec.get("cells", spec.get("jobs"))
    if not isinstance(header, dict) or not isinstance(cells, list) or not all(
        isinstance(cell, dict) for cell in cells
    ):
        raise ValueError("plan spec requires object header and object-list cells")
    authority = CampaignManifest.create(args.campaign_dir, header, cells)
    _print_json(
        {
            "campaign_dir": str(authority.campaign_dir),
            "content_hash": authority.content_hash,
            "results_root": str(authority.results_root),
            "cell_count": len(cells),
        }
    )
    return 0


def _submit(args: argparse.Namespace) -> int:
    authority = _load_authority(args)
    reason: dict[str, object] = {"code": "submitted", "text": args.reason}
    if args.slurm_job_id is not None:
        reason["slurm_job_id"] = args.slurm_job_id
    with authority.acquire_controller(_controller_id(authority, args)) as lease:
        state = authority.transition(
            args.attempt_id,
            "submitted",
            lease=lease,
            reason=reason,
            environment_contract=_environment_contract(authority),
            evidence_hash=args.evidence_hash,
            ts=args.ts,
        )
    _print_json(state)
    return 0


def _reconcile(args: argparse.Namespace) -> int:
    authority = _load_authority(args)
    with authority.acquire_controller(_controller_id(authority, args)) as lease:
        report = authority.reconcile(
            live_attempt_ids=set(args.live_attempt_id),
            lease=lease,
            ts=args.ts,
        )
    _print_json(report)
    return 0


def _validate(args: argparse.Namespace) -> int:
    authority = _load_authority(args)
    receipt = load_validator_receipt(args.receipt)
    if (
        receipt.get("attempt_id") != args.attempt_id
        or receipt.get("verdict") != args.verdict
        or receipt.get("results_root") != str(authority.results_root)
    ):
        raise ValueError("validator receipt does not match command or manifest root")
    reason_code = (
        "validator_accept"
        if args.verdict == "complete"
        else f"validator_reject({args.rule})"
    )
    with authority.acquire_controller(_controller_id(authority, args)) as lease:
        state = authority.validator_verdict(
            args.attempt_id,
            verdict=args.verdict,
            receipt_hash=_receipt_hash(args.receipt),
            lease=lease,
            reason={"code": reason_code, "text": args.reason},
            ts=args.ts,
        )
    _print_json(state)
    return 0


def _status(args: argparse.Namespace) -> int:
    authority = _load_authority(args)
    if args.validated_only:
        payload: object = authority.validated_jobs()
    elif args.summary:
        payload = authority.summary()
    else:
        payload = authority.state()
    _print_json(payload)
    return 0


def _retry(args: argparse.Namespace) -> int:
    authority = _load_authority(args)
    with authority.acquire_controller(_controller_id(authority, args)) as lease:
        row = authority.retry(
            args.attempt_id,
            lease=lease,
            reason={"code": "retry_authorized", "text": args.reason},
            environment_contract=_environment_contract(authority),
            ts=args.ts,
        )
    _print_json(row)
    return 0


def _exclude(args: argparse.Namespace) -> int:
    authority = _load_authority(args)
    with authority.acquire_controller(_controller_id(authority, args)) as lease:
        state = authority.transition(
            args.attempt_id,
            "excluded_by_contract",
            lease=lease,
            reason={"code": args.code, "text": args.reason},
            ts=args.ts,
        )
    _print_json(state)
    return 0


def _freeze(args: argparse.Namespace) -> int:
    try:
        state = _load_authority(args).freeze()
    except FreezeError as error:
        print("campaign freeze refused; non-terminal cells:", file=sys.stderr)
        for cell_id in error.offending_cells:
            print(cell_id, file=sys.stderr)
        return 2
    _print_json(state)
    return 0


def _revise(args: argparse.Namespace) -> int:
    old = CampaignManifest.load(args.campaign_dir)
    old_manifest = old.manifest()
    old_header = _header(old)
    old_cells = old_manifest.get("cells")
    old_attempts = old.state().get("attempts")
    if not isinstance(old_cells, list) or not isinstance(old_attempts, list):
        raise TypeError("old campaign cells/attempts are invalid")
    successful_cells = {
        str(row["cell_id"])
        for row in old_attempts
        if isinstance(row, dict)
        and row.get("execution_state") == "completed_unvalidated"
        and row.get("validation_state") == "complete"
    }
    unresolved = [
        {key: value for key, value in cell.items() if key != "cell_id"}
        for cell in old_cells
        if isinstance(cell, dict) and str(cell.get("cell_id")) not in successful_cells
    ]
    if not unresolved:
        raise ValueError("old campaign has no unresolved cells to revise")
    contract = _parse_object(args.environment_contract, "environment_contract")
    old_version = int(old_header.get("manifest_schema_version", 2))
    target_version = (
        old_version
        if args.manifest_schema_version is None
        else int(args.manifest_schema_version)
    )
    if target_version not in {2, 3}:
        raise ValueError("manifest_schema_version must be 2 or 3")
    if old_version == 3 and target_version == 2:
        raise ValueError(
            "a schema-3 campaign cannot be revised down to schema 2"
        )
    if target_version == 3 and args.execution_contract is None:
        raise ValueError("schema-3 revision requires --execution-contract")
    if target_version == 2 and args.execution_contract is not None:
        raise ValueError("--execution-contract requires manifest schema 3")
    header = dict(old_header)
    header.pop("execution_contract", None)
    header.pop("execution_contract_sha256", None)
    header["manifest_schema_version"] = target_version
    if target_version == 3:
        execution = _parse_object(args.execution_contract, "execution_contract")
        header["execution_contract"] = execution
        header["execution_contract_sha256"] = "sha256:" + hashlib.sha256(
            _canonical(execution).encode("utf-8")
        ).hexdigest()
    header.update(
        {
            "campaign_id": args.campaign_id,
            "created_utc": args.created_utc,
            "created_by": "campaign_ctl",
            "results_root": str(args.results_root),
            "controller_id": args.controller_id,
            "campaign_revision": int(old_header["campaign_revision"]) + 1,
            "supersedes_campaign_id": old_header["campaign_id"],
            "revision_reason": args.reason,
            "environment_contract": contract,
            "environment_contract_sha256": "sha256:"
            + hashlib.sha256(_canonical(contract).encode("utf-8")).hexdigest(),
        }
    )
    revised = CampaignManifest.create(args.new_campaign_dir, header, unresolved)
    _print_json(
        {
            "campaign_dir": str(revised.campaign_dir),
            "campaign_id": args.campaign_id,
            "campaign_revision": header["campaign_revision"],
            "manifest_schema_version": target_version,
            "supersedes_campaign_id": old_header["campaign_id"],
            "results_root": str(revised.results_root),
            "cell_count": len(unresolved),
        }
    )
    return 0


def _add_campaign_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("campaign_dir", type=Path)


def _add_controller_provenance(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--controller-id")
    parser.add_argument("--ts", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage an rrv1 schema-v2 campaign manifest authority."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="Create an immutable campaign plan")
    _add_campaign_dir(plan)
    plan.add_argument("--spec", type=Path, required=True)
    plan.set_defaults(handler=_plan)

    submit = subparsers.add_parser(
        "submit",
        help="Record an externally submitted attempt without invoking a scheduler",
    )
    _add_campaign_dir(submit)
    submit.add_argument("attempt_id")
    submit.add_argument("--slurm-job-id")
    submit.add_argument("--evidence-hash")
    submit.add_argument("--reason", default="submission recorded")
    _add_controller_provenance(submit)
    submit.set_defaults(handler=_submit)

    reconcile = subparsers.add_parser(
        "reconcile", help="Rebuild state and classify orphaned running attempts"
    )
    _add_campaign_dir(reconcile)
    reconcile.add_argument("--live-attempt-id", action="append", default=[])
    _add_controller_provenance(reconcile)
    reconcile.set_defaults(handler=_reconcile)

    validate = subparsers.add_parser(
        "validate", help="Record one explicit validator verdict"
    )
    _add_campaign_dir(validate)
    validate.add_argument("attempt_id")
    validate.add_argument("--verdict", choices=("complete", "invalid"), required=True)
    validate.add_argument("--receipt", type=Path, required=True)
    validate.add_argument("--rule", default="unspecified_rule")
    validate.add_argument("--reason", default="validator receipt recorded")
    _add_controller_provenance(validate)
    validate.set_defaults(handler=_validate)

    status = subparsers.add_parser("status", help="Print the regenerable state view")
    _add_campaign_dir(status)
    status_mode = status.add_mutually_exclusive_group()
    status_mode.add_argument("--validated-only", action="store_true")
    status_mode.add_argument("--summary", action="store_true")
    status.set_defaults(handler=_status)

    retry = subparsers.add_parser("retry", help="Plan a new attempt for a failed cell")
    _add_campaign_dir(retry)
    retry.add_argument("attempt_id")
    retry.add_argument("--reason", default="retry authorized")
    _add_controller_provenance(retry)
    retry.set_defaults(handler=_retry)

    exclude = subparsers.add_parser(
        "exclude", help="Exclude a planned attempt under an explicit contract reason"
    )
    _add_campaign_dir(exclude)
    exclude.add_argument("attempt_id")
    exclude.add_argument(
        "--code",
        choices=(
            "model_unavailable",
            "insufficient_series",
            "preprocessing_contract",
        ),
        required=True,
    )
    exclude.add_argument("--reason", required=True)
    _add_controller_provenance(exclude)
    exclude.set_defaults(handler=_exclude)

    freeze = subparsers.add_parser(
        "freeze", help="Fail closed unless every logical cell is terminal"
    )
    _add_campaign_dir(freeze)
    freeze.set_defaults(handler=_freeze)

    revise = subparsers.add_parser(
        "revise", help="Create a successor campaign for a changed environment contract"
    )
    _add_campaign_dir(revise)
    revise.add_argument("new_campaign_dir", type=Path)
    revise.add_argument("--campaign-id", required=True)
    revise.add_argument("--results-root", type=Path, required=True)
    revise.add_argument("--environment-contract", required=True, metavar="JSON_OBJECT")
    revise.add_argument("--execution-contract", default=None, metavar="JSON_OBJECT")
    revise.add_argument("--manifest-schema-version", default=None, type=int)
    revise.add_argument("--reason", required=True)
    revise.add_argument("--created-utc", default=None)
    revise.add_argument("--controller-id", required=True)
    revise.set_defaults(handler=_revise)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(args, "ts") and args.ts is None:
        args.ts = _utc_now()
    if hasattr(args, "created_utc") and args.created_utc is None:
        args.created_utc = _utc_now()
    try:
        return int(args.handler(args))
    except (CampaignManifestError, TypeError, ValueError, OSError) as error:
        print(f"campaign_ctl: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
