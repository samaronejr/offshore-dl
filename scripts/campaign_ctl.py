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


def _print_json(value: object) -> None:
    print(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


def _read_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _receipt_hash(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"sha256:{digest}"


def _load_authority(args: argparse.Namespace) -> CampaignManifest:
    return CampaignManifest.load(args.campaign_dir)


def _plan(args: argparse.Namespace) -> int:
    spec = _read_object(args.spec)
    header = spec.get("header")
    jobs = spec.get("jobs")
    if not isinstance(header, dict) or not isinstance(jobs, list) or not all(
        isinstance(job, dict) for job in jobs
    ):
        raise ValueError("plan spec requires object header and object-list jobs")
    authority = CampaignManifest.create(args.campaign_dir, header, jobs)
    _print_json(
        {
            "campaign_dir": str(authority.campaign_dir),
            "content_hash": authority.content_hash,
            "job_count": len(jobs),
        }
    )
    return 0


def _submit(args: argparse.Namespace) -> int:
    authority = _load_authority(args)
    reason: dict[str, object] = {
        "code": "submitted",
        "text": args.reason,
    }
    if args.slurm_job_id is not None:
        reason["slurm_job_id"] = args.slurm_job_id
    state = authority.transition(
        args.job_id,
        "submitted",
        actor=args.actor,
        reason=reason,
        evidence_hash=args.evidence_hash,
        ts=args.ts,
    )
    _print_json(state)
    return 0


def _reconcile(args: argparse.Namespace) -> int:
    report = _load_authority(args).reconcile(
        live_job_ids=set(args.live_job_id),
        receipts_dir=args.receipts_dir,
        actor=args.actor,
        ts=args.ts,
    )
    _print_json(report)
    return 0


def _validate(args: argparse.Namespace) -> int:
    receipt = load_validator_receipt(args.receipt)
    if receipt.get("job_id") != args.job_id or receipt.get("verdict") != args.verdict:
        raise ValueError("validator receipt job_id/verdict does not match command")
    reason_code = (
        "validator_accept"
        if args.verdict == "validated"
        else f"validator_reject({args.rule})"
    )
    state = _load_authority(args).validator_verdict(
        args.job_id,
        verdict=args.verdict,
        receipt_hash=_receipt_hash(args.receipt),
        actor=args.actor,
        reason={"code": reason_code, "text": args.reason},
        ts=args.ts,
    )
    _print_json(state)
    return 0


def _status(args: argparse.Namespace) -> int:
    authority = _load_authority(args)
    payload: object = authority.validated_jobs() if args.validated_only else authority.state()
    _print_json(payload)
    return 0


def _retry(args: argparse.Namespace) -> int:
    row = _load_authority(args).retry(
        args.job_id,
        actor=args.actor,
        reason={"code": "retry_authorized", "text": args.reason},
        ts=args.ts,
    )
    _print_json(row)
    return 0


def _exclude(args: argparse.Namespace) -> int:
    state = _load_authority(args).transition(
        args.job_id,
        "excluded_by_contract",
        actor=args.actor,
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
        for job_id in error.offending_cells:
            print(job_id, file=sys.stderr)
        return 2
    _print_json(state)
    return 0


def _add_campaign_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("campaign_dir", type=Path)


def _add_provenance(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--actor", default="campaign_ctl")
    parser.add_argument("--ts", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage an rrv1 schema-v1 campaign manifest authority."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="Create an immutable campaign plan")
    _add_campaign_dir(plan)
    plan.add_argument("--spec", type=Path, required=True)
    plan.set_defaults(handler=_plan)

    submit = subparsers.add_parser(
        "submit",
        help="Record an externally submitted job without invoking a scheduler",
    )
    _add_campaign_dir(submit)
    submit.add_argument("job_id")
    submit.add_argument("--slurm-job-id")
    submit.add_argument("--evidence-hash")
    submit.add_argument("--reason", default="submission recorded")
    _add_provenance(submit)
    submit.set_defaults(handler=_submit)

    reconcile = subparsers.add_parser(
        "reconcile", help="Rebuild state and classify orphaned running jobs"
    )
    _add_campaign_dir(reconcile)
    reconcile.add_argument("--live-job-id", action="append", default=[])
    reconcile.add_argument("--receipts-dir", type=Path)
    _add_provenance(reconcile)
    reconcile.set_defaults(handler=_reconcile)

    validate = subparsers.add_parser(
        "validate", help="Record one explicit validator verdict"
    )
    _add_campaign_dir(validate)
    validate.add_argument("job_id")
    validate.add_argument("--verdict", choices=("validated", "invalid"), required=True)
    validate.add_argument("--receipt", type=Path, required=True)
    validate.add_argument("--rule", default="unspecified_rule")
    validate.add_argument("--reason", default="validator receipt recorded")
    _add_provenance(validate)
    validate.set_defaults(handler=_validate)

    status = subparsers.add_parser("status", help="Print the regenerable state view")
    _add_campaign_dir(status)
    status.add_argument("--validated-only", action="store_true")
    status.set_defaults(handler=_status)

    retry = subparsers.add_parser("retry", help="Plan a new attempt for a failed job")
    _add_campaign_dir(retry)
    retry.add_argument("job_id")
    retry.add_argument("--reason", default="retry authorized")
    _add_provenance(retry)
    retry.set_defaults(handler=_retry)

    exclude = subparsers.add_parser(
        "exclude", help="Exclude a planned job under an explicit contract reason"
    )
    _add_campaign_dir(exclude)
    exclude.add_argument("job_id")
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
    _add_provenance(exclude)
    exclude.set_defaults(handler=_exclude)

    freeze = subparsers.add_parser("freeze", help="Fail closed unless every cell is terminal")
    _add_campaign_dir(freeze)
    freeze.set_defaults(handler=_freeze)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(args, "ts") and args.ts is None:
        args.ts = _utc_now()
    try:
        return int(args.handler(args))
    except (CampaignManifestError, ValueError, OSError) as error:
        print(f"campaign_ctl: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
