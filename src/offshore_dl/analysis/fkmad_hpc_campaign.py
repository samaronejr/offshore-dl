"""Prepare dry-run-only local 3W FK-MAD manifests; never calls sbatch or a cluster."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Final


Scalar = str | int | bool
Task = dict[str, Scalar]
CampaignValue = str | list[str] | dict[str, str] | list[Task]
Campaign = dict[str, CampaignValue]
Paths = dict[str, str]

DEFAULT_OUTPUT_DIR: Final = Path("reports/fkmad_improvement")
DEFAULT_PROFILE: Final = "A0_current_baseline"
A1_LABEL: Final = "FK-MAD A1 normalization-gate"
A1_NOTE: Final = (
    "A1 normalization-gate campaign: HPO search, not preprocessing profile, "
    "controls input_norm_mode; the preprocessing profile remains A0_current_baseline."
)
REJECTED_PROFILES: Final = {
    "robust_clip_scale": (
        "rejected_prior_candidate: robust_clip_scale already underperformed in prior full HPO "
        "and is not the A1 normalization-gate candidate."
    ),
}
TASK_FIELDNAMES: Final = "stage campaign_id model preprocessing_profile n_trials trial_folds final_eval expected_result manifest_path dry_run_command validation_command notes".split()


class RejectedProfileError(Exception):
    pass


def _profile_result_path(campaign_id: str, profile: str, model: str) -> str:
    base = Path("results/hpo/3w") / campaign_id
    if profile != DEFAULT_PROFILE:
        base = base / profile
    return str(base / f"{model}.json")


def _manifest_file_name(campaign_id: str, profile: str, model: str) -> str:
    return f"{campaign_id}_{profile}_{model}.txt"


def _normalize_profiles(profiles: tuple[str, ...]) -> tuple[str, ...]:
    normalized = [
        profile for value in profiles for profile in value.split(",") if profile
    ]
    return tuple(normalized or (DEFAULT_PROFILE,))


def _reject_prior_profiles(profiles: tuple[str, ...]) -> None:
    for profile in profiles:
        if profile in REJECTED_PROFILES:
            raise RejectedProfileError(f"{profile}: {REJECTED_PROFILES[profile]}")


def _stage_task(
    *,
    stage: str,
    campaign_id: str,
    model: str,
    profile: str,
    n_trials: int,
    trial_folds: int,
    final_eval: bool,
) -> Task:
    manifest_path = f"logs/{_manifest_file_name(campaign_id, profile, model)}"
    profile_env = (
        "" if profile == DEFAULT_PROFILE else f" PREPROCESSING_PROFILE={profile}"
    )
    return {
        "stage": stage,
        "campaign_id": campaign_id,
        "model": model,
        "preprocessing_profile": profile,
        "n_trials": n_trials,
        "trial_folds": trial_folds,
        "final_eval": final_eval,
        "expected_result": _profile_result_path(campaign_id, profile, model),
        "manifest_path": manifest_path,
        "dry_run_command": (
            f"DRY_RUN=1 CAMPAIGN_ID={campaign_id}{profile_env} "
            f"N_TRIALS={n_trials} TRIAL_FOLDS={trial_folds} "
            f"FINAL_EVAL={1 if final_eval else 0} MANIFEST={manifest_path} "
            "bash scripts/submit_hpo_3w_array.sh"
        ),
        "validation_command": (
            "python scripts/validate_hpo_3w_results.py "
            f"--campaign-id {campaign_id} --output-dir results/hpo --models {model}"
            f"{'' if profile == DEFAULT_PROFILE else f' --preprocessing-profile {profile}'} --require-best-param input_norm_mode --write-summary"
        ),
        "notes": A1_NOTE,
    }


def build_campaign(
    *,
    campaign_id: str | None = None,
    smoke_campaign_id: str | None = None,
    full_campaign_id: str | None = None,
    confirm_campaign_id: str | None = None,
    model: str = "fkmad",
    profiles: tuple[str, ...] = (DEFAULT_PROFILE,),
    smoke_trials: int = 2,
    full_trials: int = 30,
    smoke_final_eval: bool = True,
) -> Campaign:
    campaign = campaign_id or f"fkmad-improvement-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    normalized_profiles = _normalize_profiles(profiles)
    _reject_prior_profiles(normalized_profiles)
    smoke_campaign = smoke_campaign_id or f"{campaign}-smoke"
    full_campaign = full_campaign_id or f"{campaign}-full"
    confirm_campaign = confirm_campaign_id or f"{campaign}-confirm"
    tasks = [
        _stage_task(
            stage=stage,
            campaign_id=stage_campaign,
            model=model,
            profile=profile,
            n_trials=trials,
            trial_folds=folds,
            final_eval=final_eval,
        )
        for profile in normalized_profiles
        for stage, stage_campaign, trials, folds, final_eval in (
            ("smoke", smoke_campaign, smoke_trials, 2, smoke_final_eval),
            ("full_validation", full_campaign, full_trials, 5, True),
        )
    ]
    return {
        "report": "fkmad_hpc_campaign",
        "campaign_id": campaign,
        "smoke_campaign_id": smoke_campaign,
        "full_campaign_id": full_campaign,
        "confirm_campaign_id": confirm_campaign,
        "model": model,
        "profiles": list(normalized_profiles),
        "a1_label": A1_LABEL,
        "a1_note": A1_NOTE,
        "submission_policy": {
            "remote_submission": "not_performed",
            "reason": (
                "HPC submission is external/credential-gated; this story prepares dry-run "
                "commands and validators only."
            ),
            "result_acceptance": (
                "No JSON is accepted unless validate_hpo_3w_results.py passes with held-out "
                "f1_macro, cv_aggregate, split metadata, and A1 input_norm_mode metadata."
            ),
        },
        "tasks": tasks,
    }


def write_campaign_files(
    campaign: Campaign,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    log_dir: str | Path = Path("logs"),
) -> Paths:
    out_dir = Path(output_dir)
    logs = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "fkmad_hpc_campaign.json"
    md_path = out_dir / "fkmad_hpc_campaign.md"
    tsv_path = logs / f"{campaign['campaign_id']}_manifest.tsv"
    json_path.write_text(json.dumps(campaign, indent=2, sort_keys=True))
    md_path.write_text(render_markdown(campaign))
    with tsv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=TASK_FIELDNAMES)
        writer.writeheader()
        writer.writerows(campaign["tasks"])
    paths = {"json": str(json_path), "markdown": str(md_path), "tsv": str(tsv_path)}
    for task in campaign["tasks"]:
        profile = str(task["preprocessing_profile"])
        stage = str(task["stage"])
        model = str(task["model"])
        manifest_path = logs / _manifest_file_name(
            str(task["campaign_id"]), profile, model
        )
        manifest_path.write_text(f"{model}\n")
        paths[f"manifest_{stage}_{profile}"] = str(manifest_path)
    latest_path = logs / "latest_fkmad_improvement_hpc_manifest.txt"
    latest_path.write_text(str(tsv_path))
    paths["latest_pointer"] = str(latest_path)
    return paths


def render_markdown(campaign: Campaign) -> str:
    lines = [
        "# FK-MAD A1 normalization-gate HPC campaign preflight",
        "",
        f"- Label: {campaign['a1_label']}",
        f"- Base campaign: `{campaign['campaign_id']}`",
        f"- Smoke campaign: `{campaign['smoke_campaign_id']}`",
        f"- Full campaign: `{campaign['full_campaign_id']}`",
        f"- Confirm campaign: `{campaign['confirm_campaign_id']}`",
        f"- Model: `{campaign['model']}`",
        f"- Profiles: `{', '.join(campaign['profiles'])}`",
        f"- A1 note: {campaign['a1_note']}",
        f"- Remote submission: `{campaign['submission_policy']['remote_submission']}`",
        f"- Reason: {campaign['submission_policy']['reason']}",
        f"- Acceptance: {campaign['submission_policy']['result_acceptance']}",
        "",
        "## Tasks",
        "",
        "| Stage | Campaign | Profile | Trials | Folds | Final eval | Expected result |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for task in campaign["tasks"]:
        lines.append(
            "| {stage} | `{campaign}` | {profile} | {trials} | {folds} | {final} | `{result}` |".format(
                stage=task["stage"],
                campaign=task["campaign_id"],
                profile=task["preprocessing_profile"],
                trials=task["n_trials"],
                folds=task["trial_folds"],
                final="yes" if task["final_eval"] else "no",
                result=task["expected_result"],
            )
        )
    lines.extend(["", "## Dry-run commands", ""])
    lines.extend(f"- `{task['dry_run_command']}`" for task in campaign["tasks"])
    lines.extend(["", "## Validation commands", ""])
    lines.extend(f"- `{task['validation_command']}`" for task in campaign["tasks"])
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "--campaign-id",
        "--smoke-campaign-id",
        "--full-campaign-id",
        "--confirm-campaign-id",
    ):
        parser.add_argument(flag, default=None)
    parser.add_argument("--model", default="fkmad")
    parser.add_argument("--profiles", nargs="+", default=[DEFAULT_PROFILE])
    parser.add_argument("--smoke-trials", type=int, default=2)
    parser.add_argument("--full-trials", type=int, default=30)
    parser.add_argument("--smoke-final-eval", type=int, choices=(0, 1), default=1)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args(argv)
    try:
        campaign = build_campaign(
            campaign_id=args.campaign_id,
            smoke_campaign_id=args.smoke_campaign_id,
            full_campaign_id=args.full_campaign_id,
            confirm_campaign_id=args.confirm_campaign_id,
            model=args.model,
            profiles=tuple(args.profiles),
            smoke_trials=args.smoke_trials,
            full_trials=args.full_trials,
            smoke_final_eval=bool(args.smoke_final_eval),
        )
    except RejectedProfileError as exc:
        parser.error(str(exc))
    paths = write_campaign_files(
        campaign, output_dir=args.output_dir, log_dir=args.log_dir
    )
    print(json.dumps(paths, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
