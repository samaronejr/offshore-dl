"""Validate and inventory local FK-MAD/3W classification baseline artifacts.

This module is intentionally conservative: an artifact is accepted as a direct
held-out baseline only when it has non-empty held-out classification metrics,
non-empty CV aggregate metrics, and split metadata. Partial HPO JSONs with tuned
params but no final evaluation are rejected as baselines.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_SPLIT_KEYS = ("n_train", "n_test", "n_cv_folds")
DEFAULT_OUTPUT_DIR = Path("reports/fkmad_improvement")


@dataclass(frozen=True)
class ArtifactCandidate:
    """Known local artifact candidate for the FK-MAD 3W campaign."""

    name: str
    path: Path
    family: str
    claim_scope: str
    notes: str = ""
    nested_key: str | None = None


CANDIDATES: tuple[ArtifactCandidate, ...] = (
    ArtifactCandidate(
        name="fkmad_feature_pre_fix",
        path=Path("results/pre_fix/fkmad/3w.json"),
        family="FK-MAD feature-path",
        claim_scope="trusted_local_historical_feature_path",
        notes="Local pre-fix production artifact with held-out predictions/probabilities.",
    ),
    ArtifactCandidate(
        name="fkmad_hpo_partial_pre_fix",
        path=Path("results/pre_fix/hpo/3w/fkmad.json"),
        family="FK-MAD HPO",
        claim_scope="invalid_partial_hpo",
        notes="Historical partial HPO artifact; reject unless final test/CV metrics exist.",
    ),
    ArtifactCandidate(
        name="fkmad_summary_pre_fix",
        path=Path("results/pre_fix/summary_production_3w_features.json"),
        family="FK-MAD feature-path summary",
        claim_scope="summary_mirror",
        notes="Summary mirror of the local pre-fix FK-MAD production artifact.",
        nested_key="fkmad",
    ),
    ArtifactCandidate(
        name="random_forest_feature_pre_fix",
        path=Path("results/pre_fix/random_forest/3w.json"),
        family="Random Forest feature-path",
        claim_scope="trusted_local_plateau_reference",
        notes="Strong feature-path plateau reference, not FK-MAD-alone.",
    ),
    ArtifactCandidate(
        name="wavelet_rf_pre_fix",
        path=Path("results/pre_fix/wavelet_rf/3w.json"),
        family="Wavelet RF follow-up",
        claim_scope="trusted_stage2_followup_reference",
        notes="Wavelet feature-family follow-up; keep separate from Stage 1 standard claims.",
    ),
    ArtifactCandidate(
        name="wavelet_deeponet_pre_fix",
        path=Path("results/pre_fix/wavelet_deeponet/3w.json"),
        family="Wavelet DeepONet follow-up",
        claim_scope="trusted_stage2_followup_reference",
        notes="Wavelet feature-family follow-up; keep separate from Stage 1 standard claims.",
    ),
    ArtifactCandidate(
        name="tirex_3w_nested_pre_fix",
        path=Path("results/pre_fix/tirex_3w_nested.json"),
        family="TiRex embeddings + RF",
        claim_scope="trusted_foundation_model_reference",
        notes="Foundation-model classifier reference, not FK-MAD-alone.",
    ),
    ArtifactCandidate(
        name="majority_baseline_pre_fix",
        path=Path("results/pre_fix/baselines/3w_majority_baseline.json"),
        family="Majority baseline",
        claim_scope="cv_baseline_context_only",
        notes="CV aggregate only; useful sanity baseline but not direct held-out FK-MAD comparison.",
    ),
)


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def nonempty_mapping(value: Any) -> bool:
    return isinstance(value, dict) and bool(value)


def split_metadata(data: dict[str, Any]) -> dict[str, Any]:
    meta = data.get("split_metadata")
    if nonempty_mapping(meta):
        return {k: meta.get(k) for k in REQUIRED_SPLIT_KEYS if meta.get(k) is not None}
    return {k: data.get(k) for k in REQUIRED_SPLIT_KEYS if data.get(k) is not None}


def sequence_len(data: dict[str, Any], key: str) -> int | None:
    value = data.get(key)
    if isinstance(value, list):
        return len(value)
    return None


def validate_direct_heldout(data: dict[str, Any] | None) -> tuple[bool, list[str]]:
    if data is None:
        return False, ["missing_or_invalid_json"]

    reasons: list[str] = []
    metrics = data.get("test_metrics")
    if not nonempty_mapping(metrics):
        reasons.append("missing_test_metrics")
    elif metrics.get("f1_macro") is None:
        reasons.append("missing_test_metrics.f1_macro")

    if not nonempty_mapping(data.get("cv_aggregate")):
        reasons.append("missing_cv_aggregate")

    meta = split_metadata(data)
    for key in REQUIRED_SPLIT_KEYS:
        if meta.get(key) is None:
            reasons.append(f"missing_split_metadata.{key}")

    n_test = meta.get("n_test")
    for key in ("test_predictions", "test_targets"):
        n = sequence_len(data, key)
        if n is not None and n_test is not None and n != n_test:
            reasons.append(f"{key}_length_{n}_does_not_match_n_test_{n_test}")

    if data.get("status") == "error":
        reasons.append("status_error")

    return not reasons, reasons


def evaluate_candidate(candidate: ArtifactCandidate) -> dict[str, Any]:
    raw = load_json(candidate.path)
    payload = raw.get(candidate.nested_key, {}) if raw and candidate.nested_key else raw
    valid, reasons = validate_direct_heldout(payload if isinstance(payload, dict) else None)
    metrics = payload.get("test_metrics", {}) if isinstance(payload, dict) else {}
    cv = payload.get("cv_aggregate", {}) if isinstance(payload, dict) else {}
    meta = split_metadata(payload) if isinstance(payload, dict) else {}

    if candidate.claim_scope == "cv_baseline_context_only":
        valid = False
        if "cv_only_context" not in reasons:
            reasons.append("cv_only_context")

    return {
        "name": candidate.name,
        "path": str(candidate.path),
        "exists": candidate.path.exists(),
        "family": candidate.family,
        "claim_scope": candidate.claim_scope,
        "valid_direct_heldout_baseline": valid,
        "reasons": reasons,
        "notes": candidate.notes,
        "test_f1_macro": metrics.get("f1_macro"),
        "test_accuracy": metrics.get("accuracy"),
        "test_auc_pr": metrics.get("auc_pr"),
        "cv_f1_macro_mean": cv.get("f1_macro_mean"),
        "cv_f1_macro_std": cv.get("f1_macro_std"),
        "n_train": meta.get("n_train"),
        "n_test": meta.get("n_test"),
        "n_cv_folds": meta.get("n_cv_folds"),
        "has_predictions": sequence_len(payload, "test_predictions") if isinstance(payload, dict) else None,
        "has_probabilities": sequence_len(payload, "test_probabilities") if isinstance(payload, dict) else None,
        "has_targets": sequence_len(payload, "test_targets") if isinstance(payload, dict) else None,
    }


def build_inventory() -> dict[str, Any]:
    rows = [evaluate_candidate(candidate) for candidate in CANDIDATES]
    trusted = [row for row in rows if row["valid_direct_heldout_baseline"]]
    fkmad_trusted = [row for row in trusted if row["name"].startswith("fkmad_")]
    return {
        "dataset": "3w",
        "task": "classification",
        "primary_metric": "macro_f1",
        "non_goals": [
            "no forecasting/regression FK-MAD fork",
            "no benchmark protocol drift",
            "no headline claims before held-out validation",
        ],
        "trusted_local_fkmad_baselines": fkmad_trusted,
        "trusted_local_references": trusted,
        "artifacts": rows,
        "known_external_gap": (
            "README references results/hpo/3w/3w-hpo-latest-20260510T180941Z/summary.json, "
            "but that directory is not present in the local checkout inspected by this script."
        ),
    }


def fmt_float(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.6f}"
    return "-"


def write_markdown(inventory: dict[str, Any], path: Path) -> None:
    rows = inventory["artifacts"]
    lines = [
        "# FK-MAD 3W Baseline Inventory",
        "",
        "This inventory is generated by `python -m offshore_dl.analysis.fkmad_3w_inventory`.",
        "It is conservative: direct baselines require held-out `test_metrics.f1_macro`, non-empty `cv_aggregate`, and split metadata.",
        "",
        "## Non-goals preserved",
        "",
    ]
    for item in inventory["non_goals"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Trusted local FK-MAD baseline", ""])
    fkmad_rows = inventory["trusted_local_fkmad_baselines"]
    if not fkmad_rows:
        lines.append("No trusted local FK-MAD held-out baseline found.")
    else:
        for row in fkmad_rows:
            lines.append(
                f"- `{row['name']}`: macro-F1 {fmt_float(row['test_f1_macro'])}, "
                f"accuracy {fmt_float(row['test_accuracy'])}, path `{row['path']}`."
            )
    lines.extend(
        [
            "",
            "## Inventory table",
            "",
            "| Artifact | Scope | Valid direct held-out? | Test macro-F1 | Accuracy | CV macro-F1 mean | n_test | Reasons/notes |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        reasons = ", ".join(row["reasons"]) if row["reasons"] else "ok"
        lines.append(
            f"| `{row['name']}` | {row['claim_scope']} | {str(row['valid_direct_heldout_baseline']).lower()} | "
            f"{fmt_float(row['test_f1_macro'])} | {fmt_float(row['test_accuracy'])} | "
            f"{fmt_float(row['cv_f1_macro_mean'])} | {row['n_test'] or '-'} | {reasons}; {row['notes']} |"
        )
    lines.extend(
        [
            "",
            "## Known external/local gap",
            "",
            inventory["known_external_gap"],
            "",
            "## Baseline decision",
            "",
            "Use `fkmad_feature_pre_fix` as the trusted local FK-MAD comparison anchor until the README-referenced Stage 1 HPO campaign artifact is synced or reproduced. Reject `fkmad_hpo_partial_pre_fix` as a baseline because it lacks held-out test metrics and CV aggregate metrics.",
            "",
            "Stage 2/follow-up references such as `wavelet_rf_pre_fix` are valid evidence, but must stay labeled as follow-up references rather than replacement Stage 1 claims.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def write_inventory(output_dir: Path, json_name: str, markdown_name: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory = build_inventory()
    json_path = output_dir / json_name
    md_path = output_dir / markdown_name
    json_path.write_text(json.dumps(inventory, indent=2, sort_keys=True))
    write_markdown(inventory, md_path)
    inventory["json_path"] = str(json_path)
    inventory["markdown_path"] = str(md_path)
    return inventory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--json-out", default="baseline_inventory.json")
    parser.add_argument("--markdown-out", default="baseline_inventory.md")
    args = parser.parse_args(argv)

    inventory = write_inventory(Path(args.output_dir), args.json_out, args.markdown_out)
    print(f"Inventory JSON: {inventory['json_path']}")
    print(f"Inventory Markdown: {inventory['markdown_path']}")
    trusted = inventory["trusted_local_fkmad_baselines"]
    if trusted:
        best = max(trusted, key=lambda row: row.get("test_f1_macro") or float("-inf"))
        print(
            "Trusted local FK-MAD baseline: "
            f"{best['name']} f1_macro={fmt_float(best['test_f1_macro'])} path={best['path']}"
        )
    else:
        print("Trusted local FK-MAD baseline: none")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
