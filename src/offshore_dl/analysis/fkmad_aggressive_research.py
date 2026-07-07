"""Rank aggressive FK-MAD 3W classification research options.

This module combines local evidence from G002-G007 with source-backed research
directions.  It does not add dependencies or implement speculative models; it
creates a dependency-gated research queue for later execution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path("reports/fkmad_improvement")

SOURCES: tuple[dict[str, str], ...] = (
    {
        "id": "fkmad",
        "title": "Fourier-KAN-Mamba: A Novel State-Space Equation Approach for Time-Series Anomaly Detection",
        "url": "https://arxiv.org/abs/2511.15083",
        "relevance": "Base architecture family: Fourier/KAN projection plus Mamba-style sequence modeling.",
    },
    {
        "id": "supcon",
        "title": "Supervised Contrastive Learning",
        "url": "https://arxiv.org/abs/2004.11362",
        "relevance": (
            "Motivates a supervised contrastive auxiliary loss over "
            "labels/embeddings; current SupCon evidence is invalid until "
            "rerun with explicit representation extraction."
        ),
    },
    {
        "id": "ts2vec",
        "title": "TS2Vec: Towards Universal Representation of Time Series",
        "url": "https://arxiv.org/abs/2106.10466",
        "relevance": "Hierarchical contrastive time-series representations for classification/forecasting/anomaly tasks.",
    },
    {
        "id": "tstcc",
        "title": "Self-supervised Contrastive Representation Learning for Semi-supervised Time-Series Classification",
        "url": "https://arxiv.org/abs/2208.06616",
        "relevance": "Temporal/contextual contrastive learning for time-series classification.",
    },
    {
        "id": "rankscl",
        "title": "Rank Supervised Contrastive Learning for Time Series Classification",
        "url": "https://arxiv.org/abs/2401.18057",
        "relevance": "Recent supervised contrastive adaptation specifically for time-series classification.",
    },
    {
        "id": "inceptiontime",
        "title": "InceptionTime: Finding AlexNet for Time Series Classification",
        "url": "https://arxiv.org/abs/1909.04939",
        "relevance": (
            "Strong time-series classification reference; this repository "
            "implements a single network rather than the paper's "
            "five-network ensemble."
        ),
    },
)


def build_report(
    *,
    fkmad_macro_f1: float = 0.9522824665859513,
    top_ensemble_macro_f1: float = 0.9690212257427209,
    normal_hydrate_errors: int = 407,
    ensemble_normal_hydrate_delta: int = -5,
) -> dict[str, Any]:
    """Build the aggressive research queue."""
    local_trigger = {
        "fk_mad_alone_macro_f1": fkmad_macro_f1,
        "top_fk_mad_containing_ensemble_macro_f1": top_ensemble_macro_f1,
        "ensemble_delta_vs_fkmad": top_ensemble_macro_f1 - fkmad_macro_f1,
        "fk_mad_normal_hydrate_errors": normal_hydrate_errors,
        "top_ensemble_normal_hydrate_delta": ensemble_normal_hydrate_delta,
        "interpretation": (
            "FK-MAD-alone remains below the strongest local FK-MAD-containing "
            "ensemble, so aggressive FK-MAD-alone research is justified if the "
            "target is to internalize complementary feature-family signal."
        ),
    }
    candidates = [
        {
            "rank": 1,
            "name": "dual_branch_fk_mad_raw_plus_preprocessed",
            "category": "architecture_adapter",
            "recommended_first": True,
            "dependencies": "none",
            "risk": "medium",
            "why": (
                "Local ensemble evidence indicates complementary statistical/wavelet "
                "views help. A dual branch can keep raw FK-MAD levels while adding "
                "G004 robust/delta views without changing the split protocol."
            ),
            "minimal_slice": (
                "Add a second input projection for transformed continuous-channel "
                "views, concatenate pooled embeddings, train with CE + existing "
                "macro-F1 checkpointing."
            ),
            "gate": "Proceed only if a synthetic forward-shape test and held-out JSON metadata remain split-safe.",
            "source_ids": ["fkmad"],
        },
        {
            "rank": 2,
            "name": "normalization_gate_ablation",
            "category": "normalization",
            "recommended_first": False,
            "dependencies": "none",
            "risk": "low_medium",
            "why": (
                "FK-MAD instance normalization may suppress absolute-level cues. "
                "A learnable or config-gated blend between raw, fold-normalized, "
                "and instance-normalized inputs is cheaper than a full rewrite."
            ),
            "minimal_slice": (
                "Expose `instance_norm_mode={on,off,gated}` for FK-MAD classification "
                "and validate no regression in existing forward tests."
            ),
            "gate": "Promote only if minority/boundary class F1 improves without broad class regressions.",
            "source_ids": ["fkmad"],
        },
        {
            "rank": 3,
            "name": "supcon_auxiliary_embedding_loss",
            "category": "loss_auxiliary",
            "recommended_first": False,
            "dependencies": "none",
            "risk": "medium",
            "why": (
                "Supervised contrastive learning can shape class clusters before "
                "the CE head; for 3W this targets high-confidence boundary errors. "
                "Current SupCon evidence is invalid until rerun with explicit "
                "representation extraction."
            ),
            "minimal_slice": (
                "Return pooled FK-MAD representations, add optional SupCon loss "
                "weighted 0.05-0.2 alongside CE, and keep CE as the "
                "primary/default loss."
            ),
            "gate": "Reject if batch composition lacks at least two samples per positive class or training becomes unstable.",
            "source_ids": ["supcon", "rankscl"],
        },
        {
            "rank": 4,
            "name": "pooling_and_sharpening_grid",
            "category": "architecture_ablation",
            "recommended_first": False,
            "dependencies": "none",
            "risk": "low_medium",
            "why": (
                "G006 already tunes `gamma_z_init`; a bounded grid over attention "
                "pooling variants and sharpening temperature can test whether the "
                "current pooling loses rare transient evidence."
            ),
            "minimal_slice": "Compare attention, mean+attention concat, and class-token pooling.",
            "gate": "Keep only variants that preserve output shape and improve worst-class F1.",
            "source_ids": ["fkmad"],
        },
        {
            "rank": 5,
            "name": "ts2vec_or_ts_tcc_pretraining",
            "category": "representation_pretraining",
            "recommended_first": False,
            "dependencies": "optional_external_or_local_reimplementation",
            "risk": "high",
            "why": (
                "TS2Vec/TS-TCC-style representation learning is source-backed for "
                "time-series classification, but it adds pretraining complexity and "
                "dependency/license review."
            ),
            "minimal_slice": (
                "No dependency adoption first: write an interface spike and compare "
                "frozen embeddings on a tiny synthetic protocol."
            ),
            "gate": "Adopt external code only after license, maintenance, and reproducibility review.",
            "source_ids": ["ts2vec", "tstcc"],
        },
        {
            "rank": 6,
            "name": "inceptiontime_reference_distillation",
            "category": "teacher_or_reference",
            "recommended_first": False,
            "dependencies": "none_if_using_existing_inception_time_path",
            "risk": "medium_high",
            "why": (
                "InceptionTime is a strong TSC reference and already appears as a "
                "raw 3W single-network model family; use it as a "
                "teacher/reference only after FK-MAD-alone slices are exhausted."
            ),
            "minimal_slice": "Use aligned probabilities as a distillation target; do not call it FK-MAD-alone.",
            "gate": "Requires explicit ensemble/distillation labeling and held-out validation.",
            "source_ids": ["inceptiontime"],
        },
    ]
    return {
        "report": "fkmad_aggressive_classification_research",
        "local_trigger": local_trigger,
        "sources": list(SOURCES),
        "candidates": candidates,
        "rejected_defaults": [
            {
                "name": "focal_loss_as_default",
                "reason": (
                    "G006 keeps CE as default; focal loss can over-focus noisy/hard "
                    "classes and should not be the default plateau-breaking move."
                ),
            },
            {
                "name": "forecasting_or_regression_fork",
                "reason": "User constraint: no forecasting fork and no protocol changes.",
            },
        ],
        "next_action": (
            "If G009/HPC resources are available, start with dual-branch FK-MAD "
            "or normalization-gate smoke tests before TS2Vec/SupCon dependency work."
        ),
    }


def write_report(
    report: dict[str, Any],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "fkmad_aggressive_research.json"
    md_path = out_dir / "fkmad_aggressive_research.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    md_path.write_text(render_markdown(report))
    return json_path, md_path


def render_markdown(report: dict[str, Any]) -> str:
    trigger = report["local_trigger"]
    lines = [
        "# FK-MAD aggressive classification research queue",
        "",
        "## Local trigger",
        "",
        (
            f"- FK-MAD-alone macro-F1: `{trigger['fk_mad_alone_macro_f1']:.6f}`; "
            f"top FK-MAD-containing ensemble macro-F1: "
            f"`{trigger['top_fk_mad_containing_ensemble_macro_f1']:.6f}` "
            f"(delta `{trigger['ensemble_delta_vs_fkmad']:+.6f}`)."
        ),
        f"- Normal↔Hydrate errors: `{trigger['fk_mad_normal_hydrate_errors']}` baseline; top ensemble delta `{trigger['top_ensemble_normal_hydrate_delta']:+d}`.",
        f"- Interpretation: {trigger['interpretation']}",
        "",
        "## Ranked candidates",
        "",
        "| Rank | Candidate | Dependencies | Risk | First? | Gate |",
        "|---:|---|---|---|---|---|",
    ]
    for candidate in report["candidates"]:
        lines.append(
            "| {rank} | {name} | {deps} | {risk} | {first} | {gate} |".format(
                rank=candidate["rank"],
                name=candidate["name"],
                deps=candidate["dependencies"],
                risk=candidate["risk"],
                first="yes" if candidate["recommended_first"] else "no",
                gate=candidate["gate"],
            )
        )
    lines.extend(["", "## Sources", ""])
    for source in report["sources"]:
        lines.append(f"- `{source['id']}`: [{source['title']}]({source['url']}) — {source['relevance']}")
    lines.extend(["", "## Rejected defaults", ""])
    for item in report["rejected_defaults"]:
        lines.append(f"- `{item['name']}`: {item['reason']}")
    lines.extend(["", f"Next action: {report['next_action']}", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args(argv)
    report = build_report()
    json_path, md_path = write_report(report, args.output_dir)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
