"""Generate a staged FK-MAD 3W HPO refinement manifest.

This report turns the FK-MAD search space into an explicit low-risk ladder:
optimizer/stability controls first, regularization/sharpening next, and only
then representation-capacity parameters.  It also records the guard that focal
loss is not part of the default FK-MAD refinement path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


DEFAULT_CONFIG = Path("configs/models/fkmad.yaml")
DEFAULT_OUTPUT_DIR = Path("reports/fkmad_improvement")


STAGE_ORDER: tuple[dict[str, Any], ...] = (
    {
        "stage": "S0_control_and_protocol",
        "params": ["checkpoint_metric", "checkpoint_mode", "loss_type"],
        "purpose": "Keep 3W selection aligned to macro-F1 and CE loss before tuning.",
    },
    {
        "stage": "S1_optimizer_and_stability",
        "params": ["lr", "weight_decay", "gradient_clip_val"],
        "purpose": "Reduce divergence/overfit risk before changing representation capacity.",
    },
    {
        "stage": "S2_regularization_and_sharpening",
        "params": ["dropout", "label_smoothing", "gamma_z_init"],
        "purpose": "Tune classification regularization and FK-MAD sharpening behavior.",
    },
    {
        "stage": "S3_fourier_mamba_capacity",
        "params": [
            "d_model",
            "d_state",
            "n_mamba_layers",
            "n_fourier_freqs",
            "fourier_rank",
        ],
        "purpose": "Adjust architecture width/depth only after stability controls exist.",
    },
)


def build_report(
    config_path: str | Path = DEFAULT_CONFIG,
    *,
    checkpoint_metric: str = "f1_macro",
    checkpoint_mode: str = "max",
) -> dict[str, Any]:
    """Build a staged HPO refinement report from FK-MAD config."""
    path = Path(config_path)
    cfg = OmegaConf.load(path)
    search_space = cfg.model.optuna_search_space
    search_container = OmegaConf.to_container(search_space, resolve=True)
    search = {key: dict(value) for key, value in search_container.items()}

    stages = []
    for stage in STAGE_ORDER:
        available = [param for param in stage["params"] if param in search]
        missing = [
            param
            for param in stage["params"]
            if param not in search and param not in {"checkpoint_metric", "checkpoint_mode", "loss_type"}
        ]
        stages.append(
            {
                **stage,
                "available_search_params": available,
                "missing_search_params": missing,
            }
        )

    default_loss = str(cfg.model.get("loss_type", "ce"))
    return {
        "report": "fkmad_hpo_refinement",
        "config_path": str(path),
        "selection_metric": checkpoint_metric,
        "checkpoint_mode": checkpoint_mode,
        "default_loss_type": default_loss,
        "avoid_focal_default": default_loss != "focal" and "loss_type" not in search,
        "search_space": search,
        "stages": stages,
        "guards": {
            "no_protocol_change": "Keep stratified-group holdout and macro-F1 selection unless a later story explicitly revises protocol.",
            "no_claim_before_validation": "Do not promote any tuning result before held-out validation.",
            "preprocessing_compatible": "3W ExperimentRunner HPO can now receive classification_preprocessing_profile for G004 profiles.",
        },
    }


def write_report(
    report: dict[str, Any],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "fkmad_hpo_refinement_plan.json"
    md_path = out_dir / "fkmad_hpo_refinement_plan.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    md_path.write_text(render_markdown(report))
    return json_path, md_path


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# FK-MAD 3W HPO refinement plan",
        "",
        f"- Config: `{report['config_path']}`",
        f"- Selection metric: `{report['selection_metric']}` ({report['checkpoint_mode']})",
        f"- Default loss: `{report['default_loss_type']}`",
        f"- Focal default avoided: `{report['avoid_focal_default']}`",
        "",
        "## Stages",
        "",
        "| Stage | Available search params | Purpose |",
        "|---|---|---|",
    ]
    for stage in report["stages"]:
        lines.append(
            "| {stage} | {params} | {purpose} |".format(
                stage=stage["stage"],
                params=", ".join(stage["available_search_params"]) or "n/a",
                purpose=stage["purpose"],
            )
        )
    lines.extend(
        [
            "",
            "## Guards",
            "",
            f"- {report['guards']['no_protocol_change']}",
            f"- {report['guards']['no_claim_before_validation']}",
            f"- {report['guards']['preprocessing_compatible']}",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args(argv)

    report = build_report(args.config)
    json_path, md_path = write_report(report, args.output_dir)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
