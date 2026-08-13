#!/usr/bin/env python3
"""Apply FKM-AD HPO best params to YAML config + production script, then re-run production.

Usage:
    python scripts/_apply_fkmad_hpo_and_rerun.py [--dry-run] [--device cuda]

Reads results/hpo/3w/fkmad.json, updates:
  1. configs/models/fkmad.yaml — architecture + training.lr (K015)
  2. scripts/run_production_3w_features.py — MODELS["fkmad"]["overrides"]
Then runs: python scripts/run_production_3w_features.py --models fkmad fkmad_raw --device <device>
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    parse_json_value,
)
from offshore_dl.training.hpo_artifact_writer import existing_claim_grade_path
from offshore_dl.training.hpo_result_schema import (
    ClaimGradeHpoResult,
    ResultContractError,
    assess_hpo_model_result,
)


def _load_claim_grade_result(path: Path) -> ClaimGradeHpoResult | None:
    try:
        raw = parse_json_value(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        print(f"ERROR: invalid HPO JSON: {path}: {error}", file=sys.stderr)
        return None
    assessment = assess_hpo_model_result(raw, dataset="3w")
    if isinstance(assessment, ClaimGradeHpoResult):
        return assessment
    detail = ",".join(
        f"{issue.code}:{issue.field}" for issue in assessment.issues
    )
    print(f"ERROR: HPO artifact is not claim-grade: {path}: {detail}", file=sys.stderr)
    return None


def _numeric_param(params: JsonObject, name: str) -> int | float:
    value = params.get(name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ResultContractError(
            "invalid_best_param", f"hpo.best_params.{name}", "expected numeric value"
        )
    return value


class _Args(argparse.Namespace):
    dry_run: bool = False
    device: str = "cuda"
    skip_rerun: bool = False


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply FKM-AD HPO results and re-run production")
    _ = parser.add_argument("--dry-run", action="store_true", help="Print changes without applying")
    _ = parser.add_argument("--device", default="cuda", help="Device for production run")
    _ = parser.add_argument("--skip-rerun", action="store_true", help="Only apply config, skip production run")
    args = _Args()
    _ = parser.parse_args(namespace=args)

    hpo_path = Path("results/hpo/3w/fkmad.json")
    yaml_path = Path("configs/models/fkmad.yaml")
    script_path = Path("scripts/run_production_3w_features.py")

    # ── 1. Read HPO results ──
    claim_path = existing_claim_grade_path(hpo_path, "3w")
    if claim_path is None:
        print(f"ERROR: no claim-grade HPO artifact for {hpo_path}", file=sys.stderr)
        return 1

    assessment = _load_claim_grade_result(claim_path)
    if assessment is None:
        return 1
    bp = assessment.best_params
    print(f"HPO best params: {json.dumps(bp, indent=2)}")
    print(f"HPO best value (f1_macro): {assessment.best_value:.4f}")
    print(f"HPO trials completed: {assessment.trial_count}")

    # ── 2. Update YAML config ──
    yaml_text = yaml_path.read_text()

    # Architecture params to update in YAML
    new_yaml = yaml_text
    for param in (
        "d_model",
        "d_state",
        "n_fourier_freqs",
        "fourier_rank",
        "n_mamba_layers",
    ):
        if param in bp:
            val = int(_numeric_param(bp, param))
            # Match "    param: value" pattern in YAML
            pattern = rf"^(\s+{param}:\s*).*$"
            replacement = rf"\g<1>{val}"
            new_yaml = re.sub(pattern, replacement, new_yaml, flags=re.MULTILINE)
            print(f"  YAML {param}: {val}")
    for param in ("dropout", "gamma_z_init"):
        if param in bp:
            val = float(_numeric_param(bp, param))
            pattern = rf"^(\s+{param}:\s*).*$"
            new_yaml = re.sub(
                pattern,
                rf"\g<1>{val}",
                new_yaml,
                flags=re.MULTILINE,
            )
            print(f"  YAML {param}: {val}")

    # Training lr — MUST be in YAML per K015
    if "lr" in bp:
        lr_val = float(_numeric_param(bp, "lr"))
        pattern = r"^(\s+lr:\s*).*$"
        # Use scientific notation for small values
        if lr_val < 0.001:
            lr_str = f"{lr_val:.10e}"
        else:
            lr_str = f"{lr_val}"
        new_yaml = re.sub(pattern, rf"\g<1>{lr_str}", new_yaml, count=1, flags=re.MULTILINE)
        print(f"  YAML training.lr: {lr_str} (K015 — MUST be in YAML)")

    if args.dry_run:
        print("\n--- YAML (dry-run) ---")
        print(new_yaml)
    else:
        _ = yaml_path.write_text(new_yaml)
        print(f"\n✓ Updated {yaml_path}")

    # ── 3. Update production script overrides ──
    script_text = script_path.read_text()

    # Build the new overrides dict string
    override_params: dict[str, int | float] = {}
    for p in ["d_model", "n_mamba_layers", "dropout"]:
        if p in bp:
            override_params[p] = _numeric_param(bp, p)
    # Also include d_state, n_fourier_freqs, fourier_rank, gamma_z_init if present
    for p in ["d_state", "n_fourier_freqs", "fourier_rank", "gamma_z_init"]:
        if p in bp:
            override_params[p] = _numeric_param(bp, p)

    # Format the overrides dict
    override_lines: list[str] = []
    for k, v in override_params.items():
        if isinstance(v, float):
            override_lines.append(f'            "{k}": {v},')
        else:
            override_lines.append(f'            "{k}": {v},')

    overrides_block = "{\n" + "\n".join(override_lines) + "\n        }"

    # Replace the overrides dict in MODELS["fkmad"]
    # Pattern: "overrides": { ... },  (possibly multiline)
    pattern = r'("overrides":\s*\{)[^}]*(\})'
    # Find the fkmad MODELS block and replace overrides within it
    # More targeted: find MODELS["fkmad"] section
    fkmad_section = re.search(
        r'(MODELS\["fkmad"\]\s*=\s*\{.*?"overrides":\s*)\{[^}]*\}',
        script_text,
        re.DOTALL,
    )
    if fkmad_section:
        new_script = (
            script_text[:fkmad_section.start(1)]
            + fkmad_section.group(1)
            + overrides_block
            + script_text[fkmad_section.end():]
        )
        if args.dry_run:
            # Show just the changed region
            new_section = re.search(
                r'MODELS\["fkmad"\]\s*=\s*\{.*?\}.*?\}',
                new_script,
                re.DOTALL,
            )
            if new_section:
                print("\n--- Script overrides (dry-run) ---")
                print(new_section.group(0))
        else:
            _ = script_path.write_text(new_script)
            print(f"✓ Updated {script_path} MODELS['fkmad']['overrides']")
    else:
        print("WARNING: Could not find MODELS['fkmad'] overrides block in script", file=sys.stderr)

    # ── 4. Run production ──
    if args.skip_rerun:
        print("\n--skip-rerun: skipping production run")
        return 0

    if args.dry_run:
        print(f"\nDry-run: would run: python scripts/run_production_3w_features.py --models fkmad fkmad_raw --device {args.device}")
        return 0

    print(f"\n{'='*60}")
    print(f"Running production: fkmad + fkmad_raw on {args.device}")
    print(f"{'='*60}")
    cmd = [
        sys.executable, "scripts/run_production_3w_features.py",
        "--models", "fkmad", "fkmad_raw",
        "--device", args.device,
    ]
    result = subprocess.run(cmd)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
