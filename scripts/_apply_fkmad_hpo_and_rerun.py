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
from offshore_dl.training.hpo_apply_input import (
    prepare_exact_model_overrides,
    validate_exact_apply_result,
)
from offshore_dl.training.hpo_result_schema import (
    ClaimGradeHpoResult,
    ResultContractError,
    assess_hpo_model_result,
)


def _load_claim_grade_result(path: Path, *, exact: bool = False) -> ClaimGradeHpoResult | None:
    try:
        raw = parse_json_value(
            path.read_bytes().decode("utf-8") if exact else path.read_text()
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        print(f"ERROR: invalid HPO JSON: {path}: {error}", file=sys.stderr)
        return None
    assessment = assess_hpo_model_result(raw, dataset="3w")
    if isinstance(assessment, ClaimGradeHpoResult):
        if exact:
            try:
                validate_exact_apply_result(assessment, "fkmad", path)
            except ResultContractError as error:
                print(f"ERROR: invalid exact HPO artifact: {path}: {error}", file=sys.stderr)
                return None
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


def _yaml_param_pattern(section: str, param: str) -> str:
    # Model configs use two-space indentation. Retain the ancestor prefix
    # so only the scalar under model.<section> changes.
    return (
        r"(^model:[^\n]*\n"
        r"(?:(?: +[^\n]*)?\n)*?"
        rf"  {section}:[^\n]*\n"
        r"(?:(?: {4,}[^\n]*)?\n)*?"
        rf"    {param}:[ \t]*)[^\n]*$"
    )


class _Args(argparse.Namespace):
    dry_run: bool = False
    device: str = "cuda"
    skip_rerun: bool = False
    hpo_artifact: Path | None = None


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply FKM-AD HPO results and re-run production")
    _ = parser.add_argument("--dry-run", action="store_true", help="Print changes without applying")
    _ = parser.add_argument("--device", default="cuda", help="Device for production run")
    _ = parser.add_argument("--skip-rerun", action="store_true", help="Only apply config, skip production run")
    _ = parser.add_argument(
        "--hpo-artifact", type=Path,
        help="Validate and apply exactly this artifact, without discovery or authority repair",
    )
    args = _Args()
    _ = parser.parse_args(namespace=args)

    hpo_path = Path("results/hpo/3w/fkmad.json")
    yaml_path = Path("configs/models/fkmad.yaml")
    script_path = Path("scripts/run_production_3w_features.py")

    # ── 1. Read HPO results ──
    claim_path = (
        args.hpo_artifact
        if args.hpo_artifact is not None
        else existing_claim_grade_path(hpo_path, "3w")
    )
    if claim_path is None:
        print(f"ERROR: no claim-grade HPO artifact for {hpo_path}", file=sys.stderr)
        return 1

    assessment = _load_claim_grade_result(claim_path, exact=args.hpo_artifact is not None)
    if assessment is None:
        return 1
    bp = assessment.best_params
    print(f"HPO best params: {json.dumps(bp, indent=2)}")
    print(f"HPO best value (f1_macro): {assessment.best_value:.4f}")
    print(f"HPO trials completed: {assessment.trial_count}")

    # ── 2. Update YAML config ──
    yaml_text = yaml_path.read_text()
    if args.hpo_artifact is not None:
        for param in bp:
            section = "training" if param == "lr" else "architecture"
            if re.search(_yaml_param_pattern(section, param), yaml_text, re.MULTILINE) is None:
                print(f"ERROR: exact HPO parameter has no target: model.{section}.{param}", file=sys.stderr)
                return 1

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
            pattern = _yaml_param_pattern("architecture", param)
            replacement = rf"\g<1>{val}"
            new_yaml = re.sub(pattern, replacement, new_yaml, flags=re.MULTILINE)
            print(f"  YAML {param}: {val}")
    for param in ("dropout", "gamma_z_init"):
        if param in bp:
            val = float(_numeric_param(bp, param))
            pattern = _yaml_param_pattern("architecture", param)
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
        pattern = _yaml_param_pattern("training", "lr")
        # Use scientific notation for small values
        if lr_val < 0.001:
            lr_str = f"{lr_val:.10e}"
        else:
            lr_str = f"{lr_val}"
        new_yaml = re.sub(pattern, rf"\g<1>{lr_str}", new_yaml, count=1, flags=re.MULTILINE)
        print(f"  YAML training.lr: {lr_str} (K015 — MUST be in YAML)")

    if args.hpo_artifact is not None and "input_norm_mode" in bp:
        new_yaml = re.sub(
            _yaml_param_pattern("architecture", "input_norm_mode"),
            rf"\g<1>{json.dumps(bp['input_norm_mode'])}",
            new_yaml,
            flags=re.MULTILINE,
        )

    if args.dry_run:
        print("\n--- YAML (dry-run) ---")
        print(new_yaml)
    elif args.hpo_artifact is None:
        _ = yaml_path.write_text(new_yaml)
        print(f"\n✓ Updated {yaml_path}")

    # ── 3. Update production script overrides ──
    script_text = script_path.read_text()

    # Build the new overrides dict string
    override_params: dict[str, int | float | str] = {}
    for p in ["d_model", "n_mamba_layers", "dropout"]:
        if p in bp:
            override_params[p] = _numeric_param(bp, p)
    # Also include d_state, n_fourier_freqs, fourier_rank, gamma_z_init if present
    for p in ["d_state", "n_fourier_freqs", "fourier_rank", "gamma_z_init"]:
        if p in bp:
            override_params[p] = _numeric_param(bp, p)
    if args.hpo_artifact is not None and "input_norm_mode" in bp:
        norm = bp["input_norm_mode"]
        assert isinstance(norm, str)
        override_params["input_norm_mode"] = norm

    # Format the overrides dict
    override_lines: list[str] = []
    for k, v in override_params.items():
        override_lines.append(f'            "{k}": {json.dumps(v)},')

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
    if args.hpo_artifact is not None:
        try:
            new_script = prepare_exact_model_overrides(script_text, "fkmad", overrides_block)
        except ResultContractError as error:
            print(f"ERROR: invalid exact production target: {error}", file=sys.stderr)
            return 1
    elif fkmad_section:
        new_script = (
            script_text[:fkmad_section.start(1)]
            + fkmad_section.group(1)
            + overrides_block
            + script_text[fkmad_section.end():]
        )
    else:
        new_script = None

    if new_script is not None:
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
            if args.hpo_artifact is not None:
                _ = yaml_path.write_text(new_yaml)
                print(f"\n✓ Updated {yaml_path}")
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
