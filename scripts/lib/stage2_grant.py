"""Stage-2 fixed-config grant for the CPU lane (no Optuna study).

The CPU lane runs fixed-configuration Random Forest variants as single-shot
jobs, so the Stage-1 segmented grant machinery can never certify them. This
module reuses the Stage-1 grant PATTERN - schema/owner/expiry pins, exact
digest-covered sbatch command lines, typed refusals - without touching any
Stage-1 code.

Grant schema ``offshore_dl.stage2_fixed_grant`` v1. ``sbatch_lines`` maps each
granted variant to a list holding exactly one shell-quoted command template;
``{nonce}`` is the only runtime substitution. ``sbatch_lines_sha256`` is
SHA-256 of UTF-8 ``json.dumps(sbatch_lines, sort_keys=True,
separators=(",", ":"))`` with no trailing newline - exactly as Stage 1.

``feature_cache_keys`` is a MAPPING variant -> 64-hex key (the cache key
includes the feature variant, so each variant has its own). A scalar key is a
schema error and is refused.

CLI surface (used by ``scripts/submit_3w_stage2.sh`` and the results
validator)::

    stage2_grant.py validate <purpose> <grant-path>   # prints canonical JSON
    stage2_grant.py pins <variant> <results-root|->   # reads grant JSON stdin
    stage2_grant.py journal <variant>                 # reads grant JSON stdin

Purposes: ``submit``/``validate``/``render`` enforce the full time window;
``query`` (status/cancel-queued) permits an expired grant; ``audit`` (results
validation) skips time checks entirely. ``render`` additionally skips the
sbatch-line content/digest checks so a skeleton grant can be filled.

Every refusal raises ``GrantError`` carrying a typed ``code``; the CLI prints
``<code>: <detail>`` on stdout and exits 4 so the caller can propagate the
exact refusal.

Python 3.9 stdlib only: this runs on the SDumont2nd login node.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import pathlib
import re
import shlex
import sys
from typing import Any, NoReturn, TypedDict


class SourcePin(TypedDict):
    commit: str
    tree: str


class ConfigPins(TypedDict):
    base: str
    data: dict[str, str]
    model: dict[str, str]


class FixedGrant(TypedDict):
    schema: str
    schema_version: int
    issued_utc: str
    expires_utc: str
    owner_statement_verbatim: str
    owner_session_id: str
    variants: list[str]
    campaign_ids: dict[str, str]
    results_root: dict[str, str]
    source: SourcePin
    sif_sha256: str
    dataset_fingerprint: str
    dataset_manifest_sha256: str
    config_sha256: ConfigPins
    feature_cache_keys: dict[str, str]
    max_concurrent_jobs: int
    max_hours_per_variant: float
    max_hours_total: float
    storage_cap_bytes_per_root: int
    sbatch_lines: dict[str, list[str]]
    sbatch_lines_sha256: str


UTC = datetime.timezone(datetime.timedelta(0))
ISO_UTC_OFFSET = "+00:00"

GRANT_SCHEMA = "offshore_dl.stage2_fixed_grant"
GRANT_SCHEMA_VERSION = 1

# The CPU lane is fixed-config, single-shot, no HPO. ``multiscale_rf`` is
# absent: the multiscale data config was retired (Task 1 evidence), so it can
# never be granted. Stage-1 model names and Stage-2 GPU campaign names are
# never valid here.
CPU_LANE_VARIANTS = (
    "wavelet_rf",
    "physics_rf",
    "window360_rf",
    "window1440_rf",
)
STAGE1_MODEL_NAMES = ("deeponet", "patchtst", "fkmad")
STAGE2_GPU_CAMPAIGNS = (
    "stage2_wavelet_deeponet",
    "stage2_physics_deeponet",
    "stage2_convtran",
    "stage2_multiscale_deeponet",
)

VARIANT_FEATURE_VARIANT = {
    "wavelet_rf": "wavelet",
    "physics_rf": "physics",
    "window360_rf": "window360",
    "window1440_rf": "window1440",
}
VARIANT_DATA_CONFIG = {
    "wavelet_rf": "configs/data/3w_wavelet.yaml",
    "physics_rf": "configs/data/3w_physics.yaml",
    "window360_rf": "configs/data/3w_window_360.yaml",
    "window1440_rf": "configs/data/3w_window_1440.yaml",
}
MODEL_CONFIG = "configs/models/random_forest.yaml"
BATCH_SCRIPT = "slurm_3w_stage2_cpu.sh"
COMMENT_PREFIX = "stage2cpu:"

# The plan's Task-11 CPU allocation is authoritative: 48 cores, 120000M, 12h.
# These options are digest-covered in argv as well as present in the script.
CPU_SBATCH_OPTIONS = (
    "--account=hubdigital_coppe", "--partition=lncc-cpu_amd", "--nodes=1",
    "--ntasks=1", "--cpus-per-task=48", "--mem=120000M", "--time=12:00:00",
    "--no-requeue", "--open-mode=append",
)
JOB_WALLTIME_SECONDS = 12 * 3600

# The exact ordered export list shared by the granted sbatch line and the
# submitter's constructed argv. Grant-bound values are validated against the
# grant; runtime values (PROJECT/DATASET/SIF/FEATURE_CACHE/STAGE2_GRANT) are
# checked for shape only - the exact argv comparison at submission binds them.
EXPORT_KEYS = (
    "VARIANT",
    "FEATURE_VARIANT",
    "CAMPAIGN_ID",
    "RESULTS_ROOT",
    "PROJECT",
    "DATASET",
    "SIF",
    "FEATURE_CACHE",
    "EXPECTED_HEAD",
    "EXPECTED_TREE",
    "EXPECTED_SIF_SHA256",
    "EXPECTED_DATASET_FINGERPRINT",
    "EXPECTED_DATASET_MANIFEST_SHA256",
    "EXPECTED_BASE_CONFIG_SHA256",
    "EXPECTED_DATA_CONFIG_SHA256",
    "EXPECTED_MODEL_CONFIG_SHA256",
    "EXPECTED_FEATURE_CACHE_KEY",
    "STAGE2_GRANT",
)
RUNTIME_EXPORT_KEYS = ("PROJECT", "DATASET", "SIF", "FEATURE_CACHE", "STAGE2_GRANT")

_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_CAMPAIGN_ID = re.compile(r"[A-Za-z0-9_-]+")
_PURPOSES = ("submit", "validate", "render", "query", "audit")


class GrantError(Exception):
    """Typed grant refusal: ``code`` is the machine-readable refusal."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


def sbatch_lines_digest(sbatch_lines: object) -> str:
    """SHA-256 of the canonical JSON encoding, exactly as Stage 1 computes."""
    return hashlib.sha256(
        json.dumps(sbatch_lines, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _parse_utc(value: object) -> datetime.datetime:
    if not isinstance(value, str):
        raise GrantError("grant_schema", "timestamp must be a string")
    try:
        # Python 3.9 host tools require an explicit offset for ISO Z timestamps.
        parsed = datetime.datetime.fromisoformat(value.replace("Z", ISO_UTC_OFFSET))
    except ValueError:
        raise GrantError("grant_schema", f"unparseable timestamp {value!r}")
    if parsed.tzinfo is None:
        raise GrantError("grant_schema", f"timezone-less timestamp {value!r}")
    return parsed


def _reject_placeholders(value: object, skip: frozenset[str], path: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if path == "" and key in skip:
                continue
            _reject_placeholders(item, frozenset(), f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_placeholders(item, frozenset(), f"{path}[{index}]")
    elif isinstance(value, str) and "<" in value:
        raise GrantError("grant_placeholder", f"unfilled placeholder at {path}")


def _grant_bound_exports(grant: dict[str, Any], variant: str) -> dict[str, Any]:
    return {
        "VARIANT": variant,
        "FEATURE_VARIANT": VARIANT_FEATURE_VARIANT[variant],
        "CAMPAIGN_ID": grant["campaign_ids"][variant],
        "RESULTS_ROOT": grant["results_root"][variant],
        "EXPECTED_HEAD": grant["source"]["commit"],
        "EXPECTED_TREE": grant["source"]["tree"],
        "EXPECTED_SIF_SHA256": grant["sif_sha256"],
        "EXPECTED_DATASET_FINGERPRINT": grant["dataset_fingerprint"],
        "EXPECTED_DATASET_MANIFEST_SHA256": grant["dataset_manifest_sha256"],
        "EXPECTED_BASE_CONFIG_SHA256": grant["config_sha256"]["base"],
        "EXPECTED_DATA_CONFIG_SHA256": grant["config_sha256"]["data"][variant],
        "EXPECTED_MODEL_CONFIG_SHA256": grant["config_sha256"]["model"][variant],
        "EXPECTED_FEATURE_CACHE_KEY": grant["feature_cache_keys"][variant],
    }


def _validate_sbatch_line(variant: str, line: object, grant: dict[str, Any]) -> None:
    """Assert the granted line is exactly what the shared construction emits.

    Grant-bound export values must equal the grant's pins; runtime values are
    checked for shape only (absolute path, no placeholder/comma/newline) - the
    submit path's exact argv comparison binds them at submission time.
    """

    def fail(detail: str) -> NoReturn:
        raise GrantError("grant_sbatch_line", f"{variant}: {detail}")

    if not isinstance(line, str) or not line.strip():
        fail("line must be a nonempty string")
    assert isinstance(line, str)
    try:
        args = shlex.split(line)
    except ValueError as error:
        fail(f"unparseable line: {error}")
    if not args or args[0] != "sbatch":
        fail("line must start with sbatch")
    script = args[-1]
    if not script.startswith("/") or pathlib.PurePosixPath(script).name != BATCH_SCRIPT:
        fail(f"final argument must be the absolute {BATCH_SCRIPT} path")
    options = args[1:-1]
    if options.count("--parsable") != 1:
        fail("exactly one --parsable required")
    comments = [a for a in options if a.startswith("--comment=")]
    if comments != [f"--comment={COMMENT_PREFIX}{grant['campaign_ids'][variant]}"]:
        fail(f"comment must be {COMMENT_PREFIX}<campaign_id>")
    names = [a for a in options if a.startswith("--job-name=")]
    if names != [f"--job-name=s2cpu-{variant}-{{nonce}}"]:
        fail(f"job name must be s2cpu-{variant}-{{nonce}}")
    root = grant["results_root"][variant]
    outputs = [a for a in options if a.startswith("--output=")]
    if outputs != [f"--output={root}/logs/slurm-%j.out"]:
        fail("output must be <results_root>/logs/slurm-%j.out")
    errors = [a for a in options if a.startswith("--error=")]
    if errors != [f"--error={root}/logs/slurm-%j.err"]:
        fail("error must be <results_root>/logs/slurm-%j.err")
    exports = [a for a in options if a.startswith("--export=")]
    if len(exports) != 1 or sum(a.startswith("--export") for a in options) != 1:
        fail("exactly one --export= option required")
    if options[1:1 + len(CPU_SBATCH_OPTIONS)] != list(CPU_SBATCH_OPTIONS):
        fail("CPU resource options differ from the pinned allocation")
    allowed = {"--parsable", *CPU_SBATCH_OPTIONS, comments[0], names[0], outputs[0], errors[0], exports[0]}
    if len(options) != len(allowed):
        fail("duplicate sbatch options")
    extra = [a for a in options if a not in allowed]
    if extra:
        fail(f"disallowed sbatch options: {extra}")
    if "{previous_job_id}" in line:
        fail("single-shot jobs carry no dependency placeholder")
    body = exports[0][len("--export="):]
    parts = body.split(",")
    if parts[0] != "ALL":
        fail("export must start with ALL,")
    pairs = parts[1:]
    keys = [p.partition("=")[0] for p in pairs]
    if keys != list(EXPORT_KEYS):
        fail("export keys differ from the granted ordered set")
    values = dict(p.split("=", 1) for p in pairs)
    for key, want in _grant_bound_exports(grant, variant).items():
        if values[key] != want:
            fail(f"export {key} differs from the grant")
    for key in RUNTIME_EXPORT_KEYS:
        value = values[key]
        if (
            not value.startswith("/")
            or "<" in value
            or "," in value
            or "\n" in value
        ):
            fail(f"export {key} must be an absolute path without placeholders")


def validate_grant(grant: object, *, purpose: str = "submit") -> dict[str, Any]:
    """Validate a parsed grant; returns it unchanged on success.

    ``purpose`` selects the time-window and sbatch-line strictness:
    ``submit``/``validate`` enforce everything; ``render`` skips the
    sbatch-line content/digest checks (and their placeholder scan) so a
    skeleton can be filled; ``query`` permits an expired grant;
    ``audit`` skips time checks entirely.
    """
    if purpose not in _PURPOSES:
        raise GrantError("invalid_grant", f"unknown purpose {purpose!r}")
    if not isinstance(grant, dict):
        raise GrantError("grant_schema", "grant must be a JSON object")
    g = grant
    if g.get("schema") != GRANT_SCHEMA or g.get("schema_version") != GRANT_SCHEMA_VERSION:
        raise GrantError("grant_schema", "unsupported grant schema")

    # A template remnant is always grant_placeholder, checked before any
    # field semantics so it can never masquerade as another refusal.
    skip = frozenset({"sbatch_lines", "sbatch_lines_sha256"}) if purpose == "render" else frozenset()
    _reject_placeholders(g, skip, "")

    if purpose != "audit":
        issued = _parse_utc(g.get("issued_utc"))
        expiry = _parse_utc(g.get("expires_utc"))
        now = datetime.datetime.now(UTC)
        if not (issued <= now and issued < expiry):
            raise GrantError("grant_expired", "invalid grant issuance interval")
        if purpose in ("submit", "validate", "render") and not now < expiry:
            raise GrantError("grant_expired", "grant expired")

    for key in ("owner_statement_verbatim", "owner_session_id"):
        if not (isinstance(g.get(key), str) and g[key].strip()):
            raise GrantError("grant_owner", f"missing owner authorization: {key}")

    variants = g.get("variants")
    if not (
        isinstance(variants, list)
        and variants
        and len(set(variants)) == len(variants)
        and all(isinstance(v, str) for v in variants)
    ):
        raise GrantError("grant_variant", "variants must be a nonempty list of unique names")
    unknown = [v for v in variants if v not in CPU_LANE_VARIANTS]
    if unknown:
        stage1 = [v for v in unknown if v in STAGE1_MODEL_NAMES]
        gpu = [v for v in unknown if v in STAGE2_GPU_CAMPAIGNS]
        if stage1:
            detail = f"Stage-1 model name(s) are not grantable on the CPU lane: {stage1}"
        elif gpu:
            detail = f"Stage-2 GPU campaign name(s) belong to the segment grant: {gpu}"
        else:
            detail = f"unknown CPU-lane variant(s): {unknown}"
        raise GrantError("grant_variant", detail)

    source = g.get("source")
    if not isinstance(source, dict):
        raise GrantError("grant_pin", "source must be a mapping")
    for key in ("commit", "tree"):
        if not (isinstance(source.get(key), str) and _HEX40.fullmatch(source[key])):
            raise GrantError("grant_pin", f"invalid source.{key}")
    for key in ("sif_sha256", "dataset_fingerprint", "dataset_manifest_sha256"):
        if not (isinstance(g.get(key), str) and _HEX64.fullmatch(g[key])):
            raise GrantError("grant_pin", f"invalid {key}")

    config = g.get("config_sha256")
    if not isinstance(config, dict) or set(config) != {"base", "data", "model"}:
        raise GrantError("grant_pin", "config_sha256 must have exactly base/data/model")
    if not (isinstance(config["base"], str) and _HEX64.fullmatch(config["base"])):
        raise GrantError("grant_pin", "invalid config_sha256.base")
    for key in ("data", "model"):
        mapping = config[key]
        if not isinstance(mapping, dict) or set(mapping) != set(variants):
            raise GrantError(
                "grant_pin",
                f"config_sha256.{key} must cover exactly the granted variants",
            )
        for variant in variants:
            if not (isinstance(mapping[variant], str) and _HEX64.fullmatch(mapping[variant])):
                raise GrantError("grant_pin", f"invalid config_sha256.{key}.{variant}")

    # The cache key includes the feature variant, so each variant carries its
    # own key. A scalar is a schema error, never a shorthand.
    cache_keys = g.get("feature_cache_keys")
    if not isinstance(cache_keys, dict):
        raise GrantError(
            "grant_cache_keys",
            "feature_cache_keys must be a mapping variant -> 64-hex key, never a scalar",
        )
    if set(cache_keys) != set(variants):
        raise GrantError(
            "grant_cache_keys",
            "feature_cache_keys must cover exactly the granted variants",
        )
    for variant in variants:
        if not (isinstance(cache_keys[variant], str) and _HEX64.fullmatch(cache_keys[variant])):
            raise GrantError("grant_cache_keys", f"invalid feature_cache_keys.{variant}")

    campaign_ids = g.get("campaign_ids")
    if not isinstance(campaign_ids, dict) or set(campaign_ids) != set(variants):
        raise GrantError(
            "grant_campaign_id", "campaign_ids must cover exactly the granted variants"
        )
    for variant in variants:
        if not (
            isinstance(campaign_ids[variant], str)
            and _CAMPAIGN_ID.fullmatch(campaign_ids[variant])
        ):
            raise GrantError("grant_campaign_id", f"invalid campaign_ids.{variant}")

    roots = g.get("results_root")
    if not isinstance(roots, dict) or set(roots) != set(variants):
        raise GrantError(
            "grant_results_root", "results_root must cover exactly the granted variants"
        )
    for variant in variants:
        root = roots[variant]
        if not (
            isinstance(root, str)
            and pathlib.PurePosixPath(root).is_absolute()
            and "," not in root
            and "\n" not in root
        ):
            raise GrantError("grant_results_root", f"invalid results_root.{variant}")
    if len({roots[v] for v in variants}) != len(variants):
        raise GrantError("grant_results_root", "results roots must be distinct per variant")

    max_jobs = g.get("max_concurrent_jobs")
    if type(max_jobs) is not int or not 1 <= max_jobs <= 8:
        raise GrantError(
            "grant_concurrency", "max_concurrent_jobs must be an integer in 1..8"
        )
    for key in ("max_hours_per_variant", "max_hours_total"):
        value = g.get(key)
        if not (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0
        ):
            raise GrantError("grant_hours", f"invalid {key}")
    if g["max_hours_per_variant"] * 3600 < JOB_WALLTIME_SECONDS:
        raise GrantError(
            "grant_hours",
            "max_hours_per_variant below the pinned 12h allocation",
        )
    if g["max_hours_total"] * 3600 < JOB_WALLTIME_SECONDS * len(variants):
        raise GrantError(
            "grant_hours", "max_hours_total below the granted variants' allocations"
        )
    cap = g.get("storage_cap_bytes_per_root")
    if not (type(cap) is int and cap > 0):
        raise GrantError("grant_storage_cap", "storage_cap_bytes_per_root must be a positive integer")

    if purpose != "render":
        lines_map = g.get("sbatch_lines")
        if not isinstance(lines_map, dict) or set(lines_map) != set(variants):
            raise GrantError(
                "grant_sbatch_line",
                "sbatch_lines must cover exactly the granted variants",
            )
        for variant in variants:
            lines = lines_map[variant]
            if not (isinstance(lines, list) and len(lines) == 1):
                raise GrantError(
                    "grant_sbatch_line", f"{variant}: exactly one line per variant"
                )
            _validate_sbatch_line(variant, lines[0], g)
        digest = g.get("sbatch_lines_sha256")
        if not (isinstance(digest, str) and _HEX64.fullmatch(digest)):
            raise GrantError("grant_sbatch_line", "sbatch_lines_sha256 must be 64-hex")
        if sbatch_lines_digest(lines_map) != digest:
            raise GrantError("sbatch_lines_digest", "sbatch_lines digest mismatch")
    return g


def load_grant(path: str, *, purpose: str = "submit") -> FixedGrant:
    """Read and validate a grant file; ``path`` may be ``/dev/stdin``."""
    try:
        grant: FixedGrant = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError) as error:
        raise GrantError("invalid_grant", f"unreadable grant: {error}")
    _ = validate_grant(grant, purpose=purpose)
    return grant


def _pins(grant: dict[str, Any], variant: str, root: str) -> int:
    if variant not in grant["variants"]:
        raise GrantError("campaign_not_granted", "variant disallowed")
    granted_root = grant["results_root"][variant]
    if root != "-" and pathlib.Path(root).resolve() != pathlib.Path(granted_root).resolve():
        raise GrantError("campaign_not_granted", "results root not granted")
    values = [
        granted_root,
        grant["campaign_ids"][variant],
        VARIANT_FEATURE_VARIANT[variant],
        grant["source"]["commit"],
        grant["source"]["tree"],
        grant["sif_sha256"],
        grant["dataset_fingerprint"],
        grant["dataset_manifest_sha256"],
        grant["config_sha256"]["base"],
        grant["config_sha256"]["data"][variant],
        grant["config_sha256"]["model"][variant],
        grant["feature_cache_keys"][variant],
        str(grant["max_concurrent_jobs"]),
    ]
    print("\n".join(values))
    return 0


def _journal(grant: dict[str, Any], variant: str) -> int:
    """Local evidence checks before a start: state, latch, journal."""
    root = pathlib.Path(grant["results_root"][variant])
    state_path = root / "STATE.json"
    if state_path.exists() or state_path.is_symlink():
        try:
            status = json.loads(state_path.read_text()).get("status")
        except (OSError, ValueError):
            raise GrantError("invalid_state", "unreadable STATE.json")
        if status == "COMPLETE":
            raise GrantError(
                "result_complete", "results root already holds a completed result"
            )
        if status not in ("RUNNING", "FAILED"):
            raise GrantError("invalid_state", f"unexpected status {status!r}")
    if (root / "FAILED.json").exists():
        raise GrantError("campaign_failed", "FAILED latch present")
    if (root / "result.json").exists() and (root / "receipt.json").exists():
        raise GrantError(
            "result_complete", "published result artifacts already present"
        )
    journal = root / "submissions.jsonl"
    campaign_id = grant["campaign_ids"][variant]
    if journal.exists() or journal.is_symlink():
        try:
            rows = [
                json.loads(line)
                for line in journal.read_text().splitlines()
                if line.strip()
            ]
        except (OSError, ValueError):
            raise GrantError("invalid_submissions", "unreadable submission journal")
        for row in rows:
            if not isinstance(row, dict) or row.get("campaign_id") != campaign_id:
                raise GrantError("invalid_submissions", "foreign submission journal")
        intents = [row for row in rows if row.get("kind") == "intent"]
        submitted = [row for row in rows if row.get("kind") == "submitted"]
        for row in submitted:
            if not str(row.get("job_id", "")).isdigit():
                raise GrantError("invalid_submissions", "invalid submitted job id")
        if any(
            sum(done.get("nonce") == intent.get("nonce") for done in submitted) != 1
            for intent in intents
        ):
            raise GrantError(
                "unresolved_submission_intent", "intent without a matching submission"
            )
        if submitted:
            raise GrantError(
                "already_submitted", "a job was already submitted under this grant"
            )
    return 0


def main(argv: list[str]) -> int:
    try:
        if not argv:
            raise GrantError("invalid_grant", "missing command")
        command, rest = argv[0], argv[1:]
        if command == "validate":
            purpose, path = rest
            grant = load_grant(path, purpose=purpose)
            print(json.dumps(grant, sort_keys=True, separators=(",", ":")))
            return 0
        if command == "pins":
            variant, root = rest
            return _pins(json.loads(sys.stdin.read()), variant, root)
        if command == "journal":
            (variant,) = rest
            return _journal(json.loads(sys.stdin.read()), variant)
        raise GrantError("invalid_grant", f"unknown command {command!r}")
    except GrantError as error:
        print(f"{error.code}: {error.detail}")
        return 4
    except (KeyError, TypeError, ValueError, IndexError) as error:
        print(f"invalid_grant: {error}")
        return 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
