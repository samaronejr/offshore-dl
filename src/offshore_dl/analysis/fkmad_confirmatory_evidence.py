"""Compatibility facade for FK-MAD confirmatory evidence helpers."""

from __future__ import annotations

from offshore_dl.analysis.fkmad_confirmatory_gate import (
    PromotionGate,
    validate_seed_result,
)
from offshore_dl.analysis.fkmad_confirmatory_metrics import (
    HYDRATE_LABEL,
    NORMAL_LABEL,
    normal_hydrate_errors,
    per_class_from_confusion,
)
from offshore_dl.analysis.fkmad_confirmatory_paths import (
    DEFAULT_REPORT_DIR,
    DEFAULT_REPORT_STEM,
    load_json,
    seed_result_path,
    sha256_file,
    trusted_fkmad_baseline,
    validate_report_stem,
)
from offshore_dl.analysis.fkmad_confirmatory_report import (
    build_confirmatory_report,
    render_markdown,
    write_confirmatory_report,
)

__all__ = [
    "DEFAULT_REPORT_DIR",
    "DEFAULT_REPORT_STEM",
    "HYDRATE_LABEL",
    "NORMAL_LABEL",
    "PromotionGate",
    "build_confirmatory_report",
    "load_json",
    "normal_hydrate_errors",
    "per_class_from_confusion",
    "render_markdown",
    "seed_result_path",
    "sha256_file",
    "trusted_fkmad_baseline",
    "validate_report_stem",
    "validate_seed_result",
    "write_confirmatory_report",
]
