from __future__ import annotations

from typing import Final, Literal

ClassificationProfile = Literal[
    "A0_current_baseline",
    "robust_clip_scale",
    "delta_rolling",
    "robust_delta_rolling",
    "a2_dual_branch_raw_plus_preprocessed",
]
BASELINE_PROFILE_NAMES: Final = {
    "",
    "none",
    "current",
    "baseline",
    "A0_current_baseline",
}
SUPPORTED_CLASSIFICATION_PROFILES: Final = BASELINE_PROFILE_NAMES | {
    "robust_clip_scale",
    "delta_rolling",
    "robust_delta_rolling",
    "a2_dual_branch_raw_plus_preprocessed",
}


def normalize_classification_profile(profile: str | None) -> ClassificationProfile:
    value = "" if profile is None else str(profile)
    if value not in SUPPORTED_CLASSIFICATION_PROFILES:
        msg = (
            f"Unsupported classification preprocessing profile {value!r}. "
            f"Supported profiles: {sorted(SUPPORTED_CLASSIFICATION_PROFILES)}"
        )
        raise ValueError(msg)
    if value in BASELINE_PROFILE_NAMES:
        return "A0_current_baseline"
    if value == "robust_clip_scale":
        return "robust_clip_scale"
    if value == "delta_rolling":
        return "delta_rolling"
    if value == "a2_dual_branch_raw_plus_preprocessed":
        return "a2_dual_branch_raw_plus_preprocessed"
    return "robust_delta_rolling"
