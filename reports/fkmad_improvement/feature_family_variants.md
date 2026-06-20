# FK-MAD 3W feature-family variant inventory

## Stage policy

- FK-MAD-alone: Only FK-MAD-alone artifacts or validated FK-MAD preprocessing ablations may support FK-MAD-alone claims.
- Feature-family follow-ups: Wavelet, physics, multiscale, RF, and DeepONet variants are Stage-2/follow-up evidence unless split metadata and protocol compatibility are explicitly proven.
- Guard: No performance-lift claim before held-out validation.

## Variants

| Variant | Family | Stage | Scope | Config shape | Result | Macro-F1 | Protocol note |
|---|---|---|---|---|---|---:|---|
| fkmad | statistical_features | stage1_fk_mad_baseline | fk_mad_alone | 14×27 | available | 0.952282 | not_proven_without_split_metadata |
| random_forest | statistical_features_reference | stage2_reference_model | reference_not_fk_mad_alone | 14×27 | available | 0.964040 | not_proven_without_split_metadata |
| wavelet_rf | wavelet_features | stage2_feature_family_followup | wavelet_feature_family_not_fk_mad_alone | 18×27; wavelet=[30, 90, 180, 360] | available | 0.964573 | not_proven_without_split_metadata |
| wavelet_deeponet | wavelet_features | stage2_feature_family_followup | wavelet_feature_family_not_fk_mad_alone | 18×27; wavelet=[30, 90, 180, 360] | available | 0.961252 | not_proven_without_split_metadata |
| physics_rf | physics_features | stage2_feature_family_followup | physics_feature_family_not_fk_mad_alone | 14×31 | available | 0.964070 | not_proven_without_split_metadata |
| physics_deeponet | physics_features | stage2_feature_family_followup | physics_feature_family_not_fk_mad_alone | 14×31 | available | 0.952286 | not_proven_without_split_metadata |
| multiscale_rf | multiscale_features | planned_feature_family_followup | multiscale_feature_family_not_fk_mad_alone | 28×27; scales=[360, 720] | missing_result_json | n/a | not_proven_without_split_metadata |
| multiscale_deeponet | multiscale_features | planned_feature_family_followup | multiscale_feature_family_not_fk_mad_alone | 28×27; scales=[360, 720] | missing_result_json | n/a | not_proven_without_split_metadata |

## Claim boundary

Wavelet/physics/multiscale/reference rows above are not FK-MAD-alone claims. Treat them as Stage-2 evidence for plateau-breaking or later ensemble work unless a later story proves protocol compatibility.
