# FK-MAD-containing ensemble evaluation

Claim boundary: Rows under ensembles are FK-MAD-containing ensemble evidence, not FK-MAD-alone claims. Promote only after held-out validation and split/protocol compatibility review.

## Baseline

| Model | Macro-F1 | Accuracy | Normal↔Hydrate errors |
|---|---:|---:|---:|
| fkmad | 0.952282 | 0.963820 | 407 |

## FK-MAD-containing ensembles

| Members | Macro-F1 | Δ Macro-F1 vs FK-MAD | Accuracy | Δ Normal↔Hydrate errors | Scope |
|---|---:|---:|---:|---:|---|
| fkmad + random_forest + wavelet_rf + physics_rf | 0.969021 | +0.016739 | 0.969794 | -5 | fk_mad_containing_ensemble_not_fk_mad_alone |
| fkmad + wavelet_rf + physics_rf | 0.968228 | +0.015946 | 0.969963 | -5 | fk_mad_containing_ensemble_not_fk_mad_alone |
| fkmad + wavelet_deeponet | 0.964682 | +0.012400 | 0.969770 | -4 | fk_mad_containing_ensemble_not_fk_mad_alone |
| fkmad + physics_rf | 0.963603 | +0.011320 | 0.969481 | -3 | fk_mad_containing_ensemble_not_fk_mad_alone |
| fkmad + wavelet_rf | 0.963274 | +0.010992 | 0.969505 | -3 | fk_mad_containing_ensemble_not_fk_mad_alone |
| fkmad + random_forest | 0.963266 | +0.010983 | 0.969505 | -3 | fk_mad_containing_ensemble_not_fk_mad_alone |
| fkmad + physics_deeponet | 0.959290 | +0.007007 | 0.966614 | -11 | fk_mad_containing_ensemble_not_fk_mad_alone |
