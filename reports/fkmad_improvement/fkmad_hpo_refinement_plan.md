# FK-MAD 3W HPO refinement plan

- Config: `configs/models/fkmad.yaml`
- Selection metric: `f1_macro` (max)
- Default loss: `ce`
- Focal default avoided: `True`

## Stages

| Stage | Available search params | Purpose |
|---|---|---|
| S0_control_and_protocol | n/a | Keep 3W selection aligned to macro-F1 and CE loss before tuning. |
| S1_optimizer_and_stability | lr, weight_decay, gradient_clip_val | Reduce divergence/overfit risk before changing representation capacity. |
| S2_regularization_and_sharpening | dropout, label_smoothing, gamma_z_init | Tune classification regularization and FK-MAD sharpening behavior. |
| S3_fourier_mamba_capacity | d_model, d_state, n_mamba_layers, n_fourier_freqs, fourier_rank | Adjust architecture width/depth only after stability controls exist. |

## Guards

- Keep stratified-group holdout and macro-F1 selection unless a later story explicitly revises protocol.
- Do not promote any tuning result before held-out validation.
- 3W ExperimentRunner HPO can now receive classification_preprocessing_profile for G004 profiles.
