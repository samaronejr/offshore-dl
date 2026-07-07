# FK-MAD improvement evidence report

## Scope and claim policy

- Primary track: classification-first FK-MAD on 3W
- Forbidden scope: `forecasting fork`, `protocol changes`, `headline claims before held-out validation`
- Promotion rule: A result can support a FK-MAD performance claim only when a held-out 3W artifact has validator-passed metrics, CV aggregate, and split metadata.

## Trusted FK-MAD baseline

- Artifact: `results/pre_fix/fkmad/3w.json`
- Held-out samples: 41515
- Test macro-F1: 0.952282
- Test accuracy: 0.963820
- Test AUC-PR: 0.964511
- CV macro-F1: 0.934196 ± 0.021145

## Error profile

| Class | F1 | Precision | Recall | Support |
|---:|---:|---:|---:|---:|
| 2 | 0.859155 | 0.806167 | 0.919598 | 398 |
| 4 | 0.908857 | 0.895939 | 0.922153 | 1914 |
| 0 | 0.912862 | 0.909752 | 0.915993 | 6559 |
| 8 | 0.939108 | 0.894877 | 0.987939 | 3731 |

- Normal→Hydrate errors: 396 / 6559 (0.060375)
- Hydrate→Normal errors: 11 / 3731 (0.002948)
- High-confidence errors (p ≥ 0.9): 1116
- Per-group breakdown: result artifact lacks test_instance_ids/test_groups metadata

## Implemented campaign assets

- Classification preprocessing profiles: `A0_current_baseline`, `robust_clip_scale`, `delta_rolling`, `robust_delta_rolling`
- Feature-family policy: Wavelet, physics, multiscale, RF, and DeepONet variants are Stage-2/follow-up evidence unless split metadata and protocol compatibility are explicitly proven.
- HPO stages: `S0_control_and_protocol`, `S1_optimizer_and_stability`, `S2_regularization_and_sharpening`, `S3_fourier_mamba_capacity`
- HPC campaign id: `fkmad-improvement-20260608T145000Z`
- HPC campaign tasks: 4
- Remote submission: `not_performed`

## Ensemble signal boundary

- Headline export allowed: `false`
- Warning: Do not copy ensemble macro-F1/delta into README, abstract, or headline FK-MAD-alone claims before held-out validation and protocol-compatibility acceptance.
- Best local FK-MAD-containing ensemble: `fkmad` + `random_forest` + `wavelet_rf` + `physics_rf`
- Scope: `fk_mad_containing_ensemble_not_fk_mad_alone`
- Macro-F1: 0.969021
- Δ macro-F1 vs FK-MAD baseline: 0.016739
- Decision: use this as complementary-evidence motivation, not as an FK-MAD-alone headline.

## Promotability matrix

| Item | Status | Claim scope | Evidence | Decision |
|---|---|---|---|---|
| FK-MAD-alone historical baseline | `validated_local_baseline` | `trusted_local_historical_feature_path` | results/pre_fix/fkmad/3w.json | Use as the comparison floor, not as a new improvement claim. |
| Classification preprocessing profiles | `implemented_tested_hook` | `FK-MAD ablation candidate` | classification_preprocessing_profile routes through ExperimentRunner/HPO. | Promote only after held-out 3W validation JSON passes the validator. |
| HPO refinement search space | `implemented_tested_hook` | `FK-MAD ablation candidate` | configs/models/fkmad.yaml | Run staged HPO; keep CE/default macro-F1 checkpointing as the control. |
| FK-MAD-containing ensemble | `local_evidence_not_fk_mad_alone` | `fk_mad_containing_ensemble_not_fk_mad_alone` | fkmad + random_forest + wavelet_rf + physics_rf | Use only as Stage-2 motivation; do not label as FK-MAD-alone lift. |
| Aggressive research queue | `ranked_follow_up` | `future slices` | If G009/HPC resources are available, start with dual-branch FK-MAD or normalization-gate smoke tests before TS2Vec/SupCon dependency work. | Start with dependency-free dual-branch FK-MAD only after campaign validation; existing SupCon evidence is invalid until rerun with representation extraction. |
| HPC campaign | `not_performed` | `dry_run_preflight` | No JSON is accepted unless validate_hpo_3w_results.py passes with held-out f1_macro, cv_aggregate, and split metadata. | No remote/HPC result is accepted without validator-passed held-out metrics. |

## Aggressive research queue

1. `dual_branch_fk_mad_raw_plus_preprocessed` — risk `medium`, dependencies `none`. Gate: Proceed only if a synthetic forward-shape test and held-out JSON metadata remain split-safe.
2. `normalization_gate_ablation` — risk `low_medium`, dependencies `none`. Gate: Promote only if minority/boundary class F1 improves without broad class regressions.
3. `supcon_auxiliary_embedding_loss` — risk `medium`, dependencies `none`. Gate: Reject if batch composition lacks at least two samples per positive class or training becomes unstable.
4. `pooling_and_sharpening_grid` — risk `low_medium`, dependencies `none`. Gate: Keep only variants that preserve output shape and improve worst-class F1.
5. `ts2vec_or_ts_tcc_pretraining` — risk `high`, dependencies `optional_external_or_local_reimplementation`. Gate: Adopt external code only after license, maintenance, and reproducibility review.
6. `inceptiontime_reference_distillation` — risk `medium_high`, dependencies `none_if_using_existing_inception_time_path`. Gate: Requires explicit ensemble/distillation labeling and held-out validation.

## Sources captured for research queue

- [Fourier-KAN-Mamba: A Novel State-Space Equation Approach for Time-Series Anomaly Detection](https://arxiv.org/abs/2511.15083) — Base architecture family: Fourier/KAN projection plus Mamba-style sequence modeling.
- [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362) — Motivates a supervised contrastive auxiliary loss over labels/embeddings; current repository evidence is invalid until rerun with explicit representation extraction.
- [TS2Vec: Towards Universal Representation of Time Series](https://arxiv.org/abs/2106.10466) — Hierarchical contrastive time-series representations for classification/forecasting/anomaly tasks.
- [Self-supervised Contrastive Representation Learning for Semi-supervised Time-Series Classification](https://arxiv.org/abs/2208.06616) — Temporal/contextual contrastive learning for time-series classification.
- [Rank Supervised Contrastive Learning for Time Series Classification](https://arxiv.org/abs/2401.18057) — Recent supervised contrastive adaptation specifically for time-series classification.
- [InceptionTime: Finding AlexNet for Time Series Classification](https://arxiv.org/abs/1909.04939) — Strong time-series classification reference; this repository implements a single network rather than the paper's five-network ensemble.

## Final quality gate

- Status: `passed`
- Evidence: see quality gate JSON
