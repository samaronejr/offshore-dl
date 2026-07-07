# FK-MAD aggressive classification research queue

## Local trigger

- FK-MAD-alone macro-F1: `0.952282`; top FK-MAD-containing ensemble macro-F1: `0.969021` (delta `+0.016739`).
- Normal↔Hydrate errors: `407` baseline; top ensemble delta `-5`.
- Interpretation: FK-MAD-alone remains below the strongest local FK-MAD-containing ensemble, so aggressive FK-MAD-alone research is justified if the target is to internalize complementary feature-family signal.

## Ranked candidates

| Rank | Candidate | Dependencies | Risk | First? | Gate |
|---:|---|---|---|---|---|
| 1 | dual_branch_fk_mad_raw_plus_preprocessed | none | medium | yes | Proceed only if a synthetic forward-shape test and held-out JSON metadata remain split-safe. |
| 2 | normalization_gate_ablation | none | low_medium | no | Promote only if minority/boundary class F1 improves without broad class regressions. |
| 3 | supcon_auxiliary_embedding_loss | none | medium | no | Reject if batch composition lacks at least two samples per positive class or training becomes unstable. |
| 4 | pooling_and_sharpening_grid | none | low_medium | no | Keep only variants that preserve output shape and improve worst-class F1. |
| 5 | ts2vec_or_ts_tcc_pretraining | optional_external_or_local_reimplementation | high | no | Adopt external code only after license, maintenance, and reproducibility review. |
| 6 | inceptiontime_reference_distillation | none_if_using_existing_inception_time_path | medium_high | no | Requires explicit ensemble/distillation labeling and held-out validation. |

## Sources

- `fkmad`: [Fourier-KAN-Mamba: A Novel State-Space Equation Approach for Time-Series Anomaly Detection](https://arxiv.org/abs/2511.15083) — Base architecture family: Fourier/KAN projection plus Mamba-style sequence modeling.
- `supcon`: [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362) — Motivates a supervised contrastive auxiliary loss over labels/embeddings; current SupCon evidence is invalid until rerun with explicit representation extraction.
- `ts2vec`: [TS2Vec: Towards Universal Representation of Time Series](https://arxiv.org/abs/2106.10466) — Hierarchical contrastive time-series representations for classification/forecasting/anomaly tasks.
- `tstcc`: [Self-supervised Contrastive Representation Learning for Semi-supervised Time-Series Classification](https://arxiv.org/abs/2208.06616) — Temporal/contextual contrastive learning for time-series classification.
- `rankscl`: [Rank Supervised Contrastive Learning for Time Series Classification](https://arxiv.org/abs/2401.18057) — Recent supervised contrastive adaptation specifically for time-series classification.
- `inceptiontime`: [InceptionTime: Finding AlexNet for Time Series Classification](https://arxiv.org/abs/1909.04939) — Strong time-series classification reference; this repository implements a single network rather than the paper's five-network ensemble.

## Rejected defaults

- `focal_loss_as_default`: G006 keeps CE as default; focal loss can over-focus noisy/hard classes and should not be the default plateau-breaking move.
- `forecasting_or_regression_fork`: User constraint: no forecasting fork and no protocol changes.

Next action: If G009/HPC resources are available, start with dual-branch FK-MAD or normalization-gate smoke tests before TS2Vec/SupCon dependency work.
