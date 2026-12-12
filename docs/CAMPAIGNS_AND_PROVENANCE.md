# Campaigns and provenance

The final post-defense dissertation, tables, and recalculation supplement live in [samaronejr/msc-thesis](https://github.com/samaronejr/msc-thesis). Within this repository, earlier May 2026 snapshots are governed by [reports/dissertation_claim_ledger_2026-05.md](../reports/dissertation_claim_ledger_2026-05.md) and [reports/dissertation_final_tables_2026-05.md](../reports/dissertation_final_tables_2026-05.md).

## Authoritative revisions and tags

| Reference | Scope |
| --- | --- |
| `v1.0.0` (`6b5908a`) | Early historical release tag. Check out this tag directly to inspect the v1.0.0 tree. |
| `dissertation-evidence-2026-05` (`e580cce`) | Pre-revision May 2026 freeze. See [dissertation_evidence_bundle_manifest_2026-05.md](../reports/dissertation_evidence_bundle_manifest_2026-05.md) and [dissertation_external_archive_manifest_2026-05.md](../reports/dissertation_external_archive_manifest_2026-05.md). |
| July 2026 source repairs (`c7f96d4..55b2a37`) | 23 source fixes documented in [verified_theory_implementation_errors.md](../reports/verified_theory_implementation_errors.md). Recorded state: `release_status=source_only`, `benchmark_rerun_performed=false`, `rerun_required=true`, `performance_status=unknown`, `promotion_allowed=false`. |
| `evidence-fhpo-2026-09` (`fbad29de`) | Final forecasting campaign publication (`fhpo-20260925T071101Z` and `fzs-20260924T043001Z`) used in the dissertation: 3 accepted tuned cells (DeepONet, TCN, PatchTST; LSTM exited `NO_TRIAL_FITS`) and 64 zero-shot evaluations. HPO producer `3b685403`, zero-shot evaluator `9d4084a5`, published under `reports/forecasting_hpo/fhpo-20260925T071101Z/` at `fbad29de`. |
| `v2.0.0-final-organized` (`30e777f`) | Consolidated steady-state codebase merged via PR #36. |

`results/pre_fix/` holds pre-repair audit artifacts excluded from the final forecasting campaign, and `results/post_fix/` holds an earlier repair epoch predating the July 2026 validators. Keep checksums and original producing commits intact even when later analyses supersede older interpretations.

## Dissertation-to-code mapping

The final dissertation (`samaronejr/msc-thesis`, Appendix C, Table C.3) uses conceptual model names that map to specific flags and modules in `offshore-dl`:

| Dissertation term | Code identifier / module | Historical revision(s) audited |
| --- | --- | --- |
| Descriptor route (`window_size <= 30`) | `normalize_raw_sequence_or_keep_features` in `base.py`, `deeponet.py` | `dd1474a04764` |
| `MLP-D` / `CNN-D` classifiers (without trunk) | `deeponet.py` with `trunk_clf=false` and `branch_type=mlp` or `conv1d` | `dd1474a`, `4728349` |
| `FK-MAD` (Fourier-KAN-Mamba adaptation) | `fkmad.py`, `fkmad_gating.py`, `fkmad_projection.py` (`window_size=14`, `n_vars=81`, `branch_mode="single"`) | `dd1474a04764`, `c6eeb6cbea` |
| `MambaSL` local pooling | `AdaptiveAttentionPooling` in `mambasl.py` | `c37eeb9bd495` |
| Process feature bank | `physics` feature variant (`configs/data/3w_physics.yaml`) | Stage 2 artifacts |
| Volve stored log target `z` | `BORE_OIL_VOL` column (`ln(y + 1e-8)`) | Processed Volve files |
| Per-well MASE denominator `d_{i,1}` | `naive_mae` in `_compute_grouped_mase` (`metrics.py`) | `3b6854032bfb`, `9d4084a5a651` |

## Protocol rules by track

### 3W fault classification
The paired primary comparison evaluates RF, FK-MAD, MambaSL, and ConvTimeNet on the same 41,687 mixed test windows (167,286 train windows, 720-step windows grouped by file), including 18,583 real windows from 227 files across 26 well prefixes. Complementary Stage 1 networks (MLP-D, LSTM, PatchTST) and Stage 2 variants (`physics`, `wavelet`, 360-step and 1,440-step windows) use different splits or window populations and must be kept separate from the paired comparison. Always report window-level vs. file-level decisions and mixed vs. real-only subsets explicitly.

### Production forecasting (Ganymede and Volve)
The final dissertation focuses on exploratory daily forecasting on Ganymede (gas) and Volve (oil); SPE Berg and Inner Mongolia scripts remain in the repo outside the final manuscript chapters. Always record field, well list, horizon, context length, preprocessing profile (A0 global z-score, A1 train-only clipping + robust scaling, A2 per-well robust scaling, A3 nonnegative `log1p`), target scale, output projection rule, and MASE aggregation (window-weighted vs. equal-well mean). See [forecasting_comparability_ledger.md](../reports/forecasting_performance_audit/forecasting_comparability_ledger.md) and [dissertation_sparse_exclusions_2026-05.csv](../reports/dissertation_sparse_exclusions_2026-05.csv) for earlier multi-field audit records.

### CDF anomaly detection (abandoned)
All unsupervised anomaly-detection experiments on the Cognite Data Fusion (CDF) compressor dataset were abandoned and omitted from the final dissertation. Legacy code, configs, and [cdf_post_fix_summary_2026-05.json](../reports/cdf_post_fix_summary_2026-05.json) remain in the repository strictly for historical traceability.

## Open engineering and reproducibility boundaries

| Area | Current status |
| --- | --- |
| Segmented 3W restart and shared GPU lanes | The original task-13 storage blocker helper is absent from Git history, leaving Stage 1 segmented restart and dependent Stage 2 shared/GPU admission open. The Stage 2 fixed-CPU path is independent. |
| Deferred claim-policy alternatives (Checkpoint 9 / R31-R33) | Stricter canonical identity, four-field claim-tuple gating, malformed-only quarantine, and concurrent atomic rollback remain deferred. |
| Full training and real-weight reproduction | Recalculating metrics from published predictions is verified in `samaronejr/msc-thesis`; reproducing full training or real-weight zero-shot inference requires separately authorized weights, external datasets, and missing per-phase historical states. The [M4 dry-run candidate](../reports/rrv1/m4-schema-v3-dry-run-candidate.json) stays `exploratory_pre_gate`. |

Related references: [campaigns.md](campaigns.md) · [CI.md](CI.md) · [archive/README.md](archive/README.md)
