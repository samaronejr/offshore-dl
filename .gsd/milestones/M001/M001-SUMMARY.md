# M001: Experimental Pipeline — Summary

**Last updated:** 2026-03-15 (after S01)

## Completed Slices

### S01: Scaffold, Configs & Data Pipeline ✅
Installable `offshore_dl` package with config system, reproducibility module, three dataset implementations (ThreeW, CDF, Ganymede), DataLoader factory with balanced sampling, and Docker image. 65 tests passing. All 3 datasets load real offshore data into PyTorch tensors.

Key patterns: BaseDataset ABC returning `(Tensor, target, metadata)`, pure stateless transforms, OmegaConf config hierarchy, preprocessing saves to data/processed/ with normalization deferred to training time.

See `.gsd/milestones/M001/slices/S01/S01-SUMMARY.md` for details.

### S02: Cross-Validation, Metrics & Naive Baselines ✅
Three CV strategies (StratifiedGroupKFold, ExpandingWindow, TemporalSplit), unified MetricRegistry, LeakageGuard, FoldNormalizer, and naive baselines for all 3 tracks. Baselines: 3W majority F1≈0.10, Ganymede seasonal naive MAE≈43, CDF mean reconstruction error≈41. 50 new tests (115 total).

See `.gsd/milestones/M001/slices/S02/S02-SUMMARY.md` for details.

### S03: Training Engine & Experiment Tracking ✅
BaseModel ABC, Trainer (train/val loop, early stopping, checkpointing), ExperimentRunner (CV folds + MLflow + Optuna), CostTracker, and model config templates. DummyModel proves the full pipeline for all 3 task types. 28 new tests (143 total).

See `.gsd/milestones/M001/slices/S03/S03-SUMMARY.md` for details.

### S04: LSTM Baseline (End-to-End Proof) ✅
LSTMModel with 3 task heads, run_experiment.py CLI with model/dataset registries, end-to-end pipeline proof on all 3 tracks. 3W F1=0.18 (beats majority 0.10), Ganymede MAE=2.57 (beats seasonal 43.0), CDF anomaly metrics produced. 16 new tests (159 total).

See `.gsd/milestones/M001/slices/S04/S04-SUMMARY.md` for details.

### S05: Time-Dependent DeepONet ✅
DeepONetModel with branch/trunk neural operator architecture. Competitive results: 3W F1=0.23 (beats LSTM), CDF error=3328 (beats LSTM), Ganymede MAE=7.57. Convergence risk retired. 15 new tests (174 total).

See `.gsd/milestones/M001/slices/S05/S05-SUMMARY.md` for details.

### S06: PatchTST-FM (Fine-Tuned Foundation Model) ✅
PatchTSTModel wrapping HuggingFace transformers. Best on Ganymede (MAE=1.11) and CDF (error=14.0). 13 new tests (187 total).

See `.gsd/milestones/M001/slices/S06/S06-SUMMARY.md` for details.

### S07: Zero-Shot Foundation Models ✅
ChronosWrapper zero-shot FM. Ganymede MAE=0.91 (best, no training), CDF error=29.7. TimesFM/TiRex wrappers ready for GPU. 11 new tests (198 total).

See `.gsd/milestones/M001/slices/S07/S07-SUMMARY.md` for details.

### S08: Comparative Analysis & Publication Output ✅
Comparison module, ranked tables, Wilcoxon/Friedman tests, COPPE LaTeX tables, DVC pipeline. 16 new tests (214 total).

See `.gsd/milestones/M001/slices/S08/S08-SUMMARY.md` for details.

## Status: MILESTONE COMPLETE

All 8 slices done. 214 tests passing. 4 trained models + 1 zero-shot FM benchmarked across 3 tracks.
