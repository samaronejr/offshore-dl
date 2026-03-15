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

## Remaining

- S03: Training Engine & Experiment Tracking
- S04-S07: Model implementations
- S08: Comparative Analysis & Publication Output
