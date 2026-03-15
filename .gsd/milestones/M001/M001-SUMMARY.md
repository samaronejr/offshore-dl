# M001: Experimental Pipeline — Summary

**Last updated:** 2026-03-15 (after S01)

## Completed Slices

### S01: Scaffold, Configs & Data Pipeline ✅
Installable `offshore_dl` package with config system, reproducibility module, three dataset implementations (ThreeW, CDF, Ganymede), DataLoader factory with balanced sampling, and Docker image. 65 tests passing. All 3 datasets load real offshore data into PyTorch tensors.

Key patterns: BaseDataset ABC returning `(Tensor, target, metadata)`, pure stateless transforms, OmegaConf config hierarchy, preprocessing saves to data/processed/ with normalization deferred to training time.

See `.gsd/milestones/M001/slices/S01/S01-SUMMARY.md` for details.

## Remaining

- S02: Cross-Validation, Metrics & Naive Baselines
- S03: Training Engine & Experiment Tracking
- S04-S07: Model implementations
- S08: Comparative Analysis & Publication Output
