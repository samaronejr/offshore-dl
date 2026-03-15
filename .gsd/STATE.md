# GSD State

**Active Milestone:** M001: Experimental Pipeline
**Active Slice:** S05: Time-Dependent DeepONet
**Active Task:** none (S05 not yet planned)
**Phase:** planning
**Slice Branch:** main (S04 merged, S05 branch pending)
**Active Workspace:** /home/samarone/Documents/final_msc_prh
**Next Action:** Plan S05 — task decomposition for DeepONet on all 3 tracks
**Last Updated:** 2026-03-15
**Requirements Status:** 18 active · 0 validated · 2 deferred · 2 out of scope

## Recent Decisions

- LSTM: final hidden for clf/forecast, full sequence for anomaly
- Model/dataset registry pattern in run_experiment.py
- 3W CPU baseline uses TemporalSplitCV; GPU runs use StratifiedGroupKFoldCV

## Blockers

- (none)
