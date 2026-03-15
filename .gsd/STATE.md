# GSD State

**Active Milestone:** M001: Experimental Pipeline
**Active Slice:** S07: Zero-Shot Foundation Models
**Active Task:** none (S07 not yet planned)
**Phase:** planning
**Slice Branch:** main (S06 merged, S07 branch pending)
**Active Workspace:** /home/samarone/Documents/final_msc_prh
**Next Action:** Plan S07 — task decomposition for TimesFM/Chronos-2/TiRex zero-shot inference
**Last Updated:** 2026-03-15
**Requirements Status:** 18 active · 0 validated · 2 deferred · 2 out of scope

## Recent Decisions

- PatchTST from scratch (not pretrained) — HF weights incompatible with our channel dims
- HF model wrapper pattern: PatchTSTConfig → HF class → bridge forward output
- PatchTST dramatically best on CDF (error=14) and Ganymede (MAE=1.11)

## Blockers

- (none)
