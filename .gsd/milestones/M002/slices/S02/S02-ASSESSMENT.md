---
id: S02-ASSESSMENT
slice: S02
milestone: M002
assessed_at: 2026-03-16
verdict: roadmap_unchanged
---

# S02 Roadmap Assessment

## Verdict: Roadmap is unchanged

S02 retired its intended risk (TimesFM/TiRex in Docker) cleanly. The remaining slices S03, S04, and S05 are still accurate and sequenced correctly.

## Success Criteria Coverage

- `docker build` GPU image + LSTM on 3W → **already proven in S01 [x]**
- All 6 models produce results on applicable tracks → **proven in S02 [x]**; S03/S05 deepen coverage
- Ganymede results for all 4 horizons × both modes → **S03** ✓
- 3W StratifiedGroupKFoldCV with full dataset → **S03** ✓
- Regenerated LaTeX tables with significant p-values → **S05** ✓
- Singularity pull and execution → **S04** ✓

All criteria have at least one remaining owning slice. Coverage check passes.

## Why No Changes Are Needed

**S03 (Full-Scale Production Runs):** Still accurately scoped. MODEL_REGISTRY is now complete with all 6 models (as anticipated), so S03 can exercise all models in multi-horizon/per-well sweeps without additional wiring. The FM inference times (TiRex 4s, TimesFM 1.8s on Ganymede) confirm they fit within production run budgets. No scope change needed.

**S04 (Singularity & NACAD):** Completely unaffected by S02. Docker image was already GPU-verified in S01; S02 adds FM deps to it. The TiRex fragility note (CUDA 7.0 V100 may need `XLSTM_DISABLE_CUDA=1`) is documented in S02-SUMMARY forward intelligence and does not change S04's scope — it just adds one diagnostic step if needed.

**S05 (Publication Output Refresh):** The boundary contract said "Consumes from S02: TimesFM and TiRex zero-shot results" — those results now exist (`results/{timesfm,tirex}/{ganymede,cdf}.json`). The `compare` DVC stage already has all 6 model deps wired. S05 can proceed as planned after S03.

## Requirement Coverage

Still sound. R003 (PARTIAL) and R005 (PARTIAL) remain owned by S03. R013 Singularity half remains owned by S04. R004 is now PASS. All 16 PASS requirements remain proven; no requirement regressed.

## Known Fragilities Carried Forward

- HF_TOKEN runtime dependency for TimesFM — handled via `--env-file .env` in docker_run.sh
- CDF single-fold std=0.0 — improves with S03 multi-fold GPU runs; not a bug
- TimesFM 1.0 vs future 2.0 — D#39 flagged for revisit when Google releases pytorch variant
- TiRex on V100 (sm_70) — may need `XLSTM_DISABLE_CUDA=1`; S04 should test on actual NACAD hardware
