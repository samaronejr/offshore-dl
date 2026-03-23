# S03 Roadmap Assessment

**Outcome: Roadmap is fine. No changes needed.**

## What S03 Delivered

S03 retired its risk ("Full-scale training time" per the proof strategy) by:
- Wiring the 192-run Ganymede sweep (`run_production_ganymede.py`) covering 6 models × 4 horizons × 2 modes
- Delivering `run_production_3w.py` on the full 208k-sample 3W dataset with TemporalSplitCV
- Adding `--horizon` / `--mode` CLI flags with horizon-aware output naming
- Smoke-testing LSTM at max-epochs=1: 32 files produced across all 4 horizons × 8 targets
- Passing 230 tests (8 FM library skips expected)

## Success Criterion Coverage

| Criterion | Remaining owner |
|---|---|
| `docker build` produces working GPU image | S01 ✅ done; S04 for Singularity |
| All 6 models produce results on all applicable tracks | S05 (GPU execution; 6-model capability proven in S02) |
| Ganymede results for all 4 horizons × both modes × all applicable models | S05 (infrastructure from S03; GPU production run is S05 pre-req) |
| 3W uses full dataset production run | S05 (TemporalSplitCV replaces StratifiedGroupKFoldCV per D#41 — criterion language outdated but coverage is sound) |
| Regenerated LaTeX tables with production results + significant p-values | S05 |
| Same image runs under Singularity | S04 |

All criteria have remaining owners. No blocking issues.

## D#41 Impact

The milestone success criterion says "StratifiedGroupKFoldCV" but D#41 (S03) establishes TemporalSplitCV as the correct 3W production strategy because folds_clf_02.csv is v1.x format with 0/1568 instance ID overlap against v2.0.0 parquets. The criterion text is outdated but the coverage intent is met: full 3W dataset runs with a valid temporal CV strategy.

## Boundary Contracts for Remaining Slices

**S04 (Singularity & NACAD HPC):** Unaffected by S03. Depends on S01's Docker image which is validated. No changes.

**S05 (Publication Output Refresh):** S03 surfaced one concrete S05 task: `compare.py` must be updated to read `ganymede_h{H}_{mode}.json` and `ganymede_h{H}_per_well_{well}.json` instead of flat `ganymede.json`. This was already implicit in S05's description. S05 also requires the GPU production run (`run_production_ganymede.py --device cuda` + `run_production_3w.py --device cuda`) to execute before `compare.py` produces meaningful statistical results. The legacy `ganymede.json` (h30 multi_well copy) maintains backward compat during the transition.

## Requirement Coverage

All 18 active requirements remain at PASS. R003 and R005 advanced from PARTIAL → PASS in S03. Requirement coverage is sound.
