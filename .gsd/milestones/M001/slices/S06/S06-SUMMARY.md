---
id: S06
parent: M001
provides:
  - PatchTSTModel(BaseModel) wrapping HuggingFace PatchTST transformers
  - Baseline results on all 3 tracks (JSON in results/patchtst/)
requires:
  - slice: S03
    provides: BaseModel ABC, Trainer, ExperimentRunner
  - slice: S04
    provides: run_experiment registry, baseline comparison
affects: [S08]
key_files:
  - src/offshore_dl/models/patchtst.py
  - scripts/run_patchtst_baseline.py
  - results/patchtst/
key_decisions:
  - "PatchTST trained from scratch (not pretrained) — HF pretrained weights have mismatched channel dims for our data"
  - "Forecasting output: first channel from multi-channel prediction"
  - "Anomaly: PatchTSTForPrediction in reconstruction mode (prediction_length=window_size)"
patterns_established:
  - "HuggingFace model wrapper: construct PatchTSTConfig → instantiate HF class → bridge output format in forward()"
drill_down_paths: []
duration: ~1.5h
verification_result: pass
completed_at: 2026-03-16T00:00:00Z
---

# S06: PatchTST-FM (Fine-Tuned Foundation Model)

**PatchTST trains on all 3 tracks — best on Ganymede (MAE=1.11) and CDF (error=14.0), weaker on 3W classification (F1=0.12); 187 tests pass.**

## What Happened

Wrapped HuggingFace's PatchTST transformer behind BaseModel. Uses PatchTSTForClassification for 3W and PatchTSTForPrediction for Ganymede/CDF. Architecture configured from scratch with our data dimensions. PatchTST dramatically outperforms all other models on CDF anomaly detection (error_mean 14 vs LSTM 3699 vs DeepONet 3328) — the patch-based transformer captures temporal patterns much better for reconstruction. Also best on Ganymede forecasting (MAE 1.11 vs LSTM 2.57). Weaker on 3W classification with small architecture.

## Results

| Track | PatchTST | LSTM | DeepONet | Naive |
|-------|----------|------|----------|-------|
| 3W F1-macro | 0.12 | 0.18 | **0.23** | 0.10 |
| Ganymede MAE | **1.11** | 2.57 | 7.57 | 43.0 |
| CDF error_mean | **14.0** | 3699 | 3328 | — |

## Files Created/Modified

- `src/offshore_dl/models/patchtst.py` — PatchTSTModel (3 tasks)
- `src/offshore_dl/models/__init__.py` — Updated exports
- `src/offshore_dl/run_experiment.py` — PatchTST in MODEL_REGISTRY
- `scripts/run_patchtst_baseline.py` — Baseline runner
- `results/patchtst/*.json` — Baseline results
- `tests/test_patchtst.py` — 13 tests
