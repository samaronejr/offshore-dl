# M002: GPU Production Runs & Full Benchmark

**Vision:** Close the 4 PARTIAL requirement gaps and 2 deferred requirements from M001 by containerizing the pipeline for GPU, running all 6 models at full scale with proper CV and multi-horizon sweeps, and regenerating publication output with production results and statistically significant comparisons.

## Success Criteria

- `docker build` produces a working GPU image and `docker run` trains LSTM on 3W in under 10 minutes
- All 6 models (LSTM, DeepONet, PatchTST, Chronos, TimesFM, TiRex) produce results on all applicable tracks
- Ganymede results exist for all 4 horizons (7d, 14d, 30d, 90d) and both modes (per_well, multi_well)
- 3W uses StratifiedGroupKFoldCV with full dataset (208k+ windows)
- Regenerated LaTeX tables contain production results with statistically significant comparisons (p<0.05 on at least one track)
- The same image runs under Singularity with `singularity pull docker://`

## Key Risks / Unknowns

- Docker GPU passthrough — the image must actually train on NVIDIA GPUs, not just build
- TimesFM on Python 3.11 in Docker — the wrapper is untested in the container environment
- TiRex CUDA 8.0+ requirement — may fail on older GPUs (V100 is 7.0, A100 is 8.0)
- Full 3W dataset (208k windows) training time — may need batch size / gradient accumulation tuning
- Singularity compatibility — some Docker features don't translate cleanly

## Proof Strategy

- Docker GPU training → retire in S01 by building the image and running LSTM on 3W with real GPU metrics
- TimesFM/TiRex in Docker → retire in S02 by running both FMs and getting real predictions
- Full-scale training time → retire in S03 by completing a full 3W run with StratifiedGroupKFoldCV
- Singularity compatibility → retire in S04 by running `singularity pull` and executing a training job

## Verification Classes

- Contract verification: existing 214+ tests pass inside container; new multi-horizon and per-well tests pass
- Integration verification: Docker image builds, runs GPU training, produces result JSONs; Singularity pulls and runs
- Operational verification: GPU memory fits within target cards (A100 40GB, V100 16GB); full training completes within NACAD time limits
- UAT / human verification: LaTeX tables visually inspected in COPPE template; dissertation advisor reviews results

## Milestone Definition of Done

This milestone is complete only when all are true:

- Docker image builds and trains all 6 models on GPU producing result JSONs
- Ganymede has results for all 4 horizons × both modes × all applicable models
- 3W has results with StratifiedGroupKFoldCV on full dataset
- Updated `reports/` contains production LaTeX tables with significant p-values
- Singularity compatibility is verified on NACAD (or documented with fallback)
- `dvc repro` reproduces all results inside the container

## Requirement Coverage

- Closes R003 (PARTIAL→PASS): multi-horizon exercised
- Closes R004 (PARTIAL→PASS): all 6 models produce results
- Closes R005 (PARTIAL→PASS): per-well vs multi-well exercised
- Closes R013 (PARTIAL→PASS): Docker built and tested on GPU
- Promotes R019 (deferred→active): production run scripts serve as the CLI
- Promotes R020 (deferred→active): Singularity def file or pull-from-Docker
- Leaves for later: none
- Orphan risks: none

## Slices

- [x] **S01: Docker GPU Pipeline — Build, Run, Verify** `risk:high` `depends:[]`
  > After this: `docker build` succeeds and `docker run` trains LSTM on 3W with real GPU metrics logged; a GPU-trained result JSON exists locally

- [x] **S02: TimesFM & TiRex — Zero-Shot FMs in Docker** `risk:high` `depends:[S01]`
  > After this: TimesFM and TiRex produce Ganymede forecasting and CDF anomaly results inside the Docker container; all 6 models have at least one result file

- [x] **S03: Full-Scale Production Runs** `risk:medium` `depends:[S01]`
  > After this: All trained models (LSTM, DeepONet, PatchTST) run with full epochs, proper CV, multi-horizon sweeps (7d/14d/30d/90d), and per-well vs multi-well on Ganymede; 3W uses StratifiedGroupKFoldCV with full dataset

- [x] **S04: Singularity & NACAD HPC Integration** `risk:medium` `depends:[S01]`
  > After this: The Docker image runs under Singularity via `singularity pull`; a Slurm job script exists and is tested on NACAD; at least one model trains successfully on HPC

- [x] **S05: Publication Output Refresh** `risk:low` `depends:[S02,S03]`
  > After this: `python -m offshore_dl.analysis.compare` regenerates LaTeX tables with all production results including 6-model comparison, multi-horizon analysis, and statistically significant p-values; updated `reports/` ready for dissertation chapter

## Boundary Map

### S01 → S02, S03, S04

Produces:
- Working Docker image (`offshore-dl:train`) that builds, installs the package, and trains models on GPU
- `scripts/docker_run.sh` — convenience wrapper for `docker run` with GPU passthrough and volume mounts
- Verified that `pytest` passes inside the container
- `docker/Dockerfile` updated with any fixes found during GPU testing

Consumes:
- `docker/Dockerfile` from M001/S01 (existing, may need patches)
- `pyproject.toml` with `[fm]` extras
- All model and training code from M001

### S01 → S02

Produces:
- Confirmed Python 3.11 environment inside Docker (required by TimesFM)
- GPU device accessible inside container

Consumes from S01:
- Working Docker image with GPU support

### S01 → S03

Produces:
- Container environment capable of running long training jobs
- Volume mount pattern for data/ and results/

Consumes from S01:
- Working Docker image
- GPU-verified training loop

### S01, S02 → S05

Produces:
- TimesFM and TiRex result JSONs in `results/timesfm/` and `results/tirex/`

Consumes from S01:
- Docker image
Consumes from S02:
- FM-specific dependencies installed and tested

### S01 → S04

Produces:
- Docker image tag that Singularity can pull

Consumes from S01:
- Working Docker image

### S03, S02 → S05

Produces:
- Production result JSONs for all models × all tracks × all horizons × all modes in `results/`
- Updated `results/baselines/` if baseline metrics change with full data

Consumes from S03:
- Full-scale trained model results
Consumes from S02:
- TimesFM and TiRex zero-shot results

### S05 (terminal)

Produces:
- Updated `reports/*.tex` — production LaTeX tables
- Updated `reports/comparison_summary.md`
- Updated `reports/statistical_tests.json` with significant p-values
- Multi-horizon analysis table (new)
- Per-well vs multi-well comparison table (new)

Consumes:
- All result JSONs from S02 and S03
