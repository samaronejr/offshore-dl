# Reproducibility

Pick the target execution environment before installing packages. The CPU verification environment covers synthetic unit and contract tests; CUDA/Mamba models and full dataset runs require the GPU stack.

## CPU verification environment

Start from a fresh checkout using **CPython 3.11** (the reference environment was built on 3.11.14). Package installation requires network access or a local wheel cache; once installed, all verification commands run offline.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/ci/install_locked_cpu_environment.sh
make check-imports
make test
```

The installer script ([install_locked_cpu_environment.sh](../scripts/ci/install_locked_cpu_environment.sh)) installs [requirements/cpu.lock.txt](../requirements/cpu.lock.txt), binds the local package without re-resolving versions, and adds the pinned JSON Schema verification layer in [requirements/verification-jsonschema.lock.txt](../requirements/verification-jsonschema.lock.txt) using wheel hashes from [consolidation-source-map.json](consolidation-source-map.json). Leave both lockfiles untouched; if you want optional development extras from [pyproject.toml](../pyproject.toml), create a separate virtual environment.

Confirm that `make check-imports` prints this checkout's `src/offshore_dl/__init__.py`. If it resolves elsewhere, recreate the virtual environment before running tests. See [docs/CI.md](CI.md) for what `make test` covers offline and how inherited failures are tracked.

## Data and experiment outputs

1. Place raw and processed files according to [data/README.md](../data/README.md) and the corresponding [configs/data/](../configs/data/) files. Check dataset fingerprints, split files, and masks against the campaign spec; [dataset-equivalence-c14939b5.md](../reports/rrv1/dataset-equivalence-c14939b5.md) records the four immutable roots audited under RRV1.
2. Log the Git commit, Python version, lock hashes, YAML layers, pretrained model revision, seed, well/instance population, horizon, preprocessing profile, target scale, and evaluation track. Fit scalers and imputers on training partitions only, and keep held-out evaluation isolated from model selection.
3. Write new runs to a fresh campaign ID and output directory rather than overwriting existing artifacts under `results/post_fix/`. Check [results/README.md](../results/README.md) and run the relevant validator in [scripts/README.md](../scripts/README.md) before quoting new figures.

## GPU containers and HPC

[docker/Dockerfile](../docker/Dockerfile) builds CPython, compiles `mamba-ssm` and `causal-conv1d`, and verifies the `train` target against [requirements/gpu.lock.txt](../requirements/gpu.lock.txt) (with build/runtime subsets in [gpu-runtime.lock.txt](../requirements/gpu-runtime.lock.txt) and [mamba-build.lock.txt](../requirements/mamba-build.lock.txt)). Build and run it on a CUDA-capable host:

```bash
docker build --target train -f docker/Dockerfile -t offshore-dl:train .
apptainer build offshore-dl_train.sif docker-daemon://offshore-dl:train
SIF_IMAGE="$PWD/offshore-dl_train.sif" scripts/singularity_run.sh python -m offshore_dl --help
```

[scripts/singularity_run.sh](../scripts/singularity_run.sh) expects GPU passthrough and mounts local data read-only. Verify writable mounts for results, reports, and tracking logs before submitting jobs, and keep gated model weights and credentials outside Git.

Before submitting Slurm jobs on Santos Dumont or another cluster, review the launcher scripts in [scripts/README.md](../scripts/README.md) along with the account, partition, image digest, storage paths, and grant settings (see [templates/stage2_fixed_grant.template.json](templates/stage2_fixed_grant.template.json) and [environment.md](environment.md)).

## Legacy DVC pipeline

`dvc.yaml` stays at the repository root because the container build copies it. Six of its `train_*` and `infer_*` stages still point to archived baseline scripts in [scripts/archive/](../scripts/archive/), and its comparison stage writes into `reports/`. Leave it unexecuted against preserved reports and launch current workflows through [docs/PROJECT_MAP.md](PROJECT_MAP.md).
