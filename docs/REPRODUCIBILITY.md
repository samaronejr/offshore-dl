# Reproducibility

Choose an execution class before installing anything. A working CPU import cannot validate CUDA kernels or a benchmark whose original assets are missing.

## CPU verification

Start in a fresh checkout with CPython 3.11. The measured interpreter was 3.11.14. Setup requires access to the pinned distributions and VCS source; the subsequent local checks are offline.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/ci/install_locked_cpu_environment.sh
make check-imports
make test
```

The [installer](../scripts/ci/install_locked_cpu_environment.sh) uses the [CPU lock](../requirements/cpu.lock.txt), installs the local package without re-resolving dependencies, and verifies the [JSON Schema extension](../requirements/verification-jsonschema.lock.txt). The [source map](consolidation-source-map.json) supplies its wheel identities. Keep the two locks intact. A general editable install from [project metadata](../pyproject.toml) is useful for development but is not this measured stack.

`make check-imports` must print this checkout’s `src/offshore_dl/__init__.py`. If it points elsewhere, stop and recreate the environment. The [CI guide](CI.md) explains which tests can run without external assets and why an inherited failure is still visible.

## Inputs and outputs

1. Match the [raw and processed directories](../data/README.md) to the [dataset contract](../configs/data/). Check original fingerprints, split definitions and masks. The [RRV1 identity record](../reports/rrv1/dataset-equivalence-c14939b5.md) concerns four particular immutable roots; a local directory with the same name is insufficient.
2. Record the Git revision, interpreter, lock hashes, configuration, model revision, seed, well or instance population, horizon, profile, target units and evaluation track. Fit only on the training partition. Keep final evaluation outside model selection.
3. Use a new campaign ID and output directory. Production writers may default to `results/post_fix/`; pass a dedicated path where supported. Never direct a new run into historical evidence. Check the [results index](../results/README.md) and the appropriate [validator](../scripts/README.md) before citing anything.

## GPU and cluster runs

The [Dockerfile](../docker/Dockerfile) builds CPython, compiles Mamba and causal convolution wheels, then verifies the `train` image against the [GPU lock](../requirements/gpu.lock.txt). [Runtime](../requirements/gpu-runtime.lock.txt) and [build](../requirements/mamba-build.lock.txt) pins serve different stages. Use an appropriate CUDA host, not the CPU verification environment.

```bash
docker build --target train -f docker/Dockerfile -t offshore-dl:train .
apptainer build offshore-dl_train.sif docker-daemon://offshore-dl:train
SIF_IMAGE="$PWD/offshore-dl_train.sif" scripts/singularity_run.sh python -m offshore_dl --help
```

The [wrapper](../scripts/singularity_run.sh) expects GPU passthrough and binds local data read-only. Check writable result, report and tracking mounts before use. Keep gated weights and access credentials outside Git. Model adapters are not proof of access to their weights.

For Slurm, inspect the [launcher inventory](../scripts/README.md), site account, partition, allocation, image digest, storage and campaign grant first. Use the exact granted feature/window and budget. A dry run or an unfilled [grant template](templates/stage2_fixed_grant.template.json) does not confer authorization. See [environment evidence](environment.md) for runtime-specific constraints.

## Legacy DVC graph

`dvc.yaml` is retained because the image build copies it. Its six `train_*` / `infer_*` baseline commands still refer to launchers now under [scripts/archive](../scripts/archive/). Its comparison stage targets the shared reports tree. **Do not run this graph against preserved outputs.** Use the [project map](PROJECT_MAP.md) for current entry points. Moving the commands back would not restore the old protocol.
