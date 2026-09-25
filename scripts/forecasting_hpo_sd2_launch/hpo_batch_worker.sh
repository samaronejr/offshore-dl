#!/usr/bin/env bash
# Runs inside a Slurm step; propagate that step's GPU binding through cleanenv.
set -euo pipefail
root=$1 local=$2 mode=$3 config=$4
pin=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["compute_source"]["commit"])' "$root/campaign.json")
for name in $(compgen -e); do
    case "$name" in SINGULARITY_*|APPTAINER_*) unset "$name";; esac
done
exec singularity exec --nv --no-home --cleanenv --pwd /compute \
    --bind "$root/checkout:/compute:ro" \
    --bind "$root/data/processed:/compute/data/processed:ro" \
    --bind "$root:$root:rw" --bind "$local:$local:rw" \
    "$root/sif/offshore-dl_train.sif" \
    env PYTHONPATH=/compute/src OFFSHORE_DL_SOURCE_COMMIT="$pin" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
    MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true \
    MLFLOW_TRACKING_URI="file://$root/mlruns" \
    /opt/venv/bin/python -s "$root/bin/hpo_batch_worker.py" "$mode" "$config"
