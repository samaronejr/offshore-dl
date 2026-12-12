#!/usr/bin/env bash
#SBATCH --account=hubdigital_coppe
#SBATCH --partition=lncc-h100_shared
#SBATCH --qos=normal_h100
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:3
#SBATCH --mem=120G
#SBATCH --time=20:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@900
#SBATCH --exclude=sdumont2nd2038
# All source/data/receipt gates remain in the legacy shell, not duplicated.
set -euo pipefail
: "${FHPO_BATCH_GPUS:?batch allocation size required}"
exec bash "$FHPO_ROOT/bin/slurm_hpo_cell.sh"
