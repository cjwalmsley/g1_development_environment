#!/usr/bin/env bash
#SBATCH --job-name=g1-yolo26s-items
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail

REPO_DIR="${YOLO_REPO_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"

# Optional cluster environment hooks (set before sbatch --export or in ~/.bashrc)
if [[ -n "${YOLO_HPC_MODULES:-}" ]] && command -v module >/dev/null 2>&1; then
    for mod in ${YOLO_HPC_MODULES}; do
        module load "${mod}"
    done
fi

if [[ -n "${YOLO_VENV_DIR:-}" && -f "${YOLO_VENV_DIR}/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${YOLO_VENV_DIR}/bin/activate"
elif [[ -n "${YOLO_CONDA_ENV:-}" ]] && command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${YOLO_CONDA_ENV}"
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

exec "${REPO_DIR}/scripts/train_yolo26.sh" \
    --target slurm \
    --model "${YOLO_MODEL:-yolo26s.pt}" \
    --data "${YOLO_DATA:-${REPO_DIR}/config/g1_items_dataset.yaml}" \
    --epochs "${YOLO_EPOCHS:-100}" \
    --batch "${YOLO_BATCH:-32}" \
    --imgsz "${YOLO_IMGSZ:-640}" \
    --workers "${YOLO_WORKERS:-${SLURM_CPUS_PER_TASK:-4}}" \
    --project "${YOLO_PROJECT:-${REPO_DIR}/runs/detect}" \
    --name "${YOLO_NAME:-g1_items_yolo26s_hpc_${SLURM_JOB_ID:-local}}" \
    "$@"
