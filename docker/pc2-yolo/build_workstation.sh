#!/usr/bin/env bash
# Build the portable linux/amd64 ROS 2 YOLO26 workstation container (cpu, cuda, or rocm).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DOCKERFILE="${SCRIPT_DIR}/Dockerfile.workstation"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/yolo_config.sh"

TORCH_VARIANT="${TORCH_VARIANT:-cpu}"
BASE_IMAGE="${BASE_IMAGE:-}"
CPU_INDEX_URL="${CPU_INDEX_URL:-}"
CUDA_INDEX_URL="${CUDA_INDEX_URL:-}"
ROCM_INDEX_URL="${ROCM_INDEX_URL:-}"
IMAGE_TAG="${IMAGE_TAG:-}"
NO_CACHE=false
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Build the linux/amd64 workstation YOLO26 container for CPU, NVIDIA CUDA, or AMD ROCm.

Options:
  --variant <cpu|cuda|rocm>     PyTorch execution backend (default: cpu)
  --tag <image:tag>             Output Docker image tag (default: g1-yolo-workstation:<variant>)
  --base-image <image>          Override Dockerfile BASE_IMAGE build arg
  --cpu-index-url <url>         Override CPU_INDEX_URL build arg
  --cuda-index-url <url>        Override CUDA_INDEX_URL build arg
  --rocm-index-url <url>        Override ROCM_INDEX_URL build arg
  --no-cache                    Pass --no-cache to docker build
  --dry-run                     Print resolved docker build command and exit
  -h, --help                    Show this help message and exit
EOF
}

require_arg() {
    if [[ $# -lt 2 || -z "${2}" ]]; then
        echo "Error: option '$1' requires a value." >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --variant)
            require_arg "$@"
            TORCH_VARIANT="$2"
            shift 2
            ;;
        --tag)
            require_arg "$@"
            IMAGE_TAG="$2"
            shift 2
            ;;
        --base-image)
            require_arg "$@"
            BASE_IMAGE="$2"
            shift 2
            ;;
        --cpu-index-url)
            require_arg "$@"
            CPU_INDEX_URL="$2"
            shift 2
            ;;
        --cuda-index-url)
            require_arg "$@"
            CUDA_INDEX_URL="$2"
            shift 2
            ;;
        --rocm-index-url)
            require_arg "$@"
            ROCM_INDEX_URL="$2"
            shift 2
            ;;
        --no-cache)
            NO_CACHE=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown option '$1'." >&2
            usage >&2
            exit 2
            ;;
    esac
done

TORCH_VARIANT="$(yolo_validate_torch_variant "${TORCH_VARIANT}")" || exit 2
IMAGE_TAG="${IMAGE_TAG:-g1-yolo-workstation:${TORCH_VARIANT}}"

CMD=(
    docker build
    --platform linux/amd64
    -f "${DOCKERFILE}"
    --build-arg "TORCH_VARIANT=${TORCH_VARIANT}"
)

if [[ -n "${BASE_IMAGE}" ]]; then
    CMD+=(--build-arg "BASE_IMAGE=${BASE_IMAGE}")
fi
if [[ -n "${CPU_INDEX_URL}" ]]; then
    CMD+=(--build-arg "CPU_INDEX_URL=${CPU_INDEX_URL}")
fi
if [[ -n "${CUDA_INDEX_URL}" ]]; then
    CMD+=(--build-arg "CUDA_INDEX_URL=${CUDA_INDEX_URL}")
fi
if [[ -n "${ROCM_INDEX_URL}" ]]; then
    CMD+=(--build-arg "ROCM_INDEX_URL=${ROCM_INDEX_URL}")
fi
if [[ "${NO_CACHE}" == "true" ]]; then
    CMD+=(--no-cache)
fi

CMD+=(-t "${IMAGE_TAG}" "${REPO_ROOT}")

if [[ "${DRY_RUN}" == "true" ]]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

echo "Building ${IMAGE_TAG} (TORCH_VARIANT=${TORCH_VARIANT}, platform=linux/amd64)..."
exec "${CMD[@]}"
