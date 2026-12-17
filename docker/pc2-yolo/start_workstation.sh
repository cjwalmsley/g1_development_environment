#!/usr/bin/env bash
# Start the portable linux/amd64 YOLO26 Item detection container for CPU, CUDA, or ROCm.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/yolo_config.sh"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/workstation_common.sh"

# Host models directory is always bind-mounted read-only at /models (matching Compose).
YOLO_MODELS_DIR="/models"
yolo_init_defaults

TORCH_VARIANT="${TORCH_VARIANT:-cpu}"
DDS_MODE="${YOLO_DDS_MODE:-offline}"
HOST_MODELS_DIR="${YOLO_HOST_MODELS_DIR:-${REPO_ROOT}/models}"
CYCLONEDDS_CONFIG="${CYCLONEDDS_CONFIG:-${REPO_ROOT}/config/cyclonedds_linux.xml}"
CONTAINER_NAME="${CONTAINER_NAME:-g1_yolo_workstation}"
IMAGE_TAG="${IMAGE_TAG:-}"
BUILD_FIRST=false
FOLLOW_LOGS=true
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Start the portable workstation YOLO26 Item detection container (${CONTAINER_NAME})
for offline rosbag verification or live CycloneDDS inference on CPU, CUDA, or ROCm.

Workstation options:
  --variant <cpu|cuda|rocm>     Compute backend (default: cpu)
  --mode <offline|live>         DDS mode: offline (localhost) or live (G1 CycloneDDS) (default: offline)
  --models-dir <dir>            Host directory mounted read-only to /models (default: ${REPO_ROOT}/models)
  --cyclonedds-config <file>    Host CycloneDDS XML for --mode live (default: config/cyclonedds_linux.xml)
  --image <image:tag>           Docker image tag (default: g1-yolo-workstation:<variant>)
  --name <container>            Docker container name (default: g1_yolo_workstation)
  --build                       Build the workstation image before starting
  --no-logs, --detach           Start container detached without following docker logs
  --dry-run                     Print resolved docker commands and exit without running
  -h, --help                    Show this help message and exit

Perception options:
$(yolo_print_common_options)

Environment overrides:
  TORCH_VARIANT                 cpu, cuda, or rocm (default: cpu)
  YOLO_DDS_MODE                 offline or live (default: offline)
  YOLO_HOST_MODELS_DIR          Host models directory (default: <repo>/models)
  CYCLONEDDS_CONFIG             CycloneDDS XML path for live mode
  CONTAINER_NAME                Container name (default: g1_yolo_workstation)
  IMAGE_TAG                     Docker image tag (default: g1-yolo-workstation:<variant>)
  ROCM_RENDER_GID               Numeric host 'render' GID for --variant rocm (auto-detected if unset)
$(yolo_print_common_env)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --variant)
            yolo_require_arg "$@"
            TORCH_VARIANT="$2"
            shift 2
            ;;
        --mode)
            yolo_require_arg "$@"
            DDS_MODE="$2"
            shift 2
            ;;
        --models-dir)
            yolo_require_arg "$@"
            HOST_MODELS_DIR="$2"
            shift 2
            ;;
        --cyclonedds-config)
            yolo_require_arg "$@"
            CYCLONEDDS_CONFIG="$2"
            shift 2
            ;;
        --image)
            yolo_require_arg "$@"
            IMAGE_TAG="$2"
            shift 2
            ;;
        --name)
            yolo_require_arg "$@"
            CONTAINER_NAME="$2"
            shift 2
            ;;
        --build)
            BUILD_FIRST=true
            shift
            ;;
        --no-logs|--detach)
            FOLLOW_LOGS=false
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
            rc=0
            yolo_parse_common_flag "$1" "${2-}" || rc=$?
            if [[ "${rc}" -eq 0 ]]; then
                shift "${YOLO_PARSED_SHIFT}"
                continue
            elif [[ "${rc}" -eq 2 ]]; then
                exit 2
            fi
            echo "Error: unknown option '$1'." >&2
            usage >&2
            exit 2
            ;;
    esac
done

TORCH_VARIANT="$(yolo_validate_torch_variant "${TORCH_VARIANT}")" || exit 2
yolo_resolve_config || exit 2

HOST_MODELS_DIR="$(yolo_resolve_abs_path "${HOST_MODELS_DIR}")"
CYCLONEDDS_CONFIG="$(yolo_resolve_abs_path "${CYCLONEDDS_CONFIG}")"
IMAGE_TAG="${IMAGE_TAG:-g1-yolo-workstation:${TORCH_VARIANT}}"

if [[ "${DRY_RUN}" != "true" && ! -d "${HOST_MODELS_DIR}" ]]; then
    echo "Error: host models directory not found at '${HOST_MODELS_DIR}'." >&2
    echo "Create it and place trained .pt or .onnx weights inside, or pass --models-dir." >&2
    exit 1
fi

yolo_validate_dds_config "${DDS_MODE}" "${CYCLONEDDS_CONFIG}" || exit $?

DOCKER_ARGS=(
    docker run -d
    --name "${CONTAINER_NAME}"
    --network host
    --ipc host
)

case "${TORCH_VARIANT}" in
    cpu)
        ;;
    cuda)
        DOCKER_ARGS+=(--gpus all)
        ;;
    rocm)
        DOCKER_ARGS+=(
            --device /dev/kfd
            --device /dev/dri
            --group-add video
            --security-opt seccomp=unconfined
        )
        RENDER_GID="${ROCM_RENDER_GID:-}"
        if [[ -n "${RENDER_GID}" ]]; then
            if [[ ! "${RENDER_GID}" =~ ^[0-9]+$ ]]; then
                echo "Error: ROCM_RENDER_GID must be a numeric group ID, got '${RENDER_GID}'." >&2
                exit 2
            fi
        elif command -v getent >/dev/null 2>&1; then
            render_entry="$(getent group render 2>/dev/null || true)"
            if [[ -n "${render_entry}" ]]; then
                IFS=':' read -r _ _ RENDER_GID _ <<< "${render_entry}"
            fi
        fi
        if [[ "${RENDER_GID}" =~ ^[0-9]+$ ]]; then
            DOCKER_ARGS+=(--group-add "${RENDER_GID}")
        fi
        if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
            DOCKER_ARGS+=(-e "HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION}")
        fi
        ;;
esac

yolo_append_docker_dds_args "${DDS_MODE}" "${CYCLONEDDS_CONFIG}" DOCKER_ARGS
DOCKER_ARGS+=(-e YOLO_CONFIG_DIR=/tmp/Ultralytics)
yolo_append_docker_env_args DOCKER_ARGS

DOCKER_ARGS+=(
    -v "${HOST_MODELS_DIR}:/models:ro"
    "${IMAGE_TAG}"
)

if [[ "${BUILD_FIRST}" == "true" ]]; then
    BUILD_CMD=(
        "${SCRIPT_DIR}/build_workstation.sh"
        --variant "${TORCH_VARIANT}"
        --tag "${IMAGE_TAG}"
    )
    if [[ "${DRY_RUN}" == "true" ]]; then
        BUILD_CMD+=(--dry-run)
    fi
    "${BUILD_CMD[@]}"
fi

if [[ "${DRY_RUN}" == "true" ]]; then
    printf '%q ' "${DOCKER_ARGS[@]}"
    printf '\n'
    exit 0
fi

EXISTING_CONTAINERS="$(docker ps -a --format '{{.Names}}')"
if grep -qx "${CONTAINER_NAME}" <<< "${EXISTING_CONTAINERS}"; then
    echo "Removing existing container ${CONTAINER_NAME}..."
    docker rm -f "${CONTAINER_NAME}"
fi

echo "Starting ${CONTAINER_NAME} (${IMAGE_TAG}, variant=${TORCH_VARIANT}, mode=${DDS_MODE}, model=${YOLO_RESOLVED_MODEL_PATH})..."
"${DOCKER_ARGS[@]}"

if [[ "${FOLLOW_LOGS}" == "true" ]]; then
    exec docker logs -f "${CONTAINER_NAME}"
fi
