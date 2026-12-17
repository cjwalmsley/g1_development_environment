#!/usr/bin/env bash
# Start the portable linux/amd64 YOLO26 Item detection container for CPU, CUDA, or ROCm.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/yolo_config.sh"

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
$(yolo_print_common_env)
EOF
}

require_arg() {
    if [[ $# -lt 2 || -z "${2}" ]]; then
        echo "Error: option '$1' requires a value." >&2
        exit 2
    fi
}

resolve_abs_path() {
    local target="$1"
    if [[ "${target}" == /* ]]; then
        printf '%s\n' "${target}"
    else
        printf '%s/%s\n' "$(pwd)" "${target#./}"
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --variant)
            require_arg "$@"
            TORCH_VARIANT="$2"
            shift 2
            ;;
        --mode)
            require_arg "$@"
            DDS_MODE="$2"
            shift 2
            ;;
        --models-dir)
            require_arg "$@"
            HOST_MODELS_DIR="$2"
            shift 2
            ;;
        --cyclonedds-config)
            require_arg "$@"
            CYCLONEDDS_CONFIG="$2"
            shift 2
            ;;
        --image)
            require_arg "$@"
            IMAGE_TAG="$2"
            shift 2
            ;;
        --name)
            require_arg "$@"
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
case "${DDS_MODE}" in
    offline|live) ;;
    *)
        echo "Error: invalid --mode '${DDS_MODE}'. Expected 'offline' or 'live'." >&2
        exit 2
        ;;
esac

yolo_resolve_config || exit 2

HOST_MODELS_DIR="$(resolve_abs_path "${HOST_MODELS_DIR}")"
CYCLONEDDS_CONFIG="$(resolve_abs_path "${CYCLONEDDS_CONFIG}")"
IMAGE_TAG="${IMAGE_TAG:-g1-yolo-workstation:${TORCH_VARIANT}}"

if [[ "${DRY_RUN}" != "true" && ! -d "${HOST_MODELS_DIR}" ]]; then
    echo "Error: host models directory not found at '${HOST_MODELS_DIR}'." >&2
    echo "Create it and place trained .pt or .onnx weights inside, or pass --models-dir." >&2
    exit 1
fi

if [[ "${DDS_MODE}" == "live" && ! -f "${CYCLONEDDS_CONFIG}" ]]; then
    echo "Error: CycloneDDS config not found at '${CYCLONEDDS_CONFIG}' for --mode live." >&2
    exit 1
fi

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
        if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
            DOCKER_ARGS+=(-e "HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION}")
        fi
        ;;
esac

DOCKER_ARGS+=(
    -e HOME=/tmp
    -e ROS_LOG_DIR=/tmp
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    -e YOLO_CONFIG_DIR=/tmp/Ultralytics
)

if [[ -n "${ROS_DOMAIN_ID:-}" ]]; then
    DOCKER_ARGS+=(-e "ROS_DOMAIN_ID=${ROS_DOMAIN_ID}")
fi

if [[ "${DDS_MODE}" == "live" ]]; then
    DOCKER_ARGS+=(
        -e CYCLONEDDS_URI=file:///etc/cyclonedds/cyclonedds_linux.xml
        -e ROS_LOCALHOST_ONLY=0
        -v "${CYCLONEDDS_CONFIG}:/etc/cyclonedds/cyclonedds_linux.xml:ro"
    )
else
    DOCKER_ARGS+=(-e ROS_LOCALHOST_ONLY=1)
fi

DOCKER_ARGS+=(
    -e "YOLO_MODELS_DIR=${YOLO_MODELS_DIR}"
    -e "YOLO_MODEL_PATH=${YOLO_RESOLVED_MODEL_PATH}"
    -e "YOLO_DEVICE=${YOLO_RESOLVED_DEVICE}"
    -e "YOLO_CONF_THRESHOLD=${YOLO_RESOLVED_CONF_THRESHOLD}"
    -e "YOLO_IOU_THRESHOLD=${YOLO_RESOLVED_IOU_THRESHOLD}"
    -e "YOLO_IMGSZ=${YOLO_RESOLVED_IMGSZ}"
    -e "YOLO_MAX_FPS=${YOLO_RESOLVED_MAX_FPS}"
    -e "YOLO_PUBLISH_ANNOTATED_IMAGE=${YOLO_RESOLVED_PUBLISH_ANNOTATED_IMAGE}"
)

if [[ -n "${YOLO_RESOLVED_ITEM_CLASS_NAMES}" ]]; then
    DOCKER_ARGS+=(-e "YOLO_ITEM_CLASS_NAMES=${YOLO_RESOLVED_ITEM_CLASS_NAMES}")
fi

DOCKER_ARGS+=(
    -v "${HOST_MODELS_DIR}:/models:ro"
    "${IMAGE_TAG}"
)

if [[ "${DRY_RUN}" == "true" ]]; then
    if [[ "${BUILD_FIRST}" == "true" ]]; then
        "${SCRIPT_DIR}/build_workstation.sh" \
            --variant "${TORCH_VARIANT}" \
            --tag "${IMAGE_TAG}" \
            --dry-run
    fi
    printf '%q ' "${DOCKER_ARGS[@]}"
    printf '\n'
    exit 0
fi

if [[ "${BUILD_FIRST}" == "true" ]]; then
    "${SCRIPT_DIR}/build_workstation.sh" \
        --variant "${TORCH_VARIANT}" \
        --tag "${IMAGE_TAG}"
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
