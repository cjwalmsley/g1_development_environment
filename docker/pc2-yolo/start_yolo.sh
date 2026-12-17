#!/usr/bin/env bash
# Single-command local/remote startup for the Unitree G1 PC2 Jetson YOLO26 container.
# Mirrors docker/pc2-realsense/start_realsense.sh while remaining decoupled from RealSense.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

resolve_helper() {
    local filename="$1"
    local fallback_dir="${HOME:-/tmp}/g1_pc2_yolo"
    if [[ -f "${SCRIPT_DIR}/${filename}" ]]; then
        printf '%s\n' "${SCRIPT_DIR}/${filename}"
    elif [[ -f "${fallback_dir}/${filename}" ]]; then
        printf '%s\n' "${fallback_dir}/${filename}"
    else
        echo "Error: ${filename} not found in '${SCRIPT_DIR}' or '${fallback_dir}'." >&2
        exit 1
    fi
}

YOLO_CONFIG_PATH="$(resolve_helper "yolo_config.sh")"
PC2_COMMON_PATH="$(resolve_helper "pc2_common.sh")"

# shellcheck disable=SC1090
source "${YOLO_CONFIG_PATH}"
# shellcheck disable=SC1090
source "${PC2_COMMON_PATH}"

MODEL_PATH_EXPLICIT=false
IMGSZ_EXPLICIT=false
if [[ -n "${YOLO_MODEL_PATH+x}" ]]; then
    MODEL_PATH_EXPLICIT=true
fi
if [[ -n "${YOLO_IMGSZ+x}" ]]; then
    IMGSZ_EXPLICIT=true
fi

# Host models directory is always bind-mounted read-only at /models.
YOLO_MODELS_DIR="/models"
yolo_init_defaults

TARGET="${G1_PC2_TARGET:-unitree@192.168.123.164}"
HOST_MODELS_DIR="${YOLO_HOST_MODELS_DIR:-${HOME:-/tmp}/g1_pc2_yolo/models}"
HOST_MODELS_DIR_EXPLICIT=false
if [[ -n "${YOLO_HOST_MODELS_DIR+x}" ]]; then
    HOST_MODELS_DIR_EXPLICIT=true
fi
CYCLONEDDS_CONFIG_EXPLICIT=false
if [[ -n "${CYCLONEDDS_CONFIG+x}" ]]; then
    CYCLONEDDS_CONFIG_EXPLICIT=true
fi
CYCLONEDDS_CONFIG="${CYCLONEDDS_CONFIG:-${HOME:-/tmp}/g1_pc2_yolo/cyclonedds_pc2.xml}"
if [[ -n "${CYCLONEDDS_CONFIG_OVERRIDE+x}" ]]; then
    CYCLONEDDS_CONFIG="${CYCLONEDDS_CONFIG_OVERRIDE}"
    CYCLONEDDS_CONFIG_EXPLICIT=true
fi
CONTAINER_NAME="${CONTAINER_NAME:-g1_pc2_yolo}"
IMAGE_TAG="${IMAGE_TAG:-g1-pc2-yolo:arm64}"
MODE=""
FOLLOW_LOGS=true
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Start the standalone PC2 Jetson YOLO26 Item detection container (${CONTAINER_NAME})
using --runtime nvidia, host networking/IPC, CycloneDDS PC2 config, and mounted /models.
Auto-detects local mode on PC2 (/etc/nv_tegra_release) or remote mode over ssh -t.

PC2 options:
  --local                       Run directly on this machine (PC2)
  --remote [user@host]          Run on PC2 over ssh -t (default target: ${TARGET})
  --target, --host <user@host>  Force remote mode with the specified SSH target
  --models-dir <dir>            Host models directory mounted read-only to /models
                                (default: ~/g1_pc2_yolo/models)
  --cyclonedds-config <file>    Path to cyclonedds_pc2.xml on PC2
                                (default: ~/g1_pc2_yolo/cyclonedds_pc2.xml)
  --image <image:tag>           Docker image tag (default: g1-pc2-yolo:arm64)
  --name <container>            Container name (default: g1_pc2_yolo)
  --no-logs, --detach           Start container detached without following docker logs
  --dry-run                     Print resolved docker/ssh command and exit
  -h, --help                    Show this help message and exit

Perception options:
$(yolo_print_common_options)

Environment overrides:
  G1_PC2_TARGET                 SSH target (default: unitree@192.168.123.164)
  YOLO_HOST_MODELS_DIR          Host models directory (default: ~/g1_pc2_yolo/models)
  CYCLONEDDS_CONFIG             Path to cyclonedds_pc2.xml on PC2
  CONTAINER_NAME                Container name (default: g1_pc2_yolo)
  IMAGE_TAG                     Docker image tag (default: g1-pc2-yolo:arm64)
  EXPECTED_L4T_RELEASE          Expected L4T release for preflight check (default: R35.3.1)
$(yolo_print_common_env)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --local)
            MODE="local"
            shift
            ;;
        --remote)
            MODE="remote"
            if [[ $# -ge 2 && "${2}" != -* ]]; then
                TARGET="$2"
                shift 2
            else
                shift
            fi
            ;;
        --target|--host)
            pc2_require_target_arg "$@"
            MODE="remote"
            TARGET="$2"
            shift 2
            ;;
        --models-dir)
            pc2_require_arg "$@"
            HOST_MODELS_DIR="$2"
            HOST_MODELS_DIR_EXPLICIT=true
            shift 2
            ;;
        --cyclonedds-config)
            pc2_require_arg "$@"
            CYCLONEDDS_CONFIG="$2"
            CYCLONEDDS_CONFIG_EXPLICIT=true
            shift 2
            ;;
        --image)
            pc2_require_arg "$@"
            IMAGE_TAG="$2"
            shift 2
            ;;
        --name)
            pc2_require_arg "$@"
            CONTAINER_NAME="$2"
            shift 2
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
            flag_name="${1%%=*}"
            rc=0
            yolo_parse_common_flag "$1" "${2-}" || rc=$?
            if [[ "${rc}" -eq 0 ]]; then
                if [[ "${flag_name}" == "--model-path" || "${flag_name}" == "--model" ]]; then
                    MODEL_PATH_EXPLICIT=true
                elif [[ "${flag_name}" == "--imgsz" ]]; then
                    IMGSZ_EXPLICIT=true
                fi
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

yolo_resolve_config || exit 2

if [[ -z "${MODE}" ]]; then
    MODE="$(pc2_detect_mode)"
fi

if [[ "${MODE}" == "remote" ]]; then
    REMOTE_ENV=(
        "CONTAINER_NAME=$(printf '%q' "${CONTAINER_NAME}")"
        "IMAGE_TAG=$(printf '%q' "${IMAGE_TAG}")"
    )
    SKIP_MODEL="false"
    SKIP_IMGSZ="false"
    if [[ "${MODEL_PATH_EXPLICIT}" != "true" ]]; then
        SKIP_MODEL="true"
    fi
    if [[ "${IMGSZ_EXPLICIT}" != "true" ]]; then
        SKIP_IMGSZ="true"
    fi
    pc2_append_yolo_env_args "shell" REMOTE_ENV "${SKIP_MODEL}" "${SKIP_IMGSZ}"

    if [[ "${HOST_MODELS_DIR_EXPLICIT}" == "true" ]]; then
        REMOTE_ENV+=("YOLO_HOST_MODELS_DIR=$(printf '%q' "${HOST_MODELS_DIR}")")
    fi
    if [[ "${CYCLONEDDS_CONFIG_EXPLICIT}" == "true" ]]; then
        REMOTE_ENV+=("CYCLONEDDS_CONFIG_OVERRIDE=$(printf '%q' "${CYCLONEDDS_CONFIG}")")
    fi
    if [[ -n "${ROS_DOMAIN_ID:-}" ]]; then
        REMOTE_ENV+=("ROS_DOMAIN_ID=$(printf '%q' "${ROS_DOMAIN_ID}")")
    fi
    if [[ -n "${EXPECTED_L4T_RELEASE:-}" ]]; then
        REMOTE_ENV+=("EXPECTED_L4T_RELEASE=$(printf '%q' "${EXPECTED_L4T_RELEASE}")")
    fi

    REMOTE_ARGS=("--local")
    if [[ "${FOLLOW_LOGS}" == "false" ]]; then
        REMOTE_ARGS+=("--no-logs")
    fi
    if [[ "${DRY_RUN}" == "true" ]]; then
        REMOTE_ARGS+=("--dry-run")
        printf 'ssh -t %q <bundled start_yolo.sh %s>\n' "${TARGET}" "${REMOTE_ARGS[*]}"
        exit 0
    fi

    if ! command -v ssh >/dev/null 2>&1; then
        echo "Error: 'ssh' command not found on PATH." >&2
        exit 1
    fi

    printf -v ENV_PREFIX '%s ' "${REMOTE_ENV[@]}"
    printf -v ARG_SUFFIX '%q ' "${REMOTE_ARGS[@]}"
    REMOTE_CMD="$(pc2_build_remote_bundle_cmd "${BASH_SOURCE[0]}" "${YOLO_CONFIG_PATH}" "${PC2_COMMON_PATH}" "${ENV_PREFIX}" "${ARG_SUFFIX}")"

    echo "Running YOLO26 startup on ${TARGET}..."
    exec ssh -t "${TARGET}" "${REMOTE_CMD}"
fi

HOST_MODELS_DIR="$(pc2_resolve_abs_path "${HOST_MODELS_DIR}")"
CYCLONEDDS_CONFIG="$(pc2_resolve_abs_path "${CYCLONEDDS_CONFIG}")"

pc2_check_l4t_release

pc2_load_active_model_env "${HOST_MODELS_DIR}"
if [[ "${MODEL_PATH_EXPLICIT}" != "true" ]]; then
    if [[ -n "${PC2_ACTIVE_MODEL_PATH}" ]]; then
        YOLO_MODEL_PATH="${PC2_ACTIVE_MODEL_PATH}"
    elif [[ -f "${HOST_MODELS_DIR}/best.engine" ]]; then
        YOLO_MODEL_PATH="/models/best.engine"
    else
        YOLO_MODEL_PATH="/models/best.pt"
    fi
fi
if [[ "${IMGSZ_EXPLICIT}" != "true" && -n "${PC2_ACTIVE_IMGSZ}" ]]; then
    YOLO_IMGSZ="${PC2_ACTIVE_IMGSZ}"
fi

yolo_resolve_config || exit 2

DOCKER_ARGS=(
    docker run -d
    --name "${CONTAINER_NAME}"
    --runtime nvidia
    --network host
    --ipc host
    -e HOME=/tmp
    -e ROS_LOG_DIR=/tmp
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    -e CYCLONEDDS_URI=file:///etc/cyclonedds/cyclonedds_pc2.xml
    -e YOLO_CONFIG_DIR=/tmp/Ultralytics
)
if [[ -n "${ROS_DOMAIN_ID:-}" ]]; then
    DOCKER_ARGS+=(-e "ROS_DOMAIN_ID=${ROS_DOMAIN_ID}")
fi
pc2_append_yolo_env_args "docker" DOCKER_ARGS
DOCKER_ARGS+=(
    -v "${CYCLONEDDS_CONFIG}:/etc/cyclonedds/cyclonedds_pc2.xml:ro"
    -v "${HOST_MODELS_DIR}:/models:ro"
    "${IMAGE_TAG}"
)

if [[ "${DRY_RUN}" == "true" ]]; then
    printf '%q ' "${DOCKER_ARGS[@]}"
    printf '\n'
    exit 0
fi

if [[ ! -f "${CYCLONEDDS_CONFIG}" ]]; then
    echo "Error: CycloneDDS config not found at '${CYCLONEDDS_CONFIG}'." >&2
    echo "Deploy it first (or pass --cyclonedds-config)." >&2
    exit 1
fi

if [[ ! -d "${HOST_MODELS_DIR}" ]]; then
    echo "Error: models directory not found at '${HOST_MODELS_DIR}'." >&2
    echo "Create it and place trained .engine or .pt weights inside, or pass --models-dir." >&2
    exit 1
fi

EXISTING_CONTAINERS="$(docker ps -a --format '{{.Names}}')"
if grep -qx "${CONTAINER_NAME}" <<< "${EXISTING_CONTAINERS}"; then
    echo "Removing existing container ${CONTAINER_NAME}..."
    docker rm -f "${CONTAINER_NAME}"
fi

echo "Starting ${CONTAINER_NAME} (${IMAGE_TAG}, model=${YOLO_RESOLVED_MODEL_PATH}, imgsz=${YOLO_RESOLVED_IMGSZ}, device=${YOLO_RESOLVED_DEVICE})..."
"${DOCKER_ARGS[@]}"

if [[ "${FOLLOW_LOGS}" == "true" ]]; then
    exec docker logs -f "${CONTAINER_NAME}"
fi
