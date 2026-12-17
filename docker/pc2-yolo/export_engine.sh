#!/usr/bin/env bash
# Single-command on-PC2 TensorRT FP16 export helper for Unitree G1 PC2 (L4T R35.3.1).
# Compiles mounted portable .pt weights into a PC2-native .engine file and updates active_model.env.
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

TARGET="${G1_PC2_TARGET:-unitree@192.168.123.164}"
HOST_MODELS_DIR="${YOLO_HOST_MODELS_DIR:-${HOME:-/tmp}/g1_pc2_yolo/models}"
MODELS_DIR_EXPLICIT=false
MODEL_SPEC="${YOLO_EXPORT_MODEL:-best.pt}"
OUTPUT_SPEC="${YOLO_EXPORT_OUTPUT:-}"
IMGSZ="${YOLO_EXPORT_IMGSZ:-640}"
DEVICE="${YOLO_EXPORT_DEVICE:-0}"
WORKSPACE="${YOLO_EXPORT_WORKSPACE:-}"
IMAGE_TAG="${IMAGE_TAG:-g1-pc2-yolo:arm64}"
MODE=""
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Export portable .pt weights inside the PC2 models directory into a PC2-native
TensorRT FP16 .engine file without rebuilding the container, and update active_model.env.

Options:
  --local                       Run export directly on this machine (PC2)
  --remote [user@host]          Run export on PC2 over ssh -t (default: ${TARGET})
  --target, --host <user@host>  Force remote mode with the specified SSH target
  --models-dir <dir>            Host models directory mounted to /models (default: ~/g1_pc2_yolo/models)
  --model, --model-path <path>  Weights relative to models dir (or /models/...) (default: best.pt)
  --output <path>               Output .engine path relative to models dir (default: <stem>.engine)
  --imgsz <px>                  Square export image size (> 0, default: 640)
  --device <dev>                CUDA device index on PC2 (default: 0)
  --workspace <GiB>             Optional TensorRT workspace size (> 0)
  --image <image:tag>           Docker image tag on PC2 (default: g1-pc2-yolo:arm64)
  --dry-run                     Print resolved commands and exit without executing
  -h, --help                    Show this help message and exit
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
            pc2_require_arg "$@"
            if [[ "${2}" == -* ]]; then
                echo "Error: $1 requires a <user@host> argument." >&2
                exit 2
            fi
            MODE="remote"
            TARGET="$2"
            shift 2
            ;;
        --models-dir)
            pc2_require_arg "$@"
            HOST_MODELS_DIR="$2"
            MODELS_DIR_EXPLICIT=true
            shift 2
            ;;
        --model|--model-path)
            pc2_require_arg "$@"
            MODEL_SPEC="$2"
            shift 2
            ;;
        --output)
            pc2_require_arg "$@"
            OUTPUT_SPEC="$2"
            shift 2
            ;;
        --imgsz)
            pc2_require_arg "$@"
            IMGSZ="$2"
            shift 2
            ;;
        --device)
            pc2_require_arg "$@"
            DEVICE="$2"
            shift 2
            ;;
        --workspace)
            pc2_require_arg "$@"
            WORKSPACE="$2"
            shift 2
            ;;
        --image)
            pc2_require_arg "$@"
            IMAGE_TAG="$2"
            shift 2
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

normalize_models_relpath() {
    local label="$1"
    local raw="$2"
    if [[ -z "${raw}" ]]; then
        echo "Error: ${label} must not be empty." >&2
        return 2
    fi

    local rel="${raw}"
    if [[ "${rel}" == "/models" || "${rel}" == "/models/" ]]; then
        echo "Error: ${label} must reference a file inside /models, got '${raw}'." >&2
        return 2
    elif [[ "${rel}" == /models/* ]]; then
        rel="${rel#/models/}"
    elif [[ "${rel}" == /* ]]; then
        echo "Error: ${label} must be relative to the models directory or under /models/, got '${raw}'." >&2
        return 2
    fi

    rel="${rel#./}"
    if [[ -z "${rel}" || "${rel}" == ".." || "${rel}" == ../* || "${rel}" == */../* || "${rel}" == */.. ]]; then
        echo "Error: ${label} contains invalid path traversal: '${raw}'." >&2
        return 2
    fi
    printf '%s\n' "${rel}"
}

MODEL_REL="$(normalize_models_relpath "--model" "${MODEL_SPEC}")" || exit 2
IMGSZ="$(yolo_validate_pos_int "imgsz" "${IMGSZ}")" || exit 2

if [[ -z "${DEVICE}" ]]; then
    echo "Error: --device must not be empty." >&2
    exit 2
fi

if [[ -n "${WORKSPACE}" ]]; then
    if [[ ! "${WORKSPACE}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || [[ "${WORKSPACE}" =~ ^0+(\.0+)?$ ]]; then
        echo "Error: --workspace must be a positive number (> 0), got '${WORKSPACE}'." >&2
        exit 2
    fi
fi

if [[ -n "${OUTPUT_SPEC}" ]]; then
    OUTPUT_REL="$(normalize_models_relpath "--output" "${OUTPUT_SPEC}")" || exit 2
    if [[ "${OUTPUT_REL}" != *.engine ]]; then
        echo "Error: --output must end with .engine, got '${OUTPUT_SPEC}'." >&2
        exit 2
    fi
else
    OUTPUT_REL="${MODEL_REL%.*}.engine"
fi

if [[ -z "${MODE}" ]]; then
    MODE="$(pc2_detect_mode)"
fi

if [[ "${MODE}" == "remote" ]]; then
    REMOTE_ARGS=(
        --local
        --model "${MODEL_REL}"
        --output "${OUTPUT_REL}"
        --imgsz "${IMGSZ}"
        --device "${DEVICE}"
        --image "${IMAGE_TAG}"
    )
    if [[ "${MODELS_DIR_EXPLICIT}" == "true" ]]; then
        REMOTE_ARGS+=(--models-dir "${HOST_MODELS_DIR}")
    fi
    if [[ -n "${WORKSPACE}" ]]; then
        REMOTE_ARGS+=(--workspace "${WORKSPACE}")
    fi

    if [[ "${DRY_RUN}" == "true" ]]; then
        REMOTE_ARGS+=(--dry-run)
        printf 'ssh -t %q <bundled export_engine.sh %s>\n' "${TARGET}" "${REMOTE_ARGS[*]}"
        exit 0
    fi

    if ! command -v ssh >/dev/null 2>&1; then
        echo "Error: 'ssh' command not found on PATH." >&2
        exit 1
    fi

    printf -v ARG_SUFFIX '%q ' "${REMOTE_ARGS[@]}"
    REMOTE_CMD="$(pc2_build_remote_bundle_cmd "${BASH_SOURCE[0]}" "${YOLO_CONFIG_PATH}" "${PC2_COMMON_PATH}" "" "${ARG_SUFFIX}")"
    echo "Running TensorRT FP16 export on ${TARGET}..."
    exec ssh -t "${TARGET}" "${REMOTE_CMD}"
fi

HOST_MODELS_DIR="$(pc2_resolve_abs_path "${HOST_MODELS_DIR}")"
HOST_MODEL_PATH="${HOST_MODELS_DIR}/${MODEL_REL}"
HOST_OUTPUT_PATH="${HOST_MODELS_DIR}/${OUTPUT_REL}"
CONTAINER_MODEL_PATH="/models/${MODEL_REL}"
CONTAINER_OUTPUT_PATH="/models/${OUTPUT_REL}"

pc2_check_l4t_release

EXPORT_CMD=(
    docker run --rm
    --runtime nvidia
    --ipc host
    -e HOME=/tmp
    -e ROS_LOG_DIR=/tmp
    -e YOLO_CONFIG_DIR=/tmp/Ultralytics
    -v "${HOST_MODELS_DIR}:/models"
    "${IMAGE_TAG}"
    /usr/local/bin/yolo-export-engine.sh
    --model "${CONTAINER_MODEL_PATH}"
    --output "${CONTAINER_OUTPUT_PATH}"
    --imgsz "${IMGSZ}"
    --device "${DEVICE}"
)
if [[ -n "${WORKSPACE}" ]]; then
    EXPORT_CMD+=(--workspace "${WORKSPACE}")
fi

if [[ "${DRY_RUN}" == "true" ]]; then
    printf '%q ' "${EXPORT_CMD[@]}"
    printf '\n'
    echo "# Would update ${HOST_MODELS_DIR}/active_model.env: YOLO_MODEL_PATH=${CONTAINER_MODEL_PATH} YOLO_IMGSZ=${IMGSZ}"
    exit 0
fi

if [[ ! -d "${HOST_MODELS_DIR}" ]]; then
    echo "Error: models directory not found at '${HOST_MODELS_DIR}'." >&2
    exit 1
fi

if [[ ! -f "${HOST_MODEL_PATH}" ]]; then
    echo "Error: portable weights not found at '${HOST_MODEL_PATH}'." >&2
    exit 1
fi

echo "1/2 Exporting ${CONTAINER_MODEL_PATH} -> ${CONTAINER_OUTPUT_PATH} inside ${IMAGE_TAG}..."
"${EXPORT_CMD[@]}"

if [[ ! -f "${HOST_OUTPUT_PATH}" ]]; then
    echo "Error: TensorRT export finished but '${HOST_OUTPUT_PATH}' was not found." >&2
    exit 1
fi

echo "2/2 Updating ${HOST_MODELS_DIR}/active_model.env..."
pc2_write_active_model_env "${HOST_MODELS_DIR}" "${CONTAINER_OUTPUT_PATH}" "${IMGSZ}"
echo "Ready: ${HOST_OUTPUT_PATH} (active_model.env -> ${CONTAINER_OUTPUT_PATH}, imgsz=${IMGSZ})"
