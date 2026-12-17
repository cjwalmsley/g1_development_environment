#!/usr/bin/env bash
# In-container TensorRT FP16 engine export helper for JetPack 5.1.1 (L4T R35.3.1).
set -euo pipefail

for setup_file in \
    /opt/ros/humble/install/setup.bash \
    /opt/ros/humble/setup.bash \
    /opt/g1_perception_ws/install/setup.bash \
    /workspace/install/setup.bash; do
    if [[ -f "${setup_file}" ]]; then
        set +u
        # shellcheck disable=SC1090
        source "${setup_file}"
        set -u
    fi
done

export HOME="${HOME:-/tmp}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-/tmp/Ultralytics}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "/usr/local/lib/yolo_config.sh" ]]; then
    # shellcheck disable=SC1091
    source /usr/local/lib/yolo_config.sh
else
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/yolo_config.sh"
fi

YOLO_MODELS_DIR="${YOLO_MODELS_DIR:-/models}"
MODEL_PATH="${YOLO_EXPORT_MODEL_PATH:-/models/best.pt}"
OUTPUT_PATH="${YOLO_EXPORT_OUTPUT:-}"
IMGSZ="${YOLO_EXPORT_IMGSZ:-640}"
DEVICE="${YOLO_EXPORT_DEVICE:-0}"
WORKSPACE="${YOLO_EXPORT_WORKSPACE:-}"
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Compile portable YOLO26 .pt weights into a PC2-native TensorRT FP16 .engine file.

Options:
  --model, --model-path <path>  Source .pt weights path (default: /models/best.pt)
  --output <path>               Destination .engine path (default: <model_stem>.engine)
  --imgsz <px>                  Square export image size (> 0, default: 640)
  --device <dev>                Export CUDA device index (default: 0)
  --workspace <GiB>             Optional TensorRT workspace size (> 0)
  --dry-run                     Print resolved yolo export command and exit
  -h, --help                    Show this help message and exit
EOF
}

require_value() {
    if [[ $# -lt 2 || -z "${2}" ]]; then
        echo "Error: option '$1' requires a value." >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model|--model-path)
            require_value "$@"
            MODEL_PATH="$2"
            shift 2
            ;;
        --output)
            require_value "$@"
            OUTPUT_PATH="$2"
            shift 2
            ;;
        --imgsz)
            require_value "$@"
            IMGSZ="$2"
            shift 2
            ;;
        --device)
            require_value "$@"
            DEVICE="$2"
            shift 2
            ;;
        --workspace)
            require_value "$@"
            WORKSPACE="$2"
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

RESOLVED_MODEL="$(yolo_resolve_model_path "${MODEL_PATH}" "${YOLO_MODELS_DIR}")" || exit 2
RESOLVED_IMGSZ="$(yolo_validate_pos_int "imgsz" "${IMGSZ}")" || exit 2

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

if [[ -n "${OUTPUT_PATH}" ]]; then
    RESOLVED_OUTPUT="$(yolo_resolve_model_path "${OUTPUT_PATH}" "${YOLO_MODELS_DIR}")" || exit 2
    if [[ "${RESOLVED_OUTPUT}" != *.engine ]]; then
        echo "Error: --output must end with .engine, got '${RESOLVED_OUTPUT}'." >&2
        exit 2
    fi
else
    RESOLVED_OUTPUT="${RESOLVED_MODEL%.*}.engine"
fi

DEFAULT_EXPORT_ENGINE="${RESOLVED_MODEL%.*}.engine"
EXPORT_ARGS=(
    export
    "model=${RESOLVED_MODEL}"
    format=engine
    half=True
    "imgsz=${RESOLVED_IMGSZ}"
    "device=${DEVICE}"
)
if [[ -n "${WORKSPACE}" ]]; then
    EXPORT_ARGS+=("workspace=${WORKSPACE}")
fi

if [[ "${DRY_RUN}" == "true" ]]; then
    printf 'yolo'
    printf ' %q' "${EXPORT_ARGS[@]}"
    printf '\n'
    if [[ "${RESOLVED_OUTPUT}" != "${DEFAULT_EXPORT_ENGINE}" ]]; then
        printf 'mv -f %q %q\n' "${DEFAULT_EXPORT_ENGINE}" "${RESOLVED_OUTPUT}"
    fi
    exit 0
fi

if [[ ! -f "${RESOLVED_MODEL}" ]]; then
    echo "Error: source .pt weights not found at '${RESOLVED_MODEL}'." >&2
    exit 1
fi

mkdir -p "${YOLO_CONFIG_DIR}" "${ROS_LOG_DIR}" "$(dirname "${RESOLVED_OUTPUT}")"

echo "Exporting TensorRT FP16 engine from '${RESOLVED_MODEL}' (imgsz=${RESOLVED_IMGSZ}, device=${DEVICE})..."
yolo "${EXPORT_ARGS[@]}"

if [[ ! -f "${DEFAULT_EXPORT_ENGINE}" ]]; then
    echo "Error: expected exported engine was not created at '${DEFAULT_EXPORT_ENGINE}'." >&2
    exit 1
fi

if [[ "${RESOLVED_OUTPUT}" != "${DEFAULT_EXPORT_ENGINE}" ]]; then
    mv -f "${DEFAULT_EXPORT_ENGINE}" "${RESOLVED_OUTPUT}"
fi

if [[ ! -f "${RESOLVED_OUTPUT}" ]]; then
    echo "Error: exported engine not found at '${RESOLVED_OUTPUT}'." >&2
    exit 1
fi

echo "TensorRT FP16 engine exported: ${RESOLVED_OUTPUT}"
