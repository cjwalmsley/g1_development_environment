#!/usr/bin/env bash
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

export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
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

yolo_init_defaults
DRY_RUN="${YOLO_DRY_RUN:-false}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS] | <command> [args...]

Launch g1_perception_nodes yolo_detector.launch.py for portable 2D Item Detection,
or pass a non-option command to run directly inside the container.

Options:
$(yolo_print_common_options)
  --dry-run                     Print resolved ros2 launch command and exit
  -h, --help                    Show this help message and exit

Environment overrides:
$(yolo_print_common_env)
  YOLO_DRY_RUN                  If true, behave like --dry-run
EOF
}

if [[ "$#" -gt 0 && "${1}" != -* ]]; then
    exec "$@"
fi

while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN="true"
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
            elif [[ "${rc}" -eq 2 ]]; then
                exit 2
            else
                echo "Error: unknown option: $1" >&2
                usage >&2
                exit 2
            fi
            ;;
    esac
done

DRY_RUN="$(yolo_normalize_bool "YOLO_DRY_RUN" "${DRY_RUN}")" || exit 2
yolo_resolve_config || exit 2

LAUNCH_ARGS=(
    "model_path:=${YOLO_RESOLVED_MODEL_PATH}"
    "device:=${YOLO_RESOLVED_DEVICE}"
    "conf_threshold:=${YOLO_RESOLVED_CONF_THRESHOLD}"
    "iou_threshold:=${YOLO_RESOLVED_IOU_THRESHOLD}"
    "imgsz:=${YOLO_RESOLVED_IMGSZ}"
    "max_fps:=${YOLO_RESOLVED_MAX_FPS}"
    "publish_annotated_image:=${YOLO_RESOLVED_PUBLISH_ANNOTATED_IMAGE}"
)

if [[ -n "${YOLO_RESOLVED_ITEM_CLASS_NAMES}" ]]; then
    LAUNCH_ARGS+=("item_class_names:=${YOLO_RESOLVED_ITEM_CLASS_NAMES}")
fi

if [[ "${DRY_RUN}" == "true" ]]; then
    printf 'ros2 launch g1_perception_nodes yolo_detector.launch.py'
    printf ' %q' "${LAUNCH_ARGS[@]}"
    printf '\n'
    exit 0
fi

if [[ ! -f "${YOLO_RESOLVED_MODEL_PATH}" ]]; then
    echo "Error: model weights file not found at '${YOLO_RESOLVED_MODEL_PATH}'." >&2
    echo "Mount your host weights directory to ${YOLO_MODELS_DIR} or pass --model-path." >&2
    exit 1
fi

mkdir -p "${YOLO_CONFIG_DIR}" "${ROS_LOG_DIR}"
exec ros2 launch g1_perception_nodes yolo_detector.launch.py "${LAUNCH_ARGS[@]}"
