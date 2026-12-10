#!/usr/bin/env bash
set -euo pipefail

if [ -f "/opt/ros/humble/setup.bash" ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
    set -u
fi

export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export CYCLONEDDS_URI="${CYCLONEDDS_URI:-file:///etc/cyclonedds/cyclonedds_pc2.xml}"
export HOME="${HOME:-/tmp}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "/usr/local/lib/realsense_config.sh" ]]; then
    # shellcheck disable=SC1091
    source /usr/local/lib/realsense_config.sh
else
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/realsense_config.sh"
fi

realsense_init_defaults
DRY_RUN="${REALSENSE_DRY_RUN:-false}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS] | <command> [args...]

Launch realsense2_camera with tabletop-friendly depth defaults, or pass a
non-option command to run it directly inside the container.

Options:
$(realsense_print_common_options)
  --dry-run                     Print resolved ros2 launch command and YAML config, then exit
  -h, --help                    Show this help message and exit

Environment overrides:
$(realsense_print_common_env)
  REALSENSE_DRY_RUN             If true, behave like --dry-run
  REALSENSE_CONFIG_FILE         Path to generated parameter YAML (default: \$ROS_LOG_DIR/realsense_params.yaml)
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
            realsense_parse_common_flag "$1" "${2-}" || rc=$?
            if [[ "${rc}" -eq 0 ]]; then
                shift "${REALSENSE_PARSED_SHIFT}"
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

DRY_RUN="$(realsense_normalize_bool "REALSENSE_DRY_RUN" "${DRY_RUN}")" || exit 2
realsense_resolve_config || exit 2

YAML_LINES=()
if [[ -n "${REALSENSE_RESOLVED_VISUAL_PRESET}" ]]; then
    YAML_LINES+=("depth_module.visual_preset: ${REALSENSE_RESOLVED_VISUAL_PRESET}")
fi
if [[ -n "${REALSENSE_RESOLVED_LASER_POWER}" ]]; then
    YAML_LINES+=("depth_module.laser_power: ${REALSENSE_RESOLVED_LASER_POWER}")
fi
if [[ -n "${REALSENSE_RESOLVED_HOLE_FILLING_MODE}" ]]; then
    YAML_LINES+=("hole_filling_filter.holes_fill: ${REALSENSE_RESOLVED_HOLE_FILLING_MODE}")
fi
if [[ -n "${REALSENSE_RESOLVED_COLOR_EXPOSURE}" ]]; then
    YAML_LINES+=("rgb_camera.exposure: ${REALSENSE_RESOLVED_COLOR_EXPOSURE}")
fi
if [[ -n "${REALSENSE_RESOLVED_COLOR_GAIN}" ]]; then
    YAML_LINES+=("rgb_camera.gain: ${REALSENSE_RESOLVED_COLOR_GAIN}")
fi

LAUNCH_ARGS=(
    "camera_name:=${REALSENSE_CAMERA_NAME}"
    "camera_namespace:=${REALSENSE_CAMERA_NAMESPACE}"
    "enable_color:=true"
    "enable_depth:=true"
    "align_depth.enable:=true"
    "spatial_filter.enable:=true"
    "temporal_filter.enable:=true"
    "hole_filling_filter.enable:=${REALSENSE_RESOLVED_HOLE_FILLING_ENABLE}"
    "pointcloud.enable:=false"
    "enable_gyro:=false"
    "enable_accel:=false"
    "enable_infra1:=false"
    "enable_infra2:=false"
    "rgb_camera.color_profile:=${REALSENSE_COLOR_PROFILE}"
    "depth_module.depth_profile:=${REALSENSE_DEPTH_PROFILE}"
    "depth_module.enable_auto_exposure:=${REALSENSE_RESOLVED_DEPTH_AUTO_EXPOSURE}"
    "rgb_camera.enable_auto_exposure:=${REALSENSE_RESOLVED_COLOR_AUTO_EXPOSURE}"
)

if [[ -n "${REALSENSE_RESOLVED_DEPTH_EXPOSURE}" ]]; then
    LAUNCH_ARGS+=("depth_module.exposure:=${REALSENSE_RESOLVED_DEPTH_EXPOSURE}")
fi
if [[ -n "${REALSENSE_RESOLVED_DEPTH_GAIN}" ]]; then
    LAUNCH_ARGS+=("depth_module.gain:=${REALSENSE_RESOLVED_DEPTH_GAIN}")
fi

CONFIG_FILE=""
if [[ "${#YAML_LINES[@]}" -gt 0 ]]; then
    CONFIG_FILE="${REALSENSE_CONFIG_FILE:-${ROS_LOG_DIR}/realsense_params.yaml}"
    mkdir -p "$(dirname "${CONFIG_FILE}")"
    printf '%s\n' "${YAML_LINES[@]}" > "${CONFIG_FILE}"
    LAUNCH_ARGS+=("config_file:=${CONFIG_FILE}")
fi

if [[ "${DRY_RUN}" == "true" ]]; then
    printf 'ros2 launch realsense2_camera rs_launch.py'
    printf ' %q' "${LAUNCH_ARGS[@]}"
    printf '\n'
    if [[ -n "${CONFIG_FILE}" ]]; then
        echo "--- ${CONFIG_FILE} ---"
        cat "${CONFIG_FILE}"
    fi
    exit 0
fi

exec ros2 launch realsense2_camera rs_launch.py "${LAUNCH_ARGS[@]}"
