#!/usr/bin/env bash
# Replay a captured ROS 2 bag through CycloneDDS/localhost to verify the workstation YOLO26 container offline.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/yolo_config.sh"

ROSBAG_DIR="${ROSBAG_DIR:-${REPO_ROOT}/captures/lab_belt/bags/item_yellow_sponge_20261210_160727}"
RATE="${ROSBAG_RATE:-1.0}"
LOOP=true
CLOCK=true
ALL_TOPICS=false
TOPICS="${ROSBAG_TOPICS:-/camera/d435/color/image_raw /camera/d435/color/camera_info /tf /tf_static /joint_states}"
DDS_MODE="${YOLO_DDS_MODE:-offline}"
CYCLONEDDS_CONFIG="${CYCLONEDDS_CONFIG:-${REPO_ROOT}/config/cyclonedds_linux.xml}"
TORCH_VARIANT="${TORCH_VARIANT:-cpu}"
IMAGE_TAG="${IMAGE_TAG:-}"
CONTAINER_NAME="${REPLAY_CONTAINER_NAME:-g1_yolo_rosbag_replay}"
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Replay a recorded ROS 2 bag directory inside the workstation container so
/camera/d435/color/image_raw feeds the YOLO26 Item detector for RViz2 verification.

Options:
  --bag <dir>                   Path to ROS 2 bag directory (default: ${ROSBAG_DIR})
  --rate <float>                Playback speed multiplier > 0 (default: ${RATE})
  --loop                        Loop bag playback continuously (default)
  --no-loop                     Play bag once and exit
  --clock                       Publish /clock during playback (default)
  --no-clock                    Do not publish /clock
  --topics "<t1> <t2>..."       Space-separated topics to replay
                                (default: "${TOPICS}")
  --all-topics                  Replay every topic recorded in the bag
  --mode <offline|live>         DDS mode: offline (localhost) or live (G1 CycloneDDS) (default: offline)
  --cyclonedds-config <file>    Host CycloneDDS XML for --mode live (default: config/cyclonedds_linux.xml)
  --variant <cpu|cuda|rocm>     Default image tag variant when --image is unset (default: cpu)
  --image <image:tag>           Docker image tag containing ros2 bag (default: g1-yolo-workstation:<variant>)
  --name <container>            Container name (default: g1_yolo_rosbag_replay)
  --dry-run                     Print resolved docker run command and exit
  -h, --help                    Show this help message and exit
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
        --bag)
            require_arg "$@"
            ROSBAG_DIR="$2"
            shift 2
            ;;
        --rate)
            require_arg "$@"
            RATE="$2"
            shift 2
            ;;
        --loop)
            LOOP=true
            shift
            ;;
        --no-loop)
            LOOP=false
            shift
            ;;
        --clock)
            CLOCK=true
            shift
            ;;
        --no-clock)
            CLOCK=false
            shift
            ;;
        --topics)
            require_arg "$@"
            TOPICS="$2"
            ALL_TOPICS=false
            shift 2
            ;;
        --all-topics)
            ALL_TOPICS=true
            shift
            ;;
        --mode)
            require_arg "$@"
            DDS_MODE="$2"
            shift 2
            ;;
        --cyclonedds-config)
            require_arg "$@"
            CYCLONEDDS_CONFIG="$2"
            shift 2
            ;;
        --variant)
            require_arg "$@"
            TORCH_VARIANT="$2"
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
case "${DDS_MODE}" in
    offline|live) ;;
    *)
        echo "Error: invalid --mode '${DDS_MODE}'. Expected 'offline' or 'live'." >&2
        exit 2
        ;;
esac

if [[ ! "${RATE}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || [[ "${RATE}" =~ ^0+(\.0+)?$ ]]; then
    echo "Error: --rate must be > 0, got '${RATE}'." >&2
    exit 2
fi

ROSBAG_DIR="$(resolve_abs_path "${ROSBAG_DIR}")"
CYCLONEDDS_CONFIG="$(resolve_abs_path "${CYCLONEDDS_CONFIG}")"
IMAGE_TAG="${IMAGE_TAG:-g1-yolo-workstation:${TORCH_VARIANT}}"

if [[ "${DRY_RUN}" != "true" && ! -d "${ROSBAG_DIR}" ]]; then
    echo "Error: ROS 2 bag directory not found at '${ROSBAG_DIR}'." >&2
    exit 1
fi

if [[ "${DDS_MODE}" == "live" && ! -f "${CYCLONEDDS_CONFIG}" ]]; then
    echo "Error: CycloneDDS config not found at '${CYCLONEDDS_CONFIG}' for --mode live." >&2
    exit 1
fi

DOCKER_ARGS=(
    docker run --rm
    --name "${CONTAINER_NAME}"
    --network host
    --ipc host
    -e HOME=/tmp
    -e ROS_LOG_DIR=/tmp
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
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
    -v "${ROSBAG_DIR}:/bag:ro"
    "${IMAGE_TAG}"
    ros2 bag play /bag
)

if [[ "${LOOP}" == "true" ]]; then
    DOCKER_ARGS+=(--loop)
fi
if [[ "${CLOCK}" == "true" ]]; then
    DOCKER_ARGS+=(--clock)
fi

DOCKER_ARGS+=(
    --disable-keyboard-controls
    --rate "${RATE}"
)

if [[ "${ALL_TOPICS}" != "true" && -n "${TOPICS}" ]]; then
    read -r -a TOPIC_LIST <<< "${TOPICS}"
    DOCKER_ARGS+=(--topics "${TOPIC_LIST[@]}")
fi

if [[ "${DRY_RUN}" == "true" ]]; then
    printf '%q ' "${DOCKER_ARGS[@]}"
    printf '\n'
    exit 0
fi

echo "Replaying ROS 2 bag '${ROSBAG_DIR}' via ${IMAGE_TAG} (mode=${DDS_MODE}, rate=${RATE}, loop=${LOOP})..."
exec "${DOCKER_ARGS[@]}"
