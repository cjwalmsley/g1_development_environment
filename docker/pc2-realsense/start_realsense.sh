#!/usr/bin/env bash
# Single-command startup for the G1 PC2 RealSense D435i container.
# Stops Unitree's video_hub_pc4 service, recreates g1_pc2_realsense, and follows logs.
# Auto-detects whether it is running on PC2 (local) or on a workstation (remote via ssh -t).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REALSENSE_CONFIG_PATH=""
if [[ -f "${SCRIPT_DIR}/realsense_config.sh" ]]; then
    REALSENSE_CONFIG_PATH="${SCRIPT_DIR}/realsense_config.sh"
elif [[ -f "${HOME}/g1_pc2_realsense/realsense_config.sh" ]]; then
    REALSENSE_CONFIG_PATH="${HOME}/g1_pc2_realsense/realsense_config.sh"
else
    echo "Error: realsense_config.sh not found in '${SCRIPT_DIR}' or '${HOME}/g1_pc2_realsense'." >&2
    exit 1
fi
# shellcheck disable=SC1090
source "${REALSENSE_CONFIG_PATH}"

TARGET="${G1_PC2_TARGET:-unitree@192.168.123.164}"
CONTAINER_NAME="${CONTAINER_NAME:-g1_pc2_realsense}"
IMAGE_TAG="${IMAGE_TAG:-g1-pc2-realsense:arm64}"
CYCLONEDDS_CONFIG_OVERRIDE="${CYCLONEDDS_CONFIG:-}"
MSCLI_BIN="${MSCLI_BIN:-/unitree/sbin/mscli}"

realsense_init_defaults

# Emit active REALSENSE_* key/value pairs into a caller-supplied array.
# Mode "shell" appends shell-escaped VAR=val; mode "docker" appends -e VAR=val.
append_realsense_env_args() {
    local mode="$1"
    local -n out_arr="$2"
    local var_name
    local active_vars=("${REALSENSE_CORE_VARS[@]}")
    for var_name in "${REALSENSE_OPTIONAL_VARS[@]}"; do
        if [[ -n "${!var_name}" ]]; then
            active_vars+=("${var_name}")
        fi
    done
    for var_name in "${active_vars[@]}"; do
        if [[ "${mode}" == "shell" ]]; then
            out_arr+=("${var_name}=$(printf '%q' "${!var_name}")")
        else
            out_arr+=(-e "${var_name}=${!var_name}")
        fi
    done
}

MODE=""
FOLLOW_LOGS=true

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Stop Unitree's video_hub_pc4 service, recreate ${CONTAINER_NAME}, and stream logs.
Auto-detects local mode on PC2 (when ${MSCLI_BIN} is executable) or remote mode
over SSH from a workstation.

Options:
  --local                       Run directly on this machine (PC2)
  --remote [user@host]          Run on PC2 over ssh -t (default target: ${TARGET})
  --target <user@host>          Force remote mode with the specified SSH target
  --host <user@host>            Alias for --target
  --no-logs                     Start container without following docker logs
  -h, --help                    Show this help message and exit

Camera & depth quality options:
$(realsense_print_common_options)

Environment overrides:
  G1_PC2_TARGET                  SSH target (default: unitree@192.168.123.164)
  CONTAINER_NAME                 Container name (default: g1_pc2_realsense)
  IMAGE_TAG                      Docker image tag (default: g1-pc2-realsense:arm64)
  CYCLONEDDS_CONFIG              Path to cyclonedds_pc2.xml on PC2
                                 (default: \$HOME/g1_pc2_realsense/cyclonedds_pc2.xml)
$(realsense_print_common_env)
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
            if [[ $# -lt 2 || -z "${2}" || "${2}" == -* ]]; then
                echo "Error: $1 requires a <user@host> argument." >&2
                exit 2
            fi
            MODE="remote"
            TARGET="$2"
            shift 2
            ;;
        --no-logs)
            FOLLOW_LOGS=false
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
                continue
            elif [[ "${rc}" -eq 2 ]]; then
                exit 2
            fi
            echo "Error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

realsense_resolve_config || exit 2

if [[ -z "${MODE}" ]]; then
    if [[ -x "${MSCLI_BIN}" ]]; then
        MODE="local"
    else
        MODE="remote"
    fi
fi

if [[ "${MODE}" == "remote" ]]; then
    if ! command -v ssh >/dev/null 2>&1; then
        echo "Error: 'ssh' command not found on PATH." >&2
        exit 1
    fi

    SCRIPT_B64="$(base64 < "${BASH_SOURCE[0]}" | tr -d '\r\n')"
    CONFIG_B64="$(base64 < "${REALSENSE_CONFIG_PATH}" | tr -d '\r\n')"
    REMOTE_ENV=(
        "CONTAINER_NAME=$(printf '%q' "${CONTAINER_NAME}")"
        "IMAGE_TAG=$(printf '%q' "${IMAGE_TAG}")"
    )
    append_realsense_env_args "shell" REMOTE_ENV
    if [[ -n "${CYCLONEDDS_CONFIG_OVERRIDE}" ]]; then
        REMOTE_ENV+=("CYCLONEDDS_CONFIG=$(printf '%q' "${CYCLONEDDS_CONFIG_OVERRIDE}")")
    fi

    REMOTE_ARGS=("--local")
    if [[ "${FOLLOW_LOGS}" == "false" ]]; then
        REMOTE_ARGS+=("--no-logs")
    fi

    printf -v ENV_PREFIX '%s ' "${REMOTE_ENV[@]}"
    printf -v ARG_SUFFIX '%q ' "${REMOTE_ARGS[@]}"

    REMOTE_CMD="tmpdir=\$(mktemp -d \"\${TMPDIR:-/tmp}/g1_start_realsense.XXXXXX\"); trap 'rm -rf \"\$tmpdir\"' EXIT INT TERM; printf '%s' '${SCRIPT_B64}' | base64 -d > \"\$tmpdir/start_realsense.sh\"; printf '%s' '${CONFIG_B64}' | base64 -d > \"\$tmpdir/realsense_config.sh\"; ${ENV_PREFIX}bash \"\$tmpdir/start_realsense.sh\" ${ARG_SUFFIX}"

    echo "Running RealSense startup on ${TARGET}..."
    exec ssh -t "${TARGET}" "${REMOTE_CMD}"
fi

CYCLONEDDS_CONFIG="${CYCLONEDDS_CONFIG_OVERRIDE:-${HOME}/g1_pc2_realsense/cyclonedds_pc2.xml}"

if [[ ! -x "${MSCLI_BIN}" ]]; then
    echo "Error: ${MSCLI_BIN} not found or not executable. Are you running on G1 PC2?" >&2
    exit 1
fi

if [[ ! -f "${CYCLONEDDS_CONFIG}" ]]; then
    echo "Error: CycloneDDS config not found at '${CYCLONEDDS_CONFIG}'." >&2
    echo "Deploy it first (or set CYCLONEDDS_CONFIG to its path on PC2)." >&2
    exit 1
fi

echo "1/4 Stopping video_hub_pc4 service..."
# Authenticate sudo on the TTY before capturing mscli output so password prompts
# are never buffered or swallowed, then tolerate mscli exiting non-zero when it
# explicitly reports "service status:1" (Unitree status 1 = stopped/off).
sudo -v
MSCLI_RC=0
MSCLI_OUT="$(sudo "${MSCLI_BIN}" stopservice video_hub_pc4 2>&1)" || MSCLI_RC=$?
if [[ "${MSCLI_RC}" -eq 0 ]]; then
    if [[ -n "${MSCLI_OUT}" ]]; then
        printf '%s\n' "${MSCLI_OUT}"
    fi
elif grep -Eq '^[[:space:]]*service status:[[:space:]]*1[[:space:]]*$' <<< "${MSCLI_OUT}"; then
    printf '%s\n' "${MSCLI_OUT}"
    echo "video_hub_pc4 confirmed stopped (mscli exited ${MSCLI_RC})."
else
    if [[ -n "${MSCLI_OUT}" ]]; then
        printf '%s\n' "${MSCLI_OUT}" >&2
    fi
    echo "Error: failed to stop video_hub_pc4 (exit code ${MSCLI_RC})." >&2
    exit "${MSCLI_RC}"
fi

echo "2/4 Checking for existing container ${CONTAINER_NAME}..."
EXISTING_CONTAINERS="$(docker ps -a --format '{{.Names}}')"
if grep -qx "${CONTAINER_NAME}" <<< "${EXISTING_CONTAINERS}"; then
    echo "Removing existing container ${CONTAINER_NAME}..."
    docker rm -f "${CONTAINER_NAME}"
else
    echo "No existing container named ${CONTAINER_NAME} found."
fi

DOCKER_ENV_ARGS=()
append_realsense_env_args "docker" DOCKER_ENV_ARGS

echo "3/4 Starting ${CONTAINER_NAME} (${IMAGE_TAG}, ${REALSENSE_COLOR_PROFILE} / ${REALSENSE_DEPTH_PROFILE}, preset=${REALSENSE_DEPTH_VISUAL_PRESET}, hole_filling=${REALSENSE_HOLE_FILLING_ENABLE}, laser=${REALSENSE_LASER_POWER}mW)..."
docker run -d \
    --name "${CONTAINER_NAME}" \
    --network host \
    --ipc host \
    --privileged \
    -e HOME=/tmp \
    -e ROS_LOG_DIR=/tmp \
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    -e CYCLONEDDS_URI=file:///etc/cyclonedds/cyclonedds_pc2.xml \
    "${DOCKER_ENV_ARGS[@]}" \
    -v /dev/bus/usb:/dev/bus/usb \
    -v "${CYCLONEDDS_CONFIG}:/etc/cyclonedds/cyclonedds_pc2.xml:ro" \
    "${IMAGE_TAG}"

if [[ "${FOLLOW_LOGS}" == "true" ]]; then
    echo "4/4 Following logs for ${CONTAINER_NAME} (press Ctrl-C to detach; container keeps running)..."
    exec docker logs -f "${CONTAINER_NAME}"
else
    echo "4/4 Container ${CONTAINER_NAME} started (--no-logs specified)."
fi
