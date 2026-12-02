#!/usr/bin/env bash
# Auto-detect offline CycloneDDS networking and fall back cleanly to localhost DDS.
# Intended to be sourced from .bashrc and container entrypoints (safe under set -euo pipefail).

_g1_apply_dds_env() {
    if [ -z "${CYCLONEDDS_URI:-}" ]; then
        return 0
    fi

    local py_script="/workspace/src/g1_moveit_config/g1_moveit_config/dds_env.py"
    local -a check_cmd=()
    if [ -f "${py_script}" ]; then
        check_cmd=(python3 "${py_script}")
    elif python3 -c "import g1_moveit_config.dds_env" >/dev/null 2>&1; then
        check_cmd=(python3 -m g1_moveit_config.dds_env)
    else
        return 0
    fi

    local state_file="${G1_DDS_STATE_FILE:-/tmp/.g1_dds_mode_${ROS_DOMAIN_ID:-0}}"
    local prev_state=""
    if [ -f "${state_file}" ]; then
        prev_state="$(cat "${state_file}" 2>/dev/null || true)"
    fi

    local reason=""
    if reason="$("${check_cmd[@]}" 2>&1)"; then
        if [ "${prev_state}" = "offline" ]; then
            printf 'online\n' > "${state_file}" 2>/dev/null || true
            ros2 daemon stop >/dev/null 2>&1 || true
        fi
    else
        unset CYCLONEDDS_URI
        export ROS_LOCALHOST_ONLY=1
        printf '[g1-dds] %s — falling back to localhost-only DDS (ROS_LOCALHOST_ONLY=%s)\n' \
            "${reason}" "${ROS_LOCALHOST_ONLY}" >&2
        if [ "${prev_state}" != "offline" ]; then
            printf 'offline\n' > "${state_file}" 2>/dev/null || true
            ros2 daemon stop >/dev/null 2>&1 || true
        fi
    fi

    return 0
}

_g1_apply_dds_env
unset -f _g1_apply_dds_env
