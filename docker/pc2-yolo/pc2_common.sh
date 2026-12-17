#!/usr/bin/env bash
# Host-side and PC2 operational helpers for the Jetson YOLO26 container stack.

_PC2_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_PC2_FALLBACK_DIR="${HOME:-/tmp}/g1_pc2_yolo"
if [[ -f "${_PC2_COMMON_DIR}/yolo_config.sh" ]]; then
    YOLO_CONFIG_PATH="${_PC2_COMMON_DIR}/yolo_config.sh"
elif [[ -f "${_PC2_FALLBACK_DIR}/yolo_config.sh" ]]; then
    YOLO_CONFIG_PATH="${_PC2_FALLBACK_DIR}/yolo_config.sh"
else
    echo "Error: yolo_config.sh not found in '${_PC2_COMMON_DIR}' or '${_PC2_FALLBACK_DIR}'." >&2
    exit 1
fi

if ! declare -F yolo_require_arg >/dev/null 2>&1; then
    # shellcheck disable=SC1090
    source "${YOLO_CONFIG_PATH}"
fi

pc2_require_target_arg() {
    yolo_require_arg "$@"
    if [[ "${2}" == -* ]]; then
        echo "Error: $1 requires a <user@host> argument." >&2
        exit 2
    fi
}

pc2_parse_mode_flag() {
    PC2_PARSED_SHIFT=0
    case "$1" in
        --local)
            MODE="local"
            PC2_PARSED_SHIFT=1
            return 0
            ;;
        --remote)
            MODE="remote"
            if [[ $# -ge 2 && "${2}" != -* ]]; then
                TARGET="$2"
                PC2_PARSED_SHIFT=2
            else
                PC2_PARSED_SHIFT=1
            fi
            return 0
            ;;
        --target|--host)
            pc2_require_target_arg "$@"
            MODE="remote"
            TARGET="$2"
            PC2_PARSED_SHIFT=2
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

pc2_parse_l4t_release() {
    local raw="$1"
    if [[ "${raw}" =~ R([0-9]+)[[:space:]]*\(release\),[[:space:]]*REVISION:[[:space:]]*([0-9]+\.[0-9]+) ]]; then
        printf 'R%s.%s\n' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
        return 0
    fi
    if [[ "${raw}" =~ (R[0-9]+\.[0-9]+\.[0-9]+) ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
        return 0
    fi
    return 1
}

pc2_warn_l4t_mismatch() {
    local context="$1"
    local detected="$2"
    local expected="$3"
    echo "Warning: ${context} reported L4T '${detected}', which diverges from expected '${expected}' (JetPack 5.1.1)." >&2
    echo "Warning: CUDA/TensorRT runtime mismatches may occur; rebuild with --base-image matching your host L4T release if needed." >&2
}

pc2_verify_l4t_text() {
    local context="$1"
    local raw_text="$2"
    local expected_release="${3:-${EXPECTED_L4T_RELEASE:-${G1_PC2_EXPECTED_L4T_RELEASE:-R35.3.1}}}"

    if [[ -z "${raw_text}" ]]; then
        echo "Warning: ${context} could not read L4T release information (expected '${expected_release}')." >&2
        return 0
    fi

    local detected=""
    if ! detected="$(pc2_parse_l4t_release "${raw_text}")"; then
        echo "Warning: ${context} returned unparseable L4T release text '${raw_text}' (expected '${expected_release}')." >&2
        return 0
    fi

    if [[ "${detected}" != "${expected_release}" ]]; then
        pc2_warn_l4t_mismatch "${context}" "${detected}" "${expected_release}"
    fi
    return 0
}

pc2_check_l4t_release() {
    local release_file="${1:-${NV_TEGRA_RELEASE_FILE:-/etc/nv_tegra_release}}"
    local expected_release="${2:-${EXPECTED_L4T_RELEASE:-${G1_PC2_EXPECTED_L4T_RELEASE:-R35.3.1}}}"

    if [[ ! -r "${release_file}" ]]; then
        echo "Warning: L4T release file not found at '${release_file}' (expected '${expected_release}')." >&2
        return 0
    fi

    local raw_text=""
    raw_text="$(cat "${release_file}" 2>/dev/null || true)"
    pc2_verify_l4t_text "local host (${release_file})" "${raw_text}" "${expected_release}"
}

pc2_check_remote_l4t_release() {
    local target="$1"
    local remote_release_file="${2:-${NV_TEGRA_RELEASE_FILE:-/etc/nv_tegra_release}}"
    local expected_release="${3:-${EXPECTED_L4T_RELEASE:-${G1_PC2_EXPECTED_L4T_RELEASE:-R35.3.1}}}"

    local raw_text=""
    local ssh_rc=0
    raw_text="$(ssh "${target}" "cat '${remote_release_file}' 2>/dev/null || true" 2>/dev/null)" || ssh_rc=$?
    if [[ "${ssh_rc}" -ne 0 ]]; then
        echo "Warning: unable to query L4T release on '${target}' via ssh (expected '${expected_release}')." >&2
        return 0
    fi
    pc2_verify_l4t_text "remote host '${target}' (${remote_release_file})" "${raw_text}" "${expected_release}"
}

pc2_detect_mode() {
    local release_file="${1:-${NV_TEGRA_RELEASE_FILE:-/etc/nv_tegra_release}}"
    if [[ -f "${release_file}" ]]; then
        printf 'local\n'
    else
        printf 'remote\n'
    fi
}

pc2_load_active_model_env() {
    local models_dir="$1"
    local env_file="${models_dir}/active_model.env"
    PC2_ACTIVE_MODEL_PATH=""
    PC2_ACTIVE_IMGSZ=""

    if [[ ! -f "${env_file}" ]]; then
        return 0
    fi

    local line key val
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%$'\r'}"
        [[ -z "${line}" || "${line}" == \#* ]] && continue
        if [[ "${line}" != *=* ]]; then
            continue
        fi
        key="${line%%=*}"
        val="${line#*=}"
        case "${key}" in
            YOLO_MODEL_PATH)
                PC2_ACTIVE_MODEL_PATH="${val}"
                ;;
            YOLO_IMGSZ)
                PC2_ACTIVE_IMGSZ="${val}"
                ;;
        esac
    done < "${env_file}"
}

pc2_write_active_model_env() {
    local models_dir="$1"
    local container_model_path="$2"
    local imgsz="$3"
    local env_file="${models_dir}/active_model.env"
    mkdir -p "${models_dir}"
    printf 'YOLO_MODEL_PATH=%s\nYOLO_IMGSZ=%s\n' "${container_model_path}" "${imgsz}" > "${env_file}"
}

_pc2_append_env_pair() {
    local mode="$1"
    local -n target_arr="$2"
    local key="$3"
    local val="$4"
    if [[ "${mode}" == "shell" ]]; then
        target_arr+=("${key}=$(printf '%q' "${val}")")
    else
        target_arr+=(-e "${key}=${val}")
    fi
}

pc2_append_yolo_env_args() {
    local mode="$1"
    local -n out_arr="$2"
    local skip_model_path="${3:-false}"
    local skip_imgsz="${4:-false}"
    local var_name resolved_var

    for var_name in "${YOLO_CORE_VARS[@]}"; do
        if [[ "${var_name}" == "YOLO_MODELS_DIR" ]]; then
            _pc2_append_env_pair "${mode}" out_arr "YOLO_MODELS_DIR" "${YOLO_MODELS_DIR}"
            continue
        fi
        if [[ "${skip_model_path}" == "true" && "${var_name}" == "YOLO_MODEL_PATH" ]]; then
            continue
        fi
        if [[ "${skip_imgsz}" == "true" && "${var_name}" == "YOLO_IMGSZ" ]]; then
            continue
        fi
        resolved_var="YOLO_RESOLVED_${var_name#YOLO_}"
        _pc2_append_env_pair "${mode}" out_arr "${var_name}" "${!resolved_var}"
    done

    for var_name in "${YOLO_OPTIONAL_VARS[@]}"; do
        resolved_var="YOLO_RESOLVED_${var_name#YOLO_}"
        if [[ -n "${!resolved_var}" ]]; then
            _pc2_append_env_pair "${mode}" out_arr "${var_name}" "${!resolved_var}"
        fi
    done
}

pc2_build_remote_bundle_cmd() {
    local script_path="$1"
    local yolo_config_path="$2"
    local pc2_common_path="$3"
    local env_prefix="$4"
    local arg_suffix="$5"

    local script_name script_b64 config_b64 common_b64
    script_name="$(basename "${script_path}")"
    script_b64="$(base64 < "${script_path}" | tr -d '\r\n')"
    config_b64="$(base64 < "${yolo_config_path}" | tr -d '\r\n')"
    common_b64="$(base64 < "${pc2_common_path}" | tr -d '\r\n')"

    printf "tmpdir=\$(mktemp -d \"\${TMPDIR:-/tmp}/g1_pc2_yolo.XXXXXX\"); trap 'rm -rf \"\$tmpdir\"' EXIT INT TERM; printf '%%s' '%s' | base64 -d > \"\$tmpdir/%s\"; printf '%%s' '%s' | base64 -d > \"\$tmpdir/yolo_config.sh\"; printf '%%s' '%s' | base64 -d > \"\$tmpdir/pc2_common.sh\"; %sbash \"\$tmpdir/%s\" %s" \
        "${script_b64}" \
        "${script_name}" \
        "${config_b64}" \
        "${common_b64}" \
        "${env_prefix}" \
        "${script_name}" \
        "${arg_suffix}"
}
