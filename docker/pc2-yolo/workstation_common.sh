#!/usr/bin/env bash
# Host-side Docker CLI helpers for building, starting, and replaying bags in the workstation YOLO26 container.

yolo_require_arg() {
    if [[ $# -lt 2 || -z "${2}" ]]; then
        echo "Error: option '$1' requires a value." >&2
        exit 2
    fi
}

yolo_resolve_abs_path() {
    local target="$1"
    if [[ "${target}" == /* ]]; then
        printf '%s\n' "${target}"
    else
        printf '%s/%s\n' "$(pwd)" "${target#./}"
    fi
}

yolo_validate_torch_variant() {
    local raw="${1,,}"
    case "${raw}" in
        cpu|cuda|rocm)
            printf '%s\n' "${raw}"
            ;;
        *)
            echo "Error: invalid TORCH_VARIANT '${1}'. Expected one of: cpu, cuda, rocm." >&2
            return 1
            ;;
    esac
}

yolo_validate_dds_config() {
    local dds_mode="$1"
    local cyclonedds_config="$2"
    case "${dds_mode}" in
        offline|live) ;;
        *)
            echo "Error: invalid --mode '${dds_mode}'. Expected 'offline' or 'live'." >&2
            return 2
            ;;
    esac
    if [[ "${dds_mode}" == "live" && ! -f "${cyclonedds_config}" ]]; then
        echo "Error: CycloneDDS config not found at '${cyclonedds_config}' for --mode live." >&2
        return 1
    fi
}

yolo_append_docker_dds_args() {
    local dds_mode="$1"
    local cyclonedds_config="$2"
    local -n out_arr="$3"

    out_arr+=(
        -e HOME=/tmp
        -e ROS_LOG_DIR=/tmp
        -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    )
    if [[ -n "${ROS_DOMAIN_ID:-}" ]]; then
        out_arr+=(-e "ROS_DOMAIN_ID=${ROS_DOMAIN_ID}")
    fi
    if [[ "${dds_mode}" == "live" ]]; then
        out_arr+=(
            -e CYCLONEDDS_URI=file:///etc/cyclonedds/cyclonedds_linux.xml
            -e ROS_LOCALHOST_ONLY=0
            -v "${cyclonedds_config}:/etc/cyclonedds/cyclonedds_linux.xml:ro"
        )
    else
        out_arr+=(-e ROS_LOCALHOST_ONLY=1)
    fi
}

yolo_append_docker_env_args() {
    local -n out_arr="$1"
    local var_name resolved_var
    for var_name in "${YOLO_CORE_VARS[@]}"; do
        if [[ "${var_name}" == "YOLO_MODELS_DIR" ]]; then
            out_arr+=(-e "YOLO_MODELS_DIR=${YOLO_MODELS_DIR}")
        else
            resolved_var="YOLO_RESOLVED_${var_name#YOLO_}"
            out_arr+=(-e "${var_name}=${!resolved_var}")
        fi
    done
    for var_name in "${YOLO_OPTIONAL_VARS[@]}"; do
        resolved_var="YOLO_RESOLVED_${var_name#YOLO_}"
        if [[ -n "${!resolved_var}" ]]; then
            out_arr+=(-e "${var_name}=${!resolved_var}")
        fi
    done
}
