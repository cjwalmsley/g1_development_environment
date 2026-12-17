#!/usr/bin/env bash
# Shared configuration defaults, CLI parsing, and validation for portable YOLO26 Item detection containers.

yolo_init_defaults() {
    YOLO_MODELS_DIR="${YOLO_MODELS_DIR:-/models}"
    YOLO_MODEL_PATH="${YOLO_MODEL_PATH-${YOLO_MODELS_DIR}/best.pt}"
    YOLO_DEVICE="${YOLO_DEVICE:-auto}"
    YOLO_CONF_THRESHOLD="${YOLO_CONF_THRESHOLD:-0.50}"
    YOLO_IOU_THRESHOLD="${YOLO_IOU_THRESHOLD:-0.45}"
    YOLO_IMGSZ="${YOLO_IMGSZ:-640}"
    YOLO_MAX_FPS="${YOLO_MAX_FPS:-0.0}"
    YOLO_PUBLISH_ANNOTATED_IMAGE="${YOLO_PUBLISH_ANNOTATED_IMAGE:-true}"
    YOLO_ITEM_CLASS_NAMES="${YOLO_ITEM_CLASS_NAMES:-}"
}

YOLO_CORE_VARS=(
    YOLO_MODELS_DIR
    YOLO_MODEL_PATH
    YOLO_DEVICE
    YOLO_CONF_THRESHOLD
    YOLO_IOU_THRESHOLD
    YOLO_IMGSZ
    YOLO_MAX_FPS
    YOLO_PUBLISH_ANNOTATED_IMAGE
)

YOLO_OPTIONAL_VARS=(
    YOLO_ITEM_CLASS_NAMES
)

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

yolo_normalize_bool() {
    local name="$1"
    local raw="${2,,}"
    case "${raw}" in
        true|1|yes|on)
            printf 'true\n'
            ;;
        false|0|no|off)
            printf 'false\n'
            ;;
        *)
            echo "Error: ${name} must be a boolean (true/false/1/0), got '${2}'." >&2
            return 1
            ;;
    esac
}

yolo_validate_unit_float() {
    local name="$1"
    local raw="$2"
    if [[ ! "${raw}" =~ ^([0-9]+)(\.([0-9]+))?$ ]]; then
        echo "Error: ${name} must be a number in [0.0, 1.0], got '${raw}'." >&2
        return 1
    fi
    local int_part="${BASH_REMATCH[1]}"
    local frac_part="${BASH_REMATCH[3]:-}"
    if (( 10#${int_part} == 0 )); then
        printf '%s\n' "${raw}"
        return 0
    fi
    if (( 10#${int_part} == 1 )) && [[ "${frac_part}" =~ ^0*$ ]]; then
        printf '%s\n' "${raw}"
        return 0
    fi
    echo "Error: ${name} must be in [0.0, 1.0], got '${raw}'." >&2
    return 1
}

yolo_validate_nonneg_float() {
    local name="$1"
    local raw="$2"
    if [[ ! "${raw}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        echo "Error: ${name} must be a non-negative number, got '${raw}'." >&2
        return 1
    fi
    printf '%s\n' "${raw}"
}

yolo_validate_pos_int() {
    local name="$1"
    local raw="$2"
    if [[ ! "${raw}" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: ${name} must be a positive integer (> 0), got '${raw}'." >&2
        return 1
    fi
    printf '%d\n' "$((10#${raw}))"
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

yolo_resolve_model_path() {
    local raw="$1"
    local models_dir="$2"
    if [[ -z "${raw}" ]]; then
        echo "Error: YOLO_MODEL_PATH must not be empty." >&2
        return 1
    fi
    if [[ "${raw}" == /* ]]; then
        printf '%s\n' "${raw}"
    else
        local clean_dir="${models_dir%/}"
        if [[ -z "${clean_dir}" ]]; then
            clean_dir="/"
        fi
        printf '%s/%s\n' "${clean_dir}" "${raw#./}"
    fi
}

yolo_resolve_config() {
    YOLO_RESOLVED_MODEL_PATH="$(
        yolo_resolve_model_path "${YOLO_MODEL_PATH}" "${YOLO_MODELS_DIR}"
    )" || return 1

    if [[ -z "${YOLO_DEVICE}" ]]; then
        echo "Error: YOLO_DEVICE must not be empty." >&2
        return 1
    fi
    YOLO_RESOLVED_DEVICE="${YOLO_DEVICE}"

    YOLO_RESOLVED_CONF_THRESHOLD="$(
        yolo_validate_unit_float "YOLO_CONF_THRESHOLD" "${YOLO_CONF_THRESHOLD}"
    )" || return 1

    YOLO_RESOLVED_IOU_THRESHOLD="$(
        yolo_validate_unit_float "YOLO_IOU_THRESHOLD" "${YOLO_IOU_THRESHOLD}"
    )" || return 1

    YOLO_RESOLVED_IMGSZ="$(
        yolo_validate_pos_int "YOLO_IMGSZ" "${YOLO_IMGSZ}"
    )" || return 1

    YOLO_RESOLVED_MAX_FPS="$(
        yolo_validate_nonneg_float "YOLO_MAX_FPS" "${YOLO_MAX_FPS}"
    )" || return 1

    YOLO_RESOLVED_PUBLISH_ANNOTATED_IMAGE="$(
        yolo_normalize_bool "YOLO_PUBLISH_ANNOTATED_IMAGE" "${YOLO_PUBLISH_ANNOTATED_IMAGE}"
    )" || return 1

    YOLO_RESOLVED_ITEM_CLASS_NAMES="${YOLO_ITEM_CLASS_NAMES}"
}

# Parse shared perception CLI flags.
# Sets YOLO_PARSED_SHIFT to 1 or 2 when matched (return 0),
# returns 1 when $1 is not a shared flag, or returns 2 on missing argument.
yolo_parse_common_flag() {
    local arg="$1"
    local next_arg="${2-}"
    local flag="${arg%%=*}"
    local val=""
    local has_eq=false

    if [[ "${arg}" == *=* ]]; then
        has_eq=true
        val="${arg#*=}"
    fi

    if [[ "${flag}" == "--no-annotated-image" ]]; then
        if [[ "${has_eq}" == "true" ]]; then
            echo "Error: --no-annotated-image does not take a value." >&2
            return 2
        fi
        YOLO_PUBLISH_ANNOTATED_IMAGE="false"
        YOLO_PARSED_SHIFT=1
        return 0
    fi

    local target_var=""
    case "${flag}" in
        --model-path|--model)        target_var="YOLO_MODEL_PATH" ;;
        --device)                    target_var="YOLO_DEVICE" ;;
        --conf-threshold|--conf)     target_var="YOLO_CONF_THRESHOLD" ;;
        --iou-threshold|--iou)       target_var="YOLO_IOU_THRESHOLD" ;;
        --imgsz)                     target_var="YOLO_IMGSZ" ;;
        --max-fps)                   target_var="YOLO_MAX_FPS" ;;
        --publish-annotated-image)   target_var="YOLO_PUBLISH_ANNOTATED_IMAGE" ;;
        --item-class-names)          target_var="YOLO_ITEM_CLASS_NAMES" ;;
        *)
            return 1
            ;;
    esac

    if [[ "${has_eq}" == "true" ]]; then
        if [[ -z "${val}" && "${target_var}" != "YOLO_ITEM_CLASS_NAMES" ]]; then
            echo "Error: ${flag}= requires a non-empty value." >&2
            return 2
        fi
        printf -v "${target_var}" '%s' "${val}"
        YOLO_PARSED_SHIFT=1
    else
        if [[ -z "${next_arg}" || "${next_arg}" == --* ]]; then
            echo "Error: ${flag} requires a value." >&2
            return 2
        fi
        printf -v "${target_var}" '%s' "${next_arg}"
        YOLO_PARSED_SHIFT=2
    fi
    return 0
}

yolo_print_common_options() {
    cat <<'EOF'
  --model-path <path>           Model weights (.pt, .onnx, or .engine) inside models/ (default: /models/best.pt)
  --model <path>                Alias for --model-path
  --device <dev>                Compute device: auto, 0, cpu, etc. (default: auto)
  --conf-threshold <float>      Detection confidence threshold in [0.0, 1.0] (default: 0.50)
  --conf <float>                Alias for --conf-threshold
  --iou-threshold <float>       IoU threshold in [0.0, 1.0] (default: 0.45)
  --iou <float>                 Alias for --iou-threshold
  --imgsz <px>                  Square inference image size in pixels (> 0, default: 640)
  --max-fps <hz>                Optional max inference rate in Hz (0.0 = uncapped, default: 0.0)
  --publish-annotated-image <bool>  Publish /perception/annotated_image for RViz2 (default: true)
  --no-annotated-image          Disable /perception/annotated_image publication
  --item-class-names <spec>     Optional JSON dict or CSV override for Item Class names
EOF
}

yolo_print_common_env() {
    cat <<'EOF'
  YOLO_MODELS_DIR               Base directory for relative model paths (default: /models)
  YOLO_MODEL_PATH               Path to weights (.pt, .onnx, or .engine; default: /models/best.pt)
  YOLO_DEVICE                   Compute device string or 'auto' (default: auto)
  YOLO_CONF_THRESHOLD           Detection confidence threshold in [0.0, 1.0] (default: 0.50)
  YOLO_IOU_THRESHOLD            IoU threshold in [0.0, 1.0] (default: 0.45)
  YOLO_IMGSZ                    Square inference image size in pixels (default: 640)
  YOLO_MAX_FPS                  Max inference rate in Hz, 0.0 = uncapped (default: 0.0)
  YOLO_PUBLISH_ANNOTATED_IMAGE  Publish /perception/annotated_image (default: true)
  YOLO_ITEM_CLASS_NAMES         Optional JSON object or CSV Item Class override
EOF
}
