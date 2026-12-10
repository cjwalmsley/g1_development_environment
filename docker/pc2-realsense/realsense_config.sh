#!/usr/bin/env bash
# Shared configuration defaults, CLI parsing, and validation for G1 PC2 RealSense D435i.

realsense_init_defaults() {
    REALSENSE_CAMERA_NAME="${REALSENSE_CAMERA_NAME:-d435}"
    REALSENSE_CAMERA_NAMESPACE="${REALSENSE_CAMERA_NAMESPACE:-camera}"
    REALSENSE_COLOR_PROFILE="${REALSENSE_COLOR_PROFILE:-848x480x15}"
    REALSENSE_DEPTH_PROFILE="${REALSENSE_DEPTH_PROFILE:-848x480x15}"
    REALSENSE_HOLE_FILLING_ENABLE="${REALSENSE_HOLE_FILLING_ENABLE:-true}"
    REALSENSE_HOLE_FILLING_MODE="${REALSENSE_HOLE_FILLING_MODE:-}"
    REALSENSE_DEPTH_VISUAL_PRESET="${REALSENSE_DEPTH_VISUAL_PRESET-high_density}"
    REALSENSE_LASER_POWER="${REALSENSE_LASER_POWER-150}"
    REALSENSE_DEPTH_AUTO_EXPOSURE="${REALSENSE_DEPTH_AUTO_EXPOSURE:-}"
    REALSENSE_DEPTH_EXPOSURE="${REALSENSE_DEPTH_EXPOSURE:-}"
    REALSENSE_DEPTH_GAIN="${REALSENSE_DEPTH_GAIN:-}"
    REALSENSE_COLOR_AUTO_EXPOSURE="${REALSENSE_COLOR_AUTO_EXPOSURE:-}"
    REALSENSE_COLOR_EXPOSURE="${REALSENSE_COLOR_EXPOSURE:-}"
    REALSENSE_COLOR_GAIN="${REALSENSE_COLOR_GAIN:-}"
}

REALSENSE_CORE_VARS=(
    REALSENSE_CAMERA_NAME
    REALSENSE_CAMERA_NAMESPACE
    REALSENSE_COLOR_PROFILE
    REALSENSE_DEPTH_PROFILE
    REALSENSE_HOLE_FILLING_ENABLE
    REALSENSE_DEPTH_VISUAL_PRESET
    REALSENSE_LASER_POWER
)

REALSENSE_OPTIONAL_VARS=(
    REALSENSE_HOLE_FILLING_MODE
    REALSENSE_DEPTH_AUTO_EXPOSURE
    REALSENSE_DEPTH_EXPOSURE
    REALSENSE_DEPTH_GAIN
    REALSENSE_COLOR_AUTO_EXPOSURE
    REALSENSE_COLOR_EXPOSURE
    REALSENSE_COLOR_GAIN
)

realsense_normalize_bool() {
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

realsense_normalize_visual_preset() {
    local raw="${1,,}"
    raw="${raw//-/_}"
    raw="${raw// /_}"
    case "${raw}" in
        0|custom)
            printf '0\n'
            ;;
        1|default)
            printf '1\n'
            ;;
        2|hand)
            printf '2\n'
            ;;
        3|high_accuracy)
            printf '3\n'
            ;;
        4|high_density)
            printf '4\n'
            ;;
        5|medium_density)
            printf '5\n'
            ;;
        6|remove_ir_pattern)
            printf '6\n'
            ;;
        *)
            echo "Error: invalid depth visual preset '${1}'. Valid values: custom(0), default(1), hand(2), high_accuracy(3), high_density(4), medium_density(5), remove_ir_pattern(6)." >&2
            return 1
            ;;
    esac
}

realsense_normalize_hole_filling_mode() {
    local raw="${1,,}"
    raw="${raw//-/_}"
    raw="${raw// /_}"
    case "${raw}" in
        0|fill_from_left)
            printf '0\n'
            ;;
        1|farest_from_around|farthest_from_around)
            printf '1\n'
            ;;
        2|nearest_from_around)
            printf '2\n'
            ;;
        *)
            echo "Error: invalid hole-filling mode '${1}'. Valid values: fill_from_left(0), farest_from_around(1), nearest_from_around(2)." >&2
            return 1
            ;;
    esac
}

realsense_normalize_laser_power() {
    local raw="$1"
    if [[ ! "${raw}" =~ ^([0-9]+)(\.0+)?$ ]]; then
        echo "Error: REALSENSE_LASER_POWER must be a multiple of 30 in [0, 360] mW, got '${raw}'." >&2
        return 1
    fi
    local val=$((10#${BASH_REMATCH[1]}))
    if (( val < 0 || val > 360 || val % 30 != 0 )); then
        echo "Error: REALSENSE_LASER_POWER must be a multiple of 30 in [0, 360] mW, got '${raw}'." >&2
        return 1
    fi
    printf '%d.0\n' "${val}"
}

realsense_validate_int_range() {
    local name="$1"
    local raw="$2"
    local min="$3"
    local max="$4"
    if [[ ! "${raw}" =~ ^[0-9]+$ ]]; then
        echo "Error: ${name} must be an integer in [${min}, ${max}], got '${raw}'." >&2
        return 1
    fi
    local val=$((10#${raw}))
    if (( val < min || val > max )); then
        echo "Error: ${name} must be in [${min}, ${max}], got '${raw}'." >&2
        return 1
    fi
    printf '%d\n' "${val}"
}

realsense_resolve_auto_exposure() {
    local label="$1"
    local auto_raw="$2"
    local exp_raw="$3"
    local gain_raw="$4"

    if [[ -n "${auto_raw}" ]]; then
        local auto_val
        auto_val="$(realsense_normalize_bool "${label}_AUTO_EXPOSURE" "${auto_raw}")" || return 1
        if [[ "${auto_val}" == "true" && ( -n "${exp_raw}" || -n "${gain_raw}" ) ]]; then
            echo "Error: ${label}_AUTO_EXPOSURE=true conflicts with manual ${label} exposure/gain settings. Unset ${label}_AUTO_EXPOSURE or set it to false." >&2
            return 1
        fi
        printf '%s\n' "${auto_val}"
    elif [[ -n "${exp_raw}" || -n "${gain_raw}" ]]; then
        printf 'false\n'
    else
        printf 'true\n'
    fi
}

realsense_resolve_stream_exposure() {
    local stream="$1"
    local exp_min="$2"
    local exp_max="$3"
    local gain_min="$4"
    local gain_max="$5"

    local exp_var="REALSENSE_${stream}_EXPOSURE"
    local gain_var="REALSENSE_${stream}_GAIN"
    local auto_var="REALSENSE_${stream}_AUTO_EXPOSURE"
    local exp_raw="${!exp_var}"
    local gain_raw="${!gain_var}"
    local auto_raw="${!auto_var}"

    local exp_resolved=""
    if [[ -n "${exp_raw}" ]]; then
        exp_resolved="$(
            realsense_validate_int_range "${exp_var}" "${exp_raw}" "${exp_min}" "${exp_max}"
        )" || return 1
    fi

    local gain_resolved=""
    if [[ -n "${gain_raw}" ]]; then
        gain_resolved="$(
            realsense_validate_int_range "${gain_var}" "${gain_raw}" "${gain_min}" "${gain_max}"
        )" || return 1
    fi

    local auto_resolved
    auto_resolved="$(
        realsense_resolve_auto_exposure \
            "REALSENSE_${stream}" \
            "${auto_raw}" \
            "${exp_resolved}" \
            "${gain_resolved}"
    )" || return 1

    printf -v "REALSENSE_RESOLVED_${stream}_EXPOSURE" '%s' "${exp_resolved}"
    printf -v "REALSENSE_RESOLVED_${stream}_GAIN" '%s' "${gain_resolved}"
    printf -v "REALSENSE_RESOLVED_${stream}_AUTO_EXPOSURE" '%s' "${auto_resolved}"
}

realsense_resolve_config() {
    REALSENSE_RESOLVED_HOLE_FILLING_ENABLE="$(
        realsense_normalize_bool "REALSENSE_HOLE_FILLING_ENABLE" "${REALSENSE_HOLE_FILLING_ENABLE}"
    )" || return 1

    REALSENSE_RESOLVED_HOLE_FILLING_MODE=""
    if [[ -n "${REALSENSE_HOLE_FILLING_MODE}" ]]; then
        REALSENSE_RESOLVED_HOLE_FILLING_MODE="$(
            realsense_normalize_hole_filling_mode "${REALSENSE_HOLE_FILLING_MODE}"
        )" || return 1
    fi

    REALSENSE_RESOLVED_VISUAL_PRESET=""
    if [[ -n "${REALSENSE_DEPTH_VISUAL_PRESET}" ]]; then
        REALSENSE_RESOLVED_VISUAL_PRESET="$(
            realsense_normalize_visual_preset "${REALSENSE_DEPTH_VISUAL_PRESET}"
        )" || return 1
    fi

    REALSENSE_RESOLVED_LASER_POWER=""
    if [[ -n "${REALSENSE_LASER_POWER}" ]]; then
        REALSENSE_RESOLVED_LASER_POWER="$(
            realsense_normalize_laser_power "${REALSENSE_LASER_POWER}"
        )" || return 1
    fi

    realsense_resolve_stream_exposure "DEPTH" 1 166000 16 248 || return 1
    realsense_resolve_stream_exposure "COLOR" 1 10000 0 128 || return 1
}

# Parse shared camera/depth CLI flags.
# Sets REALSENSE_PARSED_SHIFT to 1 or 2 when matched (return 0),
# returns 1 when $1 is not a shared flag, or returns 2 on missing argument.
realsense_parse_common_flag() {
    local arg="$1"
    local next_arg="${2-}"
    local flag="${arg%%=*}"
    local val=""
    local has_eq=false

    if [[ "${arg}" == *=* ]]; then
        has_eq=true
        val="${arg#*=}"
    fi

    if [[ "${flag}" == "--no-hole-filling" ]]; then
        if [[ "${has_eq}" == "true" ]]; then
            echo "Error: --no-hole-filling does not take a value." >&2
            return 2
        fi
        REALSENSE_HOLE_FILLING_ENABLE="false"
        REALSENSE_PARSED_SHIFT=1
        return 0
    fi

    local target_var=""
    case "${flag}" in
        --camera-name)        target_var="REALSENSE_CAMERA_NAME" ;;
        --camera-namespace)   target_var="REALSENSE_CAMERA_NAMESPACE" ;;
        --color-profile)      target_var="REALSENSE_COLOR_PROFILE" ;;
        --depth-profile)      target_var="REALSENSE_DEPTH_PROFILE" ;;
        --hole-filling)       target_var="REALSENSE_HOLE_FILLING_ENABLE" ;;
        --hole-filling-mode)  target_var="REALSENSE_HOLE_FILLING_MODE" ;;
        --visual-preset)      target_var="REALSENSE_DEPTH_VISUAL_PRESET" ;;
        --laser-power)        target_var="REALSENSE_LASER_POWER" ;;
        --depth-auto-exposure) target_var="REALSENSE_DEPTH_AUTO_EXPOSURE" ;;
        --depth-exposure)     target_var="REALSENSE_DEPTH_EXPOSURE" ;;
        --depth-gain)         target_var="REALSENSE_DEPTH_GAIN" ;;
        --color-auto-exposure) target_var="REALSENSE_COLOR_AUTO_EXPOSURE" ;;
        --color-exposure)     target_var="REALSENSE_COLOR_EXPOSURE" ;;
        --color-gain)         target_var="REALSENSE_COLOR_GAIN" ;;
        *)
            return 1
            ;;
    esac

    if [[ "${has_eq}" == "true" ]]; then
        if [[ -z "${val}" ]]; then
            echo "Error: ${flag}= requires a non-empty value." >&2
            return 2
        fi
        printf -v "${target_var}" '%s' "${val}"
        REALSENSE_PARSED_SHIFT=1
    else
        if [[ -z "${next_arg}" || "${next_arg}" == --* ]]; then
            echo "Error: ${flag} requires a value." >&2
            return 2
        fi
        printf -v "${target_var}" '%s' "${next_arg}"
        REALSENSE_PARSED_SHIFT=2
    fi
    return 0
}

realsense_print_common_options() {
    cat <<'EOF'
  --camera-name <name>          Camera node name (default: d435)
  --camera-namespace <ns>       Camera ROS namespace (default: camera)
  --color-profile <WxHxFPS>     RGB profile (default: 848x480x15)
  --depth-profile <WxHxFPS>     Depth profile (default: 848x480x15)
  --hole-filling <bool>         Enable hole-filling filter (default: true)
  --no-hole-filling             Disable hole-filling filter
  --hole-filling-mode <mode>    0|fill_from_left, 1|farest_from_around, 2|nearest_from_around
  --visual-preset <preset>      custom(0), default(1), hand(2), high_accuracy(3),
                                high_density(4), medium_density(5), remove_ir_pattern(6)
                                (default: high_density)
  --laser-power <mW>            IR projector laser power in mW, 0-360 step 30 (default: 150)
  --depth-auto-exposure <bool>  Enable depth auto-exposure (default: true unless manual set)
  --depth-exposure <us>         Manual depth exposure in us, 1-166000 (auto-disables depth AE)
  --depth-gain <val>            Manual depth gain, 16-248 (auto-disables depth AE)
  --color-auto-exposure <bool>  Enable color auto-exposure (default: true unless manual set)
  --color-exposure <100us>      Manual color exposure in 100us units, 1-10000 (auto-disables color AE)
  --color-gain <val>            Manual color gain, 0-128 (auto-disables color AE)
EOF
}

realsense_print_common_env() {
    cat <<'EOF'
  REALSENSE_CAMERA_NAME          Camera name (default: d435)
  REALSENSE_CAMERA_NAMESPACE     Camera namespace (default: camera)
  REALSENSE_COLOR_PROFILE        RGB profile (default: 848x480x15)
  REALSENSE_DEPTH_PROFILE        Depth profile (default: 848x480x15)
  REALSENSE_HOLE_FILLING_ENABLE  Enable hole-filling filter (default: true)
  REALSENSE_HOLE_FILLING_MODE    Hole-filling mode: 0..2 or name (default: driver default)
  REALSENSE_DEPTH_VISUAL_PRESET  Depth visual preset name or 0..6 (default: high_density)
  REALSENSE_LASER_POWER          IR projector laser power 0..360 step 30 mW (default: 150)
  REALSENSE_DEPTH_AUTO_EXPOSURE  Override depth auto-exposure (true/false)
  REALSENSE_DEPTH_EXPOSURE       Manual depth exposure in us (1..166000)
  REALSENSE_DEPTH_GAIN           Manual depth gain (16..248)
  REALSENSE_COLOR_AUTO_EXPOSURE  Override color auto-exposure (true/false)
  REALSENSE_COLOR_EXPOSURE       Manual color exposure in 100us units (1..10000)
  REALSENSE_COLOR_GAIN           Manual color gain (0..128)
EOF
}
