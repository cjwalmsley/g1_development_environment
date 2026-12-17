#!/usr/bin/env bash
# Portable Ultralytics yolo26s training wrapper for Linux CUDA, AMD ROCm, Slurm HPC, and CPU.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL="${YOLO_MODEL:-yolo26s.pt}"
DATA="${YOLO_DATA:-${REPO_ROOT}/config/g1_items_dataset.yaml}"
TARGET="${YOLO_TARGET:-auto}"
DEVICE="${YOLO_DEVICE:-auto}"
EPOCHS="${YOLO_EPOCHS:-100}"
IMGSZ="${YOLO_IMGSZ:-640}"
BATCH="${YOLO_BATCH:-16}"
PATIENCE="${YOLO_PATIENCE:-25}"
WORKERS="${YOLO_WORKERS:-}"
SEED="${YOLO_SEED:-42}"
PROJECT="${YOLO_PROJECT:-${REPO_ROOT}/runs/detect}"
NAME="${YOLO_NAME:-g1_items_yolo26s}"
CLOSE_MOSAIC="${YOLO_CLOSE_MOSAIC:-10}"
COS_LR="${YOLO_COS_LR:-true}"
FLIPLR="${YOLO_FLIPLR:-0.5}"
FLIPUD="${YOLO_FLIPUD:-0.0}"
HSV_H="${YOLO_HSV_H:-0.015}"
HSV_S="${YOLO_HSV_S:-0.5}"
HSV_V="${YOLO_HSV_V:-0.4}"
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS] [-- EXTRA_YOLO_ARGS...]

Run portable Ultralytics yolo26s detection training across CUDA, ROCm, Slurm, or CPU.

Options:
  --model PATH          Base weights or model YAML (default: yolo26s.pt)
  --data PATH           Dataset YAML manifest (default: config/g1_items_dataset.yaml)
  --target TARGET       Execution target: auto|cuda|rocm|slurm|cpu (default: auto)
  --device DEVICE       Ultralytics device string or 'auto' (default: auto)
  --epochs N            Training epochs (default: 100)
  --imgsz N             Square input image size in pixels (default: 640)
  --batch N             Batch size (default: 16)
  --patience N          Early-stopping patience epochs (default: 25)
  --workers N           DataLoader workers (default: 4, or SLURM_CPUS_PER_TASK<=8)
  --seed N              Random seed (default: 42)
  --project DIR         Output runs directory (default: runs/detect)
  --name NAME           Run subdirectory name (default: g1_items_yolo26s)
  --close-mosaic N      Disable mosaic for last N epochs (default: 10)
  --cos-lr BOOL         Use cosine LR schedule: true|false (default: true)
  --fliplr FLOAT        Horizontal flip probability (default: 0.5)
  --flipud FLOAT        Vertical flip probability (default: 0.0)
  --hsv-h FLOAT         HSV hue augmentation fraction (default: 0.015)
  --hsv-s FLOAT         HSV saturation augmentation fraction (default: 0.5)
  --hsv-v FLOAT         HSV value augmentation fraction (default: 0.4)
  --dry-run             Print the resolved yolo command without executing
  -h, --help            Show this help message
EOF
}

require_arg() {
    if [[ $# -lt 2 ]]; then
        echo "Error: Option '$1' requires an argument." >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) require_arg "$@"; MODEL="$2"; shift 2 ;;
        --data) require_arg "$@"; DATA="$2"; shift 2 ;;
        --target) require_arg "$@"; TARGET="$2"; shift 2 ;;
        --device) require_arg "$@"; DEVICE="$2"; shift 2 ;;
        --epochs) require_arg "$@"; EPOCHS="$2"; shift 2 ;;
        --imgsz) require_arg "$@"; IMGSZ="$2"; shift 2 ;;
        --batch) require_arg "$@"; BATCH="$2"; shift 2 ;;
        --patience) require_arg "$@"; PATIENCE="$2"; shift 2 ;;
        --workers) require_arg "$@"; WORKERS="$2"; shift 2 ;;
        --seed) require_arg "$@"; SEED="$2"; shift 2 ;;
        --project) require_arg "$@"; PROJECT="$2"; shift 2 ;;
        --name) require_arg "$@"; NAME="$2"; shift 2 ;;
        --close-mosaic) require_arg "$@"; CLOSE_MOSAIC="$2"; shift 2 ;;
        --cos-lr) require_arg "$@"; COS_LR="$2"; shift 2 ;;
        --fliplr) require_arg "$@"; FLIPLR="$2"; shift 2 ;;
        --flipud) require_arg "$@"; FLIPUD="$2"; shift 2 ;;
        --hsv-h) require_arg "$@"; HSV_H="$2"; shift 2 ;;
        --hsv-s) require_arg "$@"; HSV_S="$2"; shift 2 ;;
        --hsv-v) require_arg "$@"; HSV_V="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        -*)
            echo "Error: Unknown option '$1'" >&2
            exit 2
            ;;
        *)
            echo "Error: Unexpected positional argument '$1' (pass extra yolo args after --)" >&2
            exit 2
            ;;
    esac
done

is_pos_int() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
is_nonneg_int() { [[ "$1" =~ ^[0-9]+$ ]]; }
is_float() { [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; }

case "${TARGET}" in
    auto|cuda|rocm|slurm|cpu) ;;
    *)
        echo "Error: Invalid --target '${TARGET}'; expected auto|cuda|rocm|slurm|cpu" >&2
        exit 1
        ;;
esac

if [[ ! -f "${DATA}" ]]; then
    echo "Error: Dataset manifest does not exist: ${DATA}" >&2
    exit 1
fi

is_pos_int "${EPOCHS}" || { echo "Error: --epochs must be > 0, got '${EPOCHS}'" >&2; exit 1; }
is_pos_int "${IMGSZ}" || { echo "Error: --imgsz must be > 0, got '${IMGSZ}'" >&2; exit 1; }
is_pos_int "${BATCH}" || { echo "Error: --batch must be > 0, got '${BATCH}'" >&2; exit 1; }
is_nonneg_int "${PATIENCE}" || { echo "Error: --patience must be >= 0, got '${PATIENCE}'" >&2; exit 1; }
is_nonneg_int "${SEED}" || { echo "Error: --seed must be >= 0, got '${SEED}'" >&2; exit 1; }
is_nonneg_int "${CLOSE_MOSAIC}" || { echo "Error: --close-mosaic must be >= 0, got '${CLOSE_MOSAIC}'" >&2; exit 1; }

if [[ "${COS_LR}" != "true" && "${COS_LR}" != "false" ]]; then
    echo "Error: --cos-lr must be 'true' or 'false', got '${COS_LR}'" >&2
    exit 1
fi

for float_pair in "fliplr:${FLIPLR}" "flipud:${FLIPUD}" "hsv-h:${HSV_H}" "hsv-s:${HSV_S}" "hsv-v:${HSV_V}"; do
    fname="${float_pair%%:*}"
    fval="${float_pair#*:}"
    is_float "${fval}" || { echo "Error: --${fname} must be a non-negative float, got '${fval}'" >&2; exit 1; }
done

resolve_target() {
    if [[ "${TARGET}" != "auto" ]]; then
        echo "${TARGET}"
        return 0
    fi
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        echo "slurm"
    elif [[ -n "${ROCM_PATH:-}" ]] || (command -v rocm-smi >/dev/null 2>&1 && ! command -v nvidia-smi >/dev/null 2>&1); then
        echo "rocm"
    elif command -v nvidia-smi >/dev/null 2>&1; then
        echo "cuda"
    else
        echo "cpu"
    fi
}

build_device_index_list() {
    local count="$1"
    local indices=()
    local i
    for ((i = 0; i < count; i++)); do
        indices+=("${i}")
    done
    local joined
    joined="$(IFS=,; echo "${indices[*]}")"
    echo "${joined}"
}

is_env_set() {
    local var_name="$1"
    [[ -n "${!var_name+x}" ]]
}

count_visible_devices() {
    local raw="$1"
    local stripped="${raw//[[:space:]]/}"
    if [[ -z "${stripped}" || "${stripped}" == "NoDevFiles" ]]; then
        echo "0"
        return 0
    fi
    local IFS=','
    read -r -a devs <<< "${stripped}"
    local count=0
    local item
    for item in "${devs[@]}"; do
        if [[ -z "${item}" ]]; then
            continue
        fi
        if [[ "${item}" == "NoDevFiles" || "${item}" =~ ^-[0-9]+$ ]]; then
            break
        fi
        count=$((count + 1))
    done
    echo "${count}"
}

resolve_gpu_device() {
    local target="$1"
    local var_name raw_val count
    local explicit_disable_var=""
    for var_name in CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES; do
        if is_env_set "${var_name}"; then
            raw_val="${!var_name}"
            count="$(count_visible_devices "${raw_val}")"
            if [[ "${count}" -ge 1 ]]; then
                build_device_index_list "${count}"
                return 0
            elif [[ -z "${explicit_disable_var}" ]]; then
                explicit_disable_var="${var_name}"
            fi
        fi
    done

    if [[ -n "${explicit_disable_var}" ]]; then
        if [[ "${TARGET}" == "auto" ]]; then
            echo "cpu"
            return 0
        fi
        echo "Error: --target ${TARGET} requested with --device auto, but ${explicit_disable_var}='${!explicit_disable_var}' hides all GPUs (pass --target cpu or --device cpu to run on CPU)." >&2
        return 1
    fi

    if [[ "${target}" == "slurm" ]]; then
        local slurm_gpus="${SLURM_GPUS_ON_NODE:-}"
        if [[ "${slurm_gpus}" =~ ^[1-9][0-9]*$ ]]; then
            build_device_index_list "${slurm_gpus}"
            return 0
        fi
        if [[ "${slurm_gpus}" =~ :([1-9][0-9]*)$ ]]; then
            build_device_index_list "${BASH_REMATCH[1]}"
            return 0
        fi
    fi

    if [[ "${target}" == "cuda" ]] && command -v nvidia-smi >/dev/null 2>&1; then
        local smi_count
        smi_count="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
        if [[ "${smi_count}" -ge 1 ]]; then
            build_device_index_list "${smi_count}"
            return 0
        fi
    fi

    echo "0"
}

RESOLVED_TARGET="$(resolve_target)"

if [[ -z "${WORKERS}" ]]; then
    if [[ "${RESOLVED_TARGET}" == "slurm" ]] && [[ "${SLURM_CPUS_PER_TASK:-}" =~ ^[1-9][0-9]*$ ]]; then
        if [[ "${SLURM_CPUS_PER_TASK}" -gt 8 ]]; then
            WORKERS="8"
        else
            WORKERS="${SLURM_CPUS_PER_TASK}"
        fi
    else
        WORKERS="4"
    fi
fi
is_nonneg_int "${WORKERS}" || { echo "Error: --workers must be >= 0, got '${WORKERS}'" >&2; exit 1; }

if [[ "${DEVICE}" == "auto" ]]; then
    case "${RESOLVED_TARGET}" in
        cuda|rocm|slurm)
            RESOLVED_DEVICE="$(resolve_gpu_device "${RESOLVED_TARGET}")" || exit 1
            ;;
        cpu) RESOLVED_DEVICE="cpu" ;;
    esac
else
    RESOLVED_DEVICE="${DEVICE}"
fi

YOLO_BIN="${YOLO_BIN:-yolo}"
if [[ "${DRY_RUN}" -eq 0 ]] && ! command -v "${YOLO_BIN}" >/dev/null 2>&1; then
    echo "Error: Ultralytics CLI '${YOLO_BIN}' not found on PATH." >&2
    exit 1
fi

CMD=(
    "${YOLO_BIN}"
    detect
    train
    "model=${MODEL}"
    "data=${DATA}"
    "epochs=${EPOCHS}"
    "imgsz=${IMGSZ}"
    "batch=${BATCH}"
    "device=${RESOLVED_DEVICE}"
    "workers=${WORKERS}"
    "patience=${PATIENCE}"
    "seed=${SEED}"
    "project=${PROJECT}"
    "name=${NAME}"
    "close_mosaic=${CLOSE_MOSAIC}"
    "cos_lr=${COS_LR}"
    "fliplr=${FLIPLR}"
    "flipud=${FLIPUD}"
    "hsv_h=${HSV_H}"
    "hsv_s=${HSV_S}"
    "hsv_v=${HSV_V}"
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

echo "Running YOLO26 training (target=${RESOLVED_TARGET}, device=${RESOLVED_DEVICE}):"
printf '  %q' "${CMD[@]}"
printf '\n'

exec "${CMD[@]}"
