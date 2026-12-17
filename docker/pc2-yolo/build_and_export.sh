#!/usr/bin/env bash
# Cross-arch build, tarball export, and SSH deploy script for the PC2 Jetson YOLO26 container.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ ! -f "${SCRIPT_DIR}/pc2_common.sh" ]]; then
    echo "Error: pc2_common.sh not found in '${SCRIPT_DIR}'." >&2
    exit 1
fi
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/pc2_common.sh"

DOCKERFILE="${SCRIPT_DIR}/Dockerfile.jetson"
IMAGE_TAG="${IMAGE_TAG:-g1-pc2-yolo:arm64}"
TAR_PATH="${SCRIPT_DIR}/g1-pc2-yolo-arm64.tar.gz"
TARGET="${G1_PC2_TARGET:-unitree@192.168.123.164}"
BASE_IMAGE="${BASE_IMAGE:-}"
QEMU_BINFMT_PATH="${QEMU_BINFMT_PATH:-/proc/sys/fs/binfmt_misc/qemu-aarch64}"
DEPLOY=false
NO_CACHE=false
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Build the linux/arm64 JetPack 5.1.1 (L4T R35.3.1) YOLO26 container for G1 PC2,
and either export a compressed tarball or deploy directly to PC2 over SSH.

Options:
  --deploy [user@host]          Deploy image and bundle to PC2 (default: ${TARGET})
  --target, --host <user@host>  Deploy to the specified SSH target
  --tag <image:tag>             Output Docker image tag (default: g1-pc2-yolo:arm64)
  --base-image <image>          Override Dockerfile.jetson BASE_IMAGE build arg
  --export-path <path>          Output tarball path when not deploying
  --no-cache                    Pass --no-cache to docker buildx build
  --dry-run                     Print resolved build/deploy commands and exit
  -h, --help                    Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --deploy)
            DEPLOY=true
            if [[ $# -ge 2 && "${2}" != -* ]]; then
                TARGET="$2"
                shift 2
            else
                shift
            fi
            ;;
        --target|--host)
            pc2_require_arg "$@"
            if [[ "${2}" == -* ]]; then
                echo "Error: $1 requires a <user@host> argument." >&2
                exit 2
            fi
            DEPLOY=true
            TARGET="$2"
            shift 2
            ;;
        --tag)
            pc2_require_arg "$@"
            IMAGE_TAG="$2"
            shift 2
            ;;
        --base-image)
            pc2_require_arg "$@"
            BASE_IMAGE="$2"
            shift 2
            ;;
        --export-path)
            pc2_require_arg "$@"
            TAR_PATH="$2"
            shift 2
            ;;
        --no-cache)
            NO_CACHE=true
            shift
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

TAR_PATH="$(pc2_resolve_abs_path "${TAR_PATH}")"

BUILD_CMD=(
    docker buildx build
    --platform linux/arm64
    --load
    -f "${DOCKERFILE}"
)
if [[ -n "${BASE_IMAGE}" ]]; then
    BUILD_CMD+=(--build-arg "BASE_IMAGE=${BASE_IMAGE}")
fi
if [[ "${NO_CACHE}" == "true" ]]; then
    BUILD_CMD+=(--no-cache)
fi
BUILD_CMD+=(-t "${IMAGE_TAG}" "${REPO_ROOT}")

DEPLOY_FILES=(
    "${SCRIPT_DIR}/docker-compose.jetson.yml"
    "${SCRIPT_DIR}/cyclonedds_pc2.xml"
    "${SCRIPT_DIR}/yolo_config.sh"
    "${SCRIPT_DIR}/pc2_common.sh"
    "${SCRIPT_DIR}/start_yolo.sh"
    "${SCRIPT_DIR}/export_engine.sh"
)

if [[ "${DRY_RUN}" == "true" ]]; then
    printf '%q ' "${BUILD_CMD[@]}"
    printf '\n'
    if [[ "${DEPLOY}" == "true" ]]; then
        printf 'ssh %q %q\n' "${TARGET}" "cat '/etc/nv_tegra_release' 2>/dev/null || true"
        printf 'ssh %q %q\n' "${TARGET}" "mkdir -p ~/g1_pc2_yolo/models"
        printf 'scp '
        printf '%q ' "${DEPLOY_FILES[@]}"
        printf '%q\n' "${TARGET}:~/g1_pc2_yolo/"
        printf 'docker save %q | gzip | ssh %q %q\n' "${IMAGE_TAG}" "${TARGET}" "gunzip | docker load"
    else
        printf 'docker save %q | gzip > %q\n' "${IMAGE_TAG}" "${TAR_PATH}"
    fi
    exit 0
fi

if [[ "${DEPLOY}" == "true" ]]; then
    for tool in ssh scp; do
        if ! command -v "${tool}" >/dev/null 2>&1; then
            echo "Error: '${tool}' command not found on PATH." >&2
            exit 1
        fi
    done
    echo "Checking target L4T release on ${TARGET}..."
    pc2_check_remote_l4t_release "${TARGET}"
fi

HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
if [[ "${HOST_OS}" == "Linux" && "${HOST_ARCH}" != "aarch64" && "${HOST_ARCH}" != "arm64" ]]; then
    if [[ ! -e "${QEMU_BINFMT_PATH}" ]]; then
        echo "Registering QEMU arm64 binfmt handler..."
        docker run --privileged --rm tonistiigi/binfmt --install arm64
    fi
fi

echo "Building ${IMAGE_TAG} for linux/arm64..."
"${BUILD_CMD[@]}"

if [[ "${DEPLOY}" == "true" ]]; then
    echo "Deploying ${IMAGE_TAG} and PC2 bundle to ${TARGET}:~/g1_pc2_yolo/..."
    ssh "${TARGET}" "mkdir -p ~/g1_pc2_yolo/models"
    scp "${DEPLOY_FILES[@]}" "${TARGET}:~/g1_pc2_yolo/"
    docker save "${IMAGE_TAG}" | gzip | ssh "${TARGET}" "gunzip | docker load"
    echo "Deploy complete. Export TensorRT FP16 engine and start YOLO on PC2 with:"
    echo "  ./docker/pc2-yolo/export_engine.sh --remote ${TARGET} --model best.pt"
    echo "  ./docker/pc2-yolo/start_yolo.sh --remote ${TARGET}"
else
    mkdir -p "$(dirname "${TAR_PATH}")"
    echo "Exporting ${IMAGE_TAG} to ${TAR_PATH}..."
    docker save "${IMAGE_TAG}" | gzip > "${TAR_PATH}"
    echo "Export complete: ${TAR_PATH}"
    echo "To copy, load, and run on PC2 (${TARGET}):"
    echo "  ssh ${TARGET} 'mkdir -p ~/g1_pc2_yolo/models'"
    echo "  scp ${TAR_PATH} ${DEPLOY_FILES[*]} ${TARGET}:~/g1_pc2_yolo/"
    echo "  ssh ${TARGET} 'gunzip -c ~/g1_pc2_yolo/$(basename "${TAR_PATH}") | docker load'"
fi
