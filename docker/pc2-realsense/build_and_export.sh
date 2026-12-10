#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_TAG="g1-pc2-realsense:arm64"
TAR_PATH="${SCRIPT_DIR}/g1-pc2-realsense-arm64.tar.gz"

DEPLOY=false
TARGET="unitree@192.168.123.164"

if [ "${1:-}" = "--deploy" ]; then
    DEPLOY=true
    if [ -n "${2:-}" ]; then
        TARGET="$2"
    fi
elif [ "$#" -gt 0 ]; then
    echo "Usage: $0 [--deploy [user@host]]" >&2
    exit 1
fi

HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
if [ "${HOST_OS}" = "Linux" ] && [ "${HOST_ARCH}" != "aarch64" ] && [ "${HOST_ARCH}" != "arm64" ]; then
    if [ ! -e /proc/sys/fs/binfmt_misc/qemu-aarch64 ]; then
        echo "Registering QEMU arm64 binfmt handler..."
        docker run --privileged --rm tonistiigi/binfmt --install arm64
    fi
fi

echo "Building ${IMAGE_TAG} for linux/arm64..."
docker buildx build \
    --platform linux/arm64 \
    --load \
    -t "${IMAGE_TAG}" \
    "${SCRIPT_DIR}"

if [ "${DEPLOY}" = true ]; then
    echo "Deploying ${IMAGE_TAG} and config to ${TARGET}:~/g1_pc2_realsense/..."
    ssh "${TARGET}" "mkdir -p ~/g1_pc2_realsense"
    scp "${SCRIPT_DIR}/docker-compose.yml" "${SCRIPT_DIR}/cyclonedds_pc2.xml" "${SCRIPT_DIR}/realsense_config.sh" "${SCRIPT_DIR}/start_realsense.sh" "${TARGET}:~/g1_pc2_realsense/"
    docker save "${IMAGE_TAG}" | gzip | ssh "${TARGET}" "gunzip | docker load"
    echo "Deploy complete. Start RealSense on PC2 with:"
    echo "  ~/g1_pc2_realsense/start_realsense.sh"
    echo "Or directly from this workstation:"
    echo "  ./docker/pc2-realsense/start_realsense.sh --remote ${TARGET}"
else
    echo "Exporting ${IMAGE_TAG} to ${TAR_PATH}..."
    docker save "${IMAGE_TAG}" | gzip > "${TAR_PATH}"
    echo "Export complete: ${TAR_PATH}"
    echo "To copy, load, and run on PC2 (${TARGET}):"
    echo "  ssh ${TARGET} 'mkdir -p ~/g1_pc2_realsense'"
    echo "  scp ${TAR_PATH} ${SCRIPT_DIR}/docker-compose.yml ${SCRIPT_DIR}/cyclonedds_pc2.xml ${SCRIPT_DIR}/realsense_config.sh ${SCRIPT_DIR}/start_realsense.sh ${TARGET}:~/g1_pc2_realsense/"
    echo "  ssh ${TARGET} 'gunzip -c ~/g1_pc2_realsense/g1-pc2-realsense-arm64.tar.gz | docker load'"
    echo "  # Then on PC2:"
    echo "  ~/g1_pc2_realsense/start_realsense.sh"
    echo "  # Or from this workstation:"
    echo "  ./docker/pc2-realsense/start_realsense.sh --remote ${TARGET}"
fi
