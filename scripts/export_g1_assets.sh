#!/usr/bin/env bash
# Export G1 URDF, MJCF (g1_29dof_with_hand_rev_1_0), and link meshes from
# g1_description inside the ROS 2 dev container into a host-accessible directory
# without modifying the dev Dockerfile.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

REL_OUT="${1:-assets/g1_description}"
if [[ "${REL_OUT}" == /* ]]; then
    if [[ "${REL_OUT}" == "${REPO_ROOT}"/* ]]; then
        CONTAINER_OUT="/workspace/${REL_OUT#${REPO_ROOT}/}"
        mkdir -p "${REL_OUT}"
    elif [[ "${REL_OUT}" == /workspace/* ]]; then
        CONTAINER_OUT="${REL_OUT}"
        mkdir -p "${REPO_ROOT}/${REL_OUT#/workspace/}"
    else
        echo "Error: output path '${REL_OUT}' must lie inside '${REPO_ROOT}'." >&2
        exit 1
    fi
else
    CONTAINER_OUT="/workspace/${REL_OUT}"
    mkdir -p "${REPO_ROOT}/${REL_OUT}"
fi

INNER_CMD=$(cat <<EOF
set -euo pipefail
if python3 -c "import g1_scene_capture.export_g1_assets" >/dev/null 2>&1; then
    python3 -m g1_scene_capture.export_g1_assets --output-dir "${CONTAINER_OUT}"
else
    G1_SHARE="\$(ros2 pkg prefix g1_description)/share/g1_description"
    mkdir -p "${CONTAINER_OUT}/meshes"
    sed 's|package://g1_description/meshes/|meshes/|g' "\${G1_SHARE}/g1_29dof_with_hand_rev_1_0.urdf" > "${CONTAINER_OUT}/g1_29dof_with_hand_rev_1_0.urdf"
    cp -f "\${G1_SHARE}/g1_29dof_with_hand_rev_1_0.xml" "${CONTAINER_OUT}/g1_29dof_with_hand_rev_1_0.xml"
    cp -rf "\${G1_SHARE}/meshes/." "${CONTAINER_OUT}/meshes/"
    echo "Exported G1 assets to ${CONTAINER_OUT}"
fi
if [[ "\$(id -u)" -eq 0 ]]; then
    chown -R "\$(stat -c '%u:%g' /workspace)" "${CONTAINER_OUT}" 2>/dev/null || true
fi
EOF
)

if docker ps --format '{{.Names}}' | grep -qx 'g1_dev_headless'; then
    docker exec g1_dev_headless /usr/local/bin/g1-entrypoint.sh bash -c "${INNER_CMD}"
elif docker ps --format '{{.Names}}' | grep -qx 'g1_dev_linux'; then
    docker exec g1_dev_linux /usr/local/bin/g1-entrypoint.sh bash -c "${INNER_CMD}"
else
    docker compose -f "${REPO_ROOT}/docker-compose.yml" run --rm --no-deps g1-dev-headless bash -c "${INNER_CMD}"
fi
