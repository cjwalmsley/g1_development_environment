#!/usr/bin/env bash
# Provision the Linux host Python 3.12 virtual environment with GPU-ready
# reconstruction and MuJoCo simulation packages installed from prebuilt wheels.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PKG_DIR="${REPO_ROOT}/host/g1_scene_reconstructor"

RECREATE=0
VENV_ARG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --recreate)
            RECREATE=1
            shift
            ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [--recreate] [VENV_DIR]

Provision a Python 3.12 host virtual environment and install
host/g1_scene_reconstructor[dev] from prebuilt wheels.

Environment variables:
  G1_HOST_VENV            Default venv directory (default: .venv-host)
  G1_HOST_PYTHON          Explicit Python 3.12 interpreter path override
  G1_HOST_PYTHON_VERSION  pyenv Python 3.12 version to install (default: 3.12.9)
  PYENV_ROOT              pyenv installation directory (default: \$HOME/.pyenv)
EOF
            exit 0
            ;;
        -*)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
        *)
            if [[ -n "${VENV_ARG}" ]]; then
                echo "Unexpected positional argument: $1" >&2
                exit 2
            fi
            VENV_ARG="$1"
            shift
            ;;
    esac
done

VENV_INPUT="${VENV_ARG:-${G1_HOST_VENV:-.venv-host}}"
if [[ "${VENV_INPUT}" == /* ]]; then
    VENV_DIR="${VENV_INPUT}"
else
    VENV_DIR="${REPO_ROOT}/${VENV_INPUT}"
fi

PYTHON_VERSION="${G1_HOST_PYTHON_VERSION:-3.12.9}"
PYENV_ROOT="${PYENV_ROOT:-${HOME}/.pyenv}"

is_python_312() {
    local py_bin="$1"
    "${py_bin}" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)' >/dev/null 2>&1
}

resolve_pyenv() {
    if command -v pyenv >/dev/null 2>&1; then
        command -v pyenv
        return 0
    fi
    if [[ -x "${PYENV_ROOT}/bin/pyenv" ]]; then
        echo "${PYENV_ROOT}/bin/pyenv"
        return 0
    fi
    return 1
}

resolve_python_312() {
    if [[ -n "${G1_HOST_PYTHON:-}" ]]; then
        if [[ ! -x "${G1_HOST_PYTHON}" ]] || ! is_python_312 "${G1_HOST_PYTHON}"; then
            echo "Error: G1_HOST_PYTHON='${G1_HOST_PYTHON}' is not a valid Python 3.12 executable." >&2
            exit 1
        fi
        echo "${G1_HOST_PYTHON}"
        return 0
    fi

    if command -v python3.12 >/dev/null 2>&1; then
        local py312
        py312="$(command -v python3.12)"
        if is_python_312 "${py312}"; then
            echo "${py312}"
            return 0
        fi
    fi

    if command -v python3 >/dev/null 2>&1; then
        local py3
        py3="$(command -v python3)"
        if is_python_312 "${py3}"; then
            echo "${py3}"
            return 0
        fi
    fi

    local pyenv_bin=""
    if ! pyenv_bin="$(resolve_pyenv)"; then
        if ! command -v git >/dev/null 2>&1; then
            echo "Error: git is required to install pyenv for Python 3.12." >&2
            exit 1
        fi
        echo "System Python is not 3.12 and pyenv was not found; installing pyenv into ${PYENV_ROOT}..." >&2
        git clone --depth 1 https://github.com/pyenv/pyenv.git "${PYENV_ROOT}" >&2
        pyenv_bin="${PYENV_ROOT}/bin/pyenv"
    fi

    export PYENV_ROOT
    export PATH="${PYENV_ROOT}/bin:${PATH}"

    local existing_312
    existing_312="$("${pyenv_bin}" versions --bare 2>/dev/null | grep -E '^3\.12\.' | sort -V | tail -n 1 || true)"
    if [[ -z "${existing_312}" ]]; then
        echo "Installing Python ${PYTHON_VERSION} via pyenv..." >&2
        "${pyenv_bin}" install -s "${PYTHON_VERSION}" >&2
        existing_312="${PYTHON_VERSION}"
    fi

    local py_candidate="${PYENV_ROOT}/versions/${existing_312}/bin/python"
    if [[ ! -x "${py_candidate}" ]] || ! is_python_312 "${py_candidate}"; then
        echo "Error: pyenv Python 3.12 binary missing or invalid at ${py_candidate}" >&2
        exit 1
    fi
    echo "${py_candidate}"
}

PYTHON_BIN="$(resolve_python_312)"
echo "Using Python 3.12 interpreter: ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"

if [[ "${RECREATE}" -eq 1 && -d "${VENV_DIR}" ]]; then
    echo "Removing existing virtual environment at ${VENV_DIR}..."
    rm -rf "${VENV_DIR}"
fi

if [[ ! -d "${VENV_DIR}" ]]; then
    echo "Creating virtual environment at ${VENV_DIR}..."
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
elif ! is_python_312 "${VENV_DIR}/bin/python"; then
    echo "Existing venv at ${VENV_DIR} is not Python 3.12; recreating..."
    rm -rf "${VENV_DIR}"
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

VENV_PY="${VENV_DIR}/bin/python"
"${VENV_PY}" -m pip install --upgrade pip setuptools wheel
"${VENV_PY}" -m pip install --prefer-binary -e "${PKG_DIR}[dev]"

echo "Running post-install verification..."
"${VENV_PY}" - <<'PYEOF'
import shutil
import subprocess
import sys

assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"

import coacd
import cv2
import mujoco
import numpy
import open3d as o3d
import scipy
import trimesh
import yaml
import g1_scene_reconstructor

print(f"Python: {sys.version.split()[0]}")
print(f"numpy: {numpy.__version__}, scipy: {scipy.__version__}, PyYAML: {yaml.__version__}")
print(
    f"open3d: {o3d.__version__}, trimesh: {trimesh.__version__}, "
    f"coacd: {getattr(coacd, '__version__', 'installed')}, "
    f"mujoco: {mujoco.__version__}, cv2: {cv2.__version__}"
)
print(f"g1_scene_reconstructor: {g1_scene_reconstructor.__version__}")

try:
    cuda_avail = o3d.core.cuda.is_available()
except Exception:
    cuda_avail = False
print(f"Open3D CUDA available: {cuda_avail}")

for tool in ("nvidia-smi", "rocm-smi"):
    exe = shutil.which(tool)
    if exe:
        res = subprocess.run([exe], capture_output=True, text=True, check=False)
        first_line = next((ln.strip() for ln in res.stdout.splitlines() if ln.strip()), "")
        print(f"{tool}: {first_line or f'exit {res.returncode}'}")
PYEOF

echo "Host virtual environment ready at ${VENV_DIR}"
