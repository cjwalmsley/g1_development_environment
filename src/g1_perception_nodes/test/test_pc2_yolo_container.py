"""Automated subprocess validation for the PC2 Jetson YOLO26 container and tooling."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
YOLO_DIR = REPO_ROOT / "docker" / "pc2-yolo"
GITIGNORE_PATH = REPO_ROOT / ".gitignore"
YOLO_CONFIG_SH = YOLO_DIR / "yolo_config.sh"
ENTRYPOINT_SH = YOLO_DIR / "entrypoint.sh"
CYCLONEDDS_PC2_XML = YOLO_DIR / "cyclonedds_pc2.xml"
JETSON_NUMPY_COMPAT_PY = YOLO_DIR / "jetson_numpy_compat.py"
DOCKERFILE_JETSON = YOLO_DIR / "Dockerfile.jetson"
DOCKERIGNORE_JETSON = YOLO_DIR / "Dockerfile.jetson.dockerignore"
COMPOSE_JETSON_YML = YOLO_DIR / "docker-compose.jetson.yml"
PC2_COMMON_SH = YOLO_DIR / "pc2_common.sh"
YOLO_EXPORT_ENGINE_SH = YOLO_DIR / "yolo_export_engine.sh"
EXPORT_ENGINE_SH = YOLO_DIR / "export_engine.sh"
BUILD_AND_EXPORT_SH = YOLO_DIR / "build_and_export.sh"
START_YOLO_SH = YOLO_DIR / "start_yolo.sh"


def _write_argv_logger_stub(
    bin_path: Path, log_path: Path, pre_hook: str = ""
) -> None:
    """Write a bash stub script that logs argv line-by-line to log_path."""
    bin_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"{pre_hook}"
        f': > "{log_path}"\n'
        'for arg in "$@"; do\n'
        f'    printf "%s\\n" "$arg" >> "{log_path}"\n'
        "done\n"
        "exit 0\n",
        encoding="utf-8",
    )
    bin_path.chmod(0o755)


def _prepare_stub_bin(tmp_path: Path, extra_tools=()) -> Path:
    """Create a hermetic bin directory with baseline POSIX tools linked."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    base_tools = (
        "bash",
        "dirname",
        "basename",
        "mkdir",
        "cat",
        "tr",
        "printf",
        "grep",
        "mktemp",
        "rm",
        "mv",
        "cp",
        "base64",
        "uname",
        "gzip",
        "gunzip",
    )
    for tool in (*base_tools, *extra_tools):
        resolved = shutil.which(tool)
        if resolved is not None and not (bin_dir / tool).exists():
            (bin_dir / tool).symlink_to(resolved)
    return bin_dir


def _build_clean_env(bin_dir: Path, extra_env=None) -> dict:
    """Build a clean environment without YOLO_* or PC2 L4T env leaks."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "YOLO_",
                "CYCLONEDDS_",
                "G1_PC2_",
                "EXPECTED_L4T_",
                "NV_TEGRA_",
                "ROS_LOCALHOST_ONLY",
                "ROS_DOMAIN_ID",
            )
        )
        and k not in ("HOME", "ROS_LOG_DIR", "RMW_IMPLEMENTATION", "IMAGE_TAG")
    }
    env["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
    if extra_env:
        env.update(extra_env)
    return env


def test_gitignore_excludes_pc2_yolo_tarballs():
    """Root .gitignore excludes exported PC2 YOLO container tarballs."""
    lines = GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()
    assert "docker/pc2-yolo/*.tar*" in lines


def test_cyclonedds_pc2_xml_matches_g1_pc2_network_topology():
    """docker/pc2-yolo/cyclonedds_pc2.xml exists and configures eth0 + G1 peers."""
    assert CYCLONEDDS_PC2_XML.is_file()
    root = ET.fromstring(CYCLONEDDS_PC2_XML.read_text(encoding="utf-8"))
    ns = {"cdds": "https://cdds.io/config"}
    iface = root.find(".//cdds:NetworkInterface", ns)
    assert iface is not None
    assert iface.attrib.get("name") == "eth0"
    peers = {
        peer.attrib.get("address")
        for peer in root.findall(".//cdds:Peer", ns)
    }
    assert {"192.168.123.164", "192.168.123.161", "192.168.123.222"} <= peers


def test_jetson_numpy_compat_restores_np_bool_only_when_missing():
    """ensure_numpy_bool_compat aliases np.bool to np.bool_ when missing."""
    assert JETSON_NUMPY_COMPAT_PY.is_file()
    spec = importlib.util.spec_from_file_location(
        "jetson_numpy_compat", JETSON_NUMPY_COMPAT_PY
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    numpy_without_bool = SimpleNamespace(bool_=bool)
    assert mod.ensure_numpy_bool_compat(numpy_without_bool) is True
    assert numpy_without_bool.bool is bool

    sentinel_bool = object()
    numpy_with_bool = SimpleNamespace(bool=sentinel_bool, bool_=bool)
    assert mod.ensure_numpy_bool_compat(numpy_with_bool) is False
    assert numpy_with_bool.bool is sentinel_bool


def test_entrypoint_sources_install_setup_and_launches_engine_weights(tmp_path: Path):
    """entrypoint.sh delegates ROS setup to yolo_source_ros_env and launches .engine weights."""
    entrypoint_text = ENTRYPOINT_SH.read_text(encoding="utf-8")
    assert "yolo_source_ros_env" in entrypoint_text
    assert "/opt/ros/humble/install/setup.bash" in YOLO_CONFIG_SH.read_text(
        encoding="utf-8"
    )

    bin_dir = _prepare_stub_bin(tmp_path)
    args_log = tmp_path / "ros2_argv.log"
    env_log = tmp_path / "ros2_env.log"
    _write_argv_logger_stub(
        bin_dir / "ros2",
        args_log,
        pre_hook=(
            f'printf "CYCLONEDDS_URI=%s\\nRMW_IMPLEMENTATION=%s\\n" '
            f'"${{CYCLONEDDS_URI:-}}" "${{RMW_IMPLEMENTATION:-}}" > "{env_log}"\n'
        ),
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    engine_path = models_dir / "best.engine"
    engine_path.write_bytes(b"trt-engine")

    env = _build_clean_env(
        bin_dir,
        {
            "YOLO_MODELS_DIR": str(models_dir),
            "YOLO_MODEL_PATH": "best.engine",
            "CYCLONEDDS_URI": "file:///etc/cyclonedds/cyclonedds_pc2.xml",
        },
    )
    res = subprocess.run(
        ["bash", str(ENTRYPOINT_SH)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    argv = args_log.read_text(encoding="utf-8").splitlines()
    assert f"model_path:={engine_path}" in argv
    env_lines = dict(
        line.split("=", 1)
        for line in env_log.read_text(encoding="utf-8").splitlines()
    )
    assert (
        env_lines["CYCLONEDDS_URI"]
        == "file:///etc/cyclonedds/cyclonedds_pc2.xml"
    )
    assert env_lines["RMW_IMPLEMENTATION"] == "rmw_cyclonedds_cpp"


def test_jetson_dockerfile_and_dockerignore_contract():
    """Dockerfile.jetson and .dockerignore satisfy L4T R35.3.1, ADR-0001/0002, and #27."""
    assert DOCKERFILE_JETSON.is_file()
    assert DOCKERIGNORE_JETSON.is_file()

    dockerignore_text = DOCKERIGNORE_JETSON.read_text(encoding="utf-8")
    for required_line in (
        "*",
        "!src/g1_perception_nodes",
        "!docker/pc2-yolo/entrypoint.sh",
        "!docker/pc2-yolo/yolo_config.sh",
        "!docker/pc2-yolo/yolo_export_engine.sh",
        "!docker/pc2-yolo/jetson_numpy_compat.py",
        "!docker/pc2-yolo/cyclonedds_pc2.xml",
    ):
        assert required_line in dockerignore_text
    assert "pc2_common.sh" not in dockerignore_text
    assert "workstation_common.sh" not in dockerignore_text

    dockerfile_text = DOCKERFILE_JETSON.read_text(encoding="utf-8")
    assert "ARG BASE_IMAGE=dustynv/ros:humble-pytorch-l4t-r35.3.1" in dockerfile_text
    assert "FROM ${BASE_IMAGE}" in dockerfile_text
    assert (
        "https://raw.githubusercontent.com/ros/rosdistro/master/ros.key"
        in dockerfile_text
    )
    assert "/usr/share/keyrings/ros-archive-keyring.gpg" in dockerfile_text
    assert dockerfile_text.index("ros-archive-keyring.gpg") < dockerfile_text.index(
        "apt-get update"
    )
    assert 'ARG ULTRALYTICS_SPEC="ultralytics>=8.4.0,<8.5.0"' in dockerfile_text
    assert "numpy>=1.23.0,<2" in dockerfile_text
    assert "jetson-pip-constraints.txt" in dockerfile_text
    assert "--no-deps" in dockerfile_text
    assert "ultralytics-thop" in dockerfile_text
    assert "site.getsitepackages()[0]" in dockerfile_text
    assert 'sysconfig.get_path("purelib")' not in dockerfile_text
    assert "jetson_numpy_compat.py" in dockerfile_text
    assert "jetson_numpy_compat.pth" in dockerfile_text
    assert "vision_msgs" in dockerfile_text
    assert "rmw_cyclonedds_cpp" in dockerfile_text
    assert "g1_perception_nodes" in dockerfile_text
    assert (
        "COPY docker/pc2-yolo/cyclonedds_pc2.xml /etc/cyclonedds/cyclonedds_pc2.xml"
        in dockerfile_text
    )
    assert (
        "COPY docker/pc2-yolo/yolo_config.sh /usr/local/lib/yolo_config.sh"
        in dockerfile_text
    )
    assert (
        "COPY docker/pc2-yolo/entrypoint.sh /usr/local/bin/yolo-entrypoint.sh"
        in dockerfile_text
    )
    assert (
        "COPY docker/pc2-yolo/yolo_export_engine.sh /usr/local/bin/yolo-export-engine.sh"
        in dockerfile_text
    )
    assert "pc2_common.sh" not in dockerfile_text
    assert "workstation_common.sh" not in dockerfile_text
    assert "ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp" in dockerfile_text
    assert "ENV CYCLONEDDS_URI=file:///etc/cyclonedds/cyclonedds_pc2.xml" in dockerfile_text
    assert "ENV HOME=/tmp" in dockerfile_text
    assert "ENV ROS_LOG_DIR=/tmp" in dockerfile_text
    assert "ENV YOLO_CONFIG_DIR=/tmp/Ultralytics" in dockerfile_text
    assert "ENV YOLO_MODEL_PATH=/models/best.engine" in dockerfile_text
    assert "ENV G1_PC2_EXPECTED_L4T_RELEASE=R35.3.1" in dockerfile_text
    assert 'ENTRYPOINT ["/usr/local/bin/yolo-entrypoint.sh"]' in dockerfile_text


def test_jetson_compose_defines_nvidia_runtime_and_invariants():
    """docker-compose.jetson.yml mirrors PC2 RealSense Compose and #27 runtime flags."""
    assert COMPOSE_JETSON_YML.is_file()
    compose = yaml.safe_load(COMPOSE_JETSON_YML.read_text(encoding="utf-8"))
    svc = compose["services"]["g1-pc2-yolo"]
    assert svc["image"] == "g1-pc2-yolo:arm64"
    assert svc["container_name"] == "g1_pc2_yolo"
    assert svc["runtime"] == "nvidia"
    assert svc["network_mode"] == "host"
    assert svc["ipc"] == "host"
    assert svc["restart"] == "no"

    env_str = "\n".join(str(item) for item in svc["environment"])
    for expected_env in (
        "HOME=/tmp",
        "ROS_LOG_DIR=/tmp",
        "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp",
        "CYCLONEDDS_URI=file:///etc/cyclonedds/cyclonedds_pc2.xml",
        "YOLO_CONFIG_DIR=/tmp/Ultralytics",
        "YOLO_MODELS_DIR=/models",
        "YOLO_MODEL_PATH=${YOLO_MODEL_PATH:-/models/best.engine}",
        "YOLO_DEVICE=${YOLO_DEVICE:-auto}",
        "YOLO_CONF_THRESHOLD=${YOLO_CONF_THRESHOLD:-0.50}",
        "YOLO_IOU_THRESHOLD=${YOLO_IOU_THRESHOLD:-0.45}",
        "YOLO_IMGSZ=${YOLO_IMGSZ:-640}",
        "YOLO_MAX_FPS=${YOLO_MAX_FPS:-0.0}",
        "YOLO_PUBLISH_ANNOTATED_IMAGE=${YOLO_PUBLISH_ANNOTATED_IMAGE:-true}",
        "YOLO_ITEM_CLASS_NAMES=${YOLO_ITEM_CLASS_NAMES:-}",
    ):
        assert expected_env in env_str

    volumes_str = "\n".join(str(v) for v in svc["volumes"])
    assert "./cyclonedds_pc2.xml:/etc/cyclonedds/cyclonedds_pc2.xml:ro" in volumes_str
    assert "${YOLO_HOST_MODELS_DIR:-./models}:/models:ro" in volumes_str


def test_pc2_common_passes_bash_syntax_check():
    """pc2_common.sh exists and passes bash -n."""
    assert PC2_COMMON_SH.is_file()
    res = subprocess.run(
        ["bash", "-n", str(PC2_COMMON_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    "tegra_text,expected_release,expect_warning",
    [
        (
            "# R35 (release), REVISION: 3.1, GCID: 32827747, "
            "BOARD: t186ref, EABI: aarch64, DATE: Sun Mar 19 15:19:21 UTC 2023\n",
            "R35.3.1",
            False,
        ),
        (
            "# R35 (release), REVISION: 4.1, GCID: 33958178, BOARD: t186ref, EABI: aarch64\n",
            "R35.3.1",
            True,
        ),
        (
            "# R36 (release), REVISION: 3.0, GCID: 36191598, BOARD: generic, EABI: aarch64\n",
            "R35.3.1",
            True,
        ),
        (
            "# R35 (release), REVISION: 4.1, GCID: 33958178\n",
            "R35.4.1",
            False,
        ),
    ],
)
def test_pc2_l4t_preflight_check_matches_quietly_and_warns_on_mismatch(
    tmp_path: Path, tegra_text, expected_release, expect_warning
):
    """pc2_check_l4t_release is quiet on match and warns on mismatch."""
    release_file = tmp_path / "nv_tegra_release"
    release_file.write_text(tegra_text, encoding="utf-8")

    bin_dir = _prepare_stub_bin(tmp_path)
    env = _build_clean_env(
        bin_dir,
        {
            "NV_TEGRA_RELEASE_FILE": str(release_file),
            "EXPECTED_L4T_RELEASE": expected_release,
        },
    )
    res = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{PC2_COMMON_SH}" && pc2_check_l4t_release',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    if expect_warning:
        assert "warning" in res.stderr.lower()
        assert expected_release in res.stderr
    else:
        assert res.stderr == ""


def test_pc2_l4t_preflight_warns_when_release_file_missing(tmp_path: Path):
    """Missing /etc/nv_tegra_release emits a clear warning without failing."""
    missing = tmp_path / "no_such_tegra_release"
    bin_dir = _prepare_stub_bin(tmp_path)
    env = _build_clean_env(bin_dir, {"NV_TEGRA_RELEASE_FILE": str(missing)})
    res = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{PC2_COMMON_SH}" && pc2_check_l4t_release',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "warning" in res.stderr.lower()
    assert "R35.3.1" in res.stderr


def test_pc2_active_model_env_write_and_safe_load_ignores_arbitrary_lines(
    tmp_path: Path,
):
    """pc2_load_active_model_env reads whitelisted keys without executing shell commands."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    pwned_marker = tmp_path / "pwned"
    bin_dir = _prepare_stub_bin(tmp_path)
    env = _build_clean_env(bin_dir)

    write_res = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{PC2_COMMON_SH}" && '
            f'pc2_write_active_model_env "{models_dir}" "/models/custom.engine" "512"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert write_res.returncode == 0, write_res.stderr
    env_file = models_dir / "active_model.env"
    assert env_file.is_file()

    # Append a shell injection attempt and unknown key to verify non-sourcing parser.
    with env_file.open("a", encoding="utf-8") as fh:
        fh.write(f"OTHER_KEY=$(touch {pwned_marker})\n")
        fh.write(f"$(touch {pwned_marker})\n")

    load_res = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{PC2_COMMON_SH}" && '
            f'pc2_load_active_model_env "{models_dir}" && '
            'printf "%s|%s\\n" "${PC2_ACTIVE_MODEL_PATH}" "${PC2_ACTIVE_IMGSZ}"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert load_res.returncode == 0, load_res.stderr
    assert load_res.stdout.strip() == "/models/custom.engine|512"
    assert not pwned_marker.exists()


def test_yolo_config_shared_helpers(tmp_path: Path):
    """yolo_config.sh provides shared arg, path, float, device, and ROS env helpers."""
    bin_dir = _prepare_stub_bin(tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    setup_ok = tmp_path / "setup_ok.bash"
    setup_ok.write_text(
        'unset UNSET_VAR_TEST; export TEST_ROS_SOURCED="yes"\n', encoding="utf-8"
    )
    setup_missing = tmp_path / "missing_setup.bash"

    env = _build_clean_env(bin_dir)
    env.pop("HOME", None)
    env.pop("ROS_LOG_DIR", None)
    env.pop("YOLO_CONFIG_DIR", None)

    script = (
        f'source "{YOLO_CONFIG_SH}"\n'
        'yolo_require_arg "--tag" "mytag"\n'
        'abs1="$(yolo_resolve_abs_path "/abs/path")"\n'
        f'cd "{work_dir}"\n'
        'abs2="$(yolo_resolve_abs_path "rel/path")"\n'
        'abs3="$(yolo_resolve_abs_path "./dot/path")"\n'
        'f1="$(yolo_validate_pos_float "--workspace" "0.5")"\n'
        'f2="$(yolo_validate_pos_float "--workspace" "4.25")"\n'
        'd1="$(yolo_validate_device "--device" "0")"\n'
        'd2="$(yolo_validate_device "--device" "auto")"\n'
        f'yolo_source_ros_env "{setup_ok}" "{setup_missing}"\n'
        'printf "%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s\\n" '
        '"${abs1}" "${abs2}" "${abs3}" "${f1}" "${f2}" "${d1}" "${d2}" '
        '"${TEST_ROS_SOURCED:-no}" "${HOME}" "${ROS_LOG_DIR}" "${YOLO_CONFIG_DIR}"\n'
    )
    res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == (
        f"/abs/path|{work_dir}/rel/path|{work_dir}/dot/path|"
        "0.5|4.25|0|auto|yes|/tmp|/tmp|/tmp/Ultralytics"
    )

    for bad_call, expected_rc in (
        ('yolo_require_arg "--tag"', 2),
        ('yolo_require_arg "--tag" ""', 2),
        ('yolo_validate_pos_float "--workspace" "0"', 1),
        ('yolo_validate_pos_float "--workspace" "0.0"', 1),
        ('yolo_validate_pos_float "--workspace" "-1"', 1),
        ('yolo_validate_pos_float "--workspace" "abc"', 1),
        ('yolo_validate_device "--device" ""', 1),
    ):
        bad_res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f'source "{YOLO_CONFIG_SH}" && {bad_call}'],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_res.returncode == expected_rc, f"{bad_call}: {bad_res.stderr}"


def test_pc2_common_parse_mode_flag(tmp_path: Path):
    """pc2_parse_mode_flag parses --local, --remote, and --target/--host consistently."""
    bin_dir = _prepare_stub_bin(tmp_path)
    env = _build_clean_env(bin_dir)

    script = (
        f'source "{PC2_COMMON_SH}"\n'
        'run_case() {\n'
        '  MODE=""; TARGET="default@host"; PC2_PARSED_SHIFT=0\n'
        '  pc2_parse_mode_flag "$@"\n'
        '  printf "%s|%s|%s\\n" "${MODE}" "${TARGET}" "${PC2_PARSED_SHIFT}"\n'
        '}\n'
        'run_case --local\n'
        'run_case --remote\n'
        'run_case --remote --dry-run\n'
        'run_case --remote unitree@10.0.0.2\n'
        'run_case --target unitree@10.0.0.3\n'
        'run_case --host unitree@10.0.0.4\n'
        'rc=0; pc2_parse_mode_flag --unknown || rc=$?\n'
        'printf "unknown_rc=%s\\n" "${rc}"\n'
    )
    res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines() == [
        "local|default@host|1",
        "remote|default@host|1",
        "remote|default@host|1",
        "remote|unitree@10.0.0.2|2",
        "remote|unitree@10.0.0.3|2",
        "remote|unitree@10.0.0.4|2",
        "unknown_rc=1",
    ]

    for bad_args in ("--target", "--target --dry-run", "--host ''"):
        bad_res = subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'source "{PC2_COMMON_SH}" && pc2_parse_mode_flag {bad_args}',
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_res.returncode == 2, f"{bad_args}: {bad_res.stderr}"


def _install_stub_yolo(tmp_path: Path, create_engine: bool = True):
    """Install a stub yolo CLI that logs argv and creates a synthetic .engine file."""
    bin_dir = _prepare_stub_bin(tmp_path)
    yolo_log = tmp_path / "yolo_argv.log"
    yolo_bin = bin_dir / "yolo"
    engine_hook = ""
    if create_engine:
        engine_hook = (
            'for arg in "$@"; do\n'
            '    if [[ "$arg" == model=* ]]; then\n'
            '        model_val="${arg#model=}"\n'
            '        : > "${model_val%.*}.engine"\n'
            "    fi\n"
            "done\n"
        )
    yolo_bin.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f': > "{yolo_log}"\n'
        'for arg in "$@"; do\n'
        f'    printf "%s\\n" "$arg" >> "{yolo_log}"\n'
        "done\n"
        f"{engine_hook}"
        "exit 0\n",
        encoding="utf-8",
    )
    yolo_bin.chmod(0o755)
    return bin_dir, yolo_log


def test_yolo_export_engine_runs_fp16_export_and_custom_output_rename(tmp_path: Path):
    """yolo_export_engine.sh invokes yolo export with half=True and renames output."""
    res_syntax = subprocess.run(
        ["bash", "-n", str(YOLO_EXPORT_ENGINE_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_syntax.returncode == 0, res_syntax.stderr

    bin_dir, yolo_log = _install_stub_yolo(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    pt_path = models_dir / "g1_items.pt"
    pt_path.write_bytes(b"pt-weights")
    out_path = models_dir / "g1_items_fp16.engine"

    env = _build_clean_env(bin_dir)
    res = subprocess.run(
        [
            "bash",
            str(YOLO_EXPORT_ENGINE_SH),
            "--model",
            str(pt_path),
            "--output",
            str(out_path),
            "--imgsz",
            "512",
            "--device",
            "0",
            "--workspace",
            "4",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert out_path.is_file()
    assert not (models_dir / "g1_items.engine").exists()

    argv = yolo_log.read_text(encoding="utf-8").splitlines()
    assert argv == [
        "export",
        f"model={pt_path}",
        "format=engine",
        "half=True",
        "imgsz=512",
        "device=0",
        "workspace=4",
    ]


def test_yolo_export_engine_dry_run_and_validation_errors(tmp_path: Path):
    """yolo_export_engine.sh --dry-run skips yolo; invalid inputs fail before yolo."""
    bin_dir, yolo_log = _install_stub_yolo(tmp_path)
    env = _build_clean_env(bin_dir)

    dry_res = subprocess.run(
        [
            "bash",
            str(YOLO_EXPORT_ENGINE_SH),
            "--model",
            "/models/missing.pt",
            "--imgsz",
            "640",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_res.returncode == 0, dry_res.stderr
    assert not yolo_log.exists()
    assert "yolo export" in dry_res.stdout
    assert "half=True" in dry_res.stdout

    for bad_args in (
        ["--model", str(tmp_path / "missing.pt")],
        ["--imgsz", "0"],
        ["--output", "/models/bad.onnx"],
        ["--workspace", "-1"],
        ["--unknown"],
    ):
        bad_res = subprocess.run(
            ["bash", str(YOLO_EXPORT_ENGINE_SH)] + bad_args,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_res.returncode != 0
        assert not yolo_log.exists()


def _install_export_docker_bridge(tmp_path: Path, models_dir: Path):
    """Install a stub docker binary that executes yolo_export_engine.sh inside tmp_path."""
    bin_dir = _prepare_stub_bin(tmp_path)
    docker_log = tmp_path / "docker_calls.log"
    docker_bin = bin_dir / "docker"
    docker_bin.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'printf "%s\\n" "$*" >> "{docker_log}"\n'
        'subcommand="${1:-}"\n'
        'if [[ "${subcommand}" == "run" ]]; then\n'
        "    # Forward trailing script args after /usr/local/bin/yolo-export-engine.sh\n"
        '    args=("$@")\n'
        "    idx=0\n"
        '    while [[ $idx -lt ${#args[@]} ]]; do\n'
        '        if [[ "${args[$idx]}" == "/usr/local/bin/yolo-export-engine.sh" ]]; then\n'
        "            idx=$((idx + 1))\n"
        "            break\n"
        "        fi\n"
        "        idx=$((idx + 1))\n"
        "    done\n"
        '    translated=()\n'
        '    while [[ $idx -lt ${#args[@]} ]]; do\n'
        '        val="${args[$idx]}"\n'
        f'        val="${{val/\\/models\\//{models_dir}/}}"\n'
        '        translated+=("${val}")\n'
        "        idx=$((idx + 1))\n"
        "    done\n"
        f'    exec bash "{YOLO_EXPORT_ENGINE_SH}" "${{translated[@]}}"\n'
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    docker_bin.chmod(0o755)
    return bin_dir, docker_log


def test_export_engine_local_end_to_end_creates_engine_and_active_model_env(
    tmp_path: Path,
):
    """export_engine.sh --local checks L4T, invokes nvidia docker, and writes active_model.env."""
    res_syntax = subprocess.run(
        ["bash", "-n", str(EXPORT_ENGINE_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_syntax.returncode == 0, res_syntax.stderr

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "custom.pt").write_bytes(b"weights")
    tegra_file = tmp_path / "nv_tegra_release"
    tegra_file.write_text("# R35 (release), REVISION: 3.1, BOARD: t186ref\n", encoding="utf-8")

    yolo_bin_dir, yolo_log = _install_stub_yolo(tmp_path)
    bin_dir, docker_log = _install_export_docker_bridge(tmp_path, models_dir)
    # Keep stub yolo on PATH inside bridged container script.
    env = _build_clean_env(
        bin_dir,
        {
            "NV_TEGRA_RELEASE_FILE": str(tegra_file),
            "PATH": f"{bin_dir}:{yolo_bin_dir}:{os.environ.get('PATH', '')}",
        },
    )
    res = subprocess.run(
        [
            "bash",
            str(EXPORT_ENGINE_SH),
            "--local",
            "--models-dir",
            str(models_dir),
            "--model",
            "custom.pt",
            "--imgsz",
            "512",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert res.stderr == ""
    assert (models_dir / "custom.engine").is_file()
    active_env = (models_dir / "active_model.env").read_text(encoding="utf-8")
    assert "YOLO_MODEL_PATH=/models/custom.engine" in active_env
    assert "YOLO_IMGSZ=512" in active_env

    docker_cmd = docker_log.read_text(encoding="utf-8").splitlines()[0].split()
    assert "--runtime" in docker_cmd and docker_cmd[docker_cmd.index("--runtime") + 1] == "nvidia"
    assert "--ipc" in docker_cmd and docker_cmd[docker_cmd.index("--ipc") + 1] == "host"
    assert f"{models_dir}:/models" in docker_cmd
    assert "format=engine" in yolo_log.read_text(encoding="utf-8")


def test_export_engine_remote_bundles_and_cleans_up_tmpdir(tmp_path: Path):
    """export_engine.sh --remote runs over ssh -t and cleans up its remote tmpdir."""
    local_bin = _prepare_stub_bin(tmp_path)
    ssh_log = tmp_path / "ssh_argv.log"
    _write_argv_logger_stub(local_bin / "ssh", ssh_log)

    res = subprocess.run(
        [
            "bash",
            str(EXPORT_ENGINE_SH),
            "--remote",
            "unitree@192.168.123.164",
            "--model",
            "g1_items.pt",
            "--imgsz",
            "640",
        ],
        env=_build_clean_env(local_bin),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    ssh_argv = ssh_log.read_text(encoding="utf-8").splitlines()
    assert ssh_argv[:2] == ["-t", "unitree@192.168.123.164"]
    remote_cmd = ssh_argv[2]

    # Execute captured remote command in an isolated remote sandbox.
    remote_root = tmp_path / "remote"
    remote_home = remote_root / "home"
    remote_models = remote_home / "g1_pc2_yolo" / "models"
    remote_models.mkdir(parents=True)
    (remote_models / "g1_items.pt").write_bytes(b"pt")
    remote_tmp = remote_root / "tmp"
    remote_tmp.mkdir()
    remote_tegra = remote_root / "nv_tegra_release"
    remote_tegra.write_text("# R35 (release), REVISION: 3.1\n", encoding="utf-8")

    yolo_bin_dir, _ = _install_stub_yolo(remote_root)
    remote_bin, _ = _install_export_docker_bridge(remote_root, remote_models)
    remote_env = _build_clean_env(
        remote_bin,
        {
            "HOME": str(remote_home),
            "TMPDIR": str(remote_tmp),
            "NV_TEGRA_RELEASE_FILE": str(remote_tegra),
            "PATH": f"{remote_bin}:{yolo_bin_dir}:{os.environ.get('PATH', '')}",
        },
    )
    remote_res = subprocess.run(
        ["bash", "-c", remote_cmd],
        env=remote_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert remote_res.returncode == 0, remote_res.stderr
    assert list(remote_tmp.iterdir()) == []
    assert (remote_models / "g1_items.engine").is_file()
    assert "YOLO_MODEL_PATH=/models/g1_items.engine" in (
        remote_models / "active_model.env"
    ).read_text(encoding="utf-8")


def test_export_engine_remote_forwards_models_dir_and_expected_l4t_env(tmp_path: Path):
    """export_engine.sh --remote forwards YOLO_HOST_MODELS_DIR and EXPECTED_L4T_RELEASE."""
    remote_root = tmp_path / "remote"
    remote_custom_models = remote_root / "custom_models"
    remote_custom_models.mkdir(parents=True)
    (remote_custom_models / "custom.pt").write_bytes(b"pt")
    remote_tegra = remote_root / "nv_tegra_release"
    remote_tegra.write_text("# R35 (release), REVISION: 3.1\n", encoding="utf-8")

    local_bin = _prepare_stub_bin(tmp_path)
    ssh_log = tmp_path / "ssh_argv.log"
    _write_argv_logger_stub(local_bin / "ssh", ssh_log)

    forward_env = {
        "YOLO_HOST_MODELS_DIR": str(remote_custom_models),
        "EXPECTED_L4T_RELEASE": "R35.4.1",
    }
    dry_res = subprocess.run(
        [
            "bash",
            str(EXPORT_ENGINE_SH),
            "--remote",
            "unitree@192.168.123.164",
            "--model",
            "custom.pt",
            "--imgsz",
            "512",
            "--dry-run",
        ],
        env=_build_clean_env(local_bin, forward_env),
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_res.returncode == 0, dry_res.stderr
    assert not ssh_log.exists()
    assert "EXPECTED_L4T_RELEASE=R35.4.1" in dry_res.stdout
    assert f"--models-dir {remote_custom_models}" in dry_res.stdout
    assert "<bundled export_engine.sh" in dry_res.stdout

    res = subprocess.run(
        [
            "bash",
            str(EXPORT_ENGINE_SH),
            "--remote",
            "unitree@192.168.123.164",
            "--model",
            "custom.pt",
            "--imgsz",
            "512",
        ],
        env=_build_clean_env(local_bin, forward_env),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    remote_cmd = ssh_log.read_text(encoding="utf-8").splitlines()[2]

    remote_home = remote_root / "home"
    remote_home.mkdir()
    remote_tmp = remote_root / "tmp"
    remote_tmp.mkdir()
    yolo_bin_dir, _ = _install_stub_yolo(remote_root)
    remote_bin, _ = _install_export_docker_bridge(remote_root, remote_custom_models)
    remote_res = subprocess.run(
        ["bash", "-c", remote_cmd],
        env=_build_clean_env(
            remote_bin,
            {
                "HOME": str(remote_home),
                "TMPDIR": str(remote_tmp),
                "NV_TEGRA_RELEASE_FILE": str(remote_tegra),
                "PATH": f"{remote_bin}:{yolo_bin_dir}:{os.environ.get('PATH', '')}",
            },
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert remote_res.returncode == 0, remote_res.stderr
    assert (remote_custom_models / "custom.engine").is_file()
    assert "YOLO_MODEL_PATH=/models/custom.engine" in (
        remote_custom_models / "active_model.env"
    ).read_text(encoding="utf-8")
    assert "R35.3.1" in remote_res.stderr
    assert "R35.4.1" in remote_res.stderr


def test_export_engine_dry_run_and_invalid_paths_fail_fast(tmp_path: Path):
    """export_engine.sh --dry-run skips docker/ssh; bad paths or missing .pt fail fast."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    bin_dir = _prepare_stub_bin(tmp_path)
    docker_log = tmp_path / "docker.log"
    ssh_log = tmp_path / "ssh.log"
    _write_argv_logger_stub(bin_dir / "docker", docker_log)
    _write_argv_logger_stub(bin_dir / "ssh", ssh_log)
    env = _build_clean_env(bin_dir)

    dry_local = subprocess.run(
        [
            "bash",
            str(EXPORT_ENGINE_SH),
            "--local",
            "--models-dir",
            str(models_dir),
            "--model",
            "future.pt",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_local.returncode == 0, dry_local.stderr
    assert not docker_log.exists()
    assert "--runtime nvidia" in dry_local.stdout
    assert "yolo-export-engine.sh" in dry_local.stdout
    assert "YOLO_MODEL_PATH=/models/future.engine" in dry_local.stdout

    dry_remote = subprocess.run(
        [
            "bash",
            str(EXPORT_ENGINE_SH),
            "--remote",
            "unitree@192.168.123.164",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_remote.returncode == 0, dry_remote.stderr
    assert not ssh_log.exists()
    assert "ssh -t" in dry_remote.stdout

    for bad_args in (
        ["--local", "--models-dir", str(models_dir), "--model", "../escape.pt"],
        ["--local", "--models-dir", str(models_dir), "--model", "/etc/passwd"],
        ["--local", "--models-dir", str(models_dir), "--model", "missing.pt"],
        ["--local", "--models-dir", str(models_dir), "--imgsz", "0"],
    ):
        bad_res = subprocess.run(
            ["bash", str(EXPORT_ENGINE_SH)] + bad_args,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_res.returncode != 0
        assert not docker_log.exists()


def _extract_flag_values(argv, flag: str):
    """Return all values passed after a repeated CLI flag such as -e or -v."""
    values = []
    i = 0
    while i < len(argv):
        if argv[i] == flag and i + 1 < len(argv):
            values.append(argv[i + 1])
            i += 2
        else:
            i += 1
    return values


def _extract_env_map(tokens):
    """Extract KEY=VALUE pairs from -e arguments in a docker run token list."""
    env_map = {}
    for item in _extract_flag_values(tokens, "-e"):
        if "=" in item:
            k, v = item.split("=", 1)
            env_map[k] = v
    return env_map


def _install_multi_call_docker(tmp_path: Path, existing_containers: str = ""):
    """Install a stub docker binary supporting ps, save, run, and buildx."""
    bin_dir = _prepare_stub_bin(tmp_path)
    calls_log = tmp_path / "docker_calls.log"
    docker_bin = bin_dir / "docker"
    docker_bin.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'printf "%s\\n" "$*" >> "{calls_log}"\n'
        'if [[ "${1:-}" == "ps" ]]; then\n'
        f'    printf "%s" "{existing_containers}"\n'
        "    exit 0\n"
        "fi\n"
        'if [[ "${1:-}" == "save" ]]; then\n'
        '    printf "stub-image-tar-stream\\n"\n'
        "    exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    docker_bin.chmod(0o755)
    return bin_dir, calls_log


def _install_deploy_ssh_and_scp(tmp_path: Path, remote_tegra_text: str):
    """Install stub ssh (handling cat nv_tegra_release and gunzip|docker load) and scp."""
    bin_dir, docker_log = _install_multi_call_docker(tmp_path)
    ssh_log = tmp_path / "ssh_calls.log"
    scp_log = tmp_path / "scp_calls.log"

    ssh_bin = bin_dir / "ssh"
    ssh_bin.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'printf "%s\\n" "$*" >> "{ssh_log}"\n'
        'cmd="${2:-}"\n'
        'if [[ "${cmd}" == *"nv_tegra_release"* ]]; then\n'
        f'    printf "%s" "{remote_tegra_text}"\n'
        "    exit 0\n"
        "fi\n"
        'if [[ "${cmd}" == *"gunzip | docker load"* ]]; then\n'
        "    gunzip > /dev/null\n"
        "    exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    ssh_bin.chmod(0o755)
    _write_argv_logger_stub(bin_dir / "scp", scp_log)
    return bin_dir, docker_log, ssh_log, scp_log


def test_build_and_export_syntax_dry_run_and_tarball_export(tmp_path: Path):
    """build_and_export.sh builds linux/arm64, exports tarball, and supports --dry-run."""
    res_syntax = subprocess.run(
        ["bash", "-n", str(BUILD_AND_EXPORT_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_syntax.returncode == 0, res_syntax.stderr

    bin_dir, docker_log = _install_multi_call_docker(tmp_path)
    tar_path = tmp_path / "out" / "pc2-yolo.tar.gz"
    binfmt_present = tmp_path / "qemu-aarch64"
    binfmt_present.write_text("enabled\n", encoding="utf-8")

    dry_res = subprocess.run(
        [
            "bash",
            str(BUILD_AND_EXPORT_SH),
            "--base-image",
            "custom/l4t:r35.4.1",
            "--tag",
            "custom/pc2-yolo:test",
            "--no-cache",
            "--export-path",
            str(tar_path),
            "--dry-run",
        ],
        env=_build_clean_env(bin_dir, {"QEMU_BINFMT_PATH": str(binfmt_present)}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_res.returncode == 0, dry_res.stderr
    assert not docker_log.exists()
    assert "docker buildx build" in dry_res.stdout
    assert "BASE_IMAGE=custom/l4t:r35.4.1" in dry_res.stdout
    assert "--no-cache" in dry_res.stdout
    assert not tar_path.exists()

    # Non-dry-run with missing binfmt registers QEMU first, then builds and saves tarball.
    res = subprocess.run(
        [
            "bash",
            str(BUILD_AND_EXPORT_SH),
            "--base-image",
            "custom/l4t:r35.4.1",
            "--tag",
            "custom/pc2-yolo:test",
            "--export-path",
            str(tar_path),
        ],
        env=_build_clean_env(
            bin_dir, {"QEMU_BINFMT_PATH": str(tmp_path / "missing_binfmt")}
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert tar_path.is_file()
    calls = [
        line.split() for line in docker_log.read_text(encoding="utf-8").splitlines()
    ]
    assert any("tonistiigi/binfmt" in c for c in calls)
    build_call = next(c for c in calls if c[:2] == ["buildx", "build"])
    assert build_call[build_call.index("--platform") + 1] == "linux/arm64"
    assert build_call[build_call.index("-f") + 1] == str(DOCKERFILE_JETSON)
    assert build_call[build_call.index("-t") + 1] == "custom/pc2-yolo:test"
    assert "BASE_IMAGE=custom/l4t:r35.4.1" in _extract_flag_values(
        build_call, "--build-arg"
    )
    assert any(c[:2] == ["save", "custom/pc2-yolo:test"] for c in calls)


@pytest.mark.parametrize(
    "tegra_line,expect_warning",
    [
        ("# R35 (release), REVISION: 3.1, BOARD: t186ref\\n", False),
        ("# R35 (release), REVISION: 4.1, BOARD: t186ref\\n", True),
    ],
)
def test_build_and_export_deploy_runs_l4t_preflight_and_copies_pc2_bundle(
    tmp_path: Path, tegra_line, expect_warning
):
    """--deploy checks remote L4T, builds arm64, scps bundle files, and loads image."""
    bin_dir, docker_log, ssh_log, scp_log = _install_deploy_ssh_and_scp(
        tmp_path, tegra_line
    )
    binfmt_present = tmp_path / "qemu-aarch64"
    binfmt_present.write_text("enabled\n", encoding="utf-8")

    res = subprocess.run(
        ["bash", str(BUILD_AND_EXPORT_SH), "--deploy", "unitree@192.168.123.164"],
        env=_build_clean_env(bin_dir, {"QEMU_BINFMT_PATH": str(binfmt_present)}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    if expect_warning:
        assert "warning" in res.stderr.lower()
        assert "R35.4.1" in res.stderr
        assert "R35.3.1" in res.stderr
    else:
        assert res.stderr == ""

    scp_argv = scp_log.read_text(encoding="utf-8").splitlines()
    for expected_file in (
        "docker-compose.jetson.yml",
        "cyclonedds_pc2.xml",
        "yolo_config.sh",
        "pc2_common.sh",
        "start_yolo.sh",
        "export_engine.sh",
    ):
        assert any(arg.endswith(expected_file) for arg in scp_argv)
    assert scp_argv[-1] == "unitree@192.168.123.164:~/g1_pc2_yolo/"

    ssh_calls = ssh_log.read_text(encoding="utf-8")
    assert "mkdir -p ~/g1_pc2_yolo/models" in ssh_calls
    assert "gunzip | docker load" in ssh_calls
    assert "buildx build" in docker_log.read_text(encoding="utf-8")


def test_build_and_export_deploy_dry_run_matches_execution_order(tmp_path: Path):
    """build_and_export.sh --deploy --dry-run prints L4T preflight before buildx."""
    bin_dir, docker_log, ssh_log, scp_log = _install_deploy_ssh_and_scp(
        tmp_path, "# R35 (release), REVISION: 3.1, BOARD: t186ref\\n"
    )
    res = subprocess.run(
        [
            "bash",
            str(BUILD_AND_EXPORT_SH),
            "--deploy",
            "unitree@192.168.123.164",
            "--dry-run",
        ],
        env=_build_clean_env(bin_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert not docker_log.exists()
    assert not ssh_log.exists()
    assert not scp_log.exists()

    lines = res.stdout.splitlines()
    idx_l4t = next(i for i, line in enumerate(lines) if "nv_tegra_release" in line)
    idx_build = next(i for i, line in enumerate(lines) if "docker buildx build" in line)
    idx_mkdir = next(
        i
        for i, line in enumerate(lines)
        if "mkdir" in line and "g1_pc2_yolo/models" in line
    )
    idx_scp = next(i for i, line in enumerate(lines) if line.startswith("scp "))
    idx_load = next(
        i for i, line in enumerate(lines) if "gunzip" in line and "load" in line
    )
    assert idx_l4t < idx_build < idx_mkdir < idx_scp < idx_load


def _run_start_yolo(
    tmp_path: Path,
    cli_args,
    extra_env=None,
    existing_containers: str = "",
    tegra_text: str = "# R35 (release), REVISION: 3.1, BOARD: t186ref\n",
    create_models_dir: bool = True,
    create_dds_xml: bool = True,
):
    """Execute start_yolo.sh with stubbed docker, ssh, and L4T release fixture."""
    bin_dir, docker_log = _install_multi_call_docker(
        tmp_path, existing_containers=existing_containers
    )
    ssh_log = tmp_path / "ssh_calls.log"
    _write_argv_logger_stub(bin_dir / "ssh", ssh_log)

    home_dir = tmp_path / "home"
    pc2_dir = home_dir / "g1_pc2_yolo"
    models_dir = pc2_dir / "models"
    pc2_dir.mkdir(parents=True, exist_ok=True)
    if create_models_dir:
        models_dir.mkdir(parents=True, exist_ok=True)
    if create_dds_xml:
        (pc2_dir / "cyclonedds_pc2.xml").write_text("<CycloneDDS/>", encoding="utf-8")

    tegra_file = tmp_path / "nv_tegra_release"
    if tegra_text is not None:
        tegra_file.write_text(tegra_text, encoding="utf-8")

    merged_env = {
        "HOME": str(home_dir),
        "NV_TEGRA_RELEASE_FILE": str(tegra_file),
    }
    if extra_env:
        merged_env.update(extra_env)
    env = _build_clean_env(bin_dir, merged_env)

    res = subprocess.run(
        ["bash", str(START_YOLO_SH)] + list(cli_args),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    docker_calls = (
        [line.split() for line in docker_log.read_text(encoding="utf-8").splitlines()]
        if docker_log.exists()
        else []
    )
    ssh_argv = (
        ssh_log.read_text(encoding="utf-8").splitlines() if ssh_log.exists() else []
    )
    return res, docker_calls, ssh_argv, models_dir, pc2_dir


def test_start_yolo_local_defaults_l4t_check_and_container_removal(tmp_path: Path):
    """start_yolo.sh --local passes nvidia runtime, host IPC/net, DDS, and invariants."""
    res_syntax = subprocess.run(
        ["bash", "-n", str(START_YOLO_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_syntax.returncode == 0, res_syntax.stderr

    res, calls, _, models_dir, pc2_dir = _run_start_yolo(
        tmp_path,
        ["--local", "--no-logs"],
        existing_containers="g1_pc2_yolo\n",
    )
    assert res.returncode == 0, res.stderr
    assert res.stderr == ""
    assert calls[0][:2] == ["ps", "-a"]
    assert calls[1] == ["rm", "-f", "g1_pc2_yolo"]

    run_args = calls[2]
    assert run_args[:2] == ["run", "-d"]
    assert run_args[run_args.index("--name") + 1] == "g1_pc2_yolo"
    assert run_args[run_args.index("--runtime") + 1] == "nvidia"
    assert run_args[run_args.index("--network") + 1] == "host"
    assert run_args[run_args.index("--ipc") + 1] == "host"
    assert run_args[-1] == "g1-pc2-yolo:arm64"

    volumes = _extract_flag_values(run_args, "-v")
    assert f"{pc2_dir / 'cyclonedds_pc2.xml'}:/etc/cyclonedds/cyclonedds_pc2.xml:ro" in volumes
    assert f"{models_dir}:/models:ro" in volumes

    env_map = _extract_env_map(run_args)
    assert env_map["HOME"] == "/tmp"
    assert env_map["ROS_LOG_DIR"] == "/tmp"
    assert env_map["RMW_IMPLEMENTATION"] == "rmw_cyclonedds_cpp"
    assert env_map["CYCLONEDDS_URI"] == "file:///etc/cyclonedds/cyclonedds_pc2.xml"
    assert env_map["YOLO_CONFIG_DIR"] == "/tmp/Ultralytics"
    assert env_map["YOLO_MODELS_DIR"] == "/models"
    assert env_map["YOLO_MODEL_PATH"] == "/models/best.pt"


def test_start_yolo_local_warns_on_l4t_mismatch_and_resolves_model_precedence(
    tmp_path: Path,
):
    """Model resolution honors CLI > env > active_model.env > best.engine > best.pt."""
    # Case 1: best.engine fallback + L4T mismatch warning.
    case1_dir = tmp_path / "case1"
    case1_home = case1_dir / "home" / "g1_pc2_yolo" / "models"
    case1_home.mkdir(parents=True)
    (case1_home / "best.engine").write_bytes(b"trt")
    res1, calls1, _, _, _ = _run_start_yolo(
        case1_dir,
        ["--local", "--no-logs"],
        tegra_text="# R35 (release), REVISION: 4.1, BOARD: t186ref\n",
    )
    assert res1.returncode == 0, res1.stderr
    assert "warning" in res1.stderr.lower()
    assert "R35.4.1" in res1.stderr
    assert _extract_env_map(calls1[-1])["YOLO_MODEL_PATH"] == "/models/best.engine"

    # Case 2: active_model.env overrides best.engine fallback.
    case2_dir = tmp_path / "case2"
    case2_models = case2_dir / "home" / "g1_pc2_yolo" / "models"
    case2_models.mkdir(parents=True)
    (case2_models / "best.engine").write_bytes(b"trt")
    (case2_models / "active_model.env").write_text(
        "YOLO_MODEL_PATH=/models/exported_512.engine\nYOLO_IMGSZ=512\n",
        encoding="utf-8",
    )
    res2, calls2, _, _, _ = _run_start_yolo(case2_dir, ["--local", "--no-logs"])
    assert res2.returncode == 0, res2.stderr
    env2 = _extract_env_map(calls2[-1])
    assert env2["YOLO_MODEL_PATH"] == "/models/exported_512.engine"
    assert env2["YOLO_IMGSZ"] == "512"

    # Case 3: explicit env overrides active_model.env, and CLI overrides env.
    res3, calls3, _, _, _ = _run_start_yolo(
        case2_dir,
        ["--local", "--no-logs", "--model-path", "cli_override.engine"],
        extra_env={"YOLO_MODEL_PATH": "env_override.engine", "YOLO_IMGSZ": "768"},
    )
    assert res3.returncode == 0, res3.stderr
    env3 = _extract_env_map(calls3[-1])
    assert env3["YOLO_MODEL_PATH"] == "/models/cli_override.engine"
    assert env3["YOLO_IMGSZ"] == "768"


def test_start_yolo_remote_auto_detects_and_preserves_pc2_active_model_env(
    tmp_path: Path,
):
    """start_yolo.sh auto-detects remote mode and lets PC2 resolve active_model.env."""
    # Without NV_TEGRA_RELEASE_FILE existing, start_yolo.sh selects remote mode.
    missing_tegra = tmp_path / "no_tegra_release"
    res, docker_calls, ssh_argv, _, _ = _run_start_yolo(
        tmp_path,
        ["--no-logs", "--conf-threshold", "0.65"],
        extra_env={"NV_TEGRA_RELEASE_FILE": str(missing_tegra)},
        tegra_text=None,
    )
    assert res.returncode == 0, res.stderr
    assert docker_calls == []
    assert ssh_argv[:2] == ["-t", "unitree@192.168.123.164"]
    remote_cmd = ssh_argv[2]

    # Execute remote command in an isolated PC2 environment with active_model.env.
    remote_root = tmp_path / "pc2"
    remote_home = remote_root / "home"
    remote_pc2 = remote_home / "g1_pc2_yolo"
    remote_models = remote_pc2 / "models"
    remote_models.mkdir(parents=True)
    (remote_pc2 / "cyclonedds_pc2.xml").write_text("<CycloneDDS/>", encoding="utf-8")
    (remote_models / "active_model.env").write_text(
        "YOLO_MODEL_PATH=/models/g1_items.engine\nYOLO_IMGSZ=512\n",
        encoding="utf-8",
    )
    remote_tmp = remote_root / "tmp"
    remote_tmp.mkdir()
    remote_tegra = remote_root / "nv_tegra_release"
    remote_tegra.write_text("# R35 (release), REVISION: 3.1\n", encoding="utf-8")
    remote_bin, remote_docker_log = _install_multi_call_docker(remote_root)

    remote_res = subprocess.run(
        ["bash", "-c", remote_cmd],
        env=_build_clean_env(
            remote_bin,
            {
                "HOME": str(remote_home),
                "TMPDIR": str(remote_tmp),
                "NV_TEGRA_RELEASE_FILE": str(remote_tegra),
            },
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert remote_res.returncode == 0, remote_res.stderr
    assert list(remote_tmp.iterdir()) == []
    remote_docker_calls = [
        line.split()
        for line in remote_docker_log.read_text(encoding="utf-8").splitlines()
    ]
    remote_env = _extract_env_map(remote_docker_calls[-1])
    assert remote_env["YOLO_MODEL_PATH"] == "/models/g1_items.engine"
    assert remote_env["YOLO_IMGSZ"] == "512"
    assert remote_env["YOLO_CONF_THRESHOLD"] == "0.65"


def test_start_yolo_remote_forwards_cyclonedds_config_and_expected_l4t_env(
    tmp_path: Path,
):
    """CYCLONEDDS_CONFIG and EXPECTED_L4T_RELEASE env vars forward to remote PC2."""
    missing_tegra = tmp_path / "no_tegra_release"
    remote_root = tmp_path / "pc2"
    remote_home = remote_root / "home"
    remote_models = remote_home / "g1_pc2_yolo" / "models"
    remote_models.mkdir(parents=True)
    custom_dds = remote_root / "custom" / "cyclonedds_pc2.xml"
    custom_dds.parent.mkdir(parents=True)
    custom_dds.write_text("<CycloneDDS/>", encoding="utf-8")

    res, _, ssh_argv, _, _ = _run_start_yolo(
        tmp_path,
        ["--remote", "unitree@192.168.123.164", "--no-logs"],
        extra_env={
            "NV_TEGRA_RELEASE_FILE": str(missing_tegra),
            "CYCLONEDDS_CONFIG": str(custom_dds),
            "EXPECTED_L4T_RELEASE": "R35.4.1",
        },
        tegra_text=None,
    )
    assert res.returncode == 0, res.stderr
    remote_cmd = ssh_argv[2]
    assert "CYCLONEDDS_CONFIG_OVERRIDE" not in remote_cmd
    assert "CYCLONEDDS_CONFIG=" in remote_cmd
    assert "EXPECTED_L4T_RELEASE=R35.4.1" in remote_cmd

    remote_tmp = remote_root / "tmp"
    remote_tmp.mkdir()
    remote_tegra = remote_root / "nv_tegra_release"
    remote_tegra.write_text("# R35 (release), REVISION: 3.1\n", encoding="utf-8")
    remote_bin, remote_docker_log = _install_multi_call_docker(remote_root)

    remote_res = subprocess.run(
        ["bash", "-c", remote_cmd],
        env=_build_clean_env(
            remote_bin,
            {
                "HOME": str(remote_home),
                "TMPDIR": str(remote_tmp),
                "NV_TEGRA_RELEASE_FILE": str(remote_tegra),
            },
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert remote_res.returncode == 0, remote_res.stderr
    assert "R35.3.1" in remote_res.stderr
    assert "R35.4.1" in remote_res.stderr
    remote_docker_calls = [
        line.split()
        for line in remote_docker_log.read_text(encoding="utf-8").splitlines()
    ]
    volumes = _extract_flag_values(remote_docker_calls[-1], "-v")
    assert f"{custom_dds}:/etc/cyclonedds/cyclonedds_pc2.xml:ro" in volumes


def test_start_yolo_remote_dry_run_includes_forwarded_overrides(tmp_path: Path):
    """start_yolo.sh --remote --dry-run prints forwarded runtime overrides inline."""
    missing_tegra = tmp_path / "no_tegra_release"
    res, docker_calls, ssh_argv, _, _ = _run_start_yolo(
        tmp_path,
        [
            "--remote",
            "unitree@192.168.123.164",
            "--conf-threshold",
            "0.65",
            "--model-path",
            "custom.engine",
            "--imgsz",
            "512",
            "--models-dir",
            "/opt/models",
            "--cyclonedds-config",
            "/opt/dds.xml",
            "--image",
            "custom:tag",
            "--name",
            "custom_yolo",
            "--no-logs",
            "--dry-run",
        ],
        extra_env={
            "NV_TEGRA_RELEASE_FILE": str(missing_tegra),
            "EXPECTED_L4T_RELEASE": "R35.4.1",
        },
        tegra_text=None,
    )
    assert res.returncode == 0, res.stderr
    assert docker_calls == []
    assert ssh_argv == []
    assert "base64" not in res.stdout
    assert "ssh -t unitree@192.168.123.164" in res.stdout
    assert "<bundled start_yolo.sh --local --no-logs --dry-run>" in res.stdout
    for expected_env in (
        "CONTAINER_NAME=custom_yolo",
        "IMAGE_TAG=custom:tag",
        "YOLO_CONF_THRESHOLD=0.65",
        "YOLO_MODEL_PATH=/models/custom.engine",
        "YOLO_IMGSZ=512",
        "YOLO_HOST_MODELS_DIR=/opt/models",
        "CYCLONEDDS_CONFIG=/opt/dds.xml",
        "EXPECTED_L4T_RELEASE=R35.4.1",
    ):
        assert expected_env in res.stdout


def test_start_yolo_dry_run_and_validation_failures_have_no_side_effects(
    tmp_path: Path,
):
    """--dry-run skips file checks/docker; missing configs or invalid flags fail fast."""
    dry_local, calls_local, _, _, _ = _run_start_yolo(
        tmp_path,
        ["--local", "--dry-run"],
        create_models_dir=False,
        create_dds_xml=False,
    )
    assert dry_local.returncode == 0, dry_local.stderr
    assert calls_local == []
    assert "--runtime nvidia" in dry_local.stdout

    dry_remote, calls_remote, ssh_remote, _, _ = _run_start_yolo(
        tmp_path,
        ["--remote", "unitree@192.168.123.164", "--dry-run"],
    )
    assert dry_remote.returncode == 0, dry_remote.stderr
    assert calls_remote == []
    assert ssh_remote == []
    assert "ssh -t" in dry_remote.stdout

    bad_dds_dir = tmp_path / "bad_dds"
    bad_dds_dir.mkdir()
    bad_dds, calls_bad_dds, _, _, _ = _run_start_yolo(
        bad_dds_dir, ["--local", "--no-logs"], create_dds_xml=False
    )
    assert bad_dds.returncode != 0
    assert calls_bad_dds == []

    bad_models_dir = tmp_path / "bad_models"
    bad_models_dir.mkdir()
    bad_models, calls_bad_models, _, _, _ = _run_start_yolo(
        bad_models_dir, ["--local", "--no-logs"], create_models_dir=False
    )
    assert bad_models.returncode != 0
    assert calls_bad_models == []

    bad_flag_dir = tmp_path / "bad_flag"
    bad_flag_dir.mkdir()
    bad_flag, calls_bad_flag, _, _, _ = _run_start_yolo(
        bad_flag_dir, ["--local", "--conf-threshold", "2.0"]
    )
    assert bad_flag.returncode != 0
    assert calls_bad_flag == []
