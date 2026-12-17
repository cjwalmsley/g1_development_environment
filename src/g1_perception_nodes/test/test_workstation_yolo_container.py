"""Automated subprocess validation for the portable workstation YOLO26 container."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
YOLO_DIR = REPO_ROOT / "docker" / "pc2-yolo"
YOLO_CONFIG_SH = YOLO_DIR / "yolo_config.sh"
WORKSTATION_COMMON_SH = YOLO_DIR / "workstation_common.sh"
ENTRYPOINT_SH = YOLO_DIR / "entrypoint.sh"
BUILD_WORKSTATION_SH = YOLO_DIR / "build_workstation.sh"
START_WORKSTATION_SH = YOLO_DIR / "start_workstation.sh"
REPLAY_ROSBAG_SH = YOLO_DIR / "replay_rosbag.sh"
DOCKERFILE_WORKSTATION = YOLO_DIR / "Dockerfile.workstation"
DOCKERIGNORE_WORKSTATION = YOLO_DIR / "Dockerfile.workstation.dockerignore"
COMPOSE_WORKSTATION_YML = YOLO_DIR / "docker-compose.workstation.yml"


def _write_argv_logger_stub(bin_path: Path, log_path: Path, pre_hook: str = "") -> None:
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
    base_tools = ("bash", "dirname", "basename", "mkdir", "cat", "tr", "printf")
    for tool in (*base_tools, *extra_tools):
        resolved = shutil.which(tool)
        if resolved is not None and not (bin_dir / tool).exists():
            (bin_dir / tool).symlink_to(resolved)
    return bin_dir


def _install_stub_ros2(tmp_path: Path):
    """Install a stub ros2 binary plus minimal POSIX helpers on a hermetic PATH."""
    bin_dir = _prepare_stub_bin(tmp_path)

    args_log = tmp_path / "ros2_argv.log"
    env_log = tmp_path / "ros2_env.log"
    _write_argv_logger_stub(
        bin_dir / "ros2",
        args_log,
        pre_hook=(
            f'printf "HOME=%s\\nROS_LOG_DIR=%s\\nRMW_IMPLEMENTATION=%s\\n'
            f'YOLO_CONFIG_DIR=%s\\nCYCLONEDDS_URI=%s\\n" '
            f'"${{HOME:-}}" "${{ROS_LOG_DIR:-}}" "${{RMW_IMPLEMENTATION:-}}" '
            f'"${{YOLO_CONFIG_DIR:-}}" "${{CYCLONEDDS_URI:-}}" > "{env_log}"\n'
        ),
    )
    return bin_dir, args_log, env_log


def _build_clean_env(bin_dir: Path, extra_env=None) -> dict:
    """Build a clean environment without YOLO_*, CYCLONEDDS_*, or TORCH_VARIANT leaks."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "YOLO_",
                "CYCLONEDDS_",
                "TORCH_VARIANT",
                "ROS_LOCALHOST_ONLY",
                "ROCM_RENDER_GID",
            )
        )
        and k not in ("HOME", "ROS_LOG_DIR", "RMW_IMPLEMENTATION")
    }
    env["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
    if extra_env:
        env.update(extra_env)
    return env


def _run_entrypoint(tmp_path: Path, extra_env=None, cli_args=None, create_model=True):
    """Execute entrypoint.sh with a stubbed ros2 binary and clean environment."""
    bin_dir, args_log, env_log = _install_stub_ros2(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    if create_model:
        (models_dir / "best.pt").write_bytes(b"stub-weights")

    merged_env = {"YOLO_MODELS_DIR": str(models_dir)}
    if extra_env:
        merged_env.update(extra_env)
    env = _build_clean_env(bin_dir, merged_env)

    res = subprocess.run(
        ["bash", str(ENTRYPOINT_SH)] + (cli_args or []),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    argv = (
        args_log.read_text(encoding="utf-8").splitlines() if args_log.exists() else []
    )
    captured_env = {}
    if env_log.exists():
        for line in env_log.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                captured_env[k] = v
    return res, argv, captured_env, models_dir


def _parse_launch_kv(argv):
    """Parse key:=value pairs from ros2 launch g1_perception_nodes yolo_detector.launch.py."""
    assert argv[:3] == [
        "launch",
        "g1_perception_nodes",
        "yolo_detector.launch.py",
    ], argv
    parsed = {}
    for item in argv[3:]:
        assert ":=" in item, f"Expected key:=value launch arg, got {item!r}"
        key, val = item.split(":=", 1)
        parsed[key] = val
    return parsed


@pytest.mark.parametrize(
    "script_path",
    [
        YOLO_CONFIG_SH,
        WORKSTATION_COMMON_SH,
        ENTRYPOINT_SH,
        BUILD_WORKSTATION_SH,
        START_WORKSTATION_SH,
        REPLAY_ROSBAG_SH,
    ],
)
def test_shell_scripts_pass_bash_syntax_check(script_path: Path):
    """All shell scripts in docker/pc2-yolo/ exist and pass bash -n."""
    assert script_path.is_file()
    res = subprocess.run(
        ["bash", "-n", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_entrypoint_defaults_launch_args_and_runtime_invariants(tmp_path: Path):
    """Default entrypoint launches yolo_detector.launch.py with expected params and invariants."""
    res, argv, captured_env, models_dir = _run_entrypoint(tmp_path)
    assert res.returncode == 0, res.stderr

    launch_kv = _parse_launch_kv(argv)
    assert launch_kv == {
        "model_path": str(models_dir / "best.pt"),
        "device": "auto",
        "conf_threshold": "0.50",
        "iou_threshold": "0.45",
        "imgsz": "640",
        "max_fps": "0.0",
        "publish_annotated_image": "true",
    }
    assert captured_env["RMW_IMPLEMENTATION"] == "rmw_cyclonedds_cpp"
    assert captured_env["HOME"] == "/tmp"
    assert captured_env["ROS_LOG_DIR"] == "/tmp"
    assert captured_env["YOLO_CONFIG_DIR"] == "/tmp/Ultralytics"
    assert captured_env["CYCLONEDDS_URI"] == ""


def test_entrypoint_preserves_explicit_runtime_env_invariants(tmp_path: Path):
    """Explicit HOME/ROS_LOG_DIR/YOLO_CONFIG_DIR overrides are respected."""
    custom_home = tmp_path / "custom_home"
    custom_log = tmp_path / "custom_log"
    custom_cfg = tmp_path / "custom_ultra"
    res, _, captured_env, _ = _run_entrypoint(
        tmp_path,
        extra_env={
            "HOME": str(custom_home),
            "ROS_LOG_DIR": str(custom_log),
            "YOLO_CONFIG_DIR": str(custom_cfg),
        },
    )
    assert res.returncode == 0, res.stderr
    assert captured_env["HOME"] == str(custom_home)
    assert captured_env["ROS_LOG_DIR"] == str(custom_log)
    assert captured_env["YOLO_CONFIG_DIR"] == str(custom_cfg)


def test_entrypoint_resolves_relative_and_absolute_model_paths(tmp_path: Path):
    """Relative model_path resolves under YOLO_MODELS_DIR; absolute path is kept."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    onnx_file = models_dir / "g1_items.onnx"
    onnx_file.write_bytes(b"onnx")

    res_rel, argv_rel, _, _ = _run_entrypoint(
        tmp_path,
        extra_env={"YOLO_MODEL_PATH": "g1_items.onnx"},
        create_model=False,
    )
    assert res_rel.returncode == 0, res_rel.stderr
    assert _parse_launch_kv(argv_rel)["model_path"] == str(onnx_file)

    alt_pt = tmp_path / "external.pt"
    alt_pt.write_bytes(b"pt")
    res_abs, argv_abs, _, _ = _run_entrypoint(
        tmp_path,
        cli_args=["--model-path", str(alt_pt)],
        create_model=False,
    )
    assert res_abs.returncode == 0, res_abs.stderr
    assert _parse_launch_kv(argv_abs)["model_path"] == str(alt_pt)


def test_entrypoint_env_and_cli_overrides_with_cli_precedence(tmp_path: Path):
    """CLI flags override YOLO_* env vars and support both --flag val and --flag=val."""
    custom_pt = tmp_path / "override.pt"
    custom_pt.write_bytes(b"weights")
    res, argv, _, _ = _run_entrypoint(
        tmp_path,
        extra_env={
            "YOLO_DEVICE": "cpu",
            "YOLO_CONF_THRESHOLD": "0.30",
            "YOLO_IOU_THRESHOLD": "0.60",
            "YOLO_IMGSZ": "416",
            "YOLO_MAX_FPS": "5.0",
            "YOLO_PUBLISH_ANNOTATED_IMAGE": "true",
            "YOLO_ITEM_CLASS_NAMES": "a,b,c,d",
        },
        cli_args=[
            "--model",
            str(custom_pt),
            "--device=0",
            "--conf",
            "0.65",
            "--iou-threshold=0.50",
            "--imgsz",
            "768",
            "--max-fps=12.5",
            "--no-annotated-image",
            "--item-class-names",
            '{"0": "yellow_sponge"}',
        ],
    )
    assert res.returncode == 0, res.stderr
    kv = _parse_launch_kv(argv)
    assert kv == {
        "model_path": str(custom_pt),
        "device": "0",
        "conf_threshold": "0.65",
        "iou_threshold": "0.50",
        "imgsz": "768",
        "max_fps": "12.5",
        "publish_annotated_image": "false",
        "item_class_names": '{"0": "yellow_sponge"}',
    }


def test_entrypoint_dry_run_and_env_dry_run_skip_ros2_and_model_check(tmp_path: Path):
    """--dry-run and YOLO_DRY_RUN=true print ros2 launch command without requiring weights."""
    for extra_env, cli_args in [
        ({}, ["--dry-run", "--model-path", "/models/nonexistent.pt"]),
        ({"YOLO_DRY_RUN": "true", "YOLO_MODEL_PATH": "/models/missing.onnx"}, []),
    ]:
        res, argv, _, _ = _run_entrypoint(
            tmp_path, extra_env=extra_env, cli_args=cli_args, create_model=False
        )
        assert res.returncode == 0, res.stderr
        assert argv == []
        assert "ros2 launch g1_perception_nodes yolo_detector.launch.py" in res.stdout
        assert "model_path:=" in res.stdout


def test_entrypoint_fails_fast_when_model_file_missing(tmp_path: Path):
    """Non-dry-run fails before calling ros2 if resolved model_path does not exist."""
    res, argv, _, _ = _run_entrypoint(tmp_path, create_model=False)
    assert res.returncode != 0
    assert argv == []
    assert "not found" in res.stderr.lower()


@pytest.mark.parametrize(
    "extra_env,cli_args",
    [
        ({"YOLO_MODEL_PATH": ""}, []),
        ({"YOLO_CONF_THRESHOLD": "-0.1"}, []),
        ({"YOLO_CONF_THRESHOLD": "1.2"}, []),
        ({"YOLO_CONF_THRESHOLD": "abc"}, []),
        ({"YOLO_IOU_THRESHOLD": "1.01"}, []),
        ({"YOLO_IOU_THRESHOLD": "-0.5"}, []),
        ({"YOLO_IMGSZ": "0"}, []),
        ({"YOLO_IMGSZ": "-640"}, []),
        ({"YOLO_MAX_FPS": "-1.0"}, []),
        ({"YOLO_PUBLISH_ANNOTATED_IMAGE": "maybe"}, []),
        ({}, ["--unknown-flag"]),
        ({}, ["--conf-threshold"]),
    ],
)
def test_entrypoint_validation_failures_exit_nonzero_without_ros2(
    tmp_path: Path, extra_env, cli_args
):
    """Invalid parameters or unknown CLI flags exit non-zero without invoking ros2."""
    res, argv, _, _ = _run_entrypoint(
        tmp_path, extra_env=extra_env, cli_args=cli_args
    )
    assert res.returncode != 0
    assert argv == []


def test_entrypoint_command_passthrough_runs_directly(tmp_path: Path):
    """Non-option command arguments bypass ros2 launch and exec directly."""
    res, argv, _, _ = _run_entrypoint(
        tmp_path, cli_args=["echo", "hello", "world"], create_model=False
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "hello world"
    assert argv == []


def test_entrypoint_is_self_contained_without_host_workstation_helpers(
    tmp_path: Path,
):
    """entrypoint.sh runs cleanly with only yolo_config.sh (no workstation_common.sh)."""
    isolated_dir = tmp_path / "isolated"
    isolated_dir.mkdir()
    shutil.copy2(ENTRYPOINT_SH, isolated_dir / "entrypoint.sh")
    shutil.copy2(YOLO_CONFIG_SH, isolated_dir / "yolo_config.sh")

    bin_dir, args_log, _ = _install_stub_ros2(tmp_path)
    env = _build_clean_env(bin_dir)
    res = subprocess.run(
        ["bash", str(isolated_dir / "entrypoint.sh"), "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "ros2 launch g1_perception_nodes yolo_detector.launch.py" in res.stdout
    assert not args_log.exists()


def _install_stub_docker(tmp_path: Path):
    """Install a stub docker CLI plus POSIX tools on a clean PATH."""
    bin_dir = _prepare_stub_bin(tmp_path, extra_tools=("grep",))

    log_path = tmp_path / "docker_argv.log"
    _write_argv_logger_stub(bin_dir / "docker", log_path)
    return bin_dir, log_path


def _run_build_workstation(tmp_path: Path, cli_args=None, extra_env=None):
    """Execute build_workstation.sh with a stubbed docker binary."""
    bin_dir, log_path = _install_stub_docker(tmp_path)
    env = _build_clean_env(bin_dir, extra_env)
    res = subprocess.run(
        ["bash", str(BUILD_WORKSTATION_SH)] + (cli_args or []),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    argv = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
    return res, argv


def _extract_flag_values(argv, flag: str):
    """Return all values passed after a repeated CLI flag such as --build-arg or -e."""
    values = []
    i = 0
    while i < len(argv):
        if argv[i] == flag and i + 1 < len(argv):
            values.append(argv[i + 1])
            i += 2
        else:
            i += 1
    return values


@pytest.mark.parametrize(
    "cli_args,expected_variant,expected_tag",
    [
        ([], "cpu", "g1-yolo-workstation:cpu"),
        (["--variant", "cuda"], "cuda", "g1-yolo-workstation:cuda"),
        (["--variant", "rocm"], "rocm", "g1-yolo-workstation:rocm"),
    ],
)
def test_build_workstation_variants_and_default_tags(
    tmp_path: Path, cli_args, expected_variant, expected_tag
):
    """build_workstation.sh builds linux/amd64 with matching TORCH_VARIANT and tag."""
    res, argv = _run_build_workstation(tmp_path, cli_args=cli_args)
    assert res.returncode == 0, res.stderr
    assert argv[0] == "build"
    assert "--platform" in argv and argv[argv.index("--platform") + 1] == "linux/amd64"
    assert "-f" in argv and argv[argv.index("-f") + 1] == str(DOCKERFILE_WORKSTATION)
    assert "-t" in argv and argv[argv.index("-t") + 1] == expected_tag
    assert f"TORCH_VARIANT={expected_variant}" in _extract_flag_values(
        argv, "--build-arg"
    )
    assert argv[-1] == str(REPO_ROOT)


def test_build_workstation_forwards_custom_build_args_and_no_cache(tmp_path: Path):
    """build_workstation.sh forwards custom tag, base image, index URLs, and --no-cache."""
    res, argv = _run_build_workstation(
        tmp_path,
        cli_args=[
            "--variant",
            "cuda",
            "--tag",
            "custom/yolo:dev",
            "--base-image",
            "ros:humble-ros-core",
            "--cpu-index-url",
            "https://example.test/cpu",
            "--cuda-index-url",
            "https://example.test/cu126",
            "--rocm-index-url",
            "https://example.test/rocm63",
            "--no-cache",
        ],
    )
    assert res.returncode == 0, res.stderr
    assert argv[argv.index("-t") + 1] == "custom/yolo:dev"
    assert "--no-cache" in argv
    build_args = _extract_flag_values(argv, "--build-arg")
    assert "TORCH_VARIANT=cuda" in build_args
    assert "BASE_IMAGE=ros:humble-ros-core" in build_args
    assert "CPU_INDEX_URL=https://example.test/cpu" in build_args
    assert "CUDA_INDEX_URL=https://example.test/cu126" in build_args
    assert "ROCM_INDEX_URL=https://example.test/rocm63" in build_args


def test_build_workstation_dry_run_and_invalid_variant(tmp_path: Path):
    """--dry-run prints the docker build command; invalid --variant fails before docker."""
    dry_res, dry_argv = _run_build_workstation(
        tmp_path, cli_args=["--variant", "rocm", "--dry-run"]
    )
    assert dry_res.returncode == 0, dry_res.stderr
    assert dry_argv == []
    assert "docker build" in dry_res.stdout
    assert "TORCH_VARIANT=rocm" in dry_res.stdout

    bad_res, bad_argv = _run_build_workstation(tmp_path, cli_args=["--variant", "tpu"])
    assert bad_res.returncode != 0
    assert bad_argv == []
    assert "TORCH_VARIANT" in bad_res.stderr


def test_workstation_dockerfile_and_dockerignore_contract():
    """Dockerfile.workstation and .dockerignore satisfy ADR-0001/ADR-0002 and #26 invariants."""
    assert DOCKERIGNORE_WORKSTATION.is_file()
    dockerignore_text = DOCKERIGNORE_WORKSTATION.read_text(encoding="utf-8")
    assert "!src/g1_perception_nodes" in dockerignore_text
    assert "!docker/pc2-yolo/entrypoint.sh" in dockerignore_text
    assert "!docker/pc2-yolo/yolo_config.sh" in dockerignore_text
    assert "!config/cyclonedds_linux.xml" in dockerignore_text
    assert "workstation_common.sh" not in dockerignore_text

    dockerfile_text = DOCKERFILE_WORKSTATION.read_text(encoding="utf-8")
    assert "workstation_common.sh" not in dockerfile_text
    yolo_config_text = YOLO_CONFIG_SH.read_text(encoding="utf-8")
    for host_helper in (
        "yolo_append_docker_dds_args",
        "yolo_append_docker_env_args",
        "yolo_validate_torch_variant",
        "yolo_validate_dds_config",
        "yolo_require_arg",
        "yolo_resolve_abs_path",
    ):
        assert host_helper not in yolo_config_text
    assert "FROM ${BASE_IMAGE} AS ros-base" in dockerfile_text
    assert "FROM ros-base AS workstation" in dockerfile_text
    ros_base_section, workstation_section = dockerfile_text.split(
        "FROM ros-base AS workstation", 1
    )
    assert "ros-humble-rmw-cyclonedds-cpp" in ros_base_section
    assert "ros-humble-rosbag2" in ros_base_section
    assert "ros-humble-rosbag2-storage-default-plugins" in ros_base_section
    assert "ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp" in ros_base_section
    assert "ENV HOME=/tmp" in ros_base_section
    assert "ENV ROS_LOG_DIR=/tmp" in ros_base_section
    assert "torch" not in ros_base_section
    assert "ultralytics" not in ros_base_section

    assert "ARG TORCH_VARIANT=cpu" in workstation_section
    assert (
        "ARG ROCM_INDEX_URL=https://download.pytorch.org/whl/rocm6.4"
        in workstation_section
    )
    for variant in ("cpu", "cuda", "rocm"):
        assert variant in workstation_section
    assert "ultralytics>=8.4.0,<8.5.0" in workstation_section
    assert (
        "numpy>=1.23.0,<2" in workstation_section or "numpy<2" in workstation_section
    )
    assert "ros-humble-vision-msgs" in workstation_section
    assert "g1_perception_nodes" in workstation_section
    assert "ENV YOLO_CONFIG_DIR=/tmp/Ultralytics" in workstation_section
    assert "/models" in workstation_section
    assert (
        "COPY docker/pc2-yolo/yolo_config.sh /usr/local/lib/yolo_config.sh"
        in workstation_section
    )
    assert (
        "COPY docker/pc2-yolo/entrypoint.sh /usr/local/bin/yolo-entrypoint.sh"
        in workstation_section
    )
    assert 'ENTRYPOINT ["/usr/local/bin/yolo-entrypoint.sh"]' in workstation_section


def _install_multi_call_stub_docker(tmp_path: Path, existing_containers: str = ""):
    """Install a stub docker binary that records every invocation and supports ps."""
    bin_dir = _prepare_stub_bin(tmp_path, extra_tools=("grep",))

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
        "exit 0\n",
        encoding="utf-8",
    )
    docker_bin.chmod(0o755)
    return bin_dir, calls_log


def _parse_docker_calls(calls_log: Path):
    """Return recorded docker invocations as a list of token lists."""
    if not calls_log.exists():
        return []
    return [line.split() for line in calls_log.read_text(encoding="utf-8").splitlines()]


def _extract_env_map(tokens):
    """Extract KEY=VALUE pairs from -e arguments in a docker run token list."""
    env_map = {}
    for item in _extract_flag_values(tokens, "-e"):
        if "=" in item:
            k, v = item.split("=", 1)
            env_map[k] = v
    return env_map


def _install_stub_getent(
    bin_dir: Path, group_line: str = "", exit_code: int = 0
) -> None:
    """Install a stub getent binary returning a synthetic group database line."""
    getent_bin = bin_dir / "getent"
    output_stmt = f'printf "%s\\n" "{group_line}"\n' if group_line else ""
    getent_bin.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"{output_stmt}"
        f"exit {exit_code}\n",
        encoding="utf-8",
    )
    getent_bin.chmod(0o755)


def _run_start_workstation(
    tmp_path: Path,
    cli_args,
    extra_env=None,
    create_models_dir=True,
    existing_containers="",
    render_group_entry=None,
):
    """Execute start_workstation.sh with stubbed docker."""
    bin_dir, calls_log = _install_multi_call_stub_docker(
        tmp_path, existing_containers=existing_containers
    )
    if render_group_entry is not None:
        if render_group_entry:
            _install_stub_getent(bin_dir, group_line=render_group_entry, exit_code=0)
        else:
            _install_stub_getent(bin_dir, group_line="", exit_code=2)
    models_dir = tmp_path / "models"
    if create_models_dir:
        models_dir.mkdir(exist_ok=True)
    args = list(cli_args)
    if "--models-dir" not in args:
        args = ["--models-dir", str(models_dir)] + args
    env = _build_clean_env(bin_dir, extra_env)
    res = subprocess.run(
        ["bash", str(START_WORKSTATION_SH)] + args,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return res, _parse_docker_calls(calls_log), models_dir


def test_start_workstation_cpu_offline_defaults(tmp_path: Path):
    """Default cpu + offline mode launches cleanly with runtime invariants and no GPU flags."""
    res, calls, models_dir = _run_start_workstation(tmp_path, ["--no-logs"])
    assert res.returncode == 0, res.stderr
    assert len(calls) == 2
    assert calls[0][:2] == ["ps", "-a"]

    run_args = calls[1]
    assert run_args[:2] == ["run", "-d"]
    assert run_args[run_args.index("--name") + 1] == "g1_yolo_workstation"
    assert run_args[run_args.index("--network") + 1] == "host"
    assert run_args[run_args.index("--ipc") + 1] == "host"
    assert "--gpus" not in run_args
    assert "/dev/kfd" not in run_args
    assert "/dev/dri" not in run_args
    assert f"{models_dir}:/models:ro" in _extract_flag_values(run_args, "-v")
    assert run_args[-1] == "g1-yolo-workstation:cpu"

    env_map = _extract_env_map(run_args)
    assert env_map["HOME"] == "/tmp"
    assert env_map["ROS_LOG_DIR"] == "/tmp"
    assert env_map["RMW_IMPLEMENTATION"] == "rmw_cyclonedds_cpp"
    assert env_map["YOLO_CONFIG_DIR"] == "/tmp/Ultralytics"
    assert env_map["ROS_LOCALHOST_ONLY"] == "1"
    assert "CYCLONEDDS_URI" not in env_map
    assert env_map["YOLO_MODEL_PATH"] == "/models/best.pt"
    assert env_map["YOLO_DEVICE"] == "auto"


def test_start_workstation_cuda_passes_gpus_all(tmp_path: Path):
    """--variant cuda passes --gpus all and selects g1-yolo-workstation:cuda."""
    res, calls, _ = _run_start_workstation(
        tmp_path, ["--variant", "cuda", "--no-logs"]
    )
    assert res.returncode == 0, res.stderr
    run_args = calls[-1]
    assert run_args[run_args.index("--gpus") + 1] == "all"
    assert run_args[-1] == "g1-yolo-workstation:cuda"


def test_start_workstation_rocm_passes_kfd_dri_and_hsa_override(tmp_path: Path):
    """--variant rocm passes /dev/kfd, /dev/dri, video + numeric render GID, seccomp, and HSA."""
    res, calls, _ = _run_start_workstation(
        tmp_path,
        ["--variant", "rocm", "--no-logs"],
        extra_env={"HSA_OVERRIDE_GFX_VERSION": "11.0.0"},
        render_group_entry="render:x:992:ronin,ollama",
    )
    assert res.returncode == 0, res.stderr
    run_args = calls[-1]
    devices = _extract_flag_values(run_args, "--device")
    assert "/dev/kfd" in devices
    assert "/dev/dri" in devices
    group_adds = _extract_flag_values(run_args, "--group-add")
    assert "video" in group_adds
    assert "992" in group_adds
    assert "render" not in group_adds
    assert "seccomp=unconfined" in _extract_flag_values(run_args, "--security-opt")
    assert run_args[-1] == "g1-yolo-workstation:rocm"
    assert _extract_env_map(run_args)["HSA_OVERRIDE_GFX_VERSION"] == "11.0.0"


def test_start_workstation_rocm_omits_render_group_when_host_has_none(tmp_path: Path):
    """--variant rocm passes only video when host has no render group."""
    res, calls, _ = _run_start_workstation(
        tmp_path,
        ["--variant", "rocm", "--no-logs"],
        render_group_entry="",
    )
    assert res.returncode == 0, res.stderr
    run_args = calls[-1]
    group_adds = _extract_flag_values(run_args, "--group-add")
    assert group_adds == ["video"]


def test_start_workstation_rocm_honors_rocm_render_gid_override_and_validates(
    tmp_path: Path,
):
    """ROCM_RENDER_GID overrides host lookup and rejects non-numeric values before docker."""
    res, calls, _ = _run_start_workstation(
        tmp_path,
        ["--variant", "rocm", "--no-logs"],
        extra_env={"ROCM_RENDER_GID": "109"},
        render_group_entry="render:x:992:ronin",
    )
    assert res.returncode == 0, res.stderr
    group_adds = _extract_flag_values(calls[-1], "--group-add")
    assert "109" in group_adds
    assert "992" not in group_adds

    bad_dir = tmp_path / "bad_gid"
    bad_dir.mkdir()
    bad_res, bad_calls, _ = _run_start_workstation(
        bad_dir,
        ["--variant", "rocm", "--no-logs"],
        extra_env={"ROCM_RENDER_GID": "render"},
    )
    assert bad_res.returncode != 0
    assert bad_calls == []


def test_start_workstation_live_mode_mounts_cyclonedds_and_disables_localhost_only(
    tmp_path: Path,
):
    """--mode live mounts cyclonedds XML and exports CYCLONEDDS_URI + ROS_LOCALHOST_ONLY=0."""
    dds_xml = tmp_path / "cyclonedds_custom.xml"
    dds_xml.write_text("<CycloneDDS/>", encoding="utf-8")

    res, calls, _ = _run_start_workstation(
        tmp_path,
        ["--mode", "live", "--cyclonedds-config", str(dds_xml), "--no-logs"],
    )
    assert res.returncode == 0, res.stderr
    run_args = calls[-1]
    volumes = _extract_flag_values(run_args, "-v")
    assert f"{dds_xml}:/etc/cyclonedds/cyclonedds_linux.xml:ro" in volumes
    env_map = _extract_env_map(run_args)
    assert env_map["CYCLONEDDS_URI"] == "file:///etc/cyclonedds/cyclonedds_linux.xml"
    assert env_map["ROS_LOCALHOST_ONLY"] == "0"


def test_start_workstation_forwards_perception_overrides_and_removes_existing(
    tmp_path: Path,
):
    """Perception CLI flags forward to -e YOLO_* and existing containers are removed."""
    res, calls, _ = _run_start_workstation(
        tmp_path,
        [
            "--no-logs",
            "--model-path",
            "custom.onnx",
            "--device",
            "0",
            "--conf-threshold",
            "0.60",
            "--iou-threshold",
            "0.40",
            "--imgsz",
            "512",
            "--max-fps",
            "15.0",
            "--no-annotated-image",
            "--item-class-names",
            "yellow_sponge,blue_box",
        ],
        existing_containers="g1_yolo_workstation\nother_container\n",
    )
    assert res.returncode == 0, res.stderr
    assert calls[1] == ["rm", "-f", "g1_yolo_workstation"]
    env_map = _extract_env_map(calls[2])
    assert env_map["YOLO_MODELS_DIR"] == "/models"
    assert env_map["YOLO_MODEL_PATH"] == "/models/custom.onnx"
    assert env_map["YOLO_DEVICE"] == "0"
    assert env_map["YOLO_CONF_THRESHOLD"] == "0.60"
    assert env_map["YOLO_IOU_THRESHOLD"] == "0.40"
    assert env_map["YOLO_IMGSZ"] == "512"
    assert env_map["YOLO_MAX_FPS"] == "15.0"
    assert env_map["YOLO_PUBLISH_ANNOTATED_IMAGE"] == "false"
    assert env_map["YOLO_ITEM_CLASS_NAMES"] == "yellow_sponge,blue_box"


def test_start_workstation_pins_container_models_dir_when_host_env_sets_yolo_models_dir(
    tmp_path: Path,
):
    """Host YOLO_MODELS_DIR env never desynchronizes the container /models mount target."""
    res_default, calls_default, models_dir = _run_start_workstation(
        tmp_path,
        ["--no-logs"],
        extra_env={"YOLO_MODELS_DIR": "/host/leaked/models"},
    )
    assert res_default.returncode == 0, res_default.stderr
    run_default = calls_default[-1]
    assert f"{models_dir}:/models:ro" in _extract_flag_values(run_default, "-v")
    env_default = _extract_env_map(run_default)
    assert env_default["YOLO_MODELS_DIR"] == "/models"
    assert env_default["YOLO_MODEL_PATH"] == "/models/best.pt"

    rel_dir = tmp_path / "rel_case"
    rel_dir.mkdir()
    res_rel, calls_rel, _ = _run_start_workstation(
        rel_dir,
        ["--no-logs", "--model-path", "custom.onnx"],
        extra_env={"YOLO_MODELS_DIR": "/host/leaked/models"},
    )
    assert res_rel.returncode == 0, res_rel.stderr
    env_rel = _extract_env_map(calls_rel[-1])
    assert env_rel["YOLO_MODELS_DIR"] == "/models"
    assert env_rel["YOLO_MODEL_PATH"] == "/models/custom.onnx"


def test_start_workstation_dry_run_and_build_skip_docker_and_models_dir_check(
    tmp_path: Path,
):
    """--dry-run prints build/run commands without requiring models dir or invoking docker."""
    missing_models = tmp_path / "not_yet_created_models"
    res, calls, _ = _run_start_workstation(
        tmp_path,
        [
            "--variant",
            "cuda",
            "--models-dir",
            str(missing_models),
            "--build",
            "--dry-run",
        ],
        create_models_dir=False,
    )
    assert res.returncode == 0, res.stderr
    assert calls == []
    assert "docker build" in res.stdout
    assert "TORCH_VARIANT=cuda" in res.stdout
    assert "docker run -d" in res.stdout
    assert "--gpus all" in res.stdout


def test_start_workstation_live_build_invokes_docker_build_before_run(tmp_path: Path):
    """--build without --dry-run builds the target image before starting the container."""
    res, calls, _ = _run_start_workstation(
        tmp_path,
        ["--variant", "cuda", "--build", "--no-logs"],
    )
    assert res.returncode == 0, res.stderr
    assert calls[0][0] == "build"
    assert "TORCH_VARIANT=cuda" in _extract_flag_values(calls[0], "--build-arg")
    assert calls[-1][:2] == ["run", "-d"]


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--variant", "tpu"],
        ["--mode", "remote"],
        ["--conf-threshold", "1.5"],
        ["--cyclonedds-config", "/nonexistent/cyclonedds.xml", "--mode", "live"],
    ],
)
def test_start_workstation_invalid_inputs_fail_before_docker(tmp_path: Path, cli_args):
    """Invalid flags or missing live CycloneDDS config fail before invoking docker."""
    res, calls, _ = _run_start_workstation(tmp_path, cli_args)
    assert res.returncode != 0
    assert calls == []


def test_start_workstation_fails_when_models_dir_missing_non_dry_run(tmp_path: Path):
    """Missing host models directory fails fast unless --dry-run is specified."""
    missing_models = tmp_path / "missing_models"
    res, calls, _ = _run_start_workstation(
        tmp_path,
        ["--models-dir", str(missing_models), "--no-logs"],
        create_models_dir=False,
    )
    assert res.returncode != 0
    assert calls == []
    assert "models" in res.stderr.lower()


def _run_replay_rosbag(tmp_path: Path, cli_args=None, extra_env=None):
    """Execute replay_rosbag.sh with stubbed docker."""
    bin_dir, calls_log = _install_multi_call_stub_docker(tmp_path)
    env = _build_clean_env(bin_dir, extra_env)
    res = subprocess.run(
        ["bash", str(REPLAY_ROSBAG_SH)] + (cli_args or []),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return res, _parse_docker_calls(calls_log)


def test_replay_rosbag_defaults_mount_bag_and_replay_camera_topics(tmp_path: Path):
    """replay_rosbag.sh mounts the bag read-only and plays /camera/d435/color/image_raw."""
    bag_dir = tmp_path / "sample_bag"
    bag_dir.mkdir()
    res, calls = _run_replay_rosbag(tmp_path, ["--bag", str(bag_dir)])
    assert res.returncode == 0, res.stderr
    assert len(calls) == 1

    run_args = calls[0]
    assert run_args[:2] == ["run", "--rm"]
    assert run_args[run_args.index("--network") + 1] == "host"
    assert run_args[run_args.index("--ipc") + 1] == "host"
    assert f"{bag_dir}:/bag:ro" in _extract_flag_values(run_args, "-v")
    env_map = _extract_env_map(run_args)
    assert env_map["HOME"] == "/tmp"
    assert env_map["ROS_LOG_DIR"] == "/tmp"
    assert env_map["RMW_IMPLEMENTATION"] == "rmw_cyclonedds_cpp"
    assert env_map["ROS_LOCALHOST_ONLY"] == "1"

    img_idx = run_args.index("g1-yolo-workstation:cpu") + 1
    bag_cmd = run_args[img_idx:]
    assert bag_cmd[:4] == ["ros2", "bag", "play", "/bag"]
    assert "--loop" in bag_cmd
    assert "--clock" in bag_cmd
    assert "--disable-keyboard-controls" in bag_cmd
    assert bag_cmd[bag_cmd.index("--rate") + 1] == "1.0"
    topics_idx = bag_cmd.index("--topics") + 1
    assert "/camera/d435/color/image_raw" in bag_cmd[topics_idx:]


def test_replay_rosbag_custom_flags_and_dry_run(tmp_path: Path):
    """replay_rosbag.sh honors --no-loop, --no-clock, --rate, --all-topics, --image, --dry-run."""
    bag_dir = tmp_path / "custom_bag"
    bag_dir.mkdir()
    res, calls = _run_replay_rosbag(
        tmp_path,
        [
            "--bag",
            str(bag_dir),
            "--no-loop",
            "--no-clock",
            "--rate",
            "0.5",
            "--all-topics",
            "--image",
            "custom/yolo:rocm",
        ],
    )
    assert res.returncode == 0, res.stderr
    run_args = calls[0]
    img_idx = run_args.index("custom/yolo:rocm") + 1
    bag_cmd = run_args[img_idx:]
    assert "--loop" not in bag_cmd
    assert "--clock" not in bag_cmd
    assert "--topics" not in bag_cmd
    assert bag_cmd[bag_cmd.index("--rate") + 1] == "0.5"

    dry_root = tmp_path / "dry"
    dry_root.mkdir()
    dry_res, dry_calls = _run_replay_rosbag(
        dry_root,
        ["--bag", str(tmp_path / "future_bag"), "--topics", "/a /b", "--dry-run"],
    )
    assert dry_res.returncode == 0, dry_res.stderr
    assert dry_calls == []
    assert "ros2 bag play /bag" in dry_res.stdout
    assert "--topics /a /b" in dry_res.stdout


def test_replay_rosbag_missing_bag_fails_fast(tmp_path: Path):
    """Nonexistent --bag fails non-zero without calling docker."""
    res, calls = _run_replay_rosbag(
        tmp_path, ["--bag", str(tmp_path / "does_not_exist")]
    )
    assert res.returncode != 0
    assert calls == []


def test_replay_rosbag_live_mode_mounts_cyclonedds_and_disables_localhost_only(
    tmp_path: Path,
):
    """--mode live mounts cyclonedds XML and exports CYCLONEDDS_URI + ROS_LOCALHOST_ONLY=0."""
    bag_dir = tmp_path / "live_bag"
    bag_dir.mkdir()
    dds_xml = tmp_path / "cyclonedds_custom.xml"
    dds_xml.write_text("<CycloneDDS/>", encoding="utf-8")

    res, calls = _run_replay_rosbag(
        tmp_path,
        ["--bag", str(bag_dir), "--mode", "live", "--cyclonedds-config", str(dds_xml)],
    )
    assert res.returncode == 0, res.stderr
    run_args = calls[-1]
    assert (
        f"{dds_xml}:/etc/cyclonedds/cyclonedds_linux.xml:ro"
        in _extract_flag_values(run_args, "-v")
    )
    env_map = _extract_env_map(run_args)
    assert env_map["CYCLONEDDS_URI"] == "file:///etc/cyclonedds/cyclonedds_linux.xml"
    assert env_map["ROS_LOCALHOST_ONLY"] == "0"


@pytest.mark.parametrize(
    "cli_args,expected_rc",
    [
        (["--mode", "remote"], 2),
        (["--mode", "live", "--cyclonedds-config", "/nonexistent/cyclonedds.xml"], 1),
    ],
)
def test_replay_rosbag_invalid_mode_and_missing_live_cyclonedds_fail_before_docker(
    tmp_path: Path, cli_args, expected_rc
):
    """Invalid --mode or missing live CycloneDDS config fails with expected code before docker."""
    bag_dir = tmp_path / "bag"
    bag_dir.mkdir()
    res, calls = _run_replay_rosbag(tmp_path, ["--bag", str(bag_dir)] + cli_args)
    assert res.returncode == expected_rc
    assert calls == []


def test_workstation_compose_defines_cpu_cuda_rocm_and_replay_profiles():
    """docker-compose.workstation.yml defines all 4 profiled services and invariants."""
    assert COMPOSE_WORKSTATION_YML.is_file()
    compose = yaml.safe_load(COMPOSE_WORKSTATION_YML.read_text(encoding="utf-8"))
    services = compose["services"]
    expected = {
        "g1-yolo-cpu": "cpu",
        "g1-yolo-cuda": "cuda",
        "g1-yolo-rocm": "rocm",
        "rosbag-replay": "replay",
    }
    for svc_name, profile in expected.items():
        assert svc_name in services
        svc = services[svc_name]
        assert svc["profiles"] == [profile]
        assert svc["platform"] == "linux/amd64"
        assert svc["network_mode"] == "host"
        assert svc["ipc"] == "host"
        env = svc["environment"]
        assert env["HOME"] == "/tmp"
        assert env["ROS_LOG_DIR"] == "/tmp"
        assert env["RMW_IMPLEMENTATION"] == "rmw_cyclonedds_cpp"

    for variant in ("cpu", "cuda", "rocm"):
        svc = services[f"g1-yolo-{variant}"]
        assert svc["build"]["args"]["TORCH_VARIANT"] == variant
        volumes_str = "\n".join(str(v) for v in svc["volumes"])
        assert ":/models:ro" in volumes_str
        env = svc["environment"]
        for env_key in (
            "YOLO_MODEL_PATH",
            "YOLO_DEVICE",
            "YOLO_CONF_THRESHOLD",
            "YOLO_IOU_THRESHOLD",
            "YOLO_IMGSZ",
            "YOLO_MAX_FPS",
            "YOLO_PUBLISH_ANNOTATED_IMAGE",
            "YOLO_ITEM_CLASS_NAMES",
            "ROS_LOCALHOST_ONLY",
        ):
            assert env_key in env

    cuda_reservations = services["g1-yolo-cuda"]["deploy"]["resources"]["reservations"][
        "devices"
    ]
    assert any(
        d.get("driver") == "nvidia"
        and d.get("count") == "all"
        and "gpu" in d.get("capabilities", [])
        for d in cuda_reservations
    )

    rocm_svc = services["g1-yolo-rocm"]
    assert "/dev/kfd:/dev/kfd" in rocm_svc["devices"]
    assert "/dev/dri:/dev/dri" in rocm_svc["devices"]
    assert "video" in rocm_svc["group_add"]
    assert "render" not in rocm_svc["group_add"]
    assert "${ROCM_RENDER_GID:-44}" in rocm_svc["group_add"]
    assert "seccomp=unconfined" in rocm_svc["security_opt"]
    assert "HSA_OVERRIDE_GFX_VERSION" in rocm_svc["environment"]
    assert rocm_svc["environment"]["HSA_OVERRIDE_GFX_VERSION"] is None

    replay_svc = services["rosbag-replay"]
    assert replay_svc["build"]["context"] == "../.."
    assert replay_svc["build"]["dockerfile"] == "docker/pc2-yolo/Dockerfile.workstation"
    assert replay_svc["build"]["target"] == "ros-base"
    assert replay_svc["image"] == "${YOLO_REPLAY_IMAGE:-g1-yolo-rosbag-replay:humble}"
    assert any(":/bag:ro" in str(v) for v in replay_svc["volumes"])
    cmd_str = " ".join(str(c) for c in replay_svc["command"])
    assert "ros2 bag play /bag" in cmd_str
    assert "/camera/d435/color/image_raw" in cmd_str
