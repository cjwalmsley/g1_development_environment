"""Automated validation for G1 PC2 RealSense D435i startup and configuration."""

import os
import subprocess

import pytest
import yaml

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.abspath(os.path.join(PKG_DIR, "..", ".."))
PC2_DIR = os.path.join(REPO_ROOT, "docker", "pc2-realsense")
ENTRYPOINT_SH = os.path.join(PC2_DIR, "entrypoint.sh")
CONFIG_SH = os.path.join(PC2_DIR, "realsense_config.sh")
START_REALSENSE_SH = os.path.join(PC2_DIR, "start_realsense.sh")
BUILD_AND_EXPORT_SH = os.path.join(PC2_DIR, "build_and_export.sh")
DOCKERFILE = os.path.join(PC2_DIR, "Dockerfile")
COMPOSE_YML = os.path.join(PC2_DIR, "docker-compose.yml")

# Subset of rs_launch.py configurable_parameters accepted as ROS 2 launch CLI args
# in ros-humble-realsense2-camera (verified against 4.55.1-4.59.2).
RS_LAUNCH_ALLOWED_ARGS = frozenset(
    {
        "camera_name",
        "camera_namespace",
        "config_file",
        "enable_color",
        "enable_depth",
        "align_depth.enable",
        "spatial_filter.enable",
        "temporal_filter.enable",
        "hole_filling_filter.enable",
        "pointcloud.enable",
        "enable_gyro",
        "enable_accel",
        "enable_infra1",
        "enable_infra2",
        "rgb_camera.color_profile",
        "depth_module.depth_profile",
        "depth_module.enable_auto_exposure",
        "depth_module.exposure",
        "depth_module.gain",
        "rgb_camera.enable_auto_exposure",
    }
)

OPTIONAL_REALSENSE_ENV_VARS = (
    "REALSENSE_HOLE_FILLING_MODE",
    "REALSENSE_DEPTH_AUTO_EXPOSURE",
    "REALSENSE_DEPTH_EXPOSURE",
    "REALSENSE_DEPTH_GAIN",
    "REALSENSE_COLOR_AUTO_EXPOSURE",
    "REALSENSE_COLOR_EXPOSURE",
    "REALSENSE_COLOR_GAIN",
)


def _write_argv_logger_stub(bin_path, log_path, pre_hook="", arg_hook=""):
    """Write a bash stub script that logs argv line-by-line to log_path."""
    bin_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"{pre_hook}"
        f': > "{log_path}"\n'
        'for arg in "$@"; do\n'
        f'    printf "%s\\n" "$arg" >> "{log_path}"\n'
        f"{arg_hook}"
        "done\n"
        "exit 0\n",
        encoding="utf-8",
    )
    bin_path.chmod(0o755)


def _install_stub_ros2(tmp_path):
    """Install a stub ros2 CLI that records arguments and snapshots config_file."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    args_log = tmp_path / "ros2_args.log"
    copied_yaml = tmp_path / "captured_config.yaml"

    _write_argv_logger_stub(
        bin_dir / "ros2",
        args_log,
        arg_hook=(
            '    if [[ "$arg" == config_file:=* ]]; then\n'
            '        cfg="${arg#config_file:=}"\n'
            '        if [[ -f "$cfg" ]]; then\n'
            f'            cp "$cfg" "{copied_yaml}"\n'
            "        fi\n"
            "    fi\n"
        ),
    )
    return bin_dir, args_log, copied_yaml


def _build_clean_env(bin_dir, extra_env=None):
    """Build a clean env without REALSENSE_* vars and prepend bin_dir."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("REALSENSE_")}
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    if extra_env:
        env.update(extra_env)
    return env


def _run_entrypoint(tmp_path, extra_env=None, cli_args=None):
    """Execute entrypoint.sh with a stubbed ros2 binary and clean REALSENSE_* env."""
    bin_dir, args_log, copied_yaml = _install_stub_ros2(tmp_path)
    home_dir = tmp_path / "home"
    ros_log_dir = tmp_path / "ros_log"
    home_dir.mkdir(exist_ok=True)
    ros_log_dir.mkdir(exist_ok=True)

    merged_env = {"HOME": str(home_dir), "ROS_LOG_DIR": str(ros_log_dir)}
    if extra_env:
        merged_env.update(extra_env)
    env = _build_clean_env(bin_dir, merged_env)

    cmd = ["bash", ENTRYPOINT_SH] + (cli_args or [])
    res = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    argv = (
        args_log.read_text(encoding="utf-8").splitlines() if args_log.exists() else []
    )
    yaml_data = (
        yaml.safe_load(copied_yaml.read_text(encoding="utf-8"))
        if copied_yaml.exists()
        else None
    )
    return res, argv, yaml_data


def _parse_launch_kv(argv):
    """Parse key:=value pairs from ros2 launch realsense2_camera rs_launch.py argv."""
    assert argv[:3] == ["launch", "realsense2_camera", "rs_launch.py"], argv
    parsed = {}
    for item in argv[3:]:
        assert ":=" in item, f"Expected key:=value launch arg, got {item!r}"
        key, val = item.split(":=", 1)
        assert key in RS_LAUNCH_ALLOWED_ARGS, f"Unsupported rs_launch.py arg: {key!r}"
        parsed[key] = val
    return parsed


def test_entrypoint_defaults_pass_valid_launch_args_and_yaml(tmp_path):
    res, argv, yaml_data = _run_entrypoint(tmp_path)
    assert res.returncode == 0, res.stderr

    launch_kv = _parse_launch_kv(argv)
    assert launch_kv["camera_name"] == "d435"
    assert launch_kv["camera_namespace"] == "camera"
    assert launch_kv["enable_color"] == "true"
    assert launch_kv["enable_depth"] == "true"
    assert launch_kv["align_depth.enable"] == "true"
    assert launch_kv["spatial_filter.enable"] == "true"
    assert launch_kv["temporal_filter.enable"] == "true"
    assert launch_kv["hole_filling_filter.enable"] == "true"
    assert launch_kv["pointcloud.enable"] == "false"
    assert launch_kv["enable_gyro"] == "false"
    assert launch_kv["enable_accel"] == "false"
    assert launch_kv["enable_infra1"] == "false"
    assert launch_kv["enable_infra2"] == "false"
    assert launch_kv["rgb_camera.color_profile"] == "848x480x15"
    assert launch_kv["depth_module.depth_profile"] == "848x480x15"
    assert launch_kv["depth_module.enable_auto_exposure"] == "true"
    assert launch_kv["rgb_camera.enable_auto_exposure"] == "true"
    assert "depth_module.exposure" not in launch_kv
    assert "depth_module.gain" not in launch_kv
    assert "config_file" in launch_kv

    assert isinstance(yaml_data, dict)
    assert yaml_data["depth_module.visual_preset"] == 4
    assert type(yaml_data["depth_module.visual_preset"]) is int
    assert yaml_data["depth_module.laser_power"] == 150.0
    assert type(yaml_data["depth_module.laser_power"]) is float
    assert "hole_filling_filter.holes_fill" not in yaml_data
    assert "rgb_camera.exposure" not in yaml_data
    assert "rgb_camera.gain" not in yaml_data


def test_entrypoint_env_overrides_and_manual_exposure_rules(tmp_path):
    res, argv, yaml_data = _run_entrypoint(
        tmp_path,
        extra_env={
            "REALSENSE_HOLE_FILLING_ENABLE": "false",
            "REALSENSE_HOLE_FILLING_MODE": "nearest_from_around",
            "REALSENSE_DEPTH_VISUAL_PRESET": "medium_density",
            "REALSENSE_LASER_POWER": "90",
            "REALSENSE_DEPTH_EXPOSURE": "5000",
            "REALSENSE_DEPTH_GAIN": "24",
            "REALSENSE_COLOR_EXPOSURE": "120",
            "REALSENSE_COLOR_GAIN": "32",
        },
    )
    assert res.returncode == 0, res.stderr

    launch_kv = _parse_launch_kv(argv)
    assert launch_kv["hole_filling_filter.enable"] == "false"
    assert launch_kv["depth_module.enable_auto_exposure"] == "false"
    assert launch_kv["depth_module.exposure"] == "5000"
    assert launch_kv["depth_module.gain"] == "24"
    assert launch_kv["rgb_camera.enable_auto_exposure"] == "false"

    assert yaml_data["depth_module.visual_preset"] == 5
    assert type(yaml_data["depth_module.visual_preset"]) is int
    assert yaml_data["depth_module.laser_power"] == 90.0
    assert type(yaml_data["depth_module.laser_power"]) is float
    assert yaml_data["hole_filling_filter.holes_fill"] == 2
    assert type(yaml_data["hole_filling_filter.holes_fill"]) is int
    assert yaml_data["rgb_camera.exposure"] == 120
    assert type(yaml_data["rgb_camera.exposure"]) is int
    assert yaml_data["rgb_camera.gain"] == 32
    assert type(yaml_data["rgb_camera.gain"]) is int


def test_entrypoint_cli_overrides_take_precedence_over_env(tmp_path):
    res, argv, yaml_data = _run_entrypoint(
        tmp_path,
        extra_env={
            "REALSENSE_HOLE_FILLING_ENABLE": "true",
            "REALSENSE_DEPTH_VISUAL_PRESET": "high_density",
            "REALSENSE_LASER_POWER": "150",
        },
        cli_args=[
            "--no-hole-filling",
            "--visual-preset=3",
            "--laser-power",
            "0",
            "--depth-exposure",
            "4000",
            "--color-exposure",
            "150",
        ],
    )
    assert res.returncode == 0, res.stderr

    launch_kv = _parse_launch_kv(argv)
    assert launch_kv["hole_filling_filter.enable"] == "false"
    assert launch_kv["depth_module.enable_auto_exposure"] == "false"
    assert launch_kv["depth_module.exposure"] == "4000"
    assert launch_kv["rgb_camera.enable_auto_exposure"] == "false"

    assert yaml_data["depth_module.visual_preset"] == 3
    assert yaml_data["depth_module.laser_power"] == 0.0
    assert yaml_data["rgb_camera.exposure"] == 150


def test_entrypoint_dry_run_exits_zero_without_running_ros2(tmp_path):
    res, argv, _ = _run_entrypoint(tmp_path, cli_args=["--dry-run"])
    assert res.returncode == 0, res.stderr
    assert argv == []
    assert "ros2 launch realsense2_camera rs_launch.py" in res.stdout
    assert "depth_module.visual_preset: 4" in res.stdout
    assert "depth_module.laser_power: 150.0" in res.stdout


@pytest.mark.parametrize(
    "extra_env,cli_args",
    [
        ({"REALSENSE_DEPTH_VISUAL_PRESET": "bogus"}, []),
        ({"REALSENSE_DEPTH_VISUAL_PRESET": "99"}, []),
        ({"REALSENSE_LASER_POWER": "-30"}, []),
        ({"REALSENSE_LASER_POWER": "100"}, []),
        ({"REALSENSE_LASER_POWER": "390"}, []),
        ({"REALSENSE_LASER_POWER": "abc"}, []),
        ({"REALSENSE_HOLE_FILLING_ENABLE": "maybe"}, []),
        ({"REALSENSE_HOLE_FILLING_MODE": "sideways"}, []),
        ({"REALSENSE_HOLE_FILLING_MODE": "3"}, []),
        ({"REALSENSE_DEPTH_EXPOSURE": "0"}, []),
        ({"REALSENSE_COLOR_GAIN": "999"}, []),
        (
            {
                "REALSENSE_DEPTH_AUTO_EXPOSURE": "true",
                "REALSENSE_DEPTH_EXPOSURE": "5000",
            },
            [],
        ),
        (
            {
                "REALSENSE_COLOR_AUTO_EXPOSURE": "true",
                "REALSENSE_COLOR_EXPOSURE": "100",
            },
            [],
        ),
        ({}, ["--does-not-exist"]),
    ],
)
def test_entrypoint_validation_failures_exit_nonzero_without_ros2(
    tmp_path, extra_env, cli_args
):
    res, argv, _ = _run_entrypoint(tmp_path, extra_env=extra_env, cli_args=cli_args)
    assert res.returncode != 0
    assert argv == []


def test_entrypoint_command_passthrough_preserves_backward_compatibility(tmp_path):
    res, argv, _ = _run_entrypoint(tmp_path, cli_args=["echo", "hello", "world"])
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "hello world"
    assert argv == []


def _install_stub_start_tools(tmp_path, mscli_body=None, sudo_body=None):
    """Install stub mscli, sudo, docker, and ssh binaries that log invocations."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log_dir = tmp_path / "logs"
    log_dir.mkdir(exist_ok=True)

    mscli_script_body = mscli_body if mscli_body is not None else "exit 0\n"
    mscli_bin = bin_dir / "mscli"
    mscli_bin.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{log_dir / "mscli.log"}"\n'
        f"{mscli_script_body}",
        encoding="utf-8",
    )
    mscli_bin.chmod(0o755)

    default_sudo_body = (
        'if [[ "${1:-}" == "-v" ]]; then\n'
        "    exit 0\n"
        "fi\n"
        '"$@"\n'
    )
    sudo_script_body = sudo_body if sudo_body is not None else default_sudo_body
    sudo_bin = bin_dir / "sudo"
    sudo_bin.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{log_dir / "sudo.log"}"\n'
        f"{sudo_script_body}",
        encoding="utf-8",
    )
    sudo_bin.chmod(0o755)

    _write_argv_logger_stub(
        bin_dir / "docker",
        log_dir / "docker_argv.log",
        pre_hook='if [[ "${1:-}" == "ps" ]]; then\n    exit 0\nfi\n',
    )
    _write_argv_logger_stub(bin_dir / "ssh", log_dir / "ssh_argv.log")

    return bin_dir, log_dir, mscli_bin


def _run_start_realsense(
    tmp_path,
    cli_args,
    extra_env=None,
    script_path=None,
    mscli_body=None,
    sudo_body=None,
):
    """Run start_realsense.sh with stubbed system tools."""
    bin_dir, log_dir, mscli_bin = _install_stub_start_tools(
        tmp_path, mscli_body=mscli_body, sudo_body=sudo_body
    )
    home_dir = tmp_path / "home"
    cfg_dir = home_dir / "g1_pc2_realsense"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "cyclonedds_pc2.xml").write_text("<CycloneDDS/>", encoding="utf-8")

    merged_env = {"HOME": str(home_dir), "MSCLI_BIN": str(mscli_bin)}
    if extra_env:
        merged_env.update(extra_env)
    env = _build_clean_env(bin_dir, merged_env)

    target_script = script_path or START_REALSENSE_SH
    res = subprocess.run(
        ["bash", str(target_script)] + cli_args,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return res, log_dir


def _extract_docker_env(docker_argv):
    """Extract KEY=VALUE pairs passed via -e to docker run."""
    env_map = {}
    i = 0
    while i < len(docker_argv):
        if docker_argv[i] == "-e" and i + 1 < len(docker_argv):
            item = docker_argv[i + 1]
            if "=" in item:
                k, v = item.split("=", 1)
                env_map[k] = v
            i += 2
        else:
            i += 1
    return env_map


def test_start_realsense_local_fails_fast_when_realsense_config_missing(tmp_path):
    isolated_dir = tmp_path / "isolated"
    isolated_dir.mkdir(parents=True, exist_ok=True)
    isolated_script = isolated_dir / "start_realsense.sh"
    isolated_script.write_text(
        open(START_REALSENSE_SH, encoding="utf-8").read(), encoding="utf-8"
    )
    isolated_script.chmod(0o755)

    res, log_dir = _run_start_realsense(
        tmp_path, ["--local", "--no-logs"], script_path=isolated_script
    )
    assert res.returncode != 0
    assert "realsense_config.sh" in res.stderr
    assert not (log_dir / "mscli.log").exists()
    assert not (log_dir / "docker_argv.log").exists()
    assert not (log_dir / "ssh_argv.log").exists()


def test_start_realsense_local_defaults(tmp_path):
    res, log_dir = _run_start_realsense(tmp_path, ["--local", "--no-logs"])
    assert res.returncode == 0, res.stderr

    assert "stopservice video_hub_pc4" in (log_dir / "mscli.log").read_text(
        encoding="utf-8"
    )
    docker_argv = (log_dir / "docker_argv.log").read_text(encoding="utf-8").splitlines()
    assert docker_argv[:2] == ["run", "-d"]
    assert "--network" in docker_argv and "host" in docker_argv
    assert "--privileged" in docker_argv

    docker_env = _extract_docker_env(docker_argv)
    assert docker_env["REALSENSE_CAMERA_NAME"] == "d435"
    assert docker_env["REALSENSE_CAMERA_NAMESPACE"] == "camera"
    assert docker_env["REALSENSE_COLOR_PROFILE"] == "848x480x15"
    assert docker_env["REALSENSE_DEPTH_PROFILE"] == "848x480x15"
    assert docker_env["REALSENSE_HOLE_FILLING_ENABLE"] == "true"
    assert docker_env["REALSENSE_DEPTH_VISUAL_PRESET"] == "high_density"
    assert docker_env["REALSENSE_LASER_POWER"] == "150"
    for unset_key in OPTIONAL_REALSENSE_ENV_VARS:
        assert unset_key not in docker_env


def test_start_realsense_local_cli_overrides_forward_to_docker_run(tmp_path):
    res, log_dir = _run_start_realsense(
        tmp_path,
        [
            "--local",
            "--no-logs",
            "--visual-preset",
            "medium_density",
            "--laser-power",
            "90",
            "--no-hole-filling",
            "--hole-filling-mode",
            "2",
            "--depth-exposure",
            "5000",
            "--depth-gain",
            "20",
            "--color-exposure",
            "120",
            "--color-gain",
            "32",
        ],
    )
    assert res.returncode == 0, res.stderr

    docker_argv = (log_dir / "docker_argv.log").read_text(encoding="utf-8").splitlines()
    docker_env = _extract_docker_env(docker_argv)
    assert docker_env["REALSENSE_DEPTH_VISUAL_PRESET"] == "medium_density"
    assert docker_env["REALSENSE_LASER_POWER"] == "90"
    assert docker_env["REALSENSE_HOLE_FILLING_ENABLE"] == "false"
    assert docker_env["REALSENSE_HOLE_FILLING_MODE"] == "2"
    assert docker_env["REALSENSE_DEPTH_EXPOSURE"] == "5000"
    assert docker_env["REALSENSE_DEPTH_GAIN"] == "20"
    assert docker_env["REALSENSE_COLOR_EXPOSURE"] == "120"
    assert docker_env["REALSENSE_COLOR_GAIN"] == "32"


def _execute_remote_cmd_isolated(tmp_path, remote_cmd):
    """Execute a captured remote SSH command in an isolated remote environment."""
    remote_root = tmp_path / "remote"
    remote_root.mkdir(parents=True, exist_ok=True)
    bin_dir, log_dir, mscli_bin = _install_stub_start_tools(remote_root)
    home_dir = remote_root / "home"
    cfg_dir = home_dir / "g1_pc2_realsense"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "cyclonedds_pc2.xml").write_text("<CycloneDDS/>", encoding="utf-8")
    remote_tmpdir = remote_root / "tmp"
    remote_tmpdir.mkdir(parents=True, exist_ok=True)

    env = _build_clean_env(
        bin_dir,
        {
            "HOME": str(home_dir),
            "MSCLI_BIN": str(mscli_bin),
            "TMPDIR": str(remote_tmpdir),
        },
    )

    res = subprocess.run(
        ["bash", "-c", remote_cmd],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return res, log_dir, remote_tmpdir


def test_start_realsense_remote_bundles_config_and_forwards_overrides(tmp_path):
    res, log_dir = _run_start_realsense(
        tmp_path,
        [
            "--remote",
            "unitree@192.168.123.164",
            "--no-logs",
            "--visual-preset",
            "high_accuracy",
            "--laser-power",
            "60",
            "--depth-exposure",
            "4000",
            "--color-exposure",
            "100",
        ],
    )
    assert res.returncode == 0, res.stderr

    ssh_argv = (log_dir / "ssh_argv.log").read_text(encoding="utf-8").splitlines()
    assert ssh_argv[:2] == ["-t", "unitree@192.168.123.164"]
    remote_cmd = ssh_argv[2]
    assert "REALSENSE_DEPTH_VISUAL_PRESET=high_accuracy" in remote_cmd
    assert "REALSENSE_LASER_POWER=60" in remote_cmd
    assert "REALSENSE_DEPTH_EXPOSURE=4000" in remote_cmd
    assert "REALSENSE_COLOR_EXPOSURE=100" in remote_cmd

    remote_res, remote_logs, remote_tmpdir = _execute_remote_cmd_isolated(
        tmp_path, remote_cmd
    )
    assert remote_res.returncode == 0, remote_res.stderr
    assert list(remote_tmpdir.iterdir()) == []
    docker_env = _extract_docker_env(
        (remote_logs / "docker_argv.log").read_text(encoding="utf-8").splitlines()
    )
    assert docker_env["REALSENSE_DEPTH_VISUAL_PRESET"] == "high_accuracy"
    assert docker_env["REALSENSE_LASER_POWER"] == "60"
    assert docker_env["REALSENSE_DEPTH_EXPOSURE"] == "4000"
    assert docker_env["REALSENSE_COLOR_EXPOSURE"] == "100"


def test_start_realsense_remote_preserves_empty_preset_and_laser_power(tmp_path):
    res, log_dir = _run_start_realsense(
        tmp_path,
        ["--remote", "unitree@192.168.123.164", "--no-logs"],
        extra_env={"REALSENSE_DEPTH_VISUAL_PRESET": "", "REALSENSE_LASER_POWER": ""},
    )
    assert res.returncode == 0, res.stderr

    ssh_argv = (log_dir / "ssh_argv.log").read_text(encoding="utf-8").splitlines()
    remote_cmd = ssh_argv[2]
    remote_res, remote_logs, remote_tmpdir = _execute_remote_cmd_isolated(
        tmp_path, remote_cmd
    )
    assert remote_res.returncode == 0, remote_res.stderr
    assert list(remote_tmpdir.iterdir()) == []
    docker_env = _extract_docker_env(
        (remote_logs / "docker_argv.log").read_text(encoding="utf-8").splitlines()
    )
    assert docker_env["REALSENSE_DEPTH_VISUAL_PRESET"] == ""
    assert docker_env["REALSENSE_LASER_POWER"] == ""


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--local", "--laser-power", "100"],
        ["--remote", "unitree@192.168.123.164", "--visual-preset", "bogus"],
    ],
)
def test_start_realsense_invalid_override_fails_before_side_effects(tmp_path, cli_args):
    res, log_dir = _run_start_realsense(tmp_path, cli_args)
    assert res.returncode != 0
    assert not (log_dir / "mscli.log").exists()
    assert not (log_dir / "docker_argv.log").exists()
    assert not (log_dir / "ssh_argv.log").exists()


@pytest.mark.parametrize(
    "script_path",
    [ENTRYPOINT_SH, CONFIG_SH, START_REALSENSE_SH, BUILD_AND_EXPORT_SH],
)
def test_pc2_shell_scripts_pass_bash_syntax_check(script_path):
    res = subprocess.run(
        ["bash", "-n", script_path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_dockerfile_copies_realsense_config_and_sets_tabletop_defaults():
    content = open(DOCKERFILE, encoding="utf-8").read()
    assert "COPY realsense_config.sh /usr/local/lib/realsense_config.sh" in content
    assert "ENV REALSENSE_HOLE_FILLING_ENABLE=true" in content
    assert "ENV REALSENSE_DEPTH_VISUAL_PRESET=high_density" in content
    assert "ENV REALSENSE_LASER_POWER=150" in content


def test_docker_compose_exposes_realsense_depth_quality_env_vars():
    compose = yaml.safe_load(open(COMPOSE_YML, encoding="utf-8").read())
    env_list = compose["services"]["g1-pc2-realsense"]["environment"]
    env_str = "\n".join(str(item) for item in env_list)
    assert (
        "REALSENSE_HOLE_FILLING_ENABLE=${REALSENSE_HOLE_FILLING_ENABLE:-true}"
        in env_str
    )
    assert (
        "REALSENSE_DEPTH_VISUAL_PRESET=${REALSENSE_DEPTH_VISUAL_PRESET-high_density}"
        in env_str
    )
    assert "REALSENSE_LASER_POWER=${REALSENSE_LASER_POWER-150}" in env_str
    for optional_var in OPTIONAL_REALSENSE_ENV_VARS:
        assert f"{optional_var}=${{{optional_var}:-}}" in env_str


def test_build_and_export_deploys_realsense_config():
    content = open(BUILD_AND_EXPORT_SH, encoding="utf-8").read()
    assert "realsense_config.sh" in content


def test_entrypoint_empty_preset_and_laser_power_omits_config_file(tmp_path):
    res, argv, yaml_data = _run_entrypoint(
        tmp_path,
        extra_env={
            "REALSENSE_DEPTH_VISUAL_PRESET": "",
            "REALSENSE_LASER_POWER": "",
        },
    )
    assert res.returncode == 0, res.stderr
    launch_kv = _parse_launch_kv(argv)
    assert "config_file" not in launch_kv
    assert yaml_data is None


def test_entrypoint_negative_laser_power_reports_range_error(tmp_path):
    res, argv, _ = _run_entrypoint(tmp_path, cli_args=["--laser-power", "-30"])
    assert res.returncode != 0
    assert argv == []
    assert "multiple of 30 in [0, 360]" in res.stderr


@pytest.mark.parametrize(
    "mscli_body",
    [
        'echo "service status:1"\nexit 1\n',
        'echo "service status:1" >&2\nexit 1\n',
    ],
)
def test_start_realsense_local_accepts_mscli_nonzero_with_service_status_1(
    tmp_path, mscli_body
):
    res, log_dir = _run_start_realsense(
        tmp_path, ["--local", "--no-logs"], mscli_body=mscli_body
    )
    assert res.returncode == 0, res.stderr
    assert "service status:1" in res.stdout
    docker_argv = (log_dir / "docker_argv.log").read_text(encoding="utf-8").splitlines()
    assert docker_argv[:2] == ["run", "-d"]


@pytest.mark.parametrize(
    "mscli_body",
    [
        'echo "service status:0"\nexit 1\n',
        'echo "service status:10"\nexit 1\n',
        "exit 1\n",
    ],
)
def test_start_realsense_local_fails_when_mscli_nonzero_without_stopped_status(
    tmp_path, mscli_body
):
    res, log_dir = _run_start_realsense(
        tmp_path, ["--local", "--no-logs"], mscli_body=mscli_body
    )
    assert res.returncode == 1
    assert "failed to stop video_hub_pc4" in res.stderr
    assert not (log_dir / "docker_argv.log").exists()


def test_start_realsense_local_fails_fast_when_sudo_validation_fails(tmp_path):
    res, log_dir = _run_start_realsense(
        tmp_path,
        ["--local", "--no-logs"],
        sudo_body='if [[ "${1:-}" == "-v" ]]; then\n    exit 1\nfi\n"$@"\n',
    )
    assert res.returncode != 0
    assert not (log_dir / "mscli.log").exists()
    assert not (log_dir / "docker_argv.log").exists()
