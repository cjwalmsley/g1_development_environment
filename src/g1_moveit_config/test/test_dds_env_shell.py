"""Tests for scripts/g1_dds_env.sh shell DDS auto-detection and fallback."""

import os
import subprocess

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.abspath(os.path.join(PKG_DIR, "..", ".."))
DDS_ENV_SCRIPT = os.path.join(REPO_ROOT, "scripts", "g1_dds_env.sh")


def _write_cyclonedds_xml(path, interfaces, peers):
    """Write a minimal CycloneDDS XML document for shell tests."""
    iface_xml = "\n".join(
        f'      <NetworkInterface name="{iface}"/>' for iface in interfaces
    )
    peer_xml = "\n".join(f'      <Peer address="{peer}"/>' for peer in peers)
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<CycloneDDS xmlns="https://cdds.io/config">\n'
        '  <Domain id="any">\n'
        f"    <General><Interfaces>\n{iface_xml}\n    </Interfaces></General>\n"
        f"    <Discovery><Peers>\n{peer_xml}\n    </Peers></Discovery>\n"
        "  </Domain>\n"
        "</CycloneDDS>\n"
    )


def _install_stub_tools(tmp_path, ping_exit_code=0):
    """Install stub ping and ros2 binaries that record invocations."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    ping_log = tmp_path / "ping.log"
    ros2_log = tmp_path / "ros2.log"

    ping_bin = bin_dir / "ping"
    ping_bin.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{ping_log}"\n'
        f"exit {ping_exit_code}\n"
    )
    ping_bin.chmod(0o755)

    ros2_bin = bin_dir / "ros2"
    ros2_bin.write_text(
        "#!/usr/bin/env bash\n" f'printf "%s\\n" "$*" >> "{ros2_log}"\n' "exit 0\n"
    )
    ros2_bin.chmod(0o755)
    return bin_dir, ping_log, ros2_log


def _run_dds_shell(bin_dir, state_file, extra_env):
    """Source g1_dds_env.sh under strict bash flags and capture resulting env."""
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["G1_DDS_STATE_FILE"] = str(state_file)
    for key in ("CYCLONEDDS_URI", "ROS_LOCALHOST_ONLY"):
        env.pop(key, None)
    env.update(extra_env)

    script = (
        f"set -euo pipefail; "
        f'source "{DDS_ENV_SCRIPT}"; '
        'printf "URI=%s\\nLOCAL=%s\\n" '
        '"${CYCLONEDDS_URI-<unset>}" "${ROS_LOCALHOST_ONLY-<unset>}"'
    )
    res = subprocess.run(
        ["bash", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    parsed = {}
    for line in res.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            parsed[k] = v
    return res, parsed


def test_offline_interface_unsets_uri_sets_localhost_and_skips_ping(tmp_path):
    xml_path = tmp_path / "offline.xml"
    _write_cyclonedds_xml(xml_path, ["g1_missing_nic0"], ["192.168.123.161"])
    bin_dir, ping_log, ros2_log = _install_stub_tools(tmp_path, ping_exit_code=0)
    state_file = tmp_path / "dds_state"

    res, env_out = _run_dds_shell(
        bin_dir, state_file, {"CYCLONEDDS_URI": f"file://{xml_path}"}
    )

    assert res.returncode == 0, res.stderr
    assert env_out["URI"] == "<unset>"
    assert env_out["LOCAL"] == "1"
    assert not ping_log.exists()
    assert "daemon stop" in ros2_log.read_text()


def test_online_interface_with_unreachable_peer_falls_back(tmp_path):
    xml_path = tmp_path / "unreachable.xml"
    _write_cyclonedds_xml(xml_path, ["lo"], ["127.0.0.1", "192.0.2.1"])
    bin_dir, ping_log, ros2_log = _install_stub_tools(tmp_path, ping_exit_code=1)
    state_file = tmp_path / "dds_state"

    res, env_out = _run_dds_shell(
        bin_dir, state_file, {"CYCLONEDDS_URI": f"file://{xml_path}"}
    )

    assert res.returncode == 0, res.stderr
    assert env_out["URI"] == "<unset>"
    assert env_out["LOCAL"] == "1"
    ping_text = ping_log.read_text()
    assert "192.0.2.1" in ping_text
    assert "127.0.0.1" not in ping_text
    assert "daemon stop" in ros2_log.read_text()


def test_online_interface_with_reachable_peer_preserves_env(tmp_path):
    xml_path = tmp_path / "online.xml"
    _write_cyclonedds_xml(xml_path, ["lo"], ["127.0.0.1", "192.168.123.161"])
    bin_dir, ping_log, ros2_log = _install_stub_tools(tmp_path, ping_exit_code=0)
    state_file = tmp_path / "dds_state"

    res, env_out = _run_dds_shell(
        bin_dir, state_file, {"CYCLONEDDS_URI": f"file://{xml_path}"}
    )

    assert res.returncode == 0, res.stderr
    assert env_out["URI"] == f"file://{xml_path}"
    assert env_out["LOCAL"] == "<unset>"
    assert "192.168.123.161" in ping_log.read_text()
    assert not ros2_log.exists()


def test_daemon_stop_only_on_mode_transitions(tmp_path):
    xml_offline = tmp_path / "offline.xml"
    xml_online = tmp_path / "online.xml"
    _write_cyclonedds_xml(xml_offline, ["g1_missing_nic0"], ["192.168.123.161"])
    _write_cyclonedds_xml(xml_online, ["lo"], ["192.168.123.161"])
    bin_dir, _ping_log, ros2_log = _install_stub_tools(tmp_path, ping_exit_code=0)
    state_file = tmp_path / "dds_state"

    _run_dds_shell(bin_dir, state_file, {"CYCLONEDDS_URI": f"file://{xml_offline}"})
    assert ros2_log.read_text().splitlines() == ["daemon stop"]

    _run_dds_shell(bin_dir, state_file, {"CYCLONEDDS_URI": f"file://{xml_offline}"})
    assert ros2_log.read_text().splitlines() == ["daemon stop"]

    _run_dds_shell(bin_dir, state_file, {"CYCLONEDDS_URI": f"file://{xml_online}"})
    assert ros2_log.read_text().splitlines() == ["daemon stop", "daemon stop"]


def test_unset_cyclonedds_uri_is_noop(tmp_path):
    bin_dir, ping_log, ros2_log = _install_stub_tools(tmp_path, ping_exit_code=1)
    state_file = tmp_path / "dds_state"

    res, env_out = _run_dds_shell(bin_dir, state_file, {})

    assert res.returncode == 0, res.stderr
    assert env_out["URI"] == "<unset>"
    assert env_out["LOCAL"] == "<unset>"
    assert not ping_log.exists()
    assert not ros2_log.exists()


def test_ros_humble_default_localhost_zero_switched_to_one_on_fallback(tmp_path):
    xml_path = tmp_path / "offline.xml"
    _write_cyclonedds_xml(xml_path, ["g1_missing_nic0"], ["192.168.123.161"])
    bin_dir, _ping_log, _ros2_log = _install_stub_tools(tmp_path, ping_exit_code=0)
    state_file = tmp_path / "dds_state"

    res, env_out = _run_dds_shell(
        bin_dir,
        state_file,
        {"CYCLONEDDS_URI": f"file://{xml_path}", "ROS_LOCALHOST_ONLY": "0"},
    )

    assert res.returncode == 0, res.stderr
    assert env_out["URI"] == "<unset>"
    assert env_out["LOCAL"] == "1"
