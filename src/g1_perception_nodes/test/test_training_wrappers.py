"""Subprocess tests for portable yolo26s training wrapper and HPC A100 Slurm template."""

import os
from pathlib import Path
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TRAIN_SH = REPO_ROOT / "scripts" / "train_yolo26.sh"
SLURM_SCRIPT = REPO_ROOT / "scripts" / "train_yolo26_hpc_a100.slurm"


def _write_stub(bin_dir: Path, name: str, body: str = "exit 0\n") -> Path:
    path = bin_dir / name
    path.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + body,
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _make_yolo_stub(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log_path = tmp_path / "yolo_argv.log"
    _write_stub(
        bin_dir,
        "yolo",
        (
            f': > "{log_path}"\n'
            'for arg in "$@"; do\n'
            f'    printf "%s\\n" "$arg" >> "{log_path}"\n'
            "done\n"
            "exit 0\n"
        ),
    )
    return bin_dir, log_path


def _clean_env(bin_dir: Path, extra_env=None) -> dict:
    # Keep minimal PATH for bash coreutils while stripping host GPU tools unless stubbed
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "YOLO_",
                "SLURM_",
                "ROCM_",
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
            )
        )
    }
    env["PATH"] = f"{bin_dir}:/usr/local/bin:/usr/bin:/bin"
    if extra_env:
        env.update(extra_env)
    return env


def _parse_yolo_argv(argv):
    assert argv[:2] == ["detect", "train"], argv
    kv = {}
    for token in argv[2:]:
        assert "=" in token, f"Expected key=value arg for yolo CLI, got {token!r}"
        key, val = token.split("=", 1)
        kv[key] = val
    return kv


class TestTrainingWrapperShellSyntaxAndDirectives:
    """Verify bash syntax and Slurm template directives."""

    @pytest.mark.parametrize("script_path", [TRAIN_SH, SLURM_SCRIPT])
    def test_scripts_exist_and_pass_bash_syntax_check(self, script_path):
        assert script_path.is_file()
        res = subprocess.run(
            ["bash", "-n", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr

    def test_slurm_template_declares_a100_sbatch_directives(self):
        text = SLURM_SCRIPT.read_text(encoding="utf-8")
        assert "#SBATCH --job-name=g1-yolo26s-items" in text
        assert "#SBATCH --gres=gpu:a100:1" in text
        assert "#SBATCH --cpus-per-task=8" in text
        assert "#SBATCH --mem=32G" in text


class TestPortableTrainingWrapper:
    """Verify target/device resolution, tabletop defaults, overrides, and validation."""

    @pytest.mark.parametrize(
        "target,extra_env,expected_device",
        [
            ("cuda", {}, "0"),
            ("cuda", {"CUDA_VISIBLE_DEVICES": "0,1"}, "0,1"),
            ("rocm", {}, "0"),
            ("rocm", {"HIP_VISIBLE_DEVICES": "0,1"}, "0,1"),
            ("cpu", {}, "cpu"),
            ("slurm", {"CUDA_VISIBLE_DEVICES": "0,1"}, "0,1"),
            ("slurm", {"SLURM_GPUS_ON_NODE": "4"}, "0,1,2,3"),
            ("slurm", {"SLURM_GPUS_ON_NODE": "gpu:a100:2"}, "0,1"),
        ],
    )
    def test_consistent_yolo26s_tabletop_args_across_targets(
        self, tmp_path, target, extra_env, expected_device
    ):
        bin_dir, log_path = _make_yolo_stub(tmp_path)
        env = _clean_env(bin_dir, extra_env)

        res = subprocess.run(
            ["bash", str(TRAIN_SH), "--target", target],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr

        argv = log_path.read_text(encoding="utf-8").splitlines()
        kv = _parse_yolo_argv(argv)
        assert kv["model"] == "yolo26s.pt"
        assert kv["data"] == str(REPO_ROOT / "config" / "g1_items_dataset.yaml")
        assert kv["epochs"] == "100"
        assert kv["imgsz"] == "640"
        assert kv["batch"] == "16"
        assert kv["device"] == expected_device
        assert kv["patience"] == "25"
        assert kv["seed"] == "42"
        assert kv["close_mosaic"] == "10"
        assert kv["cos_lr"] == "true"
        assert kv["fliplr"] == "0.5"
        assert kv["flipud"] == "0.0"
        assert kv["hsv_h"] == "0.015"
        assert kv["hsv_s"] == "0.5"
        assert kv["hsv_v"] == "0.4"

    @pytest.mark.parametrize(
        "stub_tool,extra_env,expected_device",
        [
            (None, {"SLURM_JOB_ID": "4444", "CUDA_VISIBLE_DEVICES": "2,3"}, "0,1"),
            ("rocm-smi", {}, "0"),
            ("nvidia-smi", {}, "0"),
            (None, {}, "cpu"),
        ],
    )
    def test_auto_target_detection(
        self, tmp_path, stub_tool, extra_env, expected_device
    ):
        bin_dir, log_path = _make_yolo_stub(tmp_path)
        if stub_tool is not None:
            _write_stub(bin_dir, stub_tool)
        env = _clean_env(bin_dir, extra_env)

        res = subprocess.run(
            ["bash", str(TRAIN_SH), "--target", "auto"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        kv = _parse_yolo_argv(log_path.read_text(encoding="utf-8").splitlines())
        assert kv["device"] == expected_device

    def test_cli_overrides_env_passthrough_and_dry_run(self, tmp_path):
        bin_dir, log_path = _make_yolo_stub(tmp_path)
        custom_yaml = tmp_path / "custom.yaml"
        custom_yaml.write_text("nc: 4\nnames: {0: a}\n", encoding="utf-8")

        env = _clean_env(
            bin_dir,
            {
                "YOLO_EPOCHS": "50",
                "YOLO_BATCH": "8",
                "YOLO_DEVICE": "1",
            },
        )
        res = subprocess.run(
            [
                "bash",
                str(TRAIN_SH),
                "--target",
                "cuda",
                "--data",
                str(custom_yaml),
                "--epochs",
                "75",
                "--device",
                "0,1",
                "--",
                "cache=ram",
                "amp=false",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        argv = log_path.read_text(encoding="utf-8").splitlines()
        kv = _parse_yolo_argv(argv)
        assert kv["data"] == str(custom_yaml)
        assert kv["epochs"] == "75"
        assert kv["batch"] == "8"
        assert kv["device"] == "0,1"
        assert kv["cache"] == "ram"
        assert kv["amp"] == "false"

        # --dry-run must exit 0 without invoking yolo
        log_path.unlink()
        dry_res = subprocess.run(
            ["bash", str(TRAIN_SH), "--target", "rocm", "--dry-run"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry_res.returncode == 0, dry_res.stderr
        assert not log_path.exists()
        assert "detect train" in dry_res.stdout
        assert "model=yolo26s.pt" in dry_res.stdout

    @pytest.mark.parametrize(
        "bad_args",
        [
            ["--target", "tpu"],
            ["--data", "/nonexistent/dataset.yaml"],
            ["--epochs", "0"],
            ["--batch", "-4"],
            ["--cos-lr", "maybe"],
        ],
    )
    def test_rejects_invalid_arguments_before_running_yolo(self, tmp_path, bad_args):
        bin_dir, log_path = _make_yolo_stub(tmp_path)
        env = _clean_env(bin_dir)
        res = subprocess.run(
            ["bash", str(TRAIN_SH)] + bad_args,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        assert not log_path.exists()


class TestSlurmJobTemplateExecution:
    """Verify HPC A100 Slurm script delegates consistently to train_yolo26.sh."""

    def test_slurm_script_executes_training_with_slurm_env(self, tmp_path):
        bin_dir, log_path = _make_yolo_stub(tmp_path)
        env = _clean_env(
            bin_dir,
            {
                "YOLO_REPO_DIR": str(REPO_ROOT),
                "SLURM_JOB_ID": "98765",
                "SLURM_CPUS_PER_TASK": "8",
                "CUDA_VISIBLE_DEVICES": "0,1",
            },
        )
        res = subprocess.run(
            ["bash", str(SLURM_SCRIPT), "--epochs", "120"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr

        kv = _parse_yolo_argv(log_path.read_text(encoding="utf-8").splitlines())
        assert kv["model"] == "yolo26s.pt"
        assert kv["epochs"] == "120"
        assert kv["batch"] == "32"
        assert kv["workers"] == "8"
        assert kv["device"] == "0,1"
        assert kv["name"] == "g1_items_yolo26s_hpc_98765"
