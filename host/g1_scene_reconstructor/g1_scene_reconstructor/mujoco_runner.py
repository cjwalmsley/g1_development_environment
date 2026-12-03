"""Headless and interactive MuJoCo scene runner with belt drive and RGB-D rendering."""

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Optional, Tuple

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from g1_scene_reconstructor.mujoco_export import (
    CONVEYOR_BELT_ACTUATOR_NAME,
    CONVEYOR_BELT_JOINT_NAME,
    CUSTOM_BELT_SPEED_NAME,
    CUSTOM_CAMERA_RES_NAME,
    D435_CAMERA_NAME,
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
)


@dataclass
class RgbdRenderFrame:
    """Rendered RGB image and metric depth buffer from a MuJoCo camera."""

    rgb: np.ndarray
    depth_m: np.ndarray
    sim_time_s: float
    camera_name: str


@dataclass(frozen=True)
class BeltDriveState:
    """Resolved MuJoCo handles and motion parameters for the conveyor belt."""

    joint_id: int
    qpos_adr: int
    qvel_adr: int
    actuator_id: int
    speed_mps: float


def resolve_scene_xml_path(scene_path: Path | str) -> Path:
    """Resolve either a scene.xml file or a reconstructed scene directory."""
    candidate = Path(scene_path)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        nested = candidate / "mujoco" / "scene.xml"
        if nested.is_file():
            return nested
        direct = candidate / "scene.xml"
        if direct.is_file():
            return direct
    raise FileNotFoundError(
        f"Could not find MuJoCo scene.xml at {candidate} or {candidate / 'mujoco'}"
    )


def _read_custom_numeric(model: mujoco.MjModel, name: str) -> Optional[np.ndarray]:
    num_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, name)
    if num_id < 0:
        return None
    adr = int(model.numeric_adr[num_id])
    size = int(model.numeric_size[num_id])
    return np.asarray(model.numeric_data[adr : adr + size], dtype=np.float64).copy()


class MujocoSceneRunner:
    """Load, step, drive conveyor motion, and render RGB-D for an exported scene."""

    def __init__(
        self,
        scene_path: Path | str,
        *,
        belt_speed_mps: Optional[float] = None,
        camera_name: str = D435_CAMERA_NAME,
        camera_width: Optional[int] = None,
        camera_height: Optional[int] = None,
    ) -> None:
        """Initialize MuJoCo model/data at the home keyframe."""
        self.scene_xml_path = resolve_scene_xml_path(scene_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_xml_path))
        self.data = mujoco.MjData(self.model)

        home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if home_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, home_id)
        mujoco.mj_forward(self.model, self.data)

        self.camera_name = str(camera_name)
        res_num = _read_custom_numeric(self.model, CUSTOM_CAMERA_RES_NAME)
        default_w = (
            int(round(float(res_num[0])))
            if res_num is not None and len(res_num) >= 2
            else DEFAULT_CAMERA_WIDTH
        )
        default_h = (
            int(round(float(res_num[1])))
            if res_num is not None and len(res_num) >= 2
            else DEFAULT_CAMERA_HEIGHT
        )
        self.camera_width = int(camera_width if camera_width is not None else default_w)
        self.camera_height = int(
            camera_height if camera_height is not None else default_h
        )
        self._renderer: Optional[mujoco.Renderer] = None
        self.belt_state = self._resolve_belt_state(belt_speed_mps)

    def _resolve_belt_state(
        self, belt_speed_override: Optional[float]
    ) -> Optional[BeltDriveState]:
        joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, CONVEYOR_BELT_JOINT_NAME
        )
        act_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, CONVEYOR_BELT_ACTUATOR_NAME
        )
        if joint_id < 0 or act_id < 0:
            return None

        if belt_speed_override is not None:
            speed = float(belt_speed_override)
        else:
            speed_num = _read_custom_numeric(self.model, CUSTOM_BELT_SPEED_NAME)
            speed = (
                float(speed_num[0])
                if speed_num is not None and len(speed_num) >= 1
                else 0.0
            )

        return BeltDriveState(
            joint_id=int(joint_id),
            qpos_adr=int(self.model.jnt_qposadr[joint_id]),
            qvel_adr=int(self.model.jnt_dofadr[joint_id]),
            actuator_id=int(act_id),
            speed_mps=speed,
        )

    def __enter__(self) -> "MujocoSceneRunner":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Release offscreen OpenGL renderer resources if allocated."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def apply_belt_drive(self) -> None:
        """Hold conveyor geom centered while imparting steady tangential velocity."""
        if self.belt_state is None:
            return
        self.data.qpos[self.belt_state.qpos_adr] = 0.0
        self.data.qvel[self.belt_state.qvel_adr] = self.belt_state.speed_mps
        self.data.ctrl[self.belt_state.actuator_id] = self.belt_state.speed_mps

    def step(self, n_steps: int = 1) -> None:
        """Advance simulation by n_steps with conveyor belt drive active."""
        for _ in range(int(n_steps)):
            self.apply_belt_drive()
            mujoco.mj_step(self.model, self.data)

    def step_duration(self, duration_s: float) -> int:
        """Advance simulation by at least duration_s seconds of sim time."""
        if duration_s <= 0.0:
            return 0
        dt = float(self.model.opt.timestep)
        n_steps = max(1, int(math.ceil(float(duration_s) / dt)))
        self.step(n_steps)
        return n_steps

    def _get_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.camera_height, width=self.camera_width
            )
        return self._renderer

    def render_rgbd(self, camera_name: Optional[str] = None) -> RgbdRenderFrame:
        """Render RGB (uint8) and metric depth (float32 meters) from camera."""
        cam = camera_name or self.camera_name
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        if cam_id < 0:
            raise ValueError(f"Camera '{cam}' not found in {self.scene_xml_path}")

        mujoco.mj_forward(self.model, self.data)
        renderer = self._get_renderer()
        renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera=cam)
        rgb = np.asarray(renderer.render(), dtype=np.uint8).copy()

        renderer.enable_depth_rendering()
        renderer.update_scene(self.data, camera=cam)
        depth_m = np.asarray(renderer.render(), dtype=np.float32).copy()
        renderer.disable_depth_rendering()

        return RgbdRenderFrame(
            rgb=rgb,
            depth_m=depth_m,
            sim_time_s=float(self.data.time),
            camera_name=cam,
        )

    def run_interactive(
        self,
        *,
        duration_s: Optional[float] = None,
        realtime: bool = True,
        render_hz: float = 60.0,
    ) -> int:
        """Open interactive mujoco.viewer window and step simulation until closed."""
        if render_hz <= 0.0:
            raise ValueError(f"render_hz must be positive, got {render_hz}")
        dt = float(self.model.opt.timestep)
        steps_per_frame = max(1, int(round((1.0 / float(render_hz)) / dt)))
        steps_taken = 0
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running():
                frame_start = time.perf_counter()
                steps_this_frame = 0
                done = False
                with viewer.lock():
                    for _ in range(steps_per_frame):
                        if duration_s is not None and float(self.data.time) >= float(
                            duration_s
                        ):
                            done = True
                            break
                        self.step(1)
                        steps_this_frame += 1
                steps_taken += steps_this_frame
                if steps_this_frame > 0:
                    viewer.sync()
                if done:
                    break
                if realtime:
                    remaining = (steps_this_frame * dt) - (
                        time.perf_counter() - frame_start
                    )
                    time.sleep(remaining if remaining > 0.0 else 0.001)
        return steps_taken


def save_rgbd_frame(
    frame: RgbdRenderFrame, output_dir: Path | str
) -> Tuple[Path, Path]:
    """Write rendered rgb.png and depth_m.npy into output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = out_dir / "rgb.png"
    depth_path = out_dir / "depth_m.npy"
    bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(rgb_path), bgr):
        raise IOError(f"Failed to write RGB image to {rgb_path}")
    np.save(depth_path, frame.depth_m.astype(np.float32))
    return rgb_path, depth_path


def run_mujoco_scene(
    scene_path: Path | str,
    *,
    headless: bool = False,
    duration_s: Optional[float] = None,
    belt_speed_mps: Optional[float] = None,
    render_output_dir: Optional[Path | str] = None,
    camera_name: str = D435_CAMERA_NAME,
) -> Optional[RgbdRenderFrame]:
    """Run an exported MuJoCo scene in headless or interactive viewer mode."""
    with MujocoSceneRunner(
        scene_path,
        belt_speed_mps=belt_speed_mps,
        camera_name=camera_name,
    ) as runner:
        if headless:
            run_dur = float(duration_s) if duration_s is not None else 1.0
            runner.step_duration(run_dur)
            frame = runner.render_rgbd(camera_name=camera_name)
            if render_output_dir is not None:
                save_rgbd_frame(frame, render_output_dir)
            return frame

        runner.run_interactive(duration_s=duration_s, realtime=True)
        if render_output_dir is not None:
            frame = runner.render_rgbd(camera_name=camera_name)
            save_rgbd_frame(frame, render_output_dir)
            return frame
        return None
