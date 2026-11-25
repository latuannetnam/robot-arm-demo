# SO-101 Eye-in-Hand Visual Servoing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an interactive CPU-only SO-101 eye-in-hand visual servoing pick-and-place lab in MuJoCo Studio (`studiod` Web Sidecar) with live hot-reload, RGB ray-plane localization, Hover-Plane IBVS, 5-DOF IK, collision-aware motion planning, and Dear ImGui/ImPlot telemetry.

**Architecture:** `scene_builder.py` attaches `robotstudio_so101` (from MuJoCo Menagerie) onto a procedural tabletop with a 5-geom hollow sorting tray, an optional `barrier_wall`, `overhead_cam`, `wrist_cam`, and two top-cap targets (`target_bar`, `target_cyl`). `vision_pipeline.py` segments top-cap colors in HSV on CPU and reuses `rgb_localization.py` + `ibvs.py`, while `arm_controller.py` drives a 5-DOF site IK + `motion_planner.py` trajectory state machine without ever reading target body poses; `sim_plugin.py` and `viewer_plugin.py` bridge simulation and Dear ImGui over `messages.py`.

**Tech Stack:** Python 3.12 (`C:\Users\latuan\.venvs\mujoco-studio`), `mujoco>=4.0.1` (`mujoco.studio`, `mujoco.Renderer`), `opencv-python-headless`, `scipy`, `numpy`, `pytest`, plus bundled robotics skill scripts (`rgb_localization.py`, `ibvs.py`, `motion_planner.py`, `studiod.py`).

**Spec:** [docs/superpowers/specs/2026-11-25-so101-visual-servoing-design.md](file:///c:/Users/latuan/Programming/robotics/robot-arm-demo/docs/superpowers/specs/2026-11-25-so101-visual-servoing-design.md)

## Global Constraints

- External Python 3.12 virtualenv at `C:\Users\latuan\.venvs\mujoco-studio` (`Scripts\python.exe`) with `mujoco>=4.0.1`, `opencv-python-headless`, `scipy`, `numpy`, `pytest`; never create `.venv` or runtime status files inside `c:\Users\latuan\Programming\robotics\robot-arm-demo`.
- Anti-cheat Sim-to-Real rule: `vision_pipeline.py` and `arm_controller.py` MUST NEVER read `target_bar` or `target_cyl` body/joint poses (`xpos`, `xquat`, `xmat`, freejoint `qpos`) from `MjData`; only `sim_plugin.py` may read true pose for `nudge`, `randomize`, and the display-only `true_loc_err_mm` telemetry meter.
- MuJoCo named access rule: Always use `model.body(name)`, `model.joint(name)`, `model.site(name)`, `model.camera(name)`, `data.joint(name)` — never `mj_name2id`, `model.name2id`, or `dm_control` patterns, and never `cat`/`head`/`tail` `motion_planner.py` or raw robot XMLs (introspect via `MjSpec`/`MjModel` APIs and `motion_planner.describe_robot`).
- Windows OpenGL thread affinity: Create, call `.render()`, and `.close()` `mujoco.Renderer` exclusively on the Simulation Thread inside `SimPlugin` (`offwidth=640`, `offheight=480`), rendering cameras at `12.5 Hz` (every 40 steps at `timestep=0.002 s`) and stepping control at `50 Hz` (every 10 steps).
- Studio hot-reload & ImGui safety: Never return `True` from `ExitEvent`; wrap every `imgui.Begin(...)` / `imgui.End()` and `BeginTable` / `EndTable` in `try...finally`; pass `so101.xml`, `scene_builder.py`, `vision_pipeline.py`, and `arm_controller.py` in `watch=[...]` of `self.handle.set_model`.

## Review Focus

1. Target contour clipped by `wrist_cam` image border (`< 4 px` margin) after a nudge → `vision_pipeline.estimate_target_pose_from_rgb` returns `status="LOST"` instead of a biased partial-contour center, and `VisualServoController` enters `RECOVER_RETRACT` (pinned in Task 3 & Task 4 tests).
2. `±180°` PCA principal-axis sign flip on `target_bar` across consecutive hover frames → `prev_yaw_rad` keeps `jaw_yaw_rad` continuous within `< 5°` across near-vertical orientations (pinned in Task 3 test).
3. `Randomize Scene` clobbered by `studiod` `DaemonSimPlugin` (`Priority.CRITICAL`) preserving old `qpos` across reload → `SimPlugin.on_post_model` overwrites target freejoint `qpos` when `randomize_requested=True` and leaves live `qpos` intact when `randomize_requested=False` (pinned in Task 5 test).
4. Grasp slip / empty jaw closure (object knocked out before jaws close) → `VisualServoController` checks actual `gripper` joint angle after the `0.45 s` close hold and transitions back to `LOCALIZE_COARSE` instead of executing an empty `LIFT_AND_PLACE` (pinned in Task 4 test).
5. `enable_barrier=True` toggled on → `RobotArmPlanner.plan_arm` routes from pick zone (`y >= 0.0 m`) over the `7.0 cm` barrier wall (`y = -0.055 m`) to tray (`y = -0.15 m`) with `min_clearance_m > 0.0` (pinned in Task 4 test).

## File Structure

- `assets/robotstudio_so101/` — Original `so101.xml` + `assets/*.stl` meshes from `google-deepmind/mujoco_menagerie`.
- `messages.py` — Frozen `@dataclass` messages (`SceneConfigSnapshot`, `ControllerCommandEvent`, `BakeEvent`, `VisionTelemetrySnapshot`) shared across `SimPlugin` and `ViewerPlugin`.
- `scene_builder.py` — Procedural `MjSpec` construction (table, lighting, 5-geom hollow tray, optional `barrier_wall`, top-cap targets, `overhead_cam`, `wrist_cam`, SO-101 attachment), spawn pose sampler, and model kinematics metadata extraction.
- `vision_pipeline.py` — Camera calibration extraction (`K`, OpenCV `T_world_cam`, `T_ee_cam`), `wrist_cam` jaw `roi_mask`, HSV top-cap segmentation, `rgb_localization` + `Ibvs` ray-plane pose estimation with border/lost checks, and RGB overlay drawing.
- `arm_controller.py` — 5-DOF damped least-squares site IK (`approach_dir_world=(0,0,-1)` + `jaw_yaw_rad`), `motion_planner.Scene3D` + `RobotArmPlanner` collision-free planning, and closed-loop `VisualServoController` FSM with retract recovery, mid-descent nudge re-servo, and slip check.
- `sim_plugin.py` — `SimPlugin` managing model lifecycle, `watch` reloads, `randomize_requested` handling, lazy Windows-safe `mujoco.Renderer`, `50 Hz` control / `12.5 Hz` vision loop, `nudge` perturbations, and `BakeEvent`.
- `viewer_plugin.py` — `ViewerPlugin` Dear ImGui / ImPlot panel (`SO-101 Visual Servoing Lab`) with `Wrist Cam | Overhead Cam` switcher, `viewer.upload_image` + `ImDrawList` fallback, telemetry/ground-truth table, error convergence plot, and action buttons.
- `tests/` — Unit, integration, AST anti-cheat, headless Studio, and full closed-loop rollout tests (`test_messages_and_assets.py`, `test_scene_builder.py`, `test_vision_pipeline.py`, `test_arm_controller.py`, `test_sim_plugin.py`, `test_viewer_plugin.py`).

---

### Task 1: Environment Bootstrap, Menagerie Assets & Shared `messages.py`

**Files:**
- Create: `.gitignore`
- Create: `assets/robotstudio_so101/so101.xml` (+ `assets/robotstudio_so101/assets/*.stl`)
- Create: `messages.py`
- Test: `tests/test_messages_and_assets.py`

**Interfaces:**
- Produces in `messages.py`:
  - `SceneConfigSnapshot(messages.Snapshot)`: `seed: int = 0`, `bar_scale: float = 1.0`, `cyl_scale: float = 1.0`, `enable_barrier: bool = False`, `active_cam: str = "wrist_cam"`
  - `ControllerCommandEvent(messages.Event)`: `action: Literal["pick_auto", "pick_bar", "pick_cyl", "nudge", "randomize", "stop", "reset"]`
  - `BakeEvent(messages.Event)`: no fields
  - `VisionTelemetrySnapshot(messages.Snapshot)`: `fsm_state: str = "IDLE"`, `target_name: str = ""`, `active_cam: str = "wrist_cam"`, `xy_err_mm: float = 0.0`, `yaw_err_deg: float = 0.0`, `anisotropy: float = 1.0`, `true_loc_err_mm: float = 0.0`, `servo_iter: int = 0`, `status_note: str = "Ready"`, `img_w: int = 0`, `img_h: int = 0`, `rgb_bytes: bytes = b""`, `contour_uv_flat: tuple[float, ...] = ()`, `crosshair_uv: tuple[float, float] | None = None`, `axis_uv: tuple[float, float, float, float] | None = None`, `err_history_xy: tuple[float, ...] = ()`, `err_history_yaw: tuple[float, ...] = ()`

- [ ] **Step 1: Initialize external venv, workspace git, and download `robotstudio_so101` assets**

Create `C:\Users\latuan\.venvs\mujoco-studio` with `uv venv` and install `mujoco>=4.0.1`, `opencv-python-headless`, `scipy`, `numpy`, `pytest` (`BypassSandbox: true` for network). Initialize git (`git init`) and `.gitignore` (`__pycache__/`, `.pytest_cache/`, `*.pyc`, `scene.xml`), then download `robotstudio_so101/so101.xml` and all referenced STL meshes from `https://github.com/google-deepmind/mujoco_menagerie` (`main` branch, `robotstudio_so101/` directory) into `assets/robotstudio_so101/`.
Verify: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -c "import mujoco, mujoco.studio, mujoco_studio_wasm, cv2, scipy; print(mujoco.__version__)"` prints `4.0.1` or higher.

- [ ] **Step 2: Write the failing test `tests/test_messages_and_assets.py`**

```python
import dataclasses
from pathlib import Path
import mujoco
from mujoco.studio import messages as mj_messages
import messages as user_messages

def test_so101_asset_compiles():
    xml = Path("assets/robotstudio_so101/so101.xml")
    assert xml.is_file()
    spec = mujoco.MjSpec.from_file(str(xml))
    model = spec.compile()
    assert model.njnt >= 6

def test_message_dataclasses_frozen_and_typed():
    cfg = user_messages.SceneConfigSnapshot(seed=3, enable_barrier=True, active_cam="overhead_cam")
    cmd = user_messages.ControllerCommandEvent(action="pick_auto")
    bake = user_messages.BakeEvent()
    tel = user_messages.VisionTelemetrySnapshot(fsm_state="IBVS_ALIGN", xy_err_mm=0.45)
    assert isinstance(cfg, mj_messages.Snapshot)
    assert isinstance(cmd, mj_messages.Event)
    assert isinstance(bake, mj_messages.Event)
    assert isinstance(tel, mj_messages.Snapshot)
    assert dataclasses.is_dataclass(cfg) and cfg.__dataclass_params__.frozen
```

- [ ] **Step 3: Run test to verify it fails**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_messages_and_assets.py -v`
Expected: `ModuleNotFoundError: No module named 'messages'` on `test_message_dataclasses_frozen_and_assets` (while `test_so101_asset_compiles` passes).

- [ ] **Step 4: Implement `messages.py`**

Define all four frozen `@dataclass(frozen=True)` classes listed in **Interfaces** inheriting from `mujoco.studio.messages.Snapshot` or `Event`, with the exact default values and field types above.

- [ ] **Step 5: Run test to verify it passes and commit**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_messages_and_assets.py -v`
Expected: `2 passed`.
Commit: `git add .gitignore assets/robotstudio_so101 messages.py tests/test_messages_and_assets.py && git commit -m "chore: bootstrap venv, SO-101 assets, and Studio messages"`

---

### Task 2: Procedural Tabletop Scene, Top-Cap Targets, Cameras & SO-101 Metadata

**Files:**
- Create: `scene_builder.py`
- Test: `tests/test_scene_builder.py`

**Interfaces:**
- Consumes: `assets/robotstudio_so101/so101.xml`, `Ibvs` from `C:\Users\latuan\.gemini\config\plugins\robotics\skills\visual-servoing\scripts\ibvs.py` (in test verification)
- Produces in `scene_builder.py`:
  - Constants: `SO101_XML_PATH: pathlib.Path`, `SO101_PREFIX = "so101_"`, `TRAY_CENTER_XY = (0.17, -0.15)`, `Z_TABLE = 0.0`, `BAR_TOP_Z = 0.020`, `CYL_TOP_Z = 0.030`, `GRIPPER_OPEN_CMD = 85.0`, `GRIPPER_CLOSED_CMD = 12.0`, `LOOK_POSE_ARM: np.ndarray` (5-element rad array keeping arm clear of `overhead_cam` central spawn zone)
  - `@dataclass(frozen=True) class RobotKinematicsMeta`: `arm_joint_names: tuple[str, ...]`, `arm_qpos_indices: tuple[int, ...]`, `arm_dof_indices: tuple[int, ...]`, `arm_actuator_names: tuple[str, ...]`, `q_min: np.ndarray`, `q_max: np.ndarray`, `gripper_joint_name: str`, `gripper_actuator_name: str`, `gripper_ctrl_range: tuple[float, float]`, `gripper_qpos_range: tuple[float, float]`, `ee_site_name: str`, `approach_axis_ee: np.ndarray`, `closing_axis_ee: np.ndarray`, `base_body_name: str`, `wrist_cam_name: str = "wrist_cam"`, `overhead_cam_name: str = "overhead_cam"`
  - `sample_spawn_poses(seed: int, bar_scale: float = 1.0, cyl_scale: float = 1.0) -> dict[str, tuple[np.ndarray, np.ndarray]]` — returns `{"target_bar": (pos3, quat_wxyz), "target_cyl": (pos3, quat_wxyz)}` with `x in [0.16, 0.25]`, `y in [0.00, 0.11]`, `0.16 <= hypot(x, y) <= 0.26`, separation `>= 0.065 m`.
  - `build_scene_spec(seed: int = 0, bar_scale: float = 1.0, cyl_scale: float = 1.0, enable_barrier: bool = False) -> tuple[mujoco.MjSpec, list[str]]` — returns `(spec, watch_paths)`.
  - `inspect_so101_meta(model: mujoco.MjModel) -> RobotKinematicsMeta` — discovers exact SO-101 site/joint/actuator indices and computes `approach_axis_ee` and `closing_axis_ee` via `mj_kinematics` using named access (`model.joint(...)`, `model.site(...)`, `model.body(...)`).
  - `gripper_cmd_to_ctrl(meta: RobotKinematicsMeta, cmd_0_100: float) -> float` and `gripper_qpos_to_cmd(meta: RobotKinematicsMeta, qpos_rad: float) -> float`.

- [ ] **Step 1: Introspect `so101.xml` structure via Python MjSpec API (no raw XML `cat`)**

Run a one-line `python -c` introspection using `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe` printing body names, joint names/ranges, site names, actuator names/ctrlranges, and fixed vs moving jaw bodies of `assets/robotstudio_so101/so101.xml` to know exact element names for `scene_builder.py` (including where to mount `wrist_cam` after `wrist_roll` and which site/offset represents the jaw midpoint).

- [ ] **Step 2: Write the failing test `tests/test_scene_builder.py`**

```python
import sys
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0, r"C:\Users\latuan\.gemini\config\plugins\robotics\skills\visual-servoing\scripts")
from ibvs import Ibvs
import scene_builder as sb

def test_scene_spec_options_cameras_tray_and_barrier():
    spec_no, watch = sb.build_scene_spec(seed=1, enable_barrier=False)
    assert str(sb.SO101_XML_PATH) in watch
    assert spec_no.visual.global_.offwidth == 640
    assert spec_no.visual.global_.offheight == 480
    assert spec_no.option.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m_no = spec_no.compile()
    assert m_no.camera("overhead_cam").id >= 0
    assert m_no.camera("wrist_cam").id >= 0
    # 5 tray geoms exist, no barrier geom
    for gname in ("tray_bottom", "tray_wall_n", "tray_wall_s", "tray_wall_e", "tray_wall_w"):
        assert m_no.geom(gname).id >= 0
    try:
        _ = m_no.geom("barrier_wall")
        assert False, "barrier_wall should not exist when enable_barrier=False"
    except KeyError:
        pass
    spec_yes, _ = sb.build_scene_spec(seed=1, enable_barrier=True)
    m_yes = spec_yes.compile()
    assert m_yes.geom("barrier_wall").id >= 0

def test_spawn_poses_and_wrist_cam_hover_geometry():
    for s in range(10):
        poses = sb.sample_spawn_poses(s)
        p_bar, _ = poses["target_bar"]
        p_cyl, _ = poses["target_cyl"]
        for p in (p_bar, p_cyl):
            assert 0.16 <= p[0] <= 0.25 and 0.00 <= p[1] <= 0.11
            assert 0.16 <= np.hypot(p[0], p[1]) <= 0.26
        assert np.linalg.norm(p_bar[:2] - p_cyl[:2]) >= 0.065

    spec, _ = sb.build_scene_spec(seed=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    meta = sb.inspect_so101_meta(m)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    r_cv = d.cam_xmat[m.camera(meta.wrist_cam_name).id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    t_wc = np.eye(4); t_wc[:3, :3] = r_cv; t_wc[:3, 3] = d.cam_xpos[m.camera(meta.wrist_cam_name).id]
    t_we = np.eye(4); t_we[:3, :3] = d.site_xmat[m.site(meta.ee_site_name).id].reshape(3, 3); t_we[:3, 3] = d.site_xpos[m.site(meta.ee_site_name).id]
    t_ec = np.linalg.inv(t_we) @ t_wc
    hover = Ibvs.principal_ray_hover_distance(t_ec, meta.approach_axis_ee)
    assert 0.08 <= hover["hover_distance_m"] <= 0.15
    assert hover["ray_axis_gap_m"] < 0.008
```

- [ ] **Step 3: Run test to verify it fails**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_scene_builder.py -v`
Expected: `ModuleNotFoundError: No module named 'scene_builder'`.

- [ ] **Step 4: Implement `scene_builder.py`**

Implement `scene_builder.py` cleanly:
- Configure `mjINT_IMPLICITFAST`, `mjCONE_ELLIPTIC`, `impratio=10.0`, `timestep=0.002`, `offwidth=640`, `offheight=480`, neutral light-gray textured tabletop at `z=0.0`, 5-box hollow tray at `(0.17, -0.15)`, optional `barrier_wall` (`pos=[0.18, -0.055, 0.035]`, `size=[0.065, 0.005, 0.035]`), `overhead_cam` at `[0.20, 0.0, 0.52]` (`fovy=50`), `target_bar` + `target_cyl` with dark matte base bodies + `1 mm` flush high-saturation top caps (`target_bar_cap` orange, `target_cyl_cap` cyan-green) and `condim=6` `freejoint`s.
- Attach `so101.xml` with `prefix="so101_"`, tune gripper pad contact (`condim=4`, high friction), add an `ee_site` (or verify/use existing jaw-center site) and mount `wrist_cam` on the fixed wrist/jaw body angled `~15–20°` toward `ee_site` so `Ibvs.principal_ray_hover_distance` returns `~0.10–0.12 m` and `LOOK_POSE_ARM` sits clear of `overhead_cam`'s view of `y >= 0.0`.
- Return `watch` list containing `str(SO101_XML_PATH)` and `str(pathlib.Path(__file__).resolve())`.

- [ ] **Step 5: Run test to verify it passes and commit**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_scene_builder.py -v`
Expected: `2 passed`.
Commit: `git add scene_builder.py tests/test_scene_builder.py && git commit -m "feat: add SO-101 procedural scene builder and camera geometry"`

---

### Task 3: CPU HSV Segmentation, Anti-Cheat Ray-Plane Localization & Debug Overlay

**Files:**
- Create: `vision_pipeline.py`
- Test: `tests/test_vision_pipeline.py`

**Interfaces:**
- Consumes: `RobotKinematicsMeta` from `scene_builder.py`; `ray_plane_contour_pose` from `rgb_localization.py`; `Ibvs` from `ibvs.py`
- Produces in `vision_pipeline.py`:
  - `TARGET_SPECS: dict[str, dict[str, Any]]` (HSV bounds and `top_z_m` offsets for `"target_bar"` and `"target_cyl"`)
  - `@dataclass(frozen=True) class CameraCalib`: `K: np.ndarray`, `fx_px: float`, `fy_px: float`, `cx_px: float`, `cy_px: float`, `T_world_cam: np.ndarray`, `T_ee_cam: np.ndarray`, `T_world_ee: np.ndarray`
  - `@dataclass(frozen=True) class VisionDetection`: `status: Literal["OK", "LOST"]`, `x_m: float = 0.0`, `y_m: float = 0.0`, `z_m: float = 0.0`, `yaw_rad: float = 0.0`, `anisotropy: float = 1.0`, `u_px: float = 0.0`, `v_px: float = 0.0`, `contour_uv: np.ndarray | None = None`, `crosshair_uv: tuple[float, float] | None = None`, `axis_uv: tuple[float, float, float, float] | None = None`, `reason: str = ""`
  - `compute_camera_calib(model: mujoco.MjModel, fk_data: mujoco.MjData, meta: RobotKinematicsMeta, cam_name: str, q_arm: np.ndarray, gripper_cmd: float, width: int, height: int) -> CameraCalib` (uses **only** `q_arm` + `gripper_cmd` via `mj_kinematics` + `mj_camlight` on private `fk_data` — never reads target poses)
  - `build_wrist_roi_mask(width: int, height: int, border_px: int = 4) -> np.ndarray` (masks out fixed jaw shroud pixels and outer margin)
  - `segment_target_hsv(rgb: np.ndarray, target_name: str) -> np.ndarray`
  - `estimate_target_pose_from_rgb(rgb: np.ndarray, target_name: str, calib: CameraCalib, z_plane_m: float, *, use_roi: bool = False, prev_yaw_rad: float | None = None, hover_dist_m: float | None = None, approach_axis_ee: np.ndarray | None = None, min_area_px: float = 80.0, border_margin_px: int = 4) -> VisionDetection`
  - `annotate_camera_frame(rgb: np.ndarray, det: VisionDetection) -> np.ndarray`

- [ ] **Step 1: Write the failing test `tests/test_vision_pipeline.py`**

Include tests for:
1. `test_overhead_and_wrist_localization_accuracy`: Render `overhead_cam` (`640×480`) and `wrist_cam` (`320×240`) from `scene_builder.build_scene_spec` using `mujoco.Renderer`, estimate both `target_bar` and `target_cyl` using `vision_pipeline.estimate_target_pose_from_rgb` (passing only `q_arm` to `compute_camera_calib`), verify `overhead_cam` error `< 2.5 mm`, `wrist_cam` at hover error `< 0.8 mm` and yaw error `< 2.0°` on `target_bar`, and `anisotropy >= 2.0` for `target_bar` vs `< 2.0` for `target_cyl`.
2. `test_border_clipped_contour_returns_lost` (**Review Focus #1**): Shift a synthetic mask within `2 px` of image border and verify `estimate_target_pose_from_rgb` returns `status == "LOST"`.
3. `test_pca_yaw_continuity_across_180_flip` (**Review Focus #2**): Pass two near-vertical rotated bar masks (`+88°` and `-89°`) sequentially with `prev_yaw_rad` and verify `abs((yaw2 - yaw1 + np.pi) % (2*np.pi) - np.pi) < np.deg2rad(5.0)`.
4. `test_vision_pipeline_anti_cheat_ast`: Parse `vision_pipeline.py` with Python `ast` and assert the string literals `"target_bar"`, `"target_cyl"`, `"free"`, and attributes `xpos`, `xquat`, `xmat` on target bodies are never accessed in `vision_pipeline.py`.

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_vision_pipeline.py -v`
Expected: `ModuleNotFoundError: No module named 'vision_pipeline'`.

- [ ] **Step 3: Implement `vision_pipeline.py`**

Implement `vision_pipeline.py` wrapping `rgb_localization.ray_plane_contour_pose` / `Ibvs.ray_plane_contour_pose` and `Ibvs.project_ee_point`, checking contour border proximity (`x < border_margin_px` or `x >= width - border_margin_px`, etc.) before returning `OK` vs `LOST`, and rendering clean OpenCV contour + crosshair + PCA axis overlays in `annotate_camera_frame`. (Tune `TARGET_SPECS` HSV bounds if needed during testing so both caps segment cleanly against the tabletop).

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_vision_pipeline.py -v`
Expected: `4 passed`.
Commit: `git add vision_pipeline.py tests/test_vision_pipeline.py && git commit -m "feat: add CPU HSV segmentation and ray-plane IBVS vision pipeline"`

---

### Task 4: 5-DOF Site IK, Collision-Aware Motion Planning & Visual Servoing FSM

**Files:**
- Create: `arm_controller.py`
- Test: `tests/test_arm_controller.py`

**Interfaces:**
- Consumes: `RobotKinematicsMeta`, `LOOK_POSE_ARM`, `TRAY_CENTER_XY`, `Z_TABLE`, `GRIPPER_OPEN_CMD`, `GRIPPER_CLOSED_CMD`, `gripper_cmd_to_ctrl`, `gripper_qpos_to_cmd` from `scene_builder.py`; `CameraCalib`, `VisionDetection`, `compute_camera_calib`, `estimate_target_pose_from_rgb` from `vision_pipeline.py`; `Ibvs` from `ibvs.py`; `motion_planner as mp` from `motion_planner.py`
- Produces in `arm_controller.py`:
  - `solve_so101_ik(model: mujoco.MjModel, fk_data: mujoco.MjData, meta: RobotKinematicsMeta, pos_world: Sequence[float], *, q_seed: np.ndarray, jaw_yaw_rad: float | None = None, q_posture: np.ndarray | None = None) -> np.ndarray`
  - `build_obstacle_scene_in_base(model: mujoco.MjModel, fk_data: mujoco.MjData, meta: RobotKinematicsMeta, *, enable_barrier: bool = False, include_tray_walls: bool = True) -> mp.Scene3D`
  - `class VisualServoController`:
    - `__init__(self, model: mujoco.MjModel, meta: RobotKinematicsMeta, *, enable_barrier: bool = False, bar_scale: float = 1.0, cyl_scale: float = 1.0)`
    - `start_pick(self, mode: Literal["pick_auto", "pick_bar", "pick_cyl"]) -> None`
    - `stop(self) -> None`
    - `reset(self) -> None`
    - `update_scene_flags(self, *, enable_barrier: bool, bar_scale: float, cyl_scale: float) -> None`
    - `needs_camera_frame(self) -> str | None` — returns `"overhead_cam"`, `"wrist_cam"`, or `None` depending on current FSM phase and `12.5 Hz` cadence
    - `step_vision(self, cam_name: str, rgb: np.ndarray, q_arm_meas: np.ndarray, gripper_cmd_meas: float) -> VisionDetection | None`
    - `step_control(self, q_arm_meas: np.ndarray, gripper_cmd_meas: float, dt_s: float) -> tuple[np.ndarray, float]` — returns `(q_arm_cmd_rad, gripper_cmd_0_100)` at `50 Hz`
    - Properties for telemetry: `fsm_state`, `current_target`, `last_xy_err_mm`, `last_yaw_err_deg`, `last_anisotropy`, `servo_iter`, `status_note`, `err_history_xy`, `err_history_yaw`, `last_detection`.

- [ ] **Step 1: Write the failing test `tests/test_arm_controller.py`**

Include tests for:
1. `test_so101_5dof_ik_topdown_and_yaw`: Solve IK across 6 tabletop & tray positions with varying `jaw_yaw_rad` values; assert FK site position error `< 1.5 mm`, approach axis dot `(0, 0, -1)` `> 0.995`, and joint limits respected.
2. `test_barrier_collision_free_planning` (**Review Focus #5**): Build obstacle scene with `enable_barrier=True`, plan from a pick pose (`y=+0.05`) to tray (`y=-0.15`) using `VisualServoController` / `RobotArmPlanner.plan_arm`, and verify `solved=True` and every trajectory waypoint has `min_clearance_m > 0.0` against the barrier wall.
3. `test_closed_loop_pick_and_place_rollout`: Step headless MuJoCo physics (`timestep=0.002`) with `mujoco.Renderer` feeding `VisualServoController` for `pick_auto` (`enable_barrier=True`) and verify both `target_bar` and `target_cyl` end inside the tray bounds (`hypot(x - 0.17, y + 0.15) < 0.055`, `z < 0.05`).
4. `test_lost_target_retract_and_grasp_slip_recovery` (**Review Focus #1 & #4**):
   - Feed `None` / clipped frames during `IBVS_ALIGN` and verify transition to `RECOVER_RETRACT` (+4 cm upward) and fallback to `LOCALIZE_COARSE` after 2 misses.
   - Simulate empty jaw closure (`gripper_cmd_meas < 14.0` after `0.45 s` close hold) and verify controller aborts lift and returns to `LOCALIZE_COARSE` rather than entering `LIFT_AND_PLACE`.
5. `test_arm_controller_anti_cheat_ast`: Verify via `ast` that `arm_controller.py` never accesses `"target_bar"`, `"target_cyl"`, `"free"`, or body `xpos`/`xquat`/`xmat`.

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_arm_controller.py -v`
Expected: `ModuleNotFoundError: No module named 'arm_controller'`.

- [ ] **Step 3: Implement `arm_controller.py`**

Implement `solve_so101_ik`, `build_obstacle_scene_in_base`, and `VisualServoController` matching the spec's exact FSM (`IDLE`, `LOCALIZE_COARSE`, `MOVE_TO_HOVER`, `IBVS_ALIGN`, `RECOVER_RETRACT`, `DESCEND_AND_GRASP`, `LIFT_AND_PLACE`):
- Use `Ibvs.principal_ray_hover_distance` to pick `h_hover`, damped `gain=0.65` in `IBVS_ALIGN` until `||e_xy|| < 1.0 mm` (and `|e_yaw| < 2.0°` when `anisotropy >= 2.0`) for 2 consecutive frames (max 10 iterations).
- Use `plan_cartesian_stroke` (`max_joint_vel_rad_s <= 0.5`) for descend/lift strokes; monitor mid-descent vision (`z_ee - z_obj >= 0.045 m`) and re-enter `IBVS_ALIGN` if `||e_xy|| > 3.0 mm`.
- Hold `0.45 s` after closing gripper (`GRIPPER_CLOSED_CMD = 12.0`); if measured gripper `< 14.0`, treat as slip and re-localize; otherwise lift `+0.10 m`, route via `plan_arm` over tray/barrier, lower, release (`0.45 s`), retract, and advance queue.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_arm_controller.py -v`
Expected: `5 passed`.
Commit: `git add arm_controller.py tests/test_arm_controller.py && git commit -m "feat: implement 5-DOF IK, collision planning, and visual servoing FSM"`

---

### Task 5: Simulation Thread Studio Plugin, Renderer Lifecycle & Hot-Reload Wiring

**Files:**
- Create: `sim_plugin.py`
- Test: `tests/test_sim_plugin.py`

**Interfaces:**
- Consumes: `messages.py`, `scene_builder.py`, `vision_pipeline.py`, `arm_controller.py`, `mujoco.studio.{messages,plugin}`
- Produces in `sim_plugin.py`:
  - `class SimPlugin(plugin.SimPlugin)`:
    - Handlers: `on_load_model(LoadModelEvent) -> bool`, `on_post_model(PostModelEvent) -> None`, `on_hot_reload(HotReloadEvent) -> None`, `on_scene_config(SceneConfigSnapshot) -> None`, `on_command(ControllerCommandEvent) -> None`, `on_bake(BakeEvent) -> None`, `on_pre_step(PreStepEvent) -> None`, `on_post_step(PostStepEvent) -> None`, `on_exit(ExitEvent) -> bool` (always closes `Renderer` and returns `False`).

- [ ] **Step 1: Write the failing test `tests/test_sim_plugin.py`**

Include tests using a lightweight mock `ViewerHandle` verifying:
1. `on_load_model` compiles spec, registers `watch` containing `so101.xml`, `scene_builder.py`, `vision_pipeline.py`, `arm_controller.py`, and returns `True`; returns `False` when `event.path` is non-empty.
2. `test_randomize_vs_preserve_in_post_model` (**Review Focus #3**): With `randomize_requested=True`, `on_post_model` moves `target_bar` and `target_cyl` freejoints to `sample_spawn_poses(seed)` and resets robot to `LOOK_POSE_ARM`; with `randomize_requested=False`, `on_post_model` preserves existing `data.qpos`.
3. `on_command("pick_bar")` + `on_command("nudge")` + stepping `PreStepEvent`/`PostStepEvent` creates lazy `mujoco.Renderer`, advances physics, emits `VisionTelemetrySnapshot` with non-empty `rgb_bytes` (`img_w`, `img_h`), and `on_exit` closes renderer and returns `False`.

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_sim_plugin.py -v`
Expected: `ModuleNotFoundError: No module named 'sim_plugin'`.

- [ ] **Step 3: Implement `sim_plugin.py`**

Implement `SimPlugin` with class-level hot-reload-safe state defaults, `importlib.reload(...)` for helper modules on `HotReloadEvent` + `LoadModelEvent`, `nudge` impulse/horizontal displacement (`2–4 cm` clamped inside spawn envelope) in `PreStepEvent`, ground-truth display-only error calculation (`true_loc_err_mm`) in `PostStepEvent`, and lazy thread-local `mujoco.Renderer` lifecycle.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_sim_plugin.py -v`
Expected: `3 passed`.
Commit: `git add sim_plugin.py tests/test_sim_plugin.py && git commit -m "feat: add SimPlugin with lazy Renderer, nudge, and hot-reload wiring"`

---

### Task 6: Dear ImGui / ImPlot Viewer Plugin & Live `studiod` Sidecar Verification

**Files:**
- Create: `viewer_plugin.py`
- Test: `tests/test_viewer_plugin.py`

**Interfaces:**
- Consumes: `messages.py`, `mujoco.studio.{messages,plugin}`, `mujoco.studio.app.plugins`
- Produces in `viewer_plugin.py`:
  - `class ViewerPlugin(plugin.ViewerPlugin)`:
    - Handlers: `on_telemetry(VisionTelemetrySnapshot) -> None`, `on_update(UpdateEvent) -> None` (uploads `rgb_bytes` via `viewer.upload_image` if present and compatible), `on_build_gui(BuildGuiEvent) -> None` (window `'SO-101 Visual Servoing Lab###SO101VisLabWindow'` with `Wrist Cam | Overhead Cam` toggle, camera preview + `ImDrawList` fallback overlay, telemetry `BeginTable`, ImPlot/fallback error convergence chart, `Auto Pick & Place`, `Pick Bar`, `Pick Cylinder`, `Nudge Object`, `Randomize Scene`, `Stop`, `Reset`, `Barrier Wall` checkbox, `Seed` / scale sliders, and `Bake to scene.xml`).

- [ ] **Step 1: Introspect `mujoco.studio` viewer image upload & ImPlot APIs in Python**

Run a short read-only `python -c` check via `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe` inspecting `viewer_protocol` / `WebViewer` / `app_plugins` for `upload_image` signature and `implot` availability so `viewer_plugin.py` uses exact verified APIs with zero guesswork.

- [ ] **Step 2: Write the failing test `tests/test_viewer_plugin.py`**

Include tests verifying:
1. `ViewerPlugin.on_telemetry` caches latest `VisionTelemetrySnapshot`.
2. Headless `studiod.py` smoke run: invoke `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe C:\Users\latuan\.gemini\config\plugins\robotics\skills\mujoco-studio-sidecar\scripts\studiod.py --workspace_dir=c:\Users\latuan\Programming\robotics\robot-arm-demo --runtime_dir=<tmp_path> --headless_test_steps=30 --no-scaffold` and assert exit code `0` and `<tmp_path>/status.json` shows `"ok": true` across `scene`, `messages`, `sim_plugin`, and `viewer_plugin`.

- [ ] **Step 3: Run test to verify it fails**

Run: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/test_viewer_plugin.py -v`
Expected: `ModuleNotFoundError: No module named 'viewer_plugin'` / `studiod` failure due to missing `viewer_plugin.py`.

- [ ] **Step 4: Implement `viewer_plugin.py`**

Implement `ViewerPlugin` following `mujoco-gui` standards (`build_gui` helper methods, `try...finally` wrapping `Begin`/`End` and `BeginTable`/`EndTable`, `###` semantic IDs, `TextUnformatted`, GPU image upload in `UpdateEvent` + `ImDrawList` fallback).

- [ ] **Step 5: Run full test suite & headless `studiod` smoke check, commit, and launch live `studiod` sidecar**

1. Run full suite: `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe -m pytest tests/ -v`
   Expected: all tests across `tests/test_*.py` pass (`0` failed, `0` skipped).
2. Commit: `git add viewer_plugin.py tests/test_viewer_plugin.py && git commit -m "feat: add ViewerPlugin Dear ImGui lab UI and headless studiod check"`
3. Launch live `studiod.py --workspace_dir=c:\Users\latuan\Programming\robotics\robot-arm-demo` (`IsDaemon: true`, `BypassSandbox: true`), inspect `status_file` / `http://127.0.0.1:<control_port>/_studio/status` to confirm `"ok": true`, and surface `[MuJoCo Studio](sidecar://robotics/mujoco_studio/)`.
