from pathlib import Path
import numpy as np
import mujoco
from mujoco.studio import messages as mj_messages
import pytest

import messages as user_messages
import scene_builder as sb
import sim_plugin as sp


@pytest.fixture(autouse=True)
def _disable_bridge_for_unit_tests(monkeypatch):
    monkeypatch.setenv("SO101_DISABLE_BRIDGE", "1")


class _MockHandle:
    def __init__(self) -> None:
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.watch: list[str] = []
        self.sent_to_viewer: list[object] = []
        self.dispatched: list[object] = []
        self.reload_count = 0

    def set_model(self, spec: mujoco.MjSpec, watch=None) -> None:
        self.watch = list(watch or [])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def send_to_viewer(self, msg: object) -> None:
        self.sent_to_viewer.append(msg)

    def reload(self) -> None:
        self.reload_count += 1

    def dispatch(self, evt: object) -> None:
        self.dispatched.append(evt)


def _bind_plugin() -> tuple[sp.SimPlugin, _MockHandle]:
    plug = sp.SimPlugin()
    handle = _MockHandle()
    plug.handle = handle
    return plug, handle


def test_sim_plugin_load_model_watch_and_path_guard():
    plug, handle = _bind_plugin()
    assert plug.on_load_model(mj_messages.LoadModelEvent(path="scene.xml")) is False
    assert plug.on_load_model(mj_messages.LoadModelEvent(path="")) is True
    watch_names = {Path(p).name for p in handle.watch}
    assert {
        "so101.xml",
        "scene_builder.py",
        "vision_pipeline.py",
        "arm_controller.py",
    }.issubset(watch_names)


def test_randomize_vs_preserve_in_post_model():
    plug, handle = _bind_plugin()
    plug.on_load_model(mj_messages.LoadModelEvent(path=""))
    model, data = handle.model, handle.data
    assert model is not None and data is not None

    # Set custom state before hot-reload without randomize
    custom_bar_xy = np.array([0.22, 0.09, 0.01])
    data.joint("target_bar_free").qpos[:3] = custom_bar_xy
    meta = sb.inspect_so101_meta(model)
    data.qpos[list(meta.arm_qpos_indices)] = np.zeros(5)
    mujoco.mj_forward(model, data)

    plug.randomize_requested = False
    plug.on_post_model(mj_messages.PostModelEvent(model=model, data=data, path=""))
    assert np.allclose(data.joint("target_bar_free").qpos[:2], custom_bar_xy[:2])
    assert np.allclose(data.qpos[list(meta.arm_qpos_indices)], np.zeros(5))

    # Trigger randomize -> PostModelEvent must apply fresh spawn poses & LOOK_POSE_ARM
    plug.on_scene_config(user_messages.SceneConfigSnapshot(seed=7))
    plug.on_command(user_messages.ControllerCommandEvent(action="randomize"))
    assert handle.reload_count >= 1
    plug.on_load_model(mj_messages.LoadModelEvent(path=""))
    model2, data2 = handle.model, handle.data
    # Simulate DaemonSimPlugin preserving old pose before SimPlugin.on_post_model
    data2.joint("target_bar_free").qpos[:3] = custom_bar_xy
    plug.on_post_model(mj_messages.PostModelEvent(model=model2, data=data2, path=""))
    expected = sb.sample_spawn_poses(seed=7)["target_bar"][0]
    assert np.allclose(data2.joint("target_bar_free").qpos[:2], expected[:2])
    assert np.allclose(
        data2.qpos[list(sb.inspect_so101_meta(model2).arm_qpos_indices)],
        sb.LOOK_POSE_ARM,
    )


def test_sim_plugin_steps_renderer_nudge_bake_and_exit(tmp_path, monkeypatch):
    plug, handle = _bind_plugin()
    plug.on_load_model(mj_messages.LoadModelEvent(path=""))
    model, data = handle.model, handle.data
    assert model is not None and data is not None
    plug.on_post_model(mj_messages.PostModelEvent(model=model, data=data, path=""))

    plug.on_command(user_messages.ControllerCommandEvent(action="pick_bar"))
    for _ in range(85):
        plug.on_pre_step(mj_messages.PreStepEvent(model=model, data=data))
        mujoco.mj_step(model, data)
        plug.on_post_step(mj_messages.PostStepEvent(model=model, data=data))

    tels = [
        m
        for m in handle.sent_to_viewer
        if isinstance(m, user_messages.VisionTelemetrySnapshot)
    ]
    assert len(tels) >= 2
    last_tel = tels[-1]
    assert last_tel.img_w == 320 and last_tel.img_h == 240
    assert len(last_tel.rgb_bytes) == 320 * 240 * 3
    assert last_tel.fsm_state != "IDLE"

    bar_before = data.body("target_bar").xpos[:2].copy()
    plug.on_command(user_messages.ControllerCommandEvent(action="nudge"))
    plug.on_pre_step(mj_messages.PreStepEvent(model=model, data=data))
    mujoco.mj_forward(model, data)
    bar_after = data.body("target_bar").xpos[:2].copy()
    disp = float(np.linalg.norm(bar_after - bar_before))
    assert 0.015 <= disp <= 0.055
    assert 0.155 <= bar_after[0] <= 0.255 and -0.02 <= bar_after[1] <= 0.12

    bake_path = tmp_path / "scene.xml"
    monkeypatch.setattr(sp, "SCENE_XML", str(bake_path))
    plug.on_bake(user_messages.BakeEvent())
    assert bake_path.is_file()
    assert any(
        isinstance(e, mj_messages.LoadModelEvent) and e.path == str(bake_path)
        for e in handle.dispatched
    )

    assert plug.on_exit(mj_messages.ExitEvent()) is False
    assert plug._renderers == {}


def test_post_model_preserves_controller_cmd_when_not_randomized():
    plug, handle = _bind_plugin()
    plug.on_load_model(mj_messages.LoadModelEvent(path=""))
    model, data = handle.model, handle.data
    assert model is not None and data is not None
    meta = sb.inspect_so101_meta(model)

    q_custom = np.array([0.15, -0.30, 0.70, 1.05, 0.20], dtype=np.float64)
    data.qpos[list(meta.arm_qpos_indices)] = q_custom
    data.joint(meta.gripper_joint_name).qpos = sb.gripper_cmd_to_ctrl(meta, 35.0)
    mujoco.mj_forward(model, data)

    plug.randomize_requested = False
    plug.on_post_model(mj_messages.PostModelEvent(model=model, data=data, path=""))
    assert plug.controller is not None
    assert np.allclose(plug.controller._q_cmd, q_custom, atol=1e-6)
    assert abs(plug.controller._g_cmd - 35.0) < 1e-3

    plug.on_pre_step(mj_messages.PreStepEvent(model=model, data=data))
    ctrl_out = np.array(
        [float(data.actuator(a).ctrl[0]) for a in meta.arm_actuator_names]
    )
    assert np.allclose(ctrl_out, q_custom, atol=1e-6)


def test_default_overhead_cam_and_instant_switch_preview():
    plug, handle = _bind_plugin()
    assert plug.active_cam == "overhead_cam"

    plug.on_load_model(mj_messages.LoadModelEvent(path=""))
    model, data = handle.model, handle.data
    assert model is not None and data is not None
    plug.on_post_model(mj_messages.PostModelEvent(model=model, data=data, path=""))

    # First post-step immediately emits overhead_cam preview without waiting 40 steps
    plug.on_post_step(mj_messages.PostStepEvent(model=model, data=data))
    tels = [
        m
        for m in handle.sent_to_viewer
        if isinstance(m, user_messages.VisionTelemetrySnapshot)
    ]
    assert len(tels) == 1
    assert tels[-1].active_cam == "overhead_cam"

    # Switching camera triggers preview on the very next step (step 2 % 40 != 0)
    plug.on_scene_config(user_messages.SceneConfigSnapshot(active_cam="wrist_cam"))
    plug.on_post_step(mj_messages.PostStepEvent(model=model, data=data))
    tels = [
        m
        for m in handle.sent_to_viewer
        if isinstance(m, user_messages.VisionTelemetrySnapshot)
    ]
    assert len(tels) == 2
    assert tels[-1].active_cam == "wrist_cam"
    assert plug.on_exit(mj_messages.ExitEvent()) is False


def test_pick_named_nowait_reports_planning_failure(monkeypatch):
    plug, handle = _bind_plugin()
    plug.on_load_model(mj_messages.LoadModelEvent(path=""))
    model, data = handle.model, handle.data
    assert model is not None and data is not None
    plug.on_post_model(mj_messages.PostModelEvent(model=model, data=data, path=""))
    assert plug.controller is not None

    monkeypatch.setattr(
        plug.controller,
        "plan_safe_move",
        lambda *a, **kw: {"solved": False, "waypoints": np.empty((0, 5)), "q_trajectory": np.empty((0, 5))},
    )
    status, res, _ = plug.execute_bridge_command(
        "pick_named", {"target": "bar", "wait": False}, bridge=None
    )
    assert status == 400
    assert res["ok"] is False
    assert res["error_code"] == "planning_failed"
    assert plug.on_exit(mj_messages.ExitEvent()) is False
