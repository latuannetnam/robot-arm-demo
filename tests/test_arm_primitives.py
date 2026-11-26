import numpy as np
import mujoco

import arm_controller as ac
import scene_builder as sb


def _init_sim(seed: int = 0, enable_barrier: bool = False):
    spec, _ = sb.build_scene_spec(seed=seed, enable_barrier=enable_barrier)
    model = spec.compile()
    data = mujoco.MjData(model)
    meta = sb.inspect_so101_meta(model)
    data.qpos[list(meta.arm_qpos_indices)] = sb.LOOK_POSE_ARM
    g0 = sb.gripper_cmd_to_ctrl(meta, sb.GRIPPER_OPEN_CMD)
    data.joint(meta.gripper_joint_name).qpos = g0
    for i, aname in enumerate(meta.arm_actuator_names):
        data.actuator(aname).ctrl = float(sb.LOOK_POSE_ARM[i])
    data.actuator(meta.gripper_actuator_name).ctrl = g0
    mujoco.mj_forward(model, data)
    ctrl = ac.VisualServoController(model, meta, enable_barrier=enable_barrier)
    return model, data, meta, ctrl


def _run_until_idle(model, data, meta, ctrl, max_steps: int = 8000):
    for step in range(max_steps):
        if step % 10 == 0:
            q_m = data.qpos[list(meta.arm_qpos_indices)].copy()
            g_m = sb.gripper_qpos_to_cmd(
                meta, float(data.joint(meta.gripper_joint_name).qpos[0])
            )
            q_c, g_c = ctrl.step_control(q_m, g_m, dt_s=0.02)
            for i, aname in enumerate(meta.arm_actuator_names):
                data.actuator(aname).ctrl = float(q_c[i])
            data.actuator(meta.gripper_actuator_name).ctrl = sb.gripper_cmd_to_ctrl(
                meta, g_c
            )
        mujoco.mj_step(model, data)
        if step >= 20 and not ctrl.is_busy():
            break


def test_workspace_bounds_and_ik_guards_fail_closed():
    _, _, _, ctrl = _init_sim(seed=0)

    ok, err, _ = ctrl.start_move_ee(0.03, 0.02, 0.08)
    assert not ok and err == "workspace_out_of_bounds"

    ok, err, _ = ctrl.start_move_ee(0.20, 0.0, 0.002)
    assert not ok and err == "workspace_out_of_bounds"

    ok, err, _ = ctrl.start_pick_at(0.18, -0.25)
    assert not ok and err == "workspace_out_of_bounds"

    ok, err, _ = ctrl.start_move_ee(0.20, 0.0, 0.14, jaw_yaw_deg=15.0, pitch="auto")
    assert not ok and err == "invalid_args"

    ok, err, _ = ctrl.start_move_ee(0.20, 0.0, 0.07, jaw_yaw_deg=10.0, pitch="free")
    assert not ok and err == "invalid_args"

    ok, err, _ = ctrl.start_move_ee(0.20, 0.0, 0.16, pitch="down")
    assert not ok and err == "ik_infeasible"


def test_move_ee_and_gripper_execute_and_clear_busy():
    model, data, meta, ctrl = _init_sim(seed=0)
    ok, err, _ = ctrl.start_move_ee(0.20, 0.04, 0.075, jaw_yaw_deg=0.0, pitch="auto")
    assert ok and err is None
    assert ctrl.is_busy() is True
    _run_until_idle(model, data, meta, ctrl, max_steps=4000)
    assert ctrl.is_busy() is False
    assert ctrl.last_action_ok is True
    assert ctrl.last_error_code is None
    ee = data.site(meta.ee_site_name).xpos
    assert np.linalg.norm(ee - np.array([0.20, 0.04, 0.075])) < 0.006

    ok, err, _ = ctrl.start_gripper(25.0)
    assert ok and err is None
    _run_until_idle(model, data, meta, ctrl, max_steps=1000)
    assert ctrl.is_busy() is False
    assert ctrl.last_action_ok is True
    g_meas = sb.gripper_qpos_to_cmd(
        meta, float(data.joint(meta.gripper_joint_name).qpos[0])
    )
    assert abs(g_meas - 25.0) < 5.0


def test_pick_at_and_place_at_over_barrier_and_empty_grasp_slip():
    model, data, meta, ctrl = _init_sim(seed=0, enable_barrier=True)
    bar_pos = data.body("target_bar").xpos.copy()
    bar_quat = data.body("target_bar").xquat.copy()
    bar_yaw = 2.0 * float(np.arctan2(bar_quat[3], bar_quat[0]))
    jaw_yaw_deg = float(np.rad2deg(bar_yaw + 0.5 * np.pi))

    ok, err, _ = ctrl.start_pick_at(
        float(bar_pos[0]), float(bar_pos[1]), z_grasp=0.014, jaw_yaw_deg=jaw_yaw_deg
    )
    assert ok and err is None
    _run_until_idle(model, data, meta, ctrl, max_steps=6000)
    assert ctrl.is_busy() is False
    assert ctrl.last_action_ok is True
    assert data.body("target_bar").xpos[2] > 0.08

    tx, ty = sb.TRAY_CENTER_XY
    ok, err, _ = ctrl.start_place_at(tx + 0.015, ty - 0.010, z_drop=0.032)
    assert ok and err is None
    _run_until_idle(model, data, meta, ctrl, max_steps=6000)
    assert ctrl.last_action_ok is True
    bar_end = data.body("target_bar").xpos
    assert abs(bar_end[0] - tx) < 0.052 and abs(bar_end[1] - ty) < 0.052
    assert bar_end[2] < 0.04

    # Empty patch -> single-shot grasp_slip without infinite retries
    ok, err, _ = ctrl.start_pick_at(0.18, -0.02, z_grasp=0.014)
    assert ok and err is None
    _run_until_idle(model, data, meta, ctrl, max_steps=6000)
    assert ctrl.is_busy() is False
    assert ctrl.last_action_ok is False
    assert ctrl.last_error_code == "grasp_slip"


def test_standalone_place_at_from_look_pose_avoids_tilted_wrist_drag():
    model, data, meta, ctrl = _init_sim(seed=0, enable_barrier=True)
    tx, ty = sb.TRAY_CENTER_XY
    ok, err, _ = ctrl.start_place_at(tx - 0.02, ty + 0.01, z_drop=0.032)
    assert ok and err is None
    _run_until_idle(model, data, meta, ctrl, max_steps=6000)
    assert ctrl.is_busy() is False
    assert ctrl.last_action_ok is True
    ee = data.site(meta.ee_site_name).xpos
    assert abs(ee[0] - (tx - 0.02)) < 0.012
    assert abs(ee[1] - (ty + 0.01)) < 0.012


def test_pick_named_is_busy_until_return_to_look_drains():
    model, data, meta, ctrl = _init_sim(seed=0, enable_barrier=False)
    ctrl.start_pick("pick_bar")
    # Force into tray release -> retracting -> _start_next_target() -> _plan_return_to_look()
    ctrl.fsm_state = "IDLE"
    assert ctrl._plan_return_to_look(sb.LOOK_POSE_ARM * 0.0 + np.array([0.8, -0.2, 0.2, 1.3, 0.0]))
    assert ctrl.has_pending_trajectory() is True
    assert ctrl.is_busy() is True
    _run_until_idle(model, data, meta, ctrl, max_steps=4000)
    assert ctrl.has_pending_trajectory() is False
    assert ctrl.is_busy() is False


def test_pick_at_is_not_hijacked_by_vision_ticks_during_descent():
    model, data, meta, ctrl = _init_sim(seed=0, enable_barrier=True)
    cyl_pos = data.body("target_cyl").xpos.copy()
    ok, err, _ = ctrl.start_pick_at(float(cyl_pos[0]), float(cyl_pos[1]), z_grasp=0.014)
    assert ok and err is None

    # Even in DESCEND_AND_GRASP with descending stage, pick_at must NOT request wrist_cam
    # or get hijacked into IBVS_ALIGN chasing target_bar.
    ren = mujoco.Renderer(model, height=240, width=320)
    try:
        for step in range(4500):
            if step % 10 == 0:
                q_m = data.qpos[list(meta.arm_qpos_indices)].copy()
                g_m = sb.gripper_qpos_to_cmd(
                    meta, float(data.joint(meta.gripper_joint_name).qpos[0])
                )
                q_c, g_c = ctrl.step_control(q_m, g_m, dt_s=0.02)
                for i, aname in enumerate(meta.arm_actuator_names):
                    data.actuator(aname).ctrl = float(q_c[i])
                data.actuator(meta.gripper_actuator_name).ctrl = sb.gripper_cmd_to_ctrl(
                    meta, g_c
                )
            mujoco.mj_step(model, data)
            if step % 40 == 0 and ctrl.fsm_state == "DESCEND_AND_GRASP":
                assert ctrl.needs_camera_frame() is None
                # Even if an external caller passes a wrist_cam frame while descending in pick_at,
                # step_vision must never switch fsm_state to IBVS_ALIGN.
                ren.update_scene(data, camera=meta.wrist_cam_name)
                rgb = ren.render().copy()
                q_m = data.qpos[list(meta.arm_qpos_indices)].copy()
                g_m = sb.gripper_qpos_to_cmd(
                    meta, float(data.joint(meta.gripper_joint_name).qpos[0])
                )
                ctrl.step_vision(meta.wrist_cam_name, rgb, q_m, g_m)
                assert ctrl.fsm_state != "IBVS_ALIGN"
                assert ctrl.current_target == ""
            if step >= 20 and not ctrl.is_busy():
                break
    finally:
        ren.close()

    assert ctrl.last_action_ok is True
    assert data.body("target_cyl").xpos[2] > 0.08


def _pump_with_vision(model, data, meta, ctrl, max_steps: int = 6000):
    ren = mujoco.Renderer(model, height=240, width=320)
    try:
        for step in range(max_steps):
            if step % 10 == 0:
                q_m = data.qpos[list(meta.arm_qpos_indices)].copy()
                g_m = sb.gripper_qpos_to_cmd(
                    meta, float(data.joint(meta.gripper_joint_name).qpos[0])
                )
                q_c, g_c = ctrl.step_control(q_m, g_m, dt_s=0.02)
                for i, aname in enumerate(meta.arm_actuator_names):
                    data.actuator(aname).ctrl = float(q_c[i])
                data.actuator(meta.gripper_actuator_name).ctrl = sb.gripper_cmd_to_ctrl(
                    meta, g_c
                )
            mujoco.mj_step(model, data)
            if step % 40 == 0:
                cam_req = ctrl.needs_camera_frame()
                if cam_req == meta.wrist_cam_name:
                    ren.update_scene(data, camera=meta.wrist_cam_name)
                    rgb = ren.render().copy()
                    q_m = data.qpos[list(meta.arm_qpos_indices)].copy()
                    g_m = sb.gripper_qpos_to_cmd(
                        meta, float(data.joint(meta.gripper_joint_name).qpos[0])
                    )
                    ctrl.step_vision(meta.wrist_cam_name, rgb, q_m, g_m)
            if step >= 20 and not ctrl.is_busy():
                break
    finally:
        ren.close()


def test_pick_at_refine_recovers_offset_on_upright_and_fallen_cylinder():
    # 1) Upright cylinder with coarse ±1.2–1.5 cm hint offset
    model, data, meta, ctrl = _init_sim(seed=0, enable_barrier=True)
    cyl_pos = data.body("target_cyl").xpos.copy()
    ok, err, _ = ctrl.start_pick_at(
        float(cyl_pos[0]) + 0.015, float(cyl_pos[1]) + 0.012, z_grasp=0.014, refine=True
    )
    assert ok and err is None
    _pump_with_vision(model, data, meta, ctrl, max_steps=6000)
    assert ctrl.last_action_ok is True
    assert data.body("target_cyl").xpos[2] > 0.08

    # 2) Tipped cylinder lying horizontally -> Tier 2 dark body refinement + perpendicular yaw
    model2, data2, meta2, ctrl2 = _init_sim(seed=0, enable_barrier=True)
    data2.joint("target_cyl_free").qpos[:3] = np.array([0.215, 0.025, 0.015], dtype=np.float64)
    data2.joint("target_cyl_free").qpos[3:7] = np.array(
        [np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0], dtype=np.float64
    )
    mujoco.mj_forward(model2, data2)
    ok2, err2, _ = ctrl2.start_pick_at(0.225, 0.017, z_grasp=0.014, refine=True)
    assert ok2 and err2 is None
    _pump_with_vision(model2, data2, meta2, ctrl2, max_steps=6000)
    assert ctrl2.last_action_ok is True
    assert data2.body("target_cyl").xpos[2] > 0.08
