import ast
from pathlib import Path
import numpy as np
import mujoco

import arm_controller as ac
import scene_builder as sb


def test_so101_5dof_ik_topdown_and_yaw():
    spec, _ = sb.build_scene_spec(seed=0)
    model = spec.compile()
    fk_data = mujoco.MjData(model)
    meta = sb.inspect_so101_meta(model)

    targets = [
        (np.array([0.17, 0.02, 0.020]), 0.0),
        (np.array([0.23, 0.08, 0.020]), 0.75),
        (np.array([0.20, 0.04, 0.075]), -0.8),
        (np.array([0.17, -0.15, 0.055]), 0.4),
        (np.array([0.17, -0.15, 0.078]), 0.0),
        (np.array([0.18, 0.00, 0.030]), 1.2),
    ]
    for pos_w, yaw_rad in targets:
        q = ac.solve_so101_ik(
            model,
            fk_data,
            meta,
            pos_w,
            q_seed=sb.LOOK_POSE_ARM,
            jaw_yaw_rad=yaw_rad,
            q_posture=sb.LOOK_POSE_ARM,
        )
        assert np.all(q >= meta.q_min - 1e-6)
        assert np.all(q <= meta.q_max + 1e-6)
        fk_data.qpos[:] = model.qpos0
        fk_data.qpos[list(meta.arm_qpos_indices)] = q
        mujoco.mj_kinematics(model, fk_data)
        p_ee = fk_data.site(meta.ee_site_name).xpos
        r_ee = fk_data.site(meta.ee_site_name).xmat.reshape(3, 3)
        assert np.linalg.norm(p_ee - pos_w) < 0.0015
        approach_world = r_ee @ meta.approach_axis_ee
        assert float(np.dot(approach_world, np.array([0.0, 0.0, -1.0]))) > 0.995


def test_barrier_collision_free_planning():
    spec, _ = sb.build_scene_spec(seed=0, enable_barrier=True)
    model = spec.compile()
    fk_data = mujoco.MjData(model)
    meta = sb.inspect_so101_meta(model)

    q_start = ac.solve_so101_ik(
        model,
        fk_data,
        meta,
        np.array([0.20, 0.06, 0.075]),
        q_seed=sb.LOOK_POSE_ARM,
    )
    q_goal = ac.solve_so101_ik(
        model,
        fk_data,
        meta,
        np.array([0.17, -0.15, 0.078]),
        q_seed=q_start,
    )
    scene3d = ac.build_obstacle_scene_in_base(
        model, fk_data, meta, enable_barrier=True
    )
    ctrl = ac.VisualServoController(model, meta, enable_barrier=True)
    res = ctrl.plan_safe_move(scene3d, q_start, q_goal)
    assert res["solved"] is True
    traj = res["q_trajectory"]
    assert len(traj) >= 5
    for wp in traj:
        chk = ctrl.planner.check_arm_config(scene3d, wp)
        assert chk["min_clearance_m"] > 0.0


def test_closed_loop_pick_and_place_rollout():
    spec, _ = sb.build_scene_spec(seed=2, enable_barrier=True)
    model = spec.compile()
    data = mujoco.MjData(model)
    meta = sb.inspect_so101_meta(model)

    data.qpos[list(meta.arm_qpos_indices)] = sb.LOOK_POSE_ARM
    grip_ctrl = sb.gripper_cmd_to_ctrl(meta, sb.GRIPPER_OPEN_CMD)
    data.joint(meta.gripper_joint_name).qpos = grip_ctrl
    for i, aname in enumerate(meta.arm_actuator_names):
        data.actuator(aname).ctrl = sb.LOOK_POSE_ARM[i]
    data.actuator(meta.gripper_actuator_name).ctrl = grip_ctrl
    mujoco.mj_forward(model, data)

    ctrl = ac.VisualServoController(model, meta, enable_barrier=True)
    ctrl.start_pick("pick_auto")

    with (
        mujoco.Renderer(model, height=480, width=640) as r_oh,
        mujoco.Renderer(model, height=240, width=320) as r_wr,
    ):
        for step in range(30000):
            q_meas = data.qpos[list(meta.arm_qpos_indices)].copy()
            g_meas = sb.gripper_qpos_to_cmd(
                meta, float(data.joint(meta.gripper_joint_name).qpos[0])
            )
            if step % 40 == 0:
                cam_req = ctrl.needs_camera_frame()
                if cam_req == meta.overhead_cam_name:
                    r_oh.update_scene(data, camera=meta.overhead_cam_name)
                    ctrl.step_vision(
                        cam_req, r_oh.render().copy(), q_meas, g_meas
                    )
                elif cam_req == meta.wrist_cam_name:
                    r_wr.update_scene(data, camera=meta.wrist_cam_name)
                    ctrl.step_vision(
                        cam_req, r_wr.render().copy(), q_meas, g_meas
                    )

            if step % 10 == 0:
                q_cmd, g_cmd = ctrl.step_control(q_meas, g_meas, dt_s=0.02)
                for i, aname in enumerate(meta.arm_actuator_names):
                    data.actuator(aname).ctrl = float(q_cmd[i])
                data.actuator(meta.gripper_actuator_name).ctrl = sb.gripper_cmd_to_ctrl(
                    meta, g_cmd
                )

            mujoco.mj_step(model, data)
            if ctrl.fsm_state == "IDLE" and step > 200:
                break

    assert ctrl.fsm_state == "IDLE"
    tx, ty = sb.TRAY_CENTER_XY
    for name in ("target_bar", "target_cyl"):
        pos = data.body(name).xpos
        assert np.hypot(pos[0] - tx, pos[1] - ty) < 0.055, f"{name} pos={pos}"
        assert pos[2] < 0.05


def test_lost_target_retract_and_grasp_slip_recovery():
    spec, _ = sb.build_scene_spec(seed=0)
    model = spec.compile()
    meta = sb.inspect_so101_meta(model)
    fk_data = mujoco.MjData(model)

    ctrl = ac.VisualServoController(model, meta)
    blank = np.full((240, 320, 3), 200, dtype=np.uint8)

    # 1) Simulate lost frames during IBVS_ALIGN -> RECOVER_RETRACT -> LOCALIZE_COARSE
    q_hover = ac.solve_so101_ik(
        model, fk_data, meta, np.array([0.20, 0.04, 0.072]), q_seed=sb.LOOK_POSE_ARM
    )
    ctrl._enter_ibvs_for_test("target_bar", np.array([0.20, 0.04, 0.02]), 0.05)
    ctrl.step_vision(meta.wrist_cam_name, blank, q_hover, sb.GRIPPER_OPEN_CMD)
    assert ctrl.fsm_state == "RECOVER_RETRACT"
    for _ in range(120):
        q_hover, _ = ctrl.step_control(q_hover, sb.GRIPPER_OPEN_CMD, dt_s=0.02)
        if ctrl.fsm_state == "IBVS_ALIGN":
            break
    assert ctrl.fsm_state == "IBVS_ALIGN"
    # Force 2nd retract failure -> fallback to LOCALIZE_COARSE
    ctrl._retract_attempts = 2
    ctrl.step_vision(meta.wrist_cam_name, blank, q_hover, sb.GRIPPER_OPEN_CMD)
    assert ctrl.fsm_state == "LOCALIZE_COARSE"

    # 2) Simulate empty jaw closure (< 8.0 after close hold) -> LOCALIZE_COARSE
    ctrl._enter_grasp_hold_for_test("target_bar", q_hover)
    for _ in range(35):
        ctrl.step_control(q_hover, 2.0, dt_s=0.02)
    assert ctrl.fsm_state == "LOCALIZE_COARSE"


def test_arm_controller_anti_cheat_ast():
    src = Path("arm_controller.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_attrs = {"xpos", "xquat", "xmat"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs, f"Forbidden attribute {node.attr}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.lower()
            assert "_free" not in val and "freejoint" not in val
            assert "target_" not in val or node.value in ("target_bar", "target_cyl")


def test_mid_descent_nudge_resets_servo_iter_and_unconverged_cap_relocalizes():
    spec, _ = sb.build_scene_spec(seed=4)
    model = spec.compile()
    data = mujoco.MjData(model)
    meta = sb.inspect_so101_meta(model)
    fk_data = mujoco.MjData(model)

    ctrl = ac.VisualServoController(model, meta)
    # 1) Mid-descent nudge resets servo_iter to 0
    mujoco.mj_forward(model, data)
    bar_pos = data.body("target_bar").xpos.copy()
    q_desc = ac.solve_so101_ik(
        model,
        fk_data,
        meta,
        np.array([bar_pos[0], bar_pos[1], sb.BAR_TOP_Z + 0.042]),
        q_seed=sb.LOOK_POSE_ARM,
    )
    data.qpos[list(meta.arm_qpos_indices)] = q_desc
    mujoco.mj_forward(model, data)

    ctrl.current_target = "target_bar"
    ctrl.fsm_state = "DESCEND_AND_GRASP"
    ctrl._descend_stage = "descending"
    ctrl.servo_iter = 10
    ctrl._converge_streak = 2
    ctrl._target_xy = np.array([bar_pos[0] + 0.012, bar_pos[1]])

    with mujoco.Renderer(model, height=240, width=320) as r_wr:
        r_wr.update_scene(data, camera=meta.wrist_cam_name)
        rgb_wr = r_wr.render().copy()

    ctrl.step_vision(meta.wrist_cam_name, rgb_wr, q_desc, sb.GRIPPER_OPEN_CMD)
    assert ctrl.fsm_state == "IBVS_ALIGN"
    assert ctrl.servo_iter == 0

    # 2) LOST resets _converge_streak
    ctrl._converge_streak = 1
    blank = np.full((240, 320, 3), 200, dtype=np.uint8)
    ctrl.step_vision(meta.wrist_cam_name, blank, q_desc, sb.GRIPPER_OPEN_CMD)
    assert ctrl._converge_streak == 0

    # 3) Unconverged (xy_err > 5 mm) at servo_iter >= 10 re-localizes instead of blind descent
    q_off = ac.solve_so101_ik(
        model,
        fk_data,
        meta,
        np.array([bar_pos[0] + 0.012, bar_pos[1], sb.BAR_TOP_Z + 0.050]),
        q_seed=sb.LOOK_POSE_ARM,
    )
    data.qpos[list(meta.arm_qpos_indices)] = q_off
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=240, width=320) as r_wr:
        r_wr.update_scene(data, camera=meta.wrist_cam_name)
        rgb_off = r_wr.render().copy()
    ctrl._enter_ibvs_for_test("target_bar", bar_pos, 0.05)
    ctrl.servo_iter = 10
    ctrl.step_vision(meta.wrist_cam_name, rgb_off, q_off, sb.GRIPPER_OPEN_CMD)
    assert ctrl.fsm_state == "LOCALIZE_COARSE"


def test_slip_and_start_pick_use_safe_retract_or_planner():
    spec, _ = sb.build_scene_spec(seed=0, enable_barrier=True)
    model = spec.compile()
    fk_data = mujoco.MjData(model)
    meta = sb.inspect_so101_meta(model)
    scene3d = ac.build_obstacle_scene_in_base(
        model, fk_data, meta, enable_barrier=True
    )

    ctrl = ac.VisualServoController(model, meta, enable_barrier=True)
    q_low = ac.solve_so101_ik(
        model, fk_data, meta, np.array([0.20, 0.06, 0.022]), q_seed=sb.LOOK_POSE_ARM
    )
    ctrl._q_cmd = q_low.copy()
    ctrl.start_pick("pick_bar")
    assert len(ctrl._traj) > 0
    for wp in ctrl._traj:
        chk = ctrl.planner.check_arm_config(scene3d, wp)
        assert chk["min_clearance_m"] > 0.0

    ctrl._enter_grasp_hold_for_test("target_bar", q_low)
    for _ in range(35):
        ctrl.step_control(q_low, 2.0, dt_s=0.02)
    assert ctrl.fsm_state == "LOCALIZE_COARSE"
    for wp in ctrl._traj:
        chk = ctrl.planner.check_arm_config(scene3d, wp)
        assert chk["min_clearance_m"] > 0.0


def test_plan_safe_move_fails_closed_to_idle_when_unsolved(monkeypatch):
    spec, _ = sb.build_scene_spec(seed=4)
    model = spec.compile()
    data = mujoco.MjData(model)
    meta = sb.inspect_so101_meta(model)

    data.qpos[list(meta.arm_qpos_indices)] = sb.LOOK_POSE_ARM
    mujoco.mj_forward(model, data)

    ctrl = ac.VisualServoController(model, meta)
    ctrl.start_pick("pick_bar")
    ctrl._traj.clear()
    ctrl._settle_ticks = 5
    monkeypatch.setattr(
        ctrl,
        "plan_safe_move",
        lambda *a, **kw: {"solved": False, "waypoints": np.zeros((2, 5)), "q_trajectory": np.zeros((2, 5))},
    )
    with mujoco.Renderer(model, height=480, width=640) as r_oh:
        r_oh.update_scene(data, camera=meta.overhead_cam_name)
        rgb_oh = r_oh.render().copy()
    ctrl.step_vision(
        meta.overhead_cam_name, rgb_oh, sb.LOOK_POSE_ARM, sb.GRIPPER_OPEN_CMD
    )
    assert ctrl.fsm_state == "IDLE"
    assert len(ctrl._traj) == 0


def test_auto_pick_with_barrier_places_both_bar_and_cyl_inside_tray():
    spec, _ = sb.build_scene_spec(seed=0, enable_barrier=True)
    model = spec.compile()
    data = mujoco.MjData(model)
    meta = sb.inspect_so101_meta(model)

    data.qpos[list(meta.arm_qpos_indices)] = sb.LOOK_POSE_ARM
    grip_ctrl = sb.gripper_cmd_to_ctrl(meta, sb.GRIPPER_OPEN_CMD)
    data.joint(meta.gripper_joint_name).qpos = grip_ctrl
    for i, aname in enumerate(meta.arm_actuator_names):
        data.actuator(aname).ctrl = sb.LOOK_POSE_ARM[i]
    data.actuator(meta.gripper_actuator_name).ctrl = grip_ctrl
    mujoco.mj_forward(model, data)

    ctrl = ac.VisualServoController(model, meta, enable_barrier=True)
    ctrl.start_pick("pick_auto")

    saw_cyl_lowering = False
    cyl_lowering_traj_len = 0
    max_cyl_ee_xy_during_lower = 0.0

    with (
        mujoco.Renderer(model, height=480, width=640) as r_oh,
        mujoco.Renderer(model, height=240, width=320) as r_wr,
    ):
        for step in range(20000):
            q_meas = data.qpos[list(meta.arm_qpos_indices)].copy()
            g_meas = sb.gripper_qpos_to_cmd(
                meta, float(data.joint(meta.gripper_joint_name).qpos[0])
            )
            if step % 40 == 0:
                cam_req = ctrl.needs_camera_frame()
                if cam_req == meta.overhead_cam_name:
                    r_oh.update_scene(data, camera=meta.overhead_cam_name)
                    ctrl.step_vision(
                        cam_req, r_oh.render().copy(), q_meas, g_meas
                    )
                elif cam_req == meta.wrist_cam_name:
                    r_wr.update_scene(data, camera=meta.wrist_cam_name)
                    ctrl.step_vision(
                        cam_req, r_wr.render().copy(), q_meas, g_meas
                    )

            if step % 10 == 0:
                prev_stage = ctrl._place_stage
                q_cmd, g_cmd = ctrl.step_control(q_meas, g_meas, dt_s=0.02)
                if (
                    ctrl.current_target == "target_cyl"
                    and ctrl.fsm_state == "LIFT_AND_PLACE"
                    and ctrl._place_stage == "lowering"
                ):
                    if prev_stage != "lowering":
                        saw_cyl_lowering = True
                        cyl_lowering_traj_len = len(ctrl._traj)
                    ee_xy = data.site(meta.ee_site_name).xpos[:2]
                    cyl_xy = data.body("target_cyl").xpos[:2]
                    max_cyl_ee_xy_during_lower = max(
                        max_cyl_ee_xy_during_lower,
                        float(np.linalg.norm(cyl_xy - ee_xy)),
                    )
                for i, aname in enumerate(meta.arm_actuator_names):
                    data.actuator(aname).ctrl = float(q_cmd[i])
                data.actuator(meta.gripper_actuator_name).ctrl = (
                    sb.gripper_cmd_to_ctrl(meta, g_cmd)
                )

            mujoco.mj_step(model, data)
            if ctrl.fsm_state == "IDLE" and step > 200:
                break

    assert ctrl.fsm_state == "IDLE"
    assert ctrl.status_note == "Completed"
    assert saw_cyl_lowering is True
    assert 0 < cyl_lowering_traj_len < 150
    assert max_cyl_ee_xy_during_lower < 0.03

    tx, ty = sb.TRAY_CENTER_XY
    for name in ("target_bar", "target_cyl"):
        pos = data.body(name).xpos
        assert abs(pos[0] - tx) < 0.052, f"{name} pos={pos}"
        assert abs(pos[1] - ty) < 0.052, f"{name} pos={pos}"
        assert pos[2] < 0.04, f"{name} pos={pos}"
