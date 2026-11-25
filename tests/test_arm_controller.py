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
