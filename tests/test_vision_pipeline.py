import ast
from pathlib import Path
import sys
import numpy as np
import mujoco

sys.path.insert(
    0,
    r"C:\Users\latuan\.gemini\config\plugins\robotics\skills\visual-servoing\scripts",
)
from ibvs import Ibvs
import scene_builder as sb
import vision_pipeline as vp


def _simple_topdown_ik(
    model: mujoco.MjModel,
    meta: sb.RobotKinematicsMeta,
    pos_world: np.ndarray,
    q_seed: np.ndarray,
) -> np.ndarray:
    """Minimal multi-seed test IK helper to place wrist_cam above target."""
    d = mujoco.MjData(model)
    sid = model.site(meta.ee_site_name).id
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    a_des = np.array([0.0, 0.0, -1.0])
    pan_guess = float(np.arctan2(pos_world[1], pos_world[0]))
    seeds = [
        q_seed.copy(),
        np.array([pan_guess, -0.4, 0.8, 1.1, 0.0]),
        np.array([pan_guess, 0.3, -0.6, 1.4, 0.0]),
        np.array([pan_guess, 0.0, 0.4, 1.1, 0.0]),
    ]
    best_q, best_err = q_seed.copy(), float("inf")
    for s in seeds:
        q = np.clip(s, meta.q_min, meta.q_max)
        for _ in range(250):
            d.qpos[:] = model.qpos0
            d.qpos[list(meta.arm_qpos_indices)] = q
            mujoco.mj_kinematics(model, d)
            mujoco.mj_comPos(model, d)
            r_cur = d.site(meta.ee_site_name).xmat.reshape(3, 3)
            e_pos = pos_world - d.site(meta.ee_site_name).xpos
            e_rot = np.cross(r_cur @ meta.approach_axis_ee, a_des)
            err_norm = float(np.linalg.norm(e_pos)) + 0.2 * float(np.linalg.norm(e_rot))
            if err_norm < best_err:
                best_err, best_q = err_norm, q.copy()
            if np.linalg.norm(e_pos) < 5e-4 and np.linalg.norm(e_rot) < 1e-2:
                return q
            mujoco.mj_jacSite(model, d, jacp, jacr, sid)
            j = np.vstack([jacp[:, list(meta.arm_dof_indices)], 0.35 * jacr[:, list(meta.arm_dof_indices)]])
            err = np.concatenate([e_pos, 0.35 * e_rot])
            dq = j.T @ np.linalg.solve(j @ j.T + 4e-4 * np.eye(6), err)
            q = np.clip(q + dq * 0.6, meta.q_min, meta.q_max)
    return best_q


def test_overhead_and_wrist_localization_accuracy():
    spec, _ = sb.build_scene_spec(seed=4)
    model = spec.compile()
    data = mujoco.MjData(model)
    meta = sb.inspect_so101_meta(model)
    fk_data = mujoco.MjData(model)

    data.qpos[list(meta.arm_qpos_indices)] = sb.LOOK_POSE_ARM
    data.joint(meta.gripper_joint_name).qpos = sb.gripper_cmd_to_ctrl(
        meta, sb.GRIPPER_OPEN_CMD
    )
    mujoco.mj_forward(model, data)

    true_bar = data.body("target_bar").xpos.copy()
    true_bar_xmat = data.body("target_bar").xmat.reshape(3, 3).copy()
    true_bar_yaw = float(np.arctan2(true_bar_xmat[1, 0], true_bar_xmat[0, 0]))
    true_cyl = data.body("target_cyl").xpos.copy()

    with mujoco.Renderer(model, height=480, width=640) as r_oh:
        r_oh.update_scene(data, camera=meta.overhead_cam_name)
        rgb_oh = r_oh.render().copy()

    cal_oh = vp.compute_camera_calib(
        model,
        fk_data,
        meta,
        meta.overhead_cam_name,
        sb.LOOK_POSE_ARM,
        sb.GRIPPER_OPEN_CMD,
        640,
        480,
    )
    det_bar_oh = vp.estimate_target_pose_from_rgb(
        rgb_oh, "target_bar", cal_oh, sb.Z_TABLE + sb.BAR_TOP_Z
    )
    det_cyl_oh = vp.estimate_target_pose_from_rgb(
        rgb_oh, "target_cyl", cal_oh, sb.Z_TABLE + sb.CYL_TOP_Z
    )
    assert det_bar_oh.status == "OK"
    assert det_cyl_oh.status == "OK"
    assert np.hypot(det_bar_oh.x_m - true_bar[0], det_bar_oh.y_m - true_bar[1]) < 0.0025
    assert np.hypot(det_cyl_oh.x_m - true_cyl[0], det_cyl_oh.y_m - true_cyl[1]) < 0.0025
    assert det_bar_oh.anisotropy >= 2.0
    assert det_cyl_oh.anisotropy < 2.0

    # Place arm at hover above target_bar and test wrist_cam accuracy
    cal_w0 = vp.compute_camera_calib(
        model,
        fk_data,
        meta,
        meta.wrist_cam_name,
        sb.LOOK_POSE_ARM,
        sb.GRIPPER_OPEN_CMD,
        320,
        240,
    )
    hover_d = Ibvs.principal_ray_hover_distance(
        cal_w0.T_ee_cam, meta.approach_axis_ee
    )["hover_distance_m"]
    q_hover = _simple_topdown_ik(
        model,
        meta,
        np.array([true_bar[0], true_bar[1], sb.Z_TABLE + sb.BAR_TOP_Z + hover_d]),
        np.zeros(5),
    )
    data.qpos[list(meta.arm_qpos_indices)] = q_hover
    mujoco.mj_forward(model, data)

    with mujoco.Renderer(model, height=240, width=320) as r_wr:
        r_wr.update_scene(data, camera=meta.wrist_cam_name)
        rgb_wr = r_wr.render().copy()

    cal_wr = vp.compute_camera_calib(
        model,
        fk_data,
        meta,
        meta.wrist_cam_name,
        q_hover,
        sb.GRIPPER_OPEN_CMD,
        320,
        240,
    )
    det_wr = vp.estimate_target_pose_from_rgb(
        rgb_wr,
        "target_bar",
        cal_wr,
        sb.Z_TABLE + sb.BAR_TOP_Z,
        use_roi=True,
        hover_dist_m=hover_d,
        approach_axis_ee=meta.approach_axis_ee,
    )
    assert det_wr.status == "OK"
    assert np.hypot(det_wr.x_m - true_bar[0], det_wr.y_m - true_bar[1]) < 0.0008
    # Axis yaw modulo pi
    yaw_diff = abs(((det_wr.yaw_rad - true_bar_yaw + 0.5 * np.pi) % np.pi) - 0.5 * np.pi)
    assert yaw_diff < np.deg2rad(2.0)


def test_border_clipped_contour_returns_lost():
    spec, _ = sb.build_scene_spec(seed=0)
    m = spec.compile()
    fk = mujoco.MjData(m)
    meta = sb.inspect_so101_meta(m)
    cal = vp.compute_camera_calib(
        m, fk, meta, meta.overhead_cam_name, sb.LOOK_POSE_ARM, sb.GRIPPER_OPEN_CMD, 320, 240
    )
    # Create magenta patch touching left border (x=0..25)
    rgb = np.full((240, 320, 3), 200, dtype=np.uint8)
    rgb[100:140, 0:25] = np.array([209, 26, 219], dtype=np.uint8)
    det = vp.estimate_target_pose_from_rgb(
        rgb, "target_bar", cal, sb.Z_TABLE + sb.BAR_TOP_Z, border_margin_px=4
    )
    assert det.status == "LOST"


def test_wrist_roi_bottom_border_clipped_returns_lost():
    spec, _ = sb.build_scene_spec(seed=0)
    m = spec.compile()
    fk = mujoco.MjData(m)
    meta = sb.inspect_so101_meta(m)
    cal = vp.compute_camera_calib(
        m, fk, meta, meta.wrist_cam_name, sb.LOOK_POSE_ARM, sb.GRIPPER_OPEN_CMD, 320, 240
    )
    # Magenta patch crossing the wrist ROI bottom cutoff (y1 = 240 - int(0.08*240) = 221)
    rgb = np.full((240, 320, 3), 200, dtype=np.uint8)
    rgb[200:235, 130:190] = np.array([209, 26, 219], dtype=np.uint8)
    det = vp.estimate_target_pose_from_rgb(
        rgb,
        "target_bar",
        cal,
        sb.Z_TABLE + sb.BAR_TOP_Z,
        use_roi=True,
        border_margin_px=4,
    )
    assert det.status == "LOST"


def test_pca_yaw_continuity_across_180_flip():
    import cv2

    spec, _ = sb.build_scene_spec(seed=0)
    m = spec.compile()
    fk = mujoco.MjData(m)
    meta = sb.inspect_so101_meta(m)
    cal = vp.compute_camera_calib(
        m, fk, meta, meta.overhead_cam_name, sb.LOOK_POSE_ARM, sb.GRIPPER_OPEN_CMD, 320, 240
    )

    def make_bar_img(angle_deg: float) -> np.ndarray:
        img = np.full((240, 320, 3), 200, dtype=np.uint8)
        rect = ((160.0, 120.0), (80.0, 24.0), angle_deg)
        box = np.int32(cv2.boxPoints(rect))
        cv2.fillPoly(img, [box], (209, 26, 219))
        return img

    det1 = vp.estimate_target_pose_from_rgb(
        make_bar_img(88.0), "target_bar", cal, sb.Z_TABLE + sb.BAR_TOP_Z
    )
    assert det1.status == "OK"
    det2 = vp.estimate_target_pose_from_rgb(
        make_bar_img(-89.0),
        "target_bar",
        cal,
        sb.Z_TABLE + sb.BAR_TOP_Z,
        prev_yaw_rad=det1.yaw_rad,
    )
    assert det2.status == "OK"
    ang_diff = abs(((det2.yaw_rad - det1.yaw_rad + np.pi) % (2.0 * np.pi)) - np.pi)
    assert ang_diff < np.deg2rad(5.0)


def test_vision_pipeline_anti_cheat_ast():
    src = Path("vision_pipeline.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_attrs = {"xpos", "xquat", "xmat"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs, f"Forbidden attribute {node.attr}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "free" not in node.value.lower()
