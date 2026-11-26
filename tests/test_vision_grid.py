import mujoco
import numpy as np

import scene_builder as sb
import vision_pipeline as vp


def test_draw_world_xy_grid_projects_known_point_and_preserves_input():
    spec, _ = sb.build_scene_spec(seed=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    meta = sb.inspect_so101_meta(m)
    d.qpos[list(meta.arm_qpos_indices)] = sb.LOOK_POSE_ARM
    mujoco.mj_forward(m, d)

    cal = vp.compute_camera_calib(
        m,
        mujoco.MjData(m),
        meta,
        meta.overhead_cam_name,
        sb.LOOK_POSE_ARM,
        sb.GRIPPER_OPEN_CMD,
        640,
        480,
    )
    blank = np.full((480, 640, 3), 200, dtype=np.uint8)
    snap = blank.copy()
    out = vp.draw_world_xy_grid(blank, cal, z_plane_m=0.0)

    assert np.array_equal(blank, snap)
    assert out.shape == (480, 640, 3) and out.dtype == np.uint8
    uv = vp._project_world_point(cal, np.array([0.20, 0.00, 0.0]))
    assert uv is not None
    u, v = int(round(uv[0])), int(round(uv[1]))
    assert not np.array_equal(out[v, u], np.array([200, 200, 200], dtype=np.uint8))


def test_draw_world_xy_grid_handles_wrist_cam_behind_plane_safely():
    spec, _ = sb.build_scene_spec(seed=0)
    m = spec.compile()
    meta = sb.inspect_so101_meta(m)
    cal = vp.compute_camera_calib(
        m,
        mujoco.MjData(m),
        meta,
        meta.wrist_cam_name,
        np.zeros(5),
        sb.GRIPPER_OPEN_CMD,
        320,
        240,
    )
    out = vp.draw_world_xy_grid(
        np.full((240, 320, 3), 128, dtype=np.uint8), cal, z_plane_m=0.0
    )
    assert out.shape == (240, 320, 3)


def test_draw_grid_centers_y_labels_and_draws_ee_crosshair():
    spec, _ = sb.build_scene_spec(seed=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    meta = sb.inspect_so101_meta(m)
    # Solve top-down hover over (0.20, 0.04, 0.078)
    import arm_controller as ac

    fk = mujoco.MjData(m)
    q_hov = ac.solve_so101_ik(
        m, fk, meta, [0.20, 0.04, 0.078], q_seed=sb.LOOK_POSE_ARM, approach_dir_world=(0, 0, -1)
    )
    cal_oh = vp.compute_camera_calib(m, fk, meta, meta.overhead_cam_name, q_hov, sb.GRIPPER_OPEN_CMD, 640, 480)
    blank_oh = np.full((480, 640, 3), 210, dtype=np.uint8)
    out_oh = vp.draw_world_xy_grid(blank_oh, cal_oh, z_plane_m=0.0, show_ee_crosshair=False)
    p0_y0 = vp._project_world_point(cal_oh, np.array([0.10, 0.02, 0.0]))
    assert p0_y0 is not None
    # Label Y+0.02 centered near p0[0] above top row (y < p0[1])
    patch_above = out_oh[max(0, int(p0_y0[1]) - 15) : max(1, int(p0_y0[1]) - 2), int(p0_y0[0]) - 12 : int(p0_y0[0]) + 12]
    assert np.any(patch_above < 200)

    cal_wr = vp.compute_camera_calib(m, fk, meta, meta.wrist_cam_name, q_hov, sb.GRIPPER_OPEN_CMD, 320, 240)
    blank_wr = np.full((240, 320, 3), 180, dtype=np.uint8)
    out_wr = vp.draw_world_xy_grid(blank_wr, cal_wr, z_plane_m=0.020, show_ee_crosshair=True)
    uv_ee = vp._project_world_point(cal_wr, np.array([cal_wr.T_world_ee[0, 3], cal_wr.T_world_ee[1, 3], 0.020]))
    assert uv_ee is not None
    eu, ev = int(round(uv_ee[0])), int(round(uv_ee[1]))
    # Crosshair draws bright yellow (255, 220, 40)
    patch_ee = out_wr[max(0, ev - 2) : ev + 3, max(0, eu - 2) : eu + 3]
    assert np.any((patch_ee[:, :, 0] > 235) & (patch_ee[:, :, 2] < 80))


def test_detect_nearest_object_in_wrist_rgb_upright_and_fallen():
    import arm_controller as ac

    spec, _ = sb.build_scene_spec(seed=0, enable_barrier=True)
    m = spec.compile()
    d = mujoco.MjData(m)
    meta = sb.inspect_so101_meta(m)
    fk = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    with mujoco.Renderer(m, height=240, width=320) as ren:
        # 1) Upright cylinder + upright bar
        for tname in ("target_cyl", "target_bar"):
            pos = d.body(tname).xpos.copy()
            q_hov = ac.solve_so101_ik(
                m, fk, meta, [pos[0] + 0.012, pos[1] - 0.010, 0.075], q_seed=sb.LOOK_POSE_ARM, approach_dir_world=(0, 0, -1)
            )
            d.qpos[list(meta.arm_qpos_indices)] = q_hov
            d.joint(meta.gripper_joint_name).qpos = sb.gripper_cmd_to_ctrl(meta, sb.GRIPPER_OPEN_CMD)
            mujoco.mj_forward(m, d)
            cal = vp.compute_camera_calib(m, fk, meta, meta.wrist_cam_name, q_hov, sb.GRIPPER_OPEN_CMD, 320, 240)
            ren.update_scene(d, camera=meta.wrist_cam_name)
            rgb = ren.render().copy()
            det = vp.detect_nearest_object_in_wrist_rgb(rgb, cal, [pos[0] + 0.012, pos[1] - 0.010])
            assert det.status == "OK"
            assert float(np.hypot(det.x_m - pos[0], det.y_m - pos[1])) < 0.004

        # 2) Fallen 90-deg tipped cylinder after bar is in tray (cyan cap tilted away -> Tier 2 dark body fallback)
        d.joint("target_bar_free").qpos[:3] = np.array([0.17, -0.15, 0.02], dtype=np.float64)
        cyl_xy = np.array([0.215, 0.025, 0.015], dtype=np.float64)
        # Rotate +90 deg about X so cylinder lies horizontally along Y
        d.joint("target_cyl_free").qpos[:3] = cyl_xy
        d.joint("target_cyl_free").qpos[3:7] = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
        q_hov_f = ac.solve_so101_ik(
            m, fk, meta, [cyl_xy[0] + 0.010, cyl_xy[1] - 0.008, 0.075], q_seed=sb.LOOK_POSE_ARM, approach_dir_world=(0, 0, -1)
        )
        d.qpos[list(meta.arm_qpos_indices)] = q_hov_f
        mujoco.mj_forward(m, d)
        cal_f = vp.compute_camera_calib(m, fk, meta, meta.wrist_cam_name, q_hov_f, sb.GRIPPER_OPEN_CMD, 320, 240)
        ren.update_scene(d, camera=meta.wrist_cam_name)
        rgb_f = ren.render().copy()
        det_f = vp.detect_nearest_object_in_wrist_rgb(rgb_f, cal_f, [cyl_xy[0] + 0.010, cyl_xy[1] - 0.008])
        assert det_f.status == "OK"
        assert float(np.hypot(det_f.x_m - cyl_xy[0], det_f.y_m - cyl_xy[1])) < 0.008
