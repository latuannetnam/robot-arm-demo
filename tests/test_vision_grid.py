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
