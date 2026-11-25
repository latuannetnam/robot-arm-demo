import sys
import numpy as np
import mujoco

sys.path.insert(
    0,
    r"C:\Users\latuan\.gemini\config\plugins\robotics\skills\visual-servoing\scripts",
)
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
    for gname in (
        "tray_bottom",
        "tray_wall_n",
        "tray_wall_s",
        "tray_wall_e",
        "tray_wall_w",
    ):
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
    r_cv = d.cam_xmat[m.camera(meta.wrist_cam_name).id].reshape(3, 3) @ np.diag(
        [1.0, -1.0, -1.0]
    )
    t_wc = np.eye(4)
    t_wc[:3, :3] = r_cv
    t_wc[:3, 3] = d.cam_xpos[m.camera(meta.wrist_cam_name).id]
    t_we = np.eye(4)
    t_we[:3, :3] = d.site_xmat[m.site(meta.ee_site_name).id].reshape(3, 3)
    t_we[:3, 3] = d.site_xpos[m.site(meta.ee_site_name).id]
    t_ec = np.linalg.inv(t_we) @ t_wc
    hover = Ibvs.principal_ray_hover_distance(t_ec, meta.approach_axis_ee)
    assert 0.045 <= hover["hover_distance_m"] <= 0.075
    assert hover["ray_axis_gap_m"] < 0.008


def test_overhead_cam_orientation_skybox_and_non_clipped_table():
    spec, _ = sb.build_scene_spec(seed=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    assert m.texture("skybox_tex").id >= 0

    cam_xmat = d.cam_xmat[m.camera("overhead_cam").id].reshape(3, 3)
    assert np.allclose(cam_xmat[:, 0], [0.0, 1.0, 0.0], atol=1e-6)
    assert np.allclose(cam_xmat[:, 1], [-1.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(cam_xmat[:, 2], [0.0, 0.0, 1.0], atol=1e-6)

    with mujoco.Renderer(m, height=240, width=320) as r:
        r.update_scene(d, camera="overhead_cam")
        rgb = r.render().astype(np.float32)

    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    assert float(np.percentile(luma, 50)) < 230.0
    assert float(np.std(luma)) > 3.0


def test_wrist_cam_upright_horizon_roll():
    spec, _ = sb.build_scene_spec(seed=0)
    m = spec.compile()
    d = mujoco.MjData(m)
    meta = sb.inspect_so101_meta(m)
    cid = m.camera(meta.wrist_cam_name).id

    for q_arm in (np.zeros(5), sb.LOOK_POSE_ARM):
        d.qpos[list(meta.arm_qpos_indices)] = q_arm
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        r_cam = d.cam_xmat[cid].reshape(3, 3)
        roll_deg = float(np.degrees(np.arctan2(r_cam[2, 0], r_cam[2, 1])))
        assert abs(roll_deg) < 15.0
        assert float(r_cam[2, 1]) > 0.3
