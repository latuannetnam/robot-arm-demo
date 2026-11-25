"""Procedural MuJoCo scene builder and SO-101 kinematics metadata."""

import dataclasses
import pathlib
from typing import Any

import mujoco
import numpy as np

SO101_XML_PATH = (
    pathlib.Path(__file__).resolve().parent
    / "assets"
    / "robotstudio_so101"
    / "so101.xml"
)
SO101_PREFIX = "so101_"
TRAY_CENTER_XY = (0.17, -0.15)
Z_TABLE = 0.0
BAR_TOP_Z = 0.020
CYL_TOP_Z = 0.030
GRIPPER_OPEN_CMD = 85.0
GRIPPER_CLOSED_CMD = 2.0
BARRIER_POS = (0.18, -0.055, 0.035)
BARRIER_HALF_EXTENTS = (0.065, 0.005, 0.035)
ARM_JOINT_BASE_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
LOOK_POSE_ARM = np.array([1.45, -1.45, 1.40, 0.55, 0.0], dtype=np.float64)


@dataclasses.dataclass(frozen=True)
class RobotKinematicsMeta:
    """Resolved SO-101 joint, actuator, site, and gripper axes metadata."""

    arm_joint_names: tuple[str, ...]
    arm_qpos_indices: tuple[int, ...]
    arm_dof_indices: tuple[int, ...]
    arm_actuator_names: tuple[str, ...]
    q_min: np.ndarray
    q_max: np.ndarray
    gripper_joint_name: str
    gripper_actuator_name: str
    gripper_ctrl_range: tuple[float, float]
    gripper_qpos_range: tuple[float, float]
    ee_site_name: str
    approach_axis_ee: np.ndarray
    closing_axis_ee: np.ndarray
    base_body_name: str
    wrist_cam_name: str = "wrist_cam"
    overhead_cam_name: str = "overhead_cam"


def sample_spawn_poses(
    seed: int, bar_scale: float = 1.0, cyl_scale: float = 1.0
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Samples non-overlapping tabletop poses within SO-101 reach."""
    rng = np.random.default_rng(int(seed))
    pts: list[np.ndarray] = []
    pair_tries = 0
    for _ in range(500):
        cand = np.array(
            [rng.uniform(0.16, 0.25), rng.uniform(0.020, 0.11)],
            dtype=np.float64,
        )
        r = float(np.hypot(cand[0], cand[1]))
        if not (0.16 <= r <= 0.26):
            continue
        if len(pts) == 1:
            pair_tries += 1
            if float(np.linalg.norm(cand - pts[0])) < 0.075:
                if pair_tries >= 40:
                    pts.clear()
                    pair_tries = 0
                continue
        pts.append(cand)
        if len(pts) == 2:
            break
    if len(pts) < 2:
        pts = [
            np.array([0.19, 0.025], dtype=np.float64),
            np.array([0.21, 0.105], dtype=np.float64),
        ]

    yaw_bar = float(rng.uniform(-np.pi, np.pi))
    quat_bar = np.array(
        [np.cos(0.5 * yaw_bar), 0.0, 0.0, np.sin(0.5 * yaw_bar)],
        dtype=np.float64,
    )
    return {
        "target_bar": (
            np.array(
                [pts[0][0], pts[0][1], Z_TABLE + 0.5 * BAR_TOP_Z * bar_scale],
                dtype=np.float64,
            ),
            quat_bar,
        ),
        "target_cyl": (
            np.array(
                [pts[1][0], pts[1][1], Z_TABLE + 0.5 * CYL_TOP_Z * cyl_scale],
                dtype=np.float64,
            ),
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        ),
    }


def _configure_wrist_cam_pose(
    so101_spec: mujoco.MjSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes local (pos, xyaxes) on camera_mount aiming 5 cm ahead of gripperframe in upright (+Z_ee up) orientation."""
    m_tmp = so101_spec.compile()
    d_tmp = mujoco.MjData(m_tmp)
    mujoco.mj_kinematics(m_tmp, d_tmp)

    p_ee = d_tmp.site("gripperframe").xpos.copy()
    r_ee = d_tmp.site("gripperframe").xmat.reshape(3, 3).copy()
    p_cm = d_tmp.body("camera_mount").xpos.copy()
    r_cm = d_tmp.body("camera_mount").xmat.reshape(3, 3).copy()

    p_cam_w = p_ee + r_ee @ np.array([-0.045, 0.0, 0.062], dtype=np.float64)
    p_tgt_w = p_ee + r_ee @ np.array([0.050, 0.0, 0.0], dtype=np.float64)

    z_cam_w = p_cam_w - p_tgt_w
    z_cam_w /= float(np.linalg.norm(z_cam_w))
    up_hint_w = r_ee @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam_w = np.cross(up_hint_w, z_cam_w)
    x_cam_w /= float(np.linalg.norm(x_cam_w))
    y_cam_w = np.cross(z_cam_w, x_cam_w)

    pos_local = r_cm.T @ (p_cam_w - p_cm)
    x_local = r_cm.T @ x_cam_w
    y_local = r_cm.T @ y_cam_w
    return pos_local, np.concatenate([x_local, y_local])


def build_scene_spec(
    seed: int = 0,
    bar_scale: float = 1.0,
    cyl_scale: float = 1.0,
    enable_barrier: bool = False,
) -> tuple[mujoco.MjSpec, list[str]]:
    """Builds the complete tabletop + SO-101 + cameras + targets MjSpec."""
    spec = mujoco.MjSpec()
    spec.modelname = "so101_visual_servoing"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.global_.azimuth = 140.0
    spec.visual.global_.elevation = -30.0
    spec.visual.headlight.diffuse = [0.32, 0.32, 0.32]
    spec.visual.headlight.ambient = [0.20, 0.20, 0.20]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]

    spec.default.geom.solref = [0.005, 1.0]
    spec.default.geom.friction = [0.8, 0.005, 0.005]

    spec.add_texture(
        name="skybox_tex",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.30, 0.32, 0.35],
        rgb2=[0.12, 0.13, 0.15],
        width=256,
        height=256,
    )
    spec.add_texture(
        name="table_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.66, 0.68, 0.71],
        rgb2=[0.57, 0.59, 0.62],
        width=256,
        height=256,
    )
    table_mat = spec.add_material(
        name="table_mat", texrepeat=[12, 12], texuniform=True, reflectance=0.05
    )
    table_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "table_tex"

    world = spec.worldbody
    world.add_light(
        name="top_light",
        pos=[0.20, 0.0, 1.5],
        dir=[0.0, 0.0, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.45, 0.45, 0.45],
        ambient=[0.05, 0.05, 0.05],
        specular=[0.05, 0.05, 0.05],
    )
    world.add_geom(
        name="table_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, Z_TABLE],
        size=[0.0, 0.0, 0.05],
        material="table_mat",
        condim=4,
    )
    world.add_camera(
        name="overhead_cam",
        pos=[0.20, 0.0, 0.52],
        xyaxes=[0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
        fovy=50.0,
    )

    # 5-geom hollow sorting tray
    tx, ty = TRAY_CENTER_XY
    tray_body = world.add_body(name="sorting_tray", pos=[tx, ty, Z_TABLE])
    tray_rgba = [0.32, 0.36, 0.42, 1.0]
    tray_body.add_geom(
        name="tray_bottom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.002],
        size=[0.063, 0.063, 0.002],
        rgba=tray_rgba,
    )
    tray_body.add_geom(
        name="tray_wall_n",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.059, 0.0, 0.015],
        size=[0.004, 0.063, 0.015],
        rgba=tray_rgba,
    )
    tray_body.add_geom(
        name="tray_wall_s",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.059, 0.0, 0.015],
        size=[0.004, 0.063, 0.015],
        rgba=tray_rgba,
    )
    tray_body.add_geom(
        name="tray_wall_e",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.059, 0.015],
        size=[0.055, 0.004, 0.015],
        rgba=tray_rgba,
    )
    tray_body.add_geom(
        name="tray_wall_w",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.059, 0.015],
        size=[0.055, 0.004, 0.015],
        rgba=tray_rgba,
    )

    if enable_barrier:
        world.add_geom(
            name="barrier_wall",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=list(BARRIER_POS),
            size=list(BARRIER_HALF_EXTENTS),
            rgba=[0.68, 0.24, 0.28, 1.0],
        )

    # Load and attach SO-101 robot arm before freejoint bodies
    so101_spec = mujoco.MjSpec.from_file(str(SO101_XML_PATH))
    cam_pos_local, cam_xyaxes_local = _configure_wrist_cam_pose(so101_spec)
    old_cam = so101_spec.camera("wrist_cam")
    if old_cam is not None:
        so101_spec.delete(old_cam)

    # Align child compiler/option settings to avoid attach warnings
    so101_spec.option.timestep = spec.option.timestep
    so101_spec.option.integrator = spec.option.integrator
    so101_spec.option.cone = spec.option.cone
    so101_spec.option.impratio = spec.option.impratio
    so101_spec.option.iterations = spec.option.iterations
    so101_spec.option.ls_iterations = spec.option.ls_iterations

    mount_site = world.add_site(name="so101_mount", pos=[0.0, 0.0, Z_TABLE])
    spec.attach(so101_spec, site=mount_site, prefix=SO101_PREFIX)
    spec.body(f"{SO101_PREFIX}camera_mount").add_camera(
        name="wrist_cam",
        pos=cam_pos_local.tolist(),
        xyaxes=cam_xyaxes_local.tolist(),
        fovy=58.0,
    )

    # Tune gripper pad friction for reliable grasping
    for geom in spec.geoms:
        if geom.name and (
            "jaw_box" in geom.name or "jaw_sph" in geom.name
        ):
            geom.condim = 4
            geom.friction = [1.2, 0.02, 0.0001]

    # Top-cap targets (neutral matte dark-gray body + 1 mm flush high-sat top cap)
    poses = sample_spawn_poses(seed=seed, bar_scale=bar_scale, cyl_scale=cyl_scale)
    body_dark = [0.22, 0.24, 0.27, 1.0]

    bar_pos, bar_quat = poses["target_bar"]
    bar_hx, bar_hy, bar_hz = 0.030 * bar_scale, 0.010 * bar_scale, 0.010 * bar_scale
    bar_cap_hz = 0.0005
    bar_body = world.add_body(
        name="target_bar", pos=bar_pos.tolist(), quat=bar_quat.tolist()
    )
    bar_body.add_freejoint(name="target_bar_free")
    bar_body.add_geom(
        name="target_bar_body",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -bar_cap_hz],
        size=[bar_hx, bar_hy, max(0.002, bar_hz - bar_cap_hz)],
        rgba=body_dark,
        condim=6,
        friction=[0.8, 0.005, 0.005],
        density=500.0,
    )
    bar_body.add_geom(
        name="target_bar_cap",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, bar_hz - bar_cap_hz],
        size=[bar_hx, bar_hy, bar_cap_hz],
        rgba=[0.82, 0.10, 0.86, 1.0],
        condim=6,
        friction=[0.8, 0.005, 0.005],
        density=500.0,
    )

    cyl_pos, cyl_quat = poses["target_cyl"]
    cyl_r, cyl_hz = 0.015 * cyl_scale, 0.015 * cyl_scale
    cyl_cap_hz = 0.0005
    cyl_body = world.add_body(
        name="target_cyl", pos=cyl_pos.tolist(), quat=cyl_quat.tolist()
    )
    cyl_body.add_freejoint(name="target_cyl_free")
    cyl_body.add_geom(
        name="target_cyl_body",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, -cyl_cap_hz],
        size=[cyl_r, max(0.002, cyl_hz - cyl_cap_hz)],
        rgba=body_dark,
        condim=6,
        friction=[0.8, 0.005, 0.005],
        density=500.0,
    )
    cyl_body.add_geom(
        name="target_cyl_cap",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, cyl_hz - cyl_cap_hz],
        size=[cyl_r, cyl_cap_hz],
        rgba=[0.10, 0.72, 0.78, 1.0],
        condim=6,
        friction=[0.8, 0.005, 0.005],
        density=500.0,
    )

    watch_paths = [
        str(SO101_XML_PATH),
        str(pathlib.Path(__file__).resolve()),
    ]
    return spec, watch_paths


def inspect_so101_meta(model: mujoco.MjModel) -> RobotKinematicsMeta:
    """Extracts SO-101 joints, actuators, limits, and gripper site axes via named access."""
    arm_j_names = tuple(f"{SO101_PREFIX}{j}" for j in ARM_JOINT_BASE_NAMES)
    arm_qpos = tuple(int(model.joint(j).qposadr[0]) for j in arm_j_names)
    arm_dof = tuple(int(model.joint(j).dofadr[0]) for j in arm_j_names)
    q_min = np.array(
        [float(model.joint(j).range[0]) for j in arm_j_names], dtype=np.float64
    )
    q_max = np.array(
        [float(model.joint(j).range[1]) for j in arm_j_names], dtype=np.float64
    )
    arm_acts = arm_j_names

    grip_j_name = f"{SO101_PREFIX}gripper"
    grip_act_name = f"{SO101_PREFIX}gripper"
    grip_ctrl_r = model.actuator(grip_act_name).ctrlrange
    grip_qpos_r = model.joint(grip_j_name).range

    return RobotKinematicsMeta(
        arm_joint_names=arm_j_names,
        arm_qpos_indices=arm_qpos,
        arm_dof_indices=arm_dof,
        arm_actuator_names=arm_acts,
        q_min=q_min,
        q_max=q_max,
        gripper_joint_name=grip_j_name,
        gripper_actuator_name=grip_act_name,
        gripper_ctrl_range=(float(grip_ctrl_r[0]), float(grip_ctrl_r[1])),
        gripper_qpos_range=(float(grip_qpos_r[0]), float(grip_qpos_r[1])),
        ee_site_name=f"{SO101_PREFIX}gripperframe",
        approach_axis_ee=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        closing_axis_ee=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        base_body_name=f"{SO101_PREFIX}base",
        wrist_cam_name="wrist_cam",
        overhead_cam_name="overhead_cam",
    )


def gripper_cmd_to_ctrl(meta: RobotKinematicsMeta, cmd_0_100: float) -> float:
    """Maps normalized gripper opening [0=closed, 100=open] to MJCF ctrl."""
    lo, hi = meta.gripper_ctrl_range
    frac = float(np.clip(cmd_0_100, 0.0, 100.0)) / 100.0
    return lo + frac * (hi - lo)


def gripper_qpos_to_cmd(meta: RobotKinematicsMeta, qpos_rad: float) -> float:
    """Maps measured gripper joint position in radians to [0, 100]."""
    lo, hi = meta.gripper_qpos_range
    span = max(hi - lo, 1e-9)
    return float(np.clip((float(qpos_rad) - lo) / span * 100.0, 0.0, 100.0))
