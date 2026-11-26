"""5-DOF site IK, collision-aware motion planning, and Visual Servoing FSM."""

from collections import deque
import pathlib
import sys
from typing import Any, Literal, Sequence

import mujoco
import numpy as np

_SKILLS_ROOT = pathlib.Path(r"C:\Users\latuan\.gemini\config\plugins\robotics\skills")
for _sub in (
    _SKILLS_ROOT / "motion-planning" / "scripts",
    _SKILLS_ROOT / "visual-servoing" / "scripts",
):
    _s = str(_sub)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from ibvs import Ibvs  # noqa: E402
import motion_planner as mp  # noqa: E402
import scene_builder as sb  # noqa: E402
import vision_pipeline as vp  # noqa: E402


def _wrap_pi(angle_rad: float) -> float:
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def _wrap_mod_pi(angle_rad: float) -> float:
    return float((angle_rad + 0.5 * np.pi) % np.pi - 0.5 * np.pi)


def solve_so101_ik(
    model: mujoco.MjModel,
    fk_data: mujoco.MjData,
    meta: sb.RobotKinematicsMeta,
    pos_world: Sequence[float],
    *,
    q_seed: np.ndarray,
    approach_dir_world: Sequence[float] | None = (0.0, 0.0, -1.0),
    jaw_yaw_rad: float | None = None,
    q_posture: np.ndarray | None = None,
    pos_tol_m: float = 1.0e-3,
    ori_tol_rad: float = 1.5e-2,
    max_iters: int = 220,
    damping: float = 2.0e-2,
) -> np.ndarray:
    """5-DOF damped least-squares site IK for SO-101 manipulation."""
    pos_des = np.asarray(pos_world, dtype=np.float64)[:3]
    ax_ee = meta.approach_axis_ee / float(np.linalg.norm(meta.approach_axis_ee))
    a_des: np.ndarray | None = None
    if approach_dir_world is not None:
        a_des = np.asarray(approach_dir_world, dtype=np.float64)[:3]
        a_des /= float(np.linalg.norm(a_des))

    seed0 = np.asarray(q_seed, dtype=np.float64).copy()
    pan_guess = float(
        np.clip(
            -np.arctan2(pos_des[1], max(pos_des[0], 1e-3)),
            meta.q_min[0],
            meta.q_max[0],
        )
    )
    natural_posture = np.array([pan_guess, -0.20, 0.70, 1.05, 0.0], dtype=np.float64)
    q_nom = (
        natural_posture
        if q_posture is None
        else np.asarray(q_posture, dtype=np.float64)
    )

    roll_seeds = [float(seed0[4]), 0.0, 1.5, -1.5]
    seeds: list[np.ndarray] = [seed0, natural_posture]
    for r_s in roll_seeds:
        seeds.append(np.array([pan_guess, -0.25, 0.75, 1.05, r_s], dtype=np.float64))
        seeds.append(np.array([pan_guess, 0.25, -0.55, 1.45, r_s], dtype=np.float64))
    seeds.append(q_nom.copy())

    sid = int(model.site(meta.ee_site_name).id)
    q_idx = list(meta.arm_qpos_indices)
    d_idx = list(meta.arm_dof_indices)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    eye_5 = np.eye(len(d_idx), dtype=np.float64)

    best_q = np.clip(seed0, meta.q_min, meta.q_max)
    best_score = float("inf")

    for s in seeds:
        q = np.clip(s.copy(), meta.q_min, meta.q_max)
        for _ in range(max_iters):
            fk_data.qpos[:] = model.qpos0
            fk_data.qpos[q_idx] = q
            mujoco.mj_kinematics(model, fk_data)
            mujoco.mj_comPos(model, fk_data)

            r_cur = fk_data.site_xmat[sid].reshape(3, 3)
            e_pos = pos_des - fk_data.site_xpos[sid]
            if a_des is not None:
                e_rot = np.cross(r_cur @ ax_ee, a_des)
                if jaw_yaw_rad is not None:
                    yd = np.array(
                        [np.cos(jaw_yaw_rad), np.sin(jaw_yaw_rad), 0.0],
                        dtype=np.float64,
                    )
                    pa = r_cur @ meta.closing_axis_ee
                    if float(np.linalg.norm(pa[:2])) > 1e-6:
                        if float(np.dot(pa, yd)) < 0.0:
                            yd = -yd
                        e_rot = (
                            e_rot
                            + 0.7 * float(np.dot(np.cross(pa, yd), a_des)) * a_des
                        )
            else:
                e_rot = np.zeros(3, dtype=np.float64)

            p_err = float(np.linalg.norm(e_pos))
            r_err = float(np.linalg.norm(e_rot))
            score = p_err + 0.25 * r_err
            if score < best_score:
                best_score = score
                best_q = q.copy()
            if p_err <= pos_tol_m and (a_des is None or r_err <= ori_tol_rad):
                return q

            mujoco.mj_jacSite(model, fk_data, jacp, jacr, sid)
            jp = jacp[:, d_idx]
            if a_des is None:
                j_mat = jp
                err = e_pos
            else:
                jr = jacr[:, d_idx]
                j_mat = np.vstack([jp, 0.35 * jr])
                err = np.concatenate([e_pos, 0.35 * e_rot])
            jjt = j_mat @ j_mat.T + (damping**2) * np.eye(
                j_mat.shape[0], dtype=np.float64
            )
            j_pinv = j_mat.T @ np.linalg.solve(
                jjt, np.eye(j_mat.shape[0], dtype=np.float64)
            )
            dq = j_pinv @ err + 0.04 * ((eye_5 - j_pinv @ j_mat) @ (q_nom - q))
            step = float(np.max(np.abs(dq)))
            if step > 0.15:
                dq = dq * (0.15 / step)
            q = np.clip(q + dq, meta.q_min, meta.q_max)

    return best_q


def build_obstacle_scene_in_base(
    model: mujoco.MjModel,
    fk_data: mujoco.MjData,
    meta: sb.RobotKinematicsMeta,
    *,
    enable_barrier: bool = False,
    include_tray_walls: bool = True,
    held_clearance_z: float = 0.0,
) -> mp.Scene3D:
    """Builds a Scene3D obstacle map in the SO-101 base frame."""
    del model, fk_data, meta
    scene = mp.Scene3D()
    scene.add_aligned_box(
        "table",
        [0.18, 0.0, sb.Z_TABLE - 0.02],
        [0.35, 0.35, 0.02],
        group="table",
    )
    if include_tray_walls:
        tx, ty = sb.TRAY_CENTER_XY
        scene.add_aligned_box(
            "tray_bottom", [tx, ty, 0.002], [0.063, 0.063, 0.002], group="tray"
        )
        scene.add_aligned_box(
            "tray_wall_n",
            [tx + 0.059, ty, 0.015],
            [0.006, 0.065, 0.017],
            group="tray",
        )
        scene.add_aligned_box(
            "tray_wall_s",
            [tx - 0.059, ty, 0.015],
            [0.006, 0.065, 0.017],
            group="tray",
        )
        scene.add_aligned_box(
            "tray_wall_e",
            [tx, ty + 0.059, 0.015],
            [0.057, 0.006, 0.017],
            group="tray",
        )
        scene.add_aligned_box(
            "tray_wall_w",
            [tx, ty - 0.059, 0.015],
            [0.057, 0.006, 0.017],
            group="tray",
        )
    if enable_barrier:
        bx, by, bz = sb.BARRIER_POS
        hx, hy, hz = sb.BARRIER_HALF_EXTENTS
        extra_z = max(0.0, float(held_clearance_z))
        scene.add_aligned_box(
            "barrier_wall",
            [bx, by, bz + 0.5 * extra_z],
            [hx + 0.004, hy + 0.004, hz + 0.004 + 0.5 * extra_z],
            group="barrier",
        )
    return scene


class VisualServoController:
    """Closed-loop RGB localization, Hover-Plane IBVS, and pick-place FSM."""

    def __init__(
        self,
        model: mujoco.MjModel,
        meta: sb.RobotKinematicsMeta,
        *,
        enable_barrier: bool = False,
        bar_scale: float = 1.0,
        cyl_scale: float = 1.0,
    ) -> None:
        self.model = model
        self.meta = meta
        self.fk_data = mujoco.MjData(model)
        self.enable_barrier = bool(enable_barrier)
        self.bar_scale = float(bar_scale)
        self.cyl_scale = float(cyl_scale)

        self.planner = mp.RobotArmPlanner(
            mjcf_path=str(sb.SO101_XML_PATH),
            arm="arm",
            gripper_cmd=1.0 - sb.GRIPPER_OPEN_CMD / 100.0,
        )
        self._hover_dist_m = self._compute_nominal_hover_distance()

        self.fsm_state: str = "IDLE"
        self.current_target: str = ""
        self.last_xy_err_mm: float = 0.0
        self.last_yaw_err_deg: float = 0.0
        self.last_anisotropy: float = 1.0
        self.servo_iter: int = 0
        self.status_note: str = "Ready"
        self.err_history_xy: list[float] = []
        self.err_history_yaw: list[float] = []
        self.last_detection: vp.VisionDetection | None = None

        self._queue: list[str] = []
        self._traj: deque[np.ndarray] = deque()
        self._q_cmd = sb.LOOK_POSE_ARM.copy()
        self._g_cmd = sb.GRIPPER_OPEN_CMD
        self._hold_ticks: int = 0
        self._settle_ticks: int = 0
        self._coarse_miss: int = 0
        self._retract_attempts: int = 0
        self._converge_streak: int = 0
        self._prev_yaw: float | None = None
        self._target_xy = np.zeros(2, dtype=np.float64)
        self._desired_close_yaw: float | None = None
        self._descend_stage: str = ""
        self._place_stage: str = ""
        self.action_seq: int = 0
        self.last_action_ok: bool = True
        self.last_error_code: str | None = None
        self._action_mode: str = ""
        self._target_grasp_z: float = 0.014
        self._gripper_start_cmd: float = sb.GRIPPER_OPEN_CMD
        self._gripper_goal_cmd: float = sb.GRIPPER_OPEN_CMD
        self._gripper_ticks: int = 0
        self._pick_at_refine: bool = False
        self._explicit_jaw_yaw: bool = False
        self._refine_iters: int = 0
        self._refine_origin_xy = np.zeros(2, dtype=np.float64)

    def has_pending_trajectory(self) -> bool:
        """Returns True while joint waypoints remain in the execution queue."""
        return bool(self._traj)

    def is_busy(self) -> bool:
        """Returns True if an active state or queued trajectory is still running."""
        return self.fsm_state != "IDLE" or bool(self._traj)

    def _finish_action(
        self, ok: bool, error_code: str | None, note: str
    ) -> None:
        self.action_seq += 1
        self.last_action_ok = bool(ok)
        self.last_error_code = error_code
        self.status_note = note

    def _compute_nominal_hover_distance(self) -> float:
        cal0 = vp.compute_camera_calib(
            self.model,
            self.fk_data,
            self.meta,
            self.meta.wrist_cam_name,
            sb.LOOK_POSE_ARM,
            sb.GRIPPER_OPEN_CMD,
            320,
            240,
        )
        res = Ibvs.principal_ray_hover_distance(
            cal0.T_ee_cam, self.meta.approach_axis_ee
        )
        return float(np.clip(res["hover_distance_m"], 0.045, 0.065))

    def _ee_fk(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.fk_data.qpos[:] = self.model.qpos0
        self.fk_data.qpos[list(self.meta.arm_qpos_indices)] = q_arm
        mujoco.mj_kinematics(self.model, self.fk_data)
        sid = int(self.model.site(self.meta.ee_site_name).id)
        return (
            self.fk_data.site_xpos[sid].copy(),
            self.fk_data.site_xmat[sid].reshape(3, 3).copy(),
        )

    def _target_top_z(self, target_name: str) -> float:
        if target_name == "target_bar":
            return sb.Z_TABLE + sb.BAR_TOP_Z * self.bar_scale
        return sb.Z_TABLE + sb.CYL_TOP_Z * self.cyl_scale

    def _hover_z(self, target_name: str) -> float:
        return min(self._target_top_z(target_name) + self._hover_dist_m, 0.080)

    def _grasp_z(self, target_name: str) -> float:
        if target_name == "target_bar":
            return max(0.011, 0.55 * sb.BAR_TOP_Z * self.bar_scale)
        return max(0.014, 0.50 * sb.CYL_TOP_Z * self.cyl_scale)

    def _tray_drop_xy(self, target_name: str) -> tuple[float, float]:
        tx, ty = sb.TRAY_CENTER_XY
        if target_name == "target_bar":
            return (tx + 0.020, ty - 0.015)
        return (tx - 0.024, ty + 0.012)

    def _enqueue_waypoints(
        self, waypoints: np.ndarray, *, max_vel: float = 1.15
    ) -> None:
        self._traj.clear()
        traj = mp.resample_waypoints_cosine(
            np.asarray(waypoints, dtype=np.float64),
            max_joint_vel_rad_s=max_vel,
            control_dt_s=0.02,
        )
        for wp in traj:
            self._traj.append(np.asarray(wp, dtype=np.float64))

    def plan_safe_move(
        self,
        scene3d: mp.Scene3D,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        *,
        max_vel: float = 1.15,
    ) -> dict[str, Any]:
        """Plans collision-free joint trajectory, adding high arch over barrier if needed."""
        self.planner.set_gripper_opening(1.0 - self._g_cmd / 100.0)
        res = self.planner.plan_arm(
            scene3d,
            q_start,
            q_goal,
            max_joint_vel_rad_s=max_vel,
            control_dt_s=0.02,
            safety_margin_m=0.012,
        )
        if res["solved"]:
            return res

        mid_pos = np.array([0.18, -0.055, 0.160], dtype=np.float64)
        q_mid = solve_so101_ik(
            self.model,
            self.fk_data,
            self.meta,
            mid_pos,
            q_seed=0.5 * (q_start + q_goal),
            approach_dir_world=None,
        )
        r1 = self.planner.plan_arm(
            scene3d,
            q_start,
            q_mid,
            max_joint_vel_rad_s=max_vel,
            control_dt_s=0.02,
            safety_margin_m=0.010,
        )
        r2 = self.planner.plan_arm(
            scene3d,
            q_mid,
            q_goal,
            max_joint_vel_rad_s=max_vel,
            control_dt_s=0.02,
            safety_margin_m=0.010,
        )
        if r1["solved"] and r2["solved"]:
            q_traj = np.vstack([r1["q_trajectory"], r2["q_trajectory"][1:]])
            return {
                "solved": True,
                "waypoints": np.vstack([r1["waypoints"], r2["waypoints"][1:]]),
                "q_trajectory": q_traj,
            }
        return {
            "solved": False,
            "waypoints": np.vstack([q_start, q_mid, q_goal]),
            "q_trajectory": np.empty((0, len(q_start)), dtype=np.float64),
        }

    def _plan_return_to_look(self, q_current: np.ndarray) -> bool:
        """Safely lifts clear of table/targets if low, then plans path to LOOK_POSE_ARM."""
        ee_pos, _ = self._ee_fk(q_current)
        prefix_traj: np.ndarray | None = None
        q_plan_start = q_current.copy()
        if float(ee_pos[2]) < 0.09:
            p_up = np.array([ee_pos[0], ee_pos[1], 0.115], dtype=np.float64)
            prefix_traj = self._plan_linear_vertical(
                q_current,
                p_up,
                None,
                approach_dir_world=None,
                num_steps=6,
                max_vel=0.6,
            )
            q_plan_start = prefix_traj[-1].copy()

        scene3d = build_obstacle_scene_in_base(
            self.model, self.fk_data, self.meta, enable_barrier=self.enable_barrier
        )
        res = self.plan_safe_move(
            scene3d, q_plan_start, sb.LOOK_POSE_ARM, max_vel=1.2
        )
        if not res["solved"]:
            self._queue.clear()
            self._traj.clear()
            self.fsm_state = "IDLE"
            self._finish_action(False, "planning_failed", "Safe return path planning failed")
            return False

        self._traj.clear()
        if prefix_traj is not None:
            for wp in prefix_traj:
                self._traj.append(wp)
        for wp in res["q_trajectory"]:
            self._traj.append(wp)
        return True

    def _plan_linear_vertical(
        self,
        q_start: np.ndarray,
        target_pos: np.ndarray,
        jaw_yaw_rad: float | None,
        *,
        approach_dir_world: Sequence[float] | None = (0.0, 0.0, -1.0),
        num_steps: int = 10,
        max_vel: float = 0.45,
    ) -> np.ndarray:
        p0, _ = self._ee_fk(q_start)
        wps = [q_start.copy()]
        q_prev = q_start.copy()
        for k in range(1, num_steps + 1):
            alpha = float(k) / float(num_steps)
            p_k = (1.0 - alpha) * p0 + alpha * target_pos
            q_k = solve_so101_ik(
                self.model,
                self.fk_data,
                self.meta,
                p_k,
                q_seed=q_prev,
                approach_dir_world=approach_dir_world,
                jaw_yaw_rad=jaw_yaw_rad,
                q_posture=q_prev,
            )
            wps.append(q_k)
            q_prev = q_k
        return mp.resample_waypoints_cosine(
            np.vstack(wps), max_joint_vel_rad_s=max_vel, control_dt_s=0.02
        )

    def start_pick(
        self, mode: Literal["pick_auto", "pick_bar", "pick_cyl"]
    ) -> None:
        self._action_mode = "pick_named"
        if mode == "pick_auto":
            self._queue = ["target_bar", "target_cyl"]
        elif mode == "pick_bar":
            self._queue = ["target_bar"]
        elif mode == "pick_cyl":
            self._queue = ["target_cyl"]
        else:
            raise ValueError(f"Unsupported pick mode {mode!r}")
        self._start_next_target()

    def _validate_pose_and_solve_ik(
        self,
        pos_world: Sequence[float],
        *,
        check_table_box: bool,
        approach_dir: Sequence[float] | None,
        jaw_yaw_deg: float | None,
        q_seed: np.ndarray | None = None,
        q_posture: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, str | None, str]:
        x, y, z = float(pos_world[0]), float(pos_world[1]), float(pos_world[2])
        r = float(np.hypot(x, y))
        if not (0.13 <= r <= 0.28 and 0.010 <= z <= 0.180):
            return None, "workspace_out_of_bounds", f"Pose ({x:.3f}, {y:.3f}, {z:.3f}) outside reach"
        if check_table_box and not (0.10 <= x <= 0.27 and -0.22 <= y <= 0.14):
            return None, "workspace_out_of_bounds", f"Pose ({x:.3f}, {y:.3f}) outside table bounds"

        seed = self._q_cmd if q_seed is None else np.asarray(q_seed, dtype=np.float64)
        posture = seed if q_posture is None else np.asarray(q_posture, dtype=np.float64)
        yaw_rad = None if jaw_yaw_deg is None else float(np.deg2rad(jaw_yaw_deg))
        q_sol = solve_so101_ik(
            self.model,
            self.fk_data,
            self.meta,
            [x, y, z],
            q_seed=seed,
            approach_dir_world=approach_dir,
            jaw_yaw_rad=yaw_rad,
            q_posture=posture,
        )
        p_act, r_act = self._ee_fk(q_sol)
        if float(np.linalg.norm(p_act - np.array([x, y, z], dtype=np.float64))) >= 0.008:
            return None, "ik_infeasible", f"IK cannot reach ({x:.3f}, {y:.3f}, {z:.3f})"
        if approach_dir is not None:
            a_des = np.asarray(approach_dir, dtype=np.float64)[:3]
            a_des /= float(np.linalg.norm(a_des))
            if float(np.dot(r_act @ self.meta.approach_axis_ee, a_des)) <= float(np.cos(0.15)):
                return None, "ik_infeasible", f"IK pitch infeasible at ({x:.3f}, {y:.3f}, {z:.3f})"
        return q_sol, None, "ok"

    def start_move_ee(
        self,
        x: float,
        y: float,
        z: float,
        *,
        jaw_yaw_deg: float | None = None,
        pitch: Literal["auto", "down", "free"] = "auto",
    ) -> tuple[bool, str | None, str]:
        xf, yf, zf = float(x), float(y), float(z)
        if jaw_yaw_deg is not None and (
            pitch == "free" or (pitch == "auto" and zf > 0.088)
        ):
            msg = "--jaw-yaw requires pitch=down with z <= 0.088 m"
            self._finish_action(False, "invalid_args", msg)
            return False, "invalid_args", msg
        if pitch not in ("auto", "down", "free"):
            msg = f"Unsupported pitch mode {pitch!r}"
            self._finish_action(False, "invalid_args", msg)
            return False, "invalid_args", msg

        use_down = (pitch == "down") or (pitch == "auto" and zf <= 0.088)
        approach = (0.0, 0.0, -1.0) if use_down else None
        q_goal, err_code, note = self._validate_pose_and_solve_ik(
            [xf, yf, zf],
            check_table_box=False,
            approach_dir=approach,
            jaw_yaw_deg=jaw_yaw_deg,
        )
        if q_goal is None:
            self._finish_action(False, err_code, note)
            return False, err_code, note

        ee_pos, _ = self._ee_fk(self._q_cmd)
        prefix_traj: np.ndarray | None = None
        q_plan_start = self._q_cmd.copy()
        if float(ee_pos[2]) < 0.09 and zf >= 0.09:
            p_up = np.array([ee_pos[0], ee_pos[1], 0.115], dtype=np.float64)
            prefix_traj = self._plan_linear_vertical(
                self._q_cmd, p_up, None, approach_dir_world=None, num_steps=6, max_vel=0.6
            )
            q_plan_start = prefix_traj[-1].copy()

        scene3d = build_obstacle_scene_in_base(
            self.model, self.fk_data, self.meta, enable_barrier=self.enable_barrier
        )
        res = self.plan_safe_move(scene3d, q_plan_start, q_goal, max_vel=1.15)
        if not res["solved"]:
            self._finish_action(False, "planning_failed", "Move path planning failed")
            return False, "planning_failed", "Move path planning failed"

        self._queue.clear()
        self._traj.clear()
        if prefix_traj is not None:
            for wp in prefix_traj:
                self._traj.append(wp)
        for wp in res["q_trajectory"]:
            self._traj.append(wp)
        self._action_mode = "move_ee"
        self.fsm_state = "MOVE_EE"
        self._settle_ticks = 0
        self.status_note = f"Moving EE to ({xf:.3f}, {yf:.3f}, {zf:.3f})"
        return True, None, self.status_note

    def start_pick_at(
        self,
        x: float,
        y: float,
        *,
        z_grasp: float = 0.014,
        jaw_yaw_deg: float | None = None,
        refine: bool = False,
    ) -> tuple[bool, str | None, str]:
        xf, yf, zg = float(x), float(y), float(z_grasp)
        z_hover = min(max(zg + 0.055, 0.068), 0.082)
        eff_yaw_deg = (
            float(jaw_yaw_deg)
            if jaw_yaw_deg is not None
            else (0.0 if self.enable_barrier else None)
        )
        q_hover, err_code, note = self._validate_pose_and_solve_ik(
            [xf, yf, z_hover],
            check_table_box=True,
            approach_dir=(0.0, 0.0, -1.0),
            jaw_yaw_deg=eff_yaw_deg,
        )
        if q_hover is None:
            self._finish_action(False, err_code, note)
            return False, err_code, note

        q_grasp_chk, err_g, note_g = self._validate_pose_and_solve_ik(
            [xf, yf, zg],
            check_table_box=True,
            approach_dir=(0.0, 0.0, -1.0),
            jaw_yaw_deg=eff_yaw_deg,
            q_seed=q_hover,
            q_posture=q_hover,
        )
        if q_grasp_chk is None:
            self._finish_action(False, err_g, note_g)
            return False, err_g, note_g

        ee_pos, _ = self._ee_fk(self._q_cmd)
        prefix_traj: np.ndarray | None = None
        q_plan_start = self._q_cmd.copy()
        if float(ee_pos[2]) < 0.09:
            p_up = np.array([ee_pos[0], ee_pos[1], 0.115], dtype=np.float64)
            prefix_traj = self._plan_linear_vertical(
                self._q_cmd, p_up, None, approach_dir_world=None, num_steps=6, max_vel=0.6
            )
            q_plan_start = prefix_traj[-1].copy()

        scene3d = build_obstacle_scene_in_base(
            self.model, self.fk_data, self.meta, enable_barrier=self.enable_barrier
        )
        res = self.plan_safe_move(scene3d, q_plan_start, q_hover, max_vel=1.15)
        if not res["solved"]:
            self._finish_action(False, "planning_failed", "Pick hover path planning failed")
            return False, "planning_failed", "Pick hover path planning failed"

        self._queue.clear()
        self._traj.clear()
        if prefix_traj is not None:
            for wp in prefix_traj:
                self._traj.append(wp)
        for wp in res["q_trajectory"]:
            self._traj.append(wp)
        self._g_cmd = sb.GRIPPER_OPEN_CMD
        self._action_mode = "pick_at"
        self.current_target = ""
        self._target_xy = np.array([xf, yf], dtype=np.float64)
        self._target_grasp_z = zg
        self._desired_close_yaw = (
            None if eff_yaw_deg is None else float(np.deg2rad(eff_yaw_deg))
        )
        self._pick_at_refine = bool(refine)
        self._explicit_jaw_yaw = jaw_yaw_deg is not None
        self._refine_iters = 0
        self._refine_origin_xy = np.array([xf, yf], dtype=np.float64)
        self._prev_yaw = None
        self.fsm_state = "MOVE_TO_HOVER"
        self._settle_ticks = 0
        self.status_note = f"Picking at ({xf:.3f}, {yf:.3f})"
        return True, None, self.status_note

    def start_place_at(
        self,
        x: float,
        y: float,
        *,
        z_drop: float = 0.032,
    ) -> tuple[bool, str | None, str]:
        xf, yf, zd = float(x), float(y), float(z_drop)
        _, err_d, note_d = self._validate_pose_and_solve_ik(
            [xf, yf, zd],
            check_table_box=True,
            approach_dir=None,
            jaw_yaw_deg=None,
        )
        if err_d is not None:
            self._finish_action(False, err_d, note_d)
            return False, err_d, note_d

        ee_pos, r_ee = self._ee_fk(self._q_cmd)
        is_down = float((r_ee @ self.meta.approach_axis_ee)[2]) < -0.5
        prefix_traj: np.ndarray | None = None
        q_plan_start = self._q_cmd.copy()
        if float(ee_pos[2]) < 0.09:
            p_up = np.array([ee_pos[0], ee_pos[1], 0.115], dtype=np.float64)
            prefix_traj = self._plan_linear_vertical(
                self._q_cmd, p_up, None, approach_dir_world=None, num_steps=6, max_vel=0.6
            )
            q_plan_start = prefix_traj[-1].copy()

        if is_down:
            posture_seed = q_plan_start
        else:
            pan_guess = float(np.clip(-np.arctan2(yf, max(xf, 1e-3)), self.meta.q_min[0], self.meta.q_max[0]))
            posture_seed = solve_so101_ik(
                self.model,
                self.fk_data,
                self.meta,
                [xf, yf, 0.080],
                q_seed=np.array([pan_guess, -0.25, 0.75, 1.05, 0.0], dtype=np.float64),
                approach_dir_world=(0.0, 0.0, -1.0),
                jaw_yaw_rad=0.0 if self.enable_barrier else None,
            )

        q_above = solve_so101_ik(
            self.model,
            self.fk_data,
            self.meta,
            np.array([xf, yf, 0.135], dtype=np.float64),
            q_seed=posture_seed,
            approach_dir_world=None,
            q_posture=posture_seed,
        )
        scene3d = build_obstacle_scene_in_base(
            self.model,
            self.fk_data,
            self.meta,
            enable_barrier=self.enable_barrier,
            held_clearance_z=0.025,
        )
        res = self.plan_safe_move(scene3d, q_plan_start, q_above, max_vel=1.1)
        if not res["solved"]:
            self._finish_action(False, "planning_failed", "Place path planning failed")
            return False, "planning_failed", "Place path planning failed"

        self._queue.clear()
        self._traj.clear()
        if prefix_traj is not None:
            for wp in prefix_traj:
                self._traj.append(wp)
        for wp in res["q_trajectory"]:
            self._traj.append(wp)
        self._action_mode = "place_at"
        self.current_target = ""
        self._target_xy = np.array([xf, yf], dtype=np.float64)
        self._target_grasp_z = zd
        self.fsm_state = "LIFT_AND_PLACE"
        self._place_stage = "moving_to_tray"
        self._settle_ticks = 0
        self.status_note = f"Placing at ({xf:.3f}, {yf:.3f})"
        return True, None, self.status_note

    def start_gripper(self, open_pct: float) -> tuple[bool, str | None, str]:
        goal = float(np.clip(float(open_pct), 0.0, 100.0))
        self._queue.clear()
        self._traj.clear()
        self._gripper_start_cmd = float(self._g_cmd)
        self._gripper_goal_cmd = goal
        self._gripper_ticks = 23
        self._action_mode = "gripper"
        self.fsm_state = "GRIPPER_WAIT"
        self._settle_ticks = 0
        self.status_note = f"Gripper -> {goal:.0f}%"
        return True, None, self.status_note

    def _start_next_target(self) -> None:
        if not self._queue:
            self.fsm_state = "IDLE"
            self.current_target = ""
            self._finish_action(True, None, "Completed")
            self._g_cmd = sb.GRIPPER_OPEN_CMD
            self._plan_return_to_look(self._q_cmd)
            return
        self.current_target = self._queue.pop(0)
        self.servo_iter = 0
        self._coarse_miss = 0
        self._retract_attempts = 0
        self._converge_streak = 0
        self._prev_yaw = None
        self.err_history_xy = []
        self.err_history_yaw = []
        self._g_cmd = sb.GRIPPER_OPEN_CMD
        if self._plan_return_to_look(self._q_cmd):
            self.fsm_state = "LOCALIZE_COARSE"
            self.status_note = f"Localizing {self.current_target}"
            self._settle_ticks = 0

    def stop(self) -> None:
        self._queue.clear()
        self._traj.clear()
        self.fsm_state = "IDLE"
        self._finish_action(False, "stopped", "Stopped")

    def reset(self) -> None:
        self._queue.clear()
        self._traj.clear()
        self.fsm_state = "IDLE"
        self.current_target = ""
        self.last_xy_err_mm = 0.0
        self.last_yaw_err_deg = 0.0
        self.last_anisotropy = 1.0
        self.servo_iter = 0
        self.last_action_ok = True
        self.last_error_code = None
        self._action_mode = ""
        self.status_note = "Ready"
        self.err_history_xy = []
        self.err_history_yaw = []
        self.last_detection = None
        self._q_cmd = sb.LOOK_POSE_ARM.copy()
        self._g_cmd = sb.GRIPPER_OPEN_CMD

    def update_scene_flags(
        self, *, enable_barrier: bool, bar_scale: float, cyl_scale: float
    ) -> None:
        self.enable_barrier = bool(enable_barrier)
        self.bar_scale = float(bar_scale)
        self.cyl_scale = float(cyl_scale)

    def needs_camera_frame(self) -> str | None:
        if self.fsm_state == "LOCALIZE_COARSE":
            if not self._traj and self._settle_ticks >= 3:
                return self.meta.overhead_cam_name
            return None
        if self.fsm_state == "IBVS_ALIGN":
            if not self._traj and self._settle_ticks >= 2:
                return self.meta.wrist_cam_name
            return None
        if self.fsm_state == "PICK_AT_REFINE":
            if not self._traj and self._settle_ticks >= 2:
                return self.meta.wrist_cam_name
            return None
        if (
            self.fsm_state == "DESCEND_AND_GRASP"
            and self._descend_stage == "descending"
            and self._action_mode in ("", "pick_named")
        ):
            ee_pos, _ = self._ee_fk(self._q_cmd)
            if ee_pos[2] - self._target_top_z(self.current_target) >= 0.025:
                return self.meta.wrist_cam_name
        return None

    def _enter_ibvs_for_test(
        self, target_name: str, target_pos: np.ndarray, hover_dist_m: float
    ) -> None:
        self.current_target = target_name
        self._target_xy = target_pos[:2].copy()
        self._hover_dist_m = float(hover_dist_m)
        self.fsm_state = "IBVS_ALIGN"
        self._traj.clear()
        self._settle_ticks = 5

    def _enter_grasp_hold_for_test(
        self, target_name: str, q_grasp: np.ndarray
    ) -> None:
        self.current_target = target_name
        self.fsm_state = "DESCEND_AND_GRASP"
        self._descend_stage = "closing"
        self._q_cmd = q_grasp.copy()
        self._g_cmd = sb.GRIPPER_CLOSED_CMD
        self._traj.clear()
        self._hold_ticks = 30

    def _start_descend(self) -> None:
        self.fsm_state = "DESCEND_AND_GRASP"
        self._descend_stage = "descending"
        z_grasp = (
            self._target_grasp_z
            if self._action_mode == "pick_at"
            else self._grasp_z(self.current_target)
        )
        p_grasp = np.array(
            [self._target_xy[0], self._target_xy[1], z_grasp], dtype=np.float64
        )
        traj = self._plan_linear_vertical(
            self._q_cmd,
            p_grasp,
            self._desired_close_yaw,
            approach_dir_world=(0.0, 0.0, -1.0),
            num_steps=10,
            max_vel=0.45,
        )
        self._traj.clear()
        for wp in traj:
            self._traj.append(wp)
        label = self.current_target or "coordinates"
        self.status_note = f"Descending onto {label}"

    def _start_lift_and_place(self) -> None:
        self.fsm_state = "LIFT_AND_PLACE"
        self._place_stage = "lifting"
        ee_pos, _ = self._ee_fk(self._q_cmd)
        p_lift = np.array([ee_pos[0], ee_pos[1], 0.135], dtype=np.float64)
        traj = self._plan_linear_vertical(
            self._q_cmd,
            p_lift,
            None,
            approach_dir_world=None,
            num_steps=8,
            max_vel=0.55,
        )
        self._traj.clear()
        for wp in traj:
            self._traj.append(wp)
        label = self.current_target or "object"
        self.status_note = f"Lifting {label}"

    def step_vision(
        self,
        cam_name: str,
        rgb: np.ndarray,
        q_arm_meas: np.ndarray,
        gripper_cmd_meas: float,
    ) -> vp.VisionDetection | None:
        """Processes a camera image and updates the visual servoing state machine."""
        if self.fsm_state == "PICK_AT_REFINE" and cam_name == self.meta.wrist_cam_name:
            h_img, w_img = rgb.shape[:2]
            calib = vp.compute_camera_calib(
                self.model,
                self.fk_data,
                self.meta,
                cam_name,
                q_arm_meas,
                gripper_cmd_meas,
                w_img,
                h_img,
            )
            det = vp.detect_nearest_object_in_wrist_rgb(
                rgb,
                calib,
                self._refine_origin_xy,
                z_default_m=self._target_grasp_z,
                bar_scale=self.bar_scale,
                cyl_scale=self.cyl_scale,
                max_offset_m=0.045,
                prev_yaw_rad=self._prev_yaw,
            )
            if det.status != "OK":
                self._start_descend()
                return det

            rx = float(
                np.clip(
                    np.clip(det.x_m, self._refine_origin_xy[0] - 0.040, self._refine_origin_xy[0] + 0.040),
                    0.10,
                    0.27,
                )
            )
            ry = float(
                np.clip(
                    np.clip(det.y_m, self._refine_origin_xy[1] - 0.040, self._refine_origin_xy[1] + 0.040),
                    -0.22,
                    0.14,
                )
            )
            self._target_xy = np.array([rx, ry], dtype=np.float64)
            self._prev_yaw = det.yaw_rad
            if not self._explicit_jaw_yaw and det.anisotropy >= 1.8:
                self._desired_close_yaw = _wrap_pi(det.yaw_rad + 0.5 * np.pi)

            ee_pos, _ = self._ee_fk(q_arm_meas)
            xy_err_m = float(np.hypot(rx - ee_pos[0], ry - ee_pos[1]))
            if xy_err_m < 0.002 or self._refine_iters >= 4:
                self._start_descend()
                return det

            self._refine_iters += 1
            z_hover = min(max(self._target_grasp_z + 0.055, 0.068), 0.082)
            next_xy = ee_pos[:2] + 0.75 * (self._target_xy - ee_pos[:2])
            q_next = solve_so101_ik(
                self.model,
                self.fk_data,
                self.meta,
                np.array([next_xy[0], next_xy[1], z_hover], dtype=np.float64),
                q_seed=q_arm_meas,
                approach_dir_world=(0.0, 0.0, -1.0),
                jaw_yaw_rad=self._desired_close_yaw,
                q_posture=q_arm_meas,
            )
            self._enqueue_waypoints(np.vstack([q_arm_meas, q_next]), max_vel=0.8)
            self._settle_ticks = 0
            self.status_note = f"Refining #{self._refine_iters}: dXY={xy_err_m * 1000.0:.2f} mm"
            return det

        if self._action_mode not in ("", "pick_named"):
            return None
        target = self.current_target or "target_bar"
        z_plane = self._target_top_z(target)
        h_img, w_img = rgb.shape[:2]
        calib = vp.compute_camera_calib(
            self.model,
            self.fk_data,
            self.meta,
            cam_name,
            q_arm_meas,
            gripper_cmd_meas,
            w_img,
            h_img,
        )
        use_roi = cam_name == self.meta.wrist_cam_name
        det = vp.estimate_target_pose_from_rgb(
            rgb,
            target,
            calib,
            z_plane,
            use_roi=use_roi,
            prev_yaw_rad=self._prev_yaw,
            hover_dist_m=self._hover_dist_m if use_roi else None,
            approach_axis_ee=self.meta.approach_axis_ee if use_roi else None,
            border_margin_px=4 if use_roi else 2,
        )
        self.last_detection = det

        if self.fsm_state == "LOCALIZE_COARSE" and cam_name == self.meta.overhead_cam_name:
            if det.status != "OK":
                self._coarse_miss += 1
                if self._coarse_miss >= 3:
                    self._queue.clear()
                    self.fsm_state = "IDLE"
                    self._finish_action(
                        False, "planning_failed", f"{target} not visible in overhead_cam"
                    )
                return det

            self._coarse_miss = 0
            self._target_xy = np.array([det.x_m, det.y_m], dtype=np.float64)
            self._prev_yaw = det.yaw_rad
            self.last_anisotropy = det.anisotropy
            self._desired_close_yaw = (
                _wrap_pi(det.yaw_rad + 0.5 * np.pi)
                if det.anisotropy >= 2.0
                else (0.0 if self.enable_barrier else None)
            )
            p_hover = np.array(
                [det.x_m, det.y_m, self._hover_z(target)], dtype=np.float64
            )
            q_hover = solve_so101_ik(
                self.model,
                self.fk_data,
                self.meta,
                p_hover,
                q_seed=q_arm_meas,
                approach_dir_world=(0.0, 0.0, -1.0),
                jaw_yaw_rad=self._desired_close_yaw,
            )
            scene3d = build_obstacle_scene_in_base(
                self.model, self.fk_data, self.meta, enable_barrier=self.enable_barrier
            )
            res = self.plan_safe_move(scene3d, q_arm_meas, q_hover, max_vel=1.2)
            if not res["solved"]:
                self._queue.clear()
                self._traj.clear()
                self.fsm_state = "IDLE"
                self._finish_action(
                    False, "planning_failed", "Hover path planning failed"
                )
                return det
            self._traj.clear()
            for wp in res["q_trajectory"]:
                self._traj.append(wp)
            self.fsm_state = "MOVE_TO_HOVER"
            self._settle_ticks = 0
            self.status_note = f"Moving to hover over {target}"
            return det

        if self.fsm_state == "IBVS_ALIGN" and cam_name == self.meta.wrist_cam_name:
            if det.status != "OK":
                self._converge_streak = 0
                self._retract_attempts += 1
                if self._retract_attempts <= 2:
                    ee_pos, _ = self._ee_fk(q_arm_meas)
                    p_up = ee_pos + np.array([0.0, 0.0, 0.04], dtype=np.float64)
                    traj = self._plan_linear_vertical(
                        q_arm_meas,
                        p_up,
                        None,
                        approach_dir_world=None,
                        num_steps=5,
                        max_vel=0.5,
                    )
                    self._traj.clear()
                    for wp in traj:
                        self._traj.append(wp)
                    self.fsm_state = "RECOVER_RETRACT"
                    self._settle_ticks = 0
                    self.status_note = (
                        f"Target lost; retracting (+4 cm #{self._retract_attempts})"
                    )
                else:
                    self._retract_attempts = 0
                    self._prev_yaw = None
                    if self._plan_return_to_look(q_arm_meas):
                        self.fsm_state = "LOCALIZE_COARSE"
                        self._settle_ticks = 0
                        self.status_note = "Re-localizing via overhead_cam"
                return det

            self._retract_attempts = 0
            self._prev_yaw = det.yaw_rad
            self.last_anisotropy = det.anisotropy
            self._target_xy = np.array([det.x_m, det.y_m], dtype=np.float64)
            self._desired_close_yaw = (
                _wrap_pi(det.yaw_rad + 0.5 * np.pi)
                if det.anisotropy >= 2.0
                else (0.0 if self.enable_barrier else None)
            )

            ee_pos, r_ee = self._ee_fk(q_arm_meas)
            xy_err_m = float(np.hypot(det.x_m - ee_pos[0], det.y_m - ee_pos[1]))
            if self._desired_close_yaw is not None:
                pa = r_ee @ self.meta.closing_axis_ee
                cur_yaw = float(np.arctan2(pa[1], pa[0]))
                yaw_err_rad = abs(_wrap_mod_pi(self._desired_close_yaw - cur_yaw))
            else:
                yaw_err_rad = 0.0

            self.last_xy_err_mm = xy_err_m * 1000.0
            self.last_yaw_err_deg = float(np.rad2deg(yaw_err_rad))
            self.err_history_xy.append(self.last_xy_err_mm)
            self.err_history_yaw.append(self.last_yaw_err_deg)

            converged = xy_err_m < 0.001 and (
                self._desired_close_yaw is None or yaw_err_rad < np.deg2rad(2.0)
            )
            self._converge_streak = self._converge_streak + 1 if converged else 0
            if self._converge_streak >= 2:
                self._start_descend()
                return det
            if self.servo_iter >= 10:
                if xy_err_m < 0.005:
                    self._start_descend()
                else:
                    self.servo_iter = 0
                    self._converge_streak = 0
                    self._prev_yaw = None
                    if self._plan_return_to_look(q_arm_meas):
                        self.fsm_state = "LOCALIZE_COARSE"
                        self._settle_ticks = 0
                        self.status_note = "IBVS unconverged; re-localizing"
                return det

            self.servo_iter += 1
            next_xy = ee_pos[:2] + 0.65 * (self._target_xy - ee_pos[:2])
            p_next = np.array(
                [next_xy[0], next_xy[1], self._hover_z(target)], dtype=np.float64
            )
            q_next = solve_so101_ik(
                self.model,
                self.fk_data,
                self.meta,
                p_next,
                q_seed=q_arm_meas,
                approach_dir_world=(0.0, 0.0, -1.0),
                jaw_yaw_rad=self._desired_close_yaw,
                q_posture=q_arm_meas,
            )
            self._enqueue_waypoints(np.vstack([q_arm_meas, q_next]), max_vel=0.8)
            self._settle_ticks = 0
            self.status_note = (
                f"IBVS #{self.servo_iter}: dXY={self.last_xy_err_mm:.2f} mm"
            )
            return det

        if (
            self.fsm_state == "DESCEND_AND_GRASP"
            and self._descend_stage == "descending"
            and cam_name == self.meta.wrist_cam_name
            and det.status == "OK"
        ):
            ee_pos, _ = self._ee_fk(q_arm_meas)
            if ee_pos[2] - z_plane >= 0.025:
                shift_m = float(
                    np.hypot(det.x_m - self._target_xy[0], det.y_m - self._target_xy[1])
                )
                if shift_m > 0.003:
                    self._target_xy = np.array([det.x_m, det.y_m], dtype=np.float64)
                    self._prev_yaw = det.yaw_rad
                    p_hover = np.array(
                        [det.x_m, det.y_m, self._hover_z(target)], dtype=np.float64
                    )
                    q_hover = solve_so101_ik(
                        self.model,
                        self.fk_data,
                        self.meta,
                        p_hover,
                        q_seed=q_arm_meas,
                        approach_dir_world=(0.0, 0.0, -1.0),
                        jaw_yaw_rad=self._desired_close_yaw,
                        q_posture=q_arm_meas,
                    )
                    self._enqueue_waypoints(
                        np.vstack([q_arm_meas, q_hover]), max_vel=0.8
                    )
                    self.fsm_state = "IBVS_ALIGN"
                    self.servo_iter = 0
                    self._converge_streak = 0
                    self._settle_ticks = 0
                    self.status_note = "Nudge detected mid-descent; re-aligning"
        return det

    def step_control(
        self, q_arm_meas: np.ndarray, gripper_cmd_meas: float, dt_s: float = 0.02
    ) -> tuple[np.ndarray, float]:
        """Advances motion queues and state transitions at 50 Hz."""
        del dt_s
        if self._traj:
            self._q_cmd = self._traj.popleft()
            self._settle_ticks = 0
            return self._q_cmd.copy(), float(self._g_cmd)

        self._settle_ticks += 1

        if self.fsm_state == "MOVE_EE" and self._settle_ticks >= 2:
            self.fsm_state = "IDLE"
            self._finish_action(True, None, "Arrived")
        elif self.fsm_state == "GRIPPER_WAIT":
            self._gripper_ticks -= 1
            frac = min(1.0, max(0.0, (23 - self._gripper_ticks) / 15.0))
            self._g_cmd = (
                1.0 - frac
            ) * self._gripper_start_cmd + frac * self._gripper_goal_cmd
            if self._gripper_ticks <= 0:
                self._g_cmd = self._gripper_goal_cmd
                self.fsm_state = "IDLE"
                self._finish_action(True, None, "Gripper updated")
        elif self.fsm_state == "MOVE_TO_HOVER" and self._settle_ticks >= 3:
            if self._action_mode == "pick_at":
                if self._pick_at_refine:
                    self.fsm_state = "PICK_AT_REFINE"
                    self._refine_iters = 0
                    self._settle_ticks = 0
                    self.status_note = "Refining grasp via wrist_cam"
                else:
                    self._start_descend()
            else:
                self.fsm_state = "IBVS_ALIGN"
                self.servo_iter = 0
                self._converge_streak = 0
                self.status_note = f"IBVS aligning {self.current_target}"
        elif self.fsm_state == "RECOVER_RETRACT" and self._settle_ticks >= 3:
            self.fsm_state = "IBVS_ALIGN"
            self.status_note = "Retrying IBVS after retract"
        elif self.fsm_state == "DESCEND_AND_GRASP":
            if self._descend_stage == "descending" and self._settle_ticks >= 3:
                self._descend_stage = "closing"
                self._hold_ticks = 30  # 0.60 s smooth close & settle >= 0.45 s
                self.status_note = "Closing gripper"
            elif self._descend_stage == "closing":
                self._hold_ticks -= 1
                # Ramp gripper gently from open -> closed over first 15 ticks (0.30 s)
                frac = min(1.0, max(0.0, (30 - self._hold_ticks) / 15.0))
                self._g_cmd = (
                    1.0 - frac
                ) * sb.GRIPPER_OPEN_CMD + frac * sb.GRIPPER_CLOSED_CMD
                if self._hold_ticks <= 0:
                    if float(gripper_cmd_meas) < 8.0:
                        self._g_cmd = sb.GRIPPER_OPEN_CMD
                        self._prev_yaw = None
                        if self._action_mode == "pick_at":
                            self.fsm_state = "IDLE"
                            self._finish_action(False, "grasp_slip", "Grasp slip detected")
                        elif self._plan_return_to_look(q_arm_meas):
                            self.fsm_state = "LOCALIZE_COARSE"
                            self._settle_ticks = 0
                            self.status_note = "Grasp slip detected; re-localizing"
                    else:
                        self._start_lift_and_place()
        elif self.fsm_state == "LIFT_AND_PLACE":
            if self._place_stage == "lifting" and self._settle_ticks >= 2:
                if float(gripper_cmd_meas) < 8.0:
                    self._g_cmd = sb.GRIPPER_OPEN_CMD
                    self._prev_yaw = None
                    if self._action_mode == "pick_at":
                        self.fsm_state = "IDLE"
                        self._finish_action(False, "grasp_slip", "Grasp lost during lift")
                    elif self._plan_return_to_look(q_arm_meas):
                        self.fsm_state = "LOCALIZE_COARSE"
                        self._settle_ticks = 0
                        self.status_note = "Grasp lost during lift; re-localizing"
                    return self._q_cmd.copy(), float(self._g_cmd)
                if self._action_mode == "pick_at":
                    self.fsm_state = "IDLE"
                    self._finish_action(True, None, "Picked object")
                    return self._q_cmd.copy(), float(self._g_cmd)
                self._place_stage = "moving_to_tray"
                dx, dy = self._tray_drop_xy(self.current_target)
                p_above = np.array([dx, dy, 0.135], dtype=np.float64)
                q_above = solve_so101_ik(
                    self.model,
                    self.fk_data,
                    self.meta,
                    p_above,
                    q_seed=q_arm_meas,
                    approach_dir_world=None,
                    q_posture=q_arm_meas,
                )
                scene3d = build_obstacle_scene_in_base(
                    self.model,
                    self.fk_data,
                    self.meta,
                    enable_barrier=self.enable_barrier,
                    held_clearance_z=0.025,
                )
                res = self.plan_safe_move(scene3d, q_arm_meas, q_above, max_vel=1.1)
                if not res["solved"]:
                    self._queue.clear()
                    self._traj.clear()
                    self.fsm_state = "IDLE"
                    self._finish_action(
                        False, "planning_failed", "Tray path planning failed"
                    )
                    return self._q_cmd.copy(), float(self._g_cmd)
                self._traj.clear()
                for wp in res["q_trajectory"]:
                    self._traj.append(wp)
                self.status_note = "Routing to sorting tray"
            elif self._place_stage == "moving_to_tray" and self._settle_ticks >= 2:
                self._place_stage = "lowering"
                if self._action_mode == "place_at":
                    dx, dy = float(self._target_xy[0]), float(self._target_xy[1])
                    z_drop = float(self._target_grasp_z)
                else:
                    dx, dy = self._tray_drop_xy(self.current_target)
                    z_drop = 0.004 + self._grasp_z(self.current_target) + 0.014
                p_drop = np.array([dx, dy, z_drop], dtype=np.float64)
                traj = self._plan_linear_vertical(
                    q_arm_meas,
                    p_drop,
                    None,
                    approach_dir_world=None,
                    num_steps=8,
                    max_vel=0.45,
                )
                self._traj.clear()
                for wp in traj:
                    self._traj.append(wp)
                self.status_note = "Lowering object"
            elif self._place_stage == "lowering" and self._settle_ticks >= 2:
                self._place_stage = "releasing"
                self._g_cmd = sb.GRIPPER_OPEN_CMD
                self._hold_ticks = 23  # 0.46 s >= 0.45 s
                self.status_note = "Releasing object"
            elif self._place_stage == "releasing":
                self._hold_ticks -= 1
                if self._hold_ticks <= 0:
                    self._place_stage = "retracting"
                    if self._action_mode == "place_at":
                        dx, dy = float(self._target_xy[0]), float(self._target_xy[1])
                    else:
                        dx, dy = self._tray_drop_xy(self.current_target)
                    p_up = np.array([dx, dy, 0.135], dtype=np.float64)
                    traj = self._plan_linear_vertical(
                        q_arm_meas,
                        p_up,
                        None,
                        approach_dir_world=None,
                        num_steps=7,
                        max_vel=0.55,
                    )
                    self._traj.clear()
                    for wp in traj:
                        self._traj.append(wp)
                    self.status_note = "Retracting arm"
            elif self._place_stage == "retracting" and self._settle_ticks >= 2:
                if self._action_mode == "place_at":
                    self.fsm_state = "IDLE"
                    self._finish_action(True, None, "Placed object")
                else:
                    self._start_next_target()

        return self._q_cmd.copy(), float(self._g_cmd)
