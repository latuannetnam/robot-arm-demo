"""Simulation-side MuJoCo Studio plugin (hot-reloaded on save)."""

import importlib
import os
import pathlib
from typing import Any

import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

import agent_bridge as ab
import arm_controller as ac
import messages as user_messages
import scene_builder as sb
import vision_pipeline as vp

SCENE_XML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "scene.xml"
)


class SimPlugin(plugin.SimPlugin):
    """Manages SO-101 scene compilation, Renderer lifecycle, and closed-loop servoing."""

    seed: int = 0
    bar_scale: float = 1.0
    cyl_scale: float = 1.0
    enable_barrier: bool = False
    active_cam: str = "overhead_cam"
    randomize_requested: bool = True

    spec: mujoco.MjSpec | None = None
    meta: sb.RobotKinematicsMeta | None = None
    controller: ac.VisualServoController | None = None
    _step_count: int = 0
    _pending_nudge: bool = False
    _nudge_seq: int = 0
    _force_preview: bool = True
    _config_revision: int = 0
    _bridge: Any = None
    _renderers: dict[str, mujoco.Renderer] | None = None

    def _close_renderers(self) -> None:
        if not self._renderers:
            self._renderers = {}
            return
        for renderer in self._renderers.values():
            try:
                renderer.close()
            except Exception:
                pass
        self._renderers = {}

    def _get_renderer(
        self, model: mujoco.MjModel, key: str, width: int, height: int
    ) -> mujoco.Renderer:
        if self._renderers is None:
            self._renderers = {}
        r = self._renderers.get(key)
        if r is None:
            r = mujoco.Renderer(model, height=height, width=width)
            self._renderers[key] = r
        return r

    def _reload_helpers(self) -> None:
        importlib.reload(sb)
        importlib.reload(vp)
        importlib.reload(ac)

    def _ensure_bridge(self) -> None:
        if self._bridge is None:
            self._bridge = ab.ensure_bridge()
        if self._bridge is not None:
            self._bridge.attach_plugin(self)

    def _apply_initial_poses(
        self, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        if self.meta is None:
            return
        data.qpos[list(self.meta.arm_qpos_indices)] = sb.LOOK_POSE_ARM
        grip_ctrl = sb.gripper_cmd_to_ctrl(self.meta, sb.GRIPPER_OPEN_CMD)
        data.joint(self.meta.gripper_joint_name).qpos = grip_ctrl
        for i, aname in enumerate(self.meta.arm_actuator_names):
            data.actuator(aname).ctrl = float(sb.LOOK_POSE_ARM[i])
        data.actuator(self.meta.gripper_actuator_name).ctrl = grip_ctrl

        poses = sb.sample_spawn_poses(
            seed=self.seed, bar_scale=self.bar_scale, cyl_scale=self.cyl_scale
        )
        for tname, (pos3, quat4) in poses.items():
            jname = f"{tname}_free"
            data.joint(jname).qpos[:3] = pos3
            data.joint(jname).qpos[3:7] = quat4
            data.joint(jname).qvel[:] = 0.0
        mujoco.mj_forward(model, data)

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        if self._bridge is not None:
            self._bridge.mark_sim_tick()
        self._reload_helpers()
        self.spec, watch_paths = sb.build_scene_spec(
            seed=self.seed,
            bar_scale=self.bar_scale,
            cyl_scale=self.cyl_scale,
            enable_barrier=self.enable_barrier,
        )
        for mod in (vp, ac):
            p = str(pathlib.Path(mod.__file__).resolve())
            if p not in watch_paths:
                watch_paths.append(p)
        self.handle.set_model(self.spec, watch=watch_paths)
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self._close_renderers()
        self.meta = sb.inspect_so101_meta(event.model)
        self.controller = ac.VisualServoController(
            event.model,
            self.meta,
            enable_barrier=self.enable_barrier,
            bar_scale=self.bar_scale,
            cyl_scale=self.cyl_scale,
        )
        self._step_count = 0
        self._force_preview = True
        if self.randomize_requested:
            self.randomize_requested = False
            self._apply_initial_poses(event.model, event.data)
            self.controller.reset()
        else:
            q_meas = event.data.qpos[list(self.meta.arm_qpos_indices)].copy()
            g_meas = sb.gripper_qpos_to_cmd(
                self.meta,
                float(event.data.joint(self.meta.gripper_joint_name).qpos[0]),
            )
            self.controller._q_cmd = q_meas
            self.controller._g_cmd = g_meas
        self._ensure_bridge()
        if self._bridge is not None:
            self._bridge.notify_post_model()

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self._reload_helpers()
            self._ensure_bridge()
            self.handle.reload()

    @messages.handler
    def on_scene_config(self, snapshot: user_messages.SceneConfigSnapshot) -> None:
        need_reload = (
            snapshot.seed != self.seed
            or abs(snapshot.bar_scale - self.bar_scale) > 1e-6
            or abs(snapshot.cyl_scale - self.cyl_scale) > 1e-6
            or snapshot.enable_barrier != self.enable_barrier
        )
        if snapshot.seed != self.seed:
            self.randomize_requested = True
        self.seed = int(snapshot.seed)
        self.bar_scale = float(snapshot.bar_scale)
        self.cyl_scale = float(snapshot.cyl_scale)
        self.enable_barrier = bool(snapshot.enable_barrier)
        new_cam = (
            snapshot.active_cam
            if snapshot.active_cam in ("wrist_cam", "overhead_cam")
            else "overhead_cam"
        )
        if new_cam != self.active_cam:
            self._force_preview = True
        self.active_cam = new_cam
        if self.controller is not None:
            self.controller.update_scene_flags(
                enable_barrier=self.enable_barrier,
                bar_scale=self.bar_scale,
                cyl_scale=self.cyl_scale,
            )
        if need_reload:
            self.handle.reload()

    @messages.handler
    def on_command(self, event: user_messages.ControllerCommandEvent) -> None:
        act = event.action
        if act in ("pick_auto", "pick_bar", "pick_cyl"):
            if self.controller is not None:
                self.controller.start_pick(act)
        elif act == "stop":
            if self.controller is not None:
                self.controller.stop()
        elif act == "reset":
            self.randomize_requested = True
            self.handle.reload()
        elif act == "randomize":
            self.randomize_requested = True
            self.handle.reload()
        elif act == "nudge":
            self._pending_nudge = True

    @messages.handler
    def on_bake(self, event: user_messages.BakeEvent) -> None:
        del event
        if self.spec is None:
            return
        with open(SCENE_XML, "w", encoding="utf-8") as f:
            f.write(self.spec.to_xml())
        self.handle.dispatch(messages.LoadModelEvent(path=SCENE_XML))

    def _apply_nudge(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        target = (
            self.controller.current_target
            if self.controller is not None and self.controller.current_target
            else "target_bar"
        )
        jname = f"{target}_free"
        self._nudge_seq += 1
        rng = np.random.default_rng(1000 + self.seed * 31 + self._nudge_seq)
        cur_xy = data.joint(jname).qpos[:2].copy()
        for _ in range(25):
            ang = float(rng.uniform(-np.pi, np.pi))
            dist = float(rng.uniform(0.022, 0.036))
            cand = cur_xy + dist * np.array([np.cos(ang), np.sin(ang)])
            cand[0] = float(np.clip(cand[0], 0.16, 0.25))
            cand[1] = float(np.clip(cand[1], 0.020, 0.11))
            if float(np.linalg.norm(cand - cur_xy)) >= 0.018:
                data.joint(jname).qpos[:2] = cand
                break
        if target == "target_bar":
            dyaw = float(rng.uniform(-0.35, 0.35))
            q_cur = data.joint(jname).qpos[3:7].copy()
            q_rot = np.array([np.cos(0.5 * dyaw), 0.0, 0.0, np.sin(0.5 * dyaw)])
            q_new = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_new, q_rot, q_cur)
            data.joint(jname).qpos[3:7] = q_new
        data.joint(jname).qvel[:] = 0.0
        mujoco.mj_forward(model, data)

    def _build_vision_only_status(
        self, model: mujoco.MjModel, data: mujoco.MjData, sim_time: float
    ) -> dict[str, Any]:
        assert self.meta is not None and self.controller is not None
        q_meas = data.qpos[list(self.meta.arm_qpos_indices)].copy()
        g_meas = sb.gripper_qpos_to_cmd(
            self.meta, float(data.joint(self.meta.gripper_joint_name).qpos[0])
        )
        ee_pos, _ = self.controller._ee_fk(q_meas)
        return {
            "ok": True,
            "error_code": self.controller.last_error_code,
            "sim_time": round(float(sim_time), 4),
            "fsm_state": self.controller.fsm_state,
            "is_busy": self.controller.is_busy(),
            "status_note": self.controller.status_note,
            "action_seq": int(self.controller.action_seq),
            "last_action_ok": bool(self.controller.last_action_ok),
            "last_error_code": self.controller.last_error_code,
            "ee_pos_m": [round(float(v), 4) for v in ee_pos],
            "q_arm_rad": [round(float(v), 4) for v in q_meas],
            "gripper_meas_pct": round(float(g_meas), 2),
            "enable_barrier": bool(self.enable_barrier),
            "seed": int(self.seed),
            "bar_scale": round(float(self.bar_scale), 3),
            "cyl_scale": round(float(self.cyl_scale), 3),
            "config_revision": int(self._config_revision),
        }

    def execute_bridge_observe(
        self,
        kind: str,
        payload: dict[str, Any],
        model: mujoco.MjModel,
        data: mujoco.MjData,
        sim_time: float,
    ) -> tuple[int, dict[str, Any], dict[str, np.ndarray]]:
        if self.meta is None or self.controller is None:
            return 503, {"ok": False, "error_code": "sim_paused", "message": "Simulation not initialized"}, {}
        state = self._build_vision_only_status(model, data, sim_time)
        if kind == "status":
            return 200, state, {}

        cam_sel = str(payload.get("cam", "both")).lower()
        use_grid = bool(payload.get("grid", False))
        grid_z = float(payload.get("grid_z", 0.0))
        q_meas = data.qpos[list(self.meta.arm_qpos_indices)].copy()
        g_meas = sb.gripper_qpos_to_cmd(
            self.meta, float(data.joint(self.meta.gripper_joint_name).qpos[0])
        )
        imgs: dict[str, np.ndarray] = {}
        cams: list[tuple[str, str, int, int]] = []
        if cam_sel in ("both", "overhead", "overhead_cam"):
            cams.append((self.meta.overhead_cam_name, "obs_oh", 640, 480))
        if cam_sel in ("both", "wrist", "wrist_cam"):
            cams.append((self.meta.wrist_cam_name, "obs_wr", 320, 240))
        for cam_name, rkey, w, h in cams:
            ren = self._get_renderer(model, rkey, w, h)
            ren.update_scene(data, camera=cam_name)
            rgb = ren.render().copy()
            if use_grid:
                cal = vp.compute_camera_calib(
                    model, self.controller.fk_data, self.meta, cam_name, q_meas, g_meas, w, h
                )
                rgb = vp.draw_world_xy_grid(
                    rgb,
                    cal,
                    z_plane_m=grid_z,
                    show_ee_crosshair=(cam_name == self.meta.wrist_cam_name),
                )
            imgs[cam_name] = rgb
        return 200, state, imgs

    def execute_bridge_command(
        self, kind: str, payload: dict[str, Any], bridge: Any
    ) -> tuple[int, dict[str, Any], Any]:
        if self.meta is None or self.controller is None:
            return 503, {"ok": False, "error_code": "sim_paused", "message": "Simulation not ready"}, None

        if kind == "stop":
            self.controller.stop()
            return 200, {"ok": True, "error_code": None, "status_note": "Stopped"}, None

        if kind == "reset":
            self.controller.stop()
            if bool(payload.get("defaults", False)):
                self.seed = 0
                self.enable_barrier = False
                self.bar_scale = 1.0
                self.cyl_scale = 1.0
            else:
                if "seed" in payload and payload["seed"] is not None:
                    self.seed = max(0, int(payload["seed"]))
                if "barrier" in payload and payload["barrier"] is not None:
                    bval = payload["barrier"]
                    if isinstance(bval, bool):
                        self.enable_barrier = bval
                    else:
                        self.enable_barrier = str(bval).lower() in ("on", "true", "1", "yes")
                if "bar_scale" in payload and payload["bar_scale"] is not None:
                    self.bar_scale = float(np.clip(float(payload["bar_scale"]), 0.75, 1.35))
                if "cyl_scale" in payload and payload["cyl_scale"] is not None:
                    self.cyl_scale = float(np.clip(float(payload["cyl_scale"]), 0.75, 1.35))
            self._config_revision += 1
            self.randomize_requested = True
            self._force_preview = True
            reset_evt = bridge.begin_reset_wait()
            self.handle.reload()
            return 200, {"ok": True, "error_code": None, "status_note": "Resetting"}, reset_evt

        if kind == "nudge":
            self._pending_nudge = True
            return 200, {"ok": True, "error_code": None, "status_note": "Nudged"}, None

        if self.controller.is_busy():
            return (
                409,
                {
                    "ok": False,
                    "error_code": "busy",
                    "message": f"Robot is busy ({self.controller.fsm_state})",
                },
                None,
            )

        init_seq = int(self.controller.action_seq)
        if kind == "move_ee":
            yaw_raw = payload.get("jaw_yaw")
            ok, err, note = self.controller.start_move_ee(
                float(payload["x"]),
                float(payload["y"]),
                float(payload["z"]),
                jaw_yaw_deg=None if yaw_raw is None else float(yaw_raw),
                pitch=str(payload.get("pitch", "auto")),  # type: ignore[arg-type]
            )
        elif kind == "pick_at":
            yaw_raw = payload.get("jaw_yaw")
            ok, err, note = self.controller.start_pick_at(
                float(payload["x"]),
                float(payload["y"]),
                z_grasp=float(payload.get("z_grasp", 0.014)),
                jaw_yaw_deg=None if yaw_raw is None else float(yaw_raw),
                refine=bool(payload.get("refine", False)),
            )
        elif kind == "place_at":
            ok, err, note = self.controller.start_place_at(
                float(payload["x"]),
                float(payload["y"]),
                z_drop=float(payload.get("z_drop", 0.032)),
            )
        elif kind == "gripper":
            ok, err, note = self.controller.start_gripper(float(payload["open_pct"]))
        elif kind == "pick_named":
            target = str(payload.get("target", "auto")).lower()
            mode_map = {"bar": "pick_bar", "cyl": "pick_cyl", "auto": "pick_auto"}
            if target not in mode_map:
                return 400, {"ok": False, "error_code": "invalid_args", "message": f"Invalid target {target!r}"}, None
            self.controller.start_pick(mode_map[target])  # type: ignore[arg-type]
            ok = bool(self.controller.is_busy() or self.controller.last_action_ok)
            err = None if self.controller.is_busy() else self.controller.last_error_code
            note = self.controller.status_note
        else:
            return 400, {"ok": False, "error_code": "invalid_args", "message": f"Unknown action {kind!r}"}, None

        status = 200 if ok else 400
        return (
            status,
            {"ok": ok, "error_code": err, "status_note": note, "initial_action_seq": init_seq},
            None,
        )

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        if self.meta is None or self.controller is None:
            return
        self._ensure_bridge()
        if self._bridge is not None:
            self._bridge.mark_sim_tick(float(event.data.time))
            self._bridge.drain_pre_step(self)
        if self._pending_nudge:
            self._pending_nudge = False
            self._apply_nudge(event.model, event.data)

        if self._step_count % 10 == 0:
            q_meas = event.data.qpos[list(self.meta.arm_qpos_indices)].copy()
            g_meas = sb.gripper_qpos_to_cmd(
                self.meta, float(event.data.joint(self.meta.gripper_joint_name).qpos[0])
            )
            q_cmd, g_cmd = self.controller.step_control(q_meas, g_meas, dt_s=0.02)
            for i, aname in enumerate(self.meta.arm_actuator_names):
                event.data.actuator(aname).ctrl = float(q_cmd[i])
            event.data.actuator(self.meta.gripper_actuator_name).ctrl = (
                sb.gripper_cmd_to_ctrl(self.meta, g_cmd)
            )
            if self._bridge is not None:
                self._bridge.mark_sim_tick(float(event.data.time))

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        self._step_count += 1
        if self.meta is None or self.controller is None:
            return
        if self._bridge is not None:
            self._bridge.mark_sim_tick(float(event.data.time))
            self._bridge.drain_post_step(self, event.model, event.data)
        run_vision_tick = self._step_count % 40 == 0
        if not run_vision_tick and not self._force_preview:
            return
        self._force_preview = False

        model, data = event.model, event.data
        q_meas = data.qpos[list(self.meta.arm_qpos_indices)].copy()
        g_meas = sb.gripper_qpos_to_cmd(
            self.meta, float(data.joint(self.meta.gripper_joint_name).qpos[0])
        )

        rendered: dict[str, np.ndarray] = {}
        if run_vision_tick:
            cam_req = self.controller.needs_camera_frame()
            if cam_req == self.meta.overhead_cam_name:
                r_oh = self._get_renderer(model, "oh_ctrl", 640, 480)
                r_oh.update_scene(data, camera=self.meta.overhead_cam_name)
                rgb_oh = r_oh.render().copy()
                rendered[cam_req] = rgb_oh
                self.controller.step_vision(cam_req, rgb_oh, q_meas, g_meas)
            elif cam_req == self.meta.wrist_cam_name:
                r_wr = self._get_renderer(model, "wr_ctrl", 320, 240)
                r_wr.update_scene(data, camera=self.meta.wrist_cam_name)
                rgb_wr = r_wr.render().copy()
                rendered[cam_req] = rgb_wr
                self.controller.step_vision(cam_req, rgb_wr, q_meas, g_meas)

        # Render UI preview camera (320x240) and overlay
        preview_cam = self.active_cam
        if preview_cam == self.meta.wrist_cam_name and "wrist_cam" in rendered:
            rgb_prev = rendered["wrist_cam"]
        else:
            r_prev = self._get_renderer(model, f"prev_{preview_cam}", 320, 240)
            r_prev.update_scene(data, camera=preview_cam)
            rgb_prev = r_prev.render().copy()

        target_name = self.controller.current_target or "target_bar"
        cal_prev = vp.compute_camera_calib(
            model,
            self.controller.fk_data,
            self.meta,
            preview_cam,
            q_meas,
            g_meas,
            320,
            240,
        )
        z_plane = self.controller._target_top_z(target_name)
        is_wrist = preview_cam == self.meta.wrist_cam_name
        det_prev = vp.estimate_target_pose_from_rgb(
            rgb_prev,
            target_name,
            cal_prev,
            z_plane,
            use_roi=is_wrist,
            prev_yaw_rad=self.controller._prev_yaw,
            hover_dist_m=self.controller._hover_dist_m if is_wrist else None,
            approach_axis_ee=self.meta.approach_axis_ee if is_wrist else None,
            border_margin_px=4 if is_wrist else 2,
        )
        overlay = vp.annotate_camera_frame(rgb_prev, det_prev)

        true_loc_err_mm = 0.0
        if det_prev.status == "OK":
            true_xy = data.body(target_name).xpos[:2]
            true_loc_err_mm = float(
                np.hypot(det_prev.x_m - true_xy[0], det_prev.y_m - true_xy[1]) * 1000.0
            )

        contour_flat: tuple[float, ...] = ()
        if det_prev.contour_uv is not None and len(det_prev.contour_uv) >= 3:
            step_pt = max(1, len(det_prev.contour_uv) // 32)
            contour_flat = tuple(
                float(v) for v in det_prev.contour_uv[::step_pt].reshape(-1)
            )

        self.handle.send_to_viewer(
            user_messages.VisionTelemetrySnapshot(
                fsm_state=self.controller.fsm_state,
                target_name=target_name,
                active_cam=preview_cam,
                xy_err_mm=float(self.controller.last_xy_err_mm),
                yaw_err_deg=float(self.controller.last_yaw_err_deg),
                anisotropy=float(
                    det_prev.anisotropy
                    if det_prev.status == "OK"
                    else self.controller.last_anisotropy
                ),
                true_loc_err_mm=true_loc_err_mm,
                servo_iter=int(self.controller.servo_iter),
                status_note=self.controller.status_note,
                img_w=320,
                img_h=240,
                rgb_bytes=overlay.tobytes(),
                contour_uv_flat=contour_flat,
                crosshair_uv=det_prev.crosshair_uv,
                axis_uv=det_prev.axis_uv,
                err_history_xy=tuple(self.controller.err_history_xy[-60:]),
                err_history_yaw=tuple(self.controller.err_history_yaw[-60:]),
                seed=int(self.seed),
                bar_scale=float(self.bar_scale),
                cyl_scale=float(self.cyl_scale),
                enable_barrier=bool(self.enable_barrier),
                config_revision=int(self._config_revision),
            )
        )
        if self._bridge is not None:
            self._bridge.mark_sim_tick(float(event.data.time))

    @messages.handler
    def on_exit(self, event: messages.ExitEvent) -> bool:
        del event
        ab.shutdown_bridge()
        self._bridge = None
        self._close_renderers()
        return False
