"""Viewer-side Dear ImGui Studio plugin (hot-reloaded on save)."""

import os
import pathlib

from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

import messages as user_messages

imgui = app_plugins.imgui

WORKSPACE_DIR = pathlib.Path(os.path.abspath(__file__)).parent


def _col_u32(r: float, g: float, b: float, a: float = 1.0) -> int:
    return int(imgui.ColorConvertFloat4ToU32(imgui.Vec4(r, g, b, a)))


class ViewerPlugin(plugin.ViewerPlugin):
    """SO-101 Visual Servoing Lab panel: live camera, telemetry, and controls."""

    seed: int = 0
    bar_scale: float = 1.0
    cyl_scale: float = 1.0
    enable_barrier: bool = False
    active_cam: str = "overhead_cam"
    window_open: bool = True
    _user_selected_cam: bool = False

    telemetry: user_messages.VisionTelemetrySnapshot = (
        user_messages.VisionTelemetrySnapshot()
    )
    _cam_tex_id: int = 0
    _last_uploaded_snap_id: int = 0
    _last_config_revision: int = 0

    @messages.handler
    def on_telemetry(
        self, snapshot: user_messages.VisionTelemetrySnapshot
    ) -> None:
        self.telemetry = snapshot
        if not self._user_selected_cam and snapshot.active_cam in (
            "overhead_cam",
            "wrist_cam",
        ):
            self.active_cam = snapshot.active_cam
        if snapshot.config_revision != self._last_config_revision:
            self._last_config_revision = int(snapshot.config_revision)
            self.seed = int(snapshot.seed)
            self.bar_scale = float(snapshot.bar_scale)
            self.cyl_scale = float(snapshot.cyl_scale)
            self.enable_barrier = bool(snapshot.enable_barrier)

    @messages.handler
    def on_update(self, event: messages.UpdateEvent) -> None:
        del event
        snap = self.telemetry
        if not snap.rgb_bytes or snap.img_w <= 0 or snap.img_h <= 0:
            return
        snap_id = id(snap)
        if snap_id == self._last_uploaded_snap_id:
            return
        upload_fn = getattr(self.viewer, "upload_image", None)
        if upload_fn is None:
            return
        try:
            self._cam_tex_id = int(
                upload_fn(
                    self._cam_tex_id,
                    snap.rgb_bytes,
                    snap.img_w,
                    snap.img_h,
                    3,
                )
            )
            self._last_uploaded_snap_id = snap_id
        except Exception:
            pass

    def _send_config(self) -> None:
        self.viewer.send_to_sim(
            user_messages.SceneConfigSnapshot(
                seed=self.seed,
                bar_scale=self.bar_scale,
                cyl_scale=self.cyl_scale,
                enable_barrier=self.enable_barrier,
                active_cam=self.active_cam,
            )
        )

    def _send_command(self, action: str) -> None:
        self.viewer.send_to_sim(
            user_messages.ControllerCommandEvent(action=action)  # type: ignore[arg-type]
        )

    def build_controls_gui(self) -> None:
        if imgui.Button("Auto Pick & Place###AutoPickBtn"):
            self._send_command("pick_auto")
        imgui.SameLine()
        if imgui.Button("Stop###StopBtn"):
            self._send_command("stop")

        if imgui.Button("Pick Bar###PickBarBtn"):
            self._send_command("pick_bar")
        imgui.SameLine()
        if imgui.Button("Pick Cylinder###PickCylBtn"):
            self._send_command("pick_cyl")

        if imgui.Button("Nudge Object###NudgeBtn"):
            self._send_command("nudge")
        imgui.SetItemTooltip(
            "Shift active target 2-4 cm and rotate yaw to test IBVS tracking."
        )
        imgui.SameLine()
        if imgui.Button("Randomize Scene###RandomizeBtn"):
            self.seed += 1
            self._send_config()
            self._send_command("randomize")
        imgui.SameLine()
        if imgui.Button("Reset###ResetBtn"):
            self._send_command("reset")

        imgui.Separator()
        barrier_changed, self.enable_barrier = imgui.Checkbox(
            "Barrier Wall (7 cm)###BarrierWallChk", self.enable_barrier
        )
        seed_changed, new_seed = imgui.InputInt("Seed###SeedInput", self.seed)
        if seed_changed:
            self.seed = max(0, int(new_seed))
        bar_changed, self.bar_scale = imgui.SliderFloat(
            "Bar Scale###BarScaleSlider", self.bar_scale, 0.75, 1.35
        )
        cyl_changed, self.cyl_scale = imgui.SliderFloat(
            "Cyl Scale###CylScaleSlider", self.cyl_scale, 0.75, 1.35
        )
        if barrier_changed or seed_changed or bar_changed or cyl_changed:
            self._send_config()

    def build_camera_gui(self) -> None:
        imgui.TextUnformatted("Camera:")
        imgui.SameLine()
        if imgui.RadioButton(
            "Overhead Cam###ViewOverheadCam", self.active_cam == "overhead_cam"
        ):
            self._user_selected_cam = True
            self.active_cam = "overhead_cam"
            self._send_config()
        imgui.SameLine()
        if imgui.RadioButton(
            "Wrist Cam###ViewWristCam", self.active_cam == "wrist_cam"
        ):
            self._user_selected_cam = True
            self.active_cam = "wrist_cam"
            self._send_config()

        disp_w, disp_h = 264.0, 198.0
        snap = self.telemetry
        if self._cam_tex_id > 0:
            imgui.Image(self._cam_tex_id, imgui.Vec2(disp_w, disp_h))
            return

        # 2D DrawList fallback schematic before/without texture upload
        origin = imgui.GetCursorScreenPos()
        imgui.Dummy(imgui.Vec2(disp_w, disp_h))
        dl = imgui.GetWindowDrawList()
        p0 = imgui.Vec2(origin.x, origin.y)
        p1 = imgui.Vec2(origin.x + disp_w, origin.y + disp_h)
        dl.AddRectFilled(p0, p1, _col_u32(0.08, 0.10, 0.13, 1.0))
        dl.AddRect(p0, p1, _col_u32(0.35, 0.42, 0.50, 1.0))

        img_w = max(1.0, float(snap.img_w or 320))
        img_h = max(1.0, float(snap.img_h or 240))
        sx = disp_w / img_w
        sy = disp_h / img_h

        pts = snap.contour_uv_flat
        if len(pts) >= 6:
            col_c = _col_u32(0.10, 0.90, 0.35, 1.0)
            n_pts = len(pts) // 2
            for i in range(n_pts):
                j = (i + 1) % n_pts
                a = imgui.Vec2(origin.x + pts[2 * i] * sx, origin.y + pts[2 * i + 1] * sy)
                b = imgui.Vec2(origin.x + pts[2 * j] * sx, origin.y + pts[2 * j + 1] * sy)
                dl.AddLine(a, b, col_c, 2.0)

        if snap.crosshair_uv is not None:
            cx = origin.x + snap.crosshair_uv[0] * sx
            cy = origin.y + snap.crosshair_uv[1] * sy
            col_x = _col_u32(1.0, 0.85, 0.15, 1.0)
            dl.AddLine(imgui.Vec2(cx - 7, cy), imgui.Vec2(cx + 7, cy), col_x, 2.0)
            dl.AddLine(imgui.Vec2(cx, cy - 7), imgui.Vec2(cx, cy + 7), col_x, 2.0)

        if snap.axis_uv is not None:
            ax0 = imgui.Vec2(origin.x + snap.axis_uv[0] * sx, origin.y + snap.axis_uv[1] * sy)
            ax1 = imgui.Vec2(origin.x + snap.axis_uv[2] * sx, origin.y + snap.axis_uv[3] * sy)
            dl.AddLine(ax0, ax1, _col_u32(0.95, 0.35, 0.85, 1.0), 2.0)

    def build_telemetry_gui(self) -> None:
        t = self.telemetry
        imgui.TextUnformatted(f"FSM: {t.fsm_state}  |  {t.status_note}")
        table_flags = int(imgui.TableFlags.SizingFixedFit) | int(
            imgui.TableFlags.PadOuterX
        )
        if imgui.BeginTable("TelemetryTable###SO101TelTable", 4, table_flags):
            try:
                rows = (
                    ("Target", t.target_name or "-", "Servo Step", str(t.servo_iter)),
                    ("IBVS dXY", f"{t.xy_err_mm:.2f} mm", "IBVS dYaw", f"{t.yaw_err_deg:.1f} deg"),
                    ("Anisotropy", f"{t.anisotropy:.2f}", "GT Error", f"{t.true_loc_err_mm:.2f} mm"),
                )
                for l1, v1, l2, v2 in rows:
                    imgui.TableNextRow()
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(l1)
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(v1)
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(l2)
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(v2)
            finally:
                imgui.EndTable()

    def build_convergence_chart_gui(self) -> None:
        imgui.TextUnformatted("IBVS Convergence (cyan: XY mm, magenta: Yaw)")
        w, h = 264.0, 56.0
        origin = imgui.GetCursorScreenPos()
        imgui.Dummy(imgui.Vec2(w, h))
        dl = imgui.GetWindowDrawList()
        p0 = imgui.Vec2(origin.x, origin.y)
        p1 = imgui.Vec2(origin.x + w, origin.y + h)
        dl.AddRectFilled(p0, p1, _col_u32(0.08, 0.09, 0.12, 1.0))
        dl.AddRect(p0, p1, _col_u32(0.30, 0.36, 0.42, 1.0))

        xy_hist = self.telemetry.err_history_xy
        yaw_hist = self.telemetry.err_history_yaw
        y_max_mm = max(10.0, max(xy_hist, default=10.0))
        tol_y = origin.y + h - (1.0 / y_max_mm) * (h - 6.0) - 3.0
        dl.AddLine(
            imgui.Vec2(origin.x, tol_y),
            imgui.Vec2(origin.x + w, tol_y),
            _col_u32(0.25, 0.75, 0.35, 0.7),
            1.0,
        )

        def _plot_series(vals: tuple[float, ...], y_max: float, col: int) -> None:
            if len(vals) < 2:
                return
            n = len(vals)
            for i in range(n - 1):
                x0 = origin.x + 4.0 + (w - 8.0) * (i / max(1, n - 1))
                x1 = origin.x + 4.0 + (w - 8.0) * ((i + 1) / max(1, n - 1))
                v0 = min(1.0, max(0.0, vals[i] / max(y_max, 1e-6)))
                v1 = min(1.0, max(0.0, vals[i + 1] / max(y_max, 1e-6)))
                y0 = origin.y + h - 4.0 - v0 * (h - 8.0)
                y1 = origin.y + h - 4.0 - v1 * (h - 8.0)
                dl.AddLine(imgui.Vec2(x0, y0), imgui.Vec2(x1, y1), col, 2.0)

        _plot_series(xy_hist, y_max_mm, _col_u32(0.20, 0.85, 0.95, 1.0))
        _plot_series(yaw_hist, 90.0, _col_u32(0.95, 0.35, 0.85, 1.0))

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        if not self.window_open:
            return
        expanded, self.window_open = imgui.Begin(
            "SO-101 Visual Servoing Lab###SO101VisLabWindow",
            self.window_open,
            int(imgui.WindowFlags.AlwaysAutoResize),
        )
        try:
            if not expanded:
                return
            self.build_controls_gui()
            imgui.Separator()
            self.build_camera_gui()
            imgui.Separator()
            self.build_telemetry_gui()
            imgui.Separator()
            self.build_convergence_chart_gui()
            imgui.Separator()
            if imgui.Button("Bake to scene.xml###BakeBtn"):
                self.viewer.send_to_sim(user_messages.BakeEvent())
            imgui.SetItemTooltip(
                f"Write current scene to {WORKSPACE_DIR / 'scene.xml'}."
            )
        finally:
            imgui.End()
