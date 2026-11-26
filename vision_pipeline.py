"""CPU-only HSV segmentation, ray-plane 3D localization, and debug overlays."""

import dataclasses
import pathlib
import sys
from typing import Any, Literal, Sequence

import cv2
import mujoco
import numpy as np

_SKILLS_ROOT = pathlib.Path(r"C:\Users\latuan\.gemini\config\plugins\robotics\skills")
for _sub in (
    _SKILLS_ROOT / "rgb-object-localization" / "scripts",
    _SKILLS_ROOT / "visual-servoing" / "scripts",
):
    _s = str(_sub)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from ibvs import Ibvs  # noqa: E402
import rgb_localization  # noqa: E402
import scene_builder as sb  # noqa: E402

_CV_FROM_MJ_CAM = np.diag([1.0, -1.0, -1.0])

TARGET_SPECS: dict[str, dict[str, Any]] = {
    "target_bar": {
        "hsv_ranges": [((138, 90, 70), (165, 255, 255))],
        "top_z_m": sb.BAR_TOP_Z,
        "bgr": (219, 26, 209),
    },
    "target_cyl": {
        "hsv_ranges": [((80, 90, 70), (108, 255, 255))],
        "top_z_m": sb.CYL_TOP_Z,
        "bgr": (199, 184, 25),
    },
}


@dataclasses.dataclass(frozen=True)
class CameraCalib:
    """Calibrated pinhole intrinsics and OpenCV-frame camera poses."""

    K: np.ndarray
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    T_world_cam: np.ndarray
    T_ee_cam: np.ndarray
    T_world_ee: np.ndarray


@dataclasses.dataclass(frozen=True)
class VisionDetection:
    """Result of single-frame HSV ray-plane localization."""

    status: Literal["OK", "LOST"]
    x_m: float = 0.0
    y_m: float = 0.0
    z_m: float = 0.0
    yaw_rad: float = 0.0
    anisotropy: float = 1.0
    u_px: float = 0.0
    v_px: float = 0.0
    contour_uv: np.ndarray | None = None
    crosshair_uv: tuple[float, float] | None = None
    axis_uv: tuple[float, float, float, float] | None = None
    reason: str = ""


def _mat4(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    mat[:3, 3] = np.asarray(pos, dtype=np.float64)[:3]
    return mat


def compute_camera_calib(
    model: mujoco.MjModel,
    fk_data: mujoco.MjData,
    meta: sb.RobotKinematicsMeta,
    cam_name: str,
    q_arm: np.ndarray,
    gripper_cmd: float,
    width: int,
    height: int,
) -> CameraCalib:
    """Computes K, T_world_cam, T_ee_cam solely from measured arm joints."""
    fk_data.qpos[:] = model.qpos0
    fk_data.qpos[list(meta.arm_qpos_indices)] = np.asarray(q_arm, dtype=np.float64)
    grip_adr = int(model.joint(meta.gripper_joint_name).qposadr[0])
    fk_data.qpos[grip_adr] = sb.gripper_cmd_to_ctrl(meta, gripper_cmd)
    mujoco.mj_kinematics(model, fk_data)
    mujoco.mj_camlight(model, fk_data)

    cid = int(model.camera(cam_name).id)
    ss = model.cam_sensorsize[cid]
    intr = model.cam_intrinsic[cid]
    if float(ss[0]) > 0.0 and float(ss[1]) > 0.0:
        fx = float(intr[0] / ss[0] * width)
        fy = float(intr[1] / ss[1] * height)
        cx = float((0.5 - intr[2] / ss[0]) * width)
        cy = float((0.5 + intr[3] / ss[1]) * height)
    else:
        fy = float(0.5 * height / np.tan(0.5 * np.deg2rad(model.cam_fovy[cid])))
        fx, cx, cy = fy, 0.5 * float(width), 0.5 * float(height)
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    r_cv = fk_data.cam_xmat[cid].reshape(3, 3) @ _CV_FROM_MJ_CAM
    t_wc = _mat4(r_cv, fk_data.cam_xpos[cid])
    sid = int(model.site(meta.ee_site_name).id)
    t_we = _mat4(fk_data.site_xmat[sid], fk_data.site_xpos[sid])
    t_ec = np.linalg.inv(t_we) @ t_wc
    return CameraCalib(
        K=k_mat,
        fx_px=fx,
        fy_px=fy,
        cx_px=cx,
        cy_px=cy,
        T_world_cam=t_wc,
        T_ee_cam=t_ec,
        T_world_ee=t_we,
    )


def build_wrist_roi_mask(
    width: int, height: int, border_px: int = 4
) -> np.ndarray:
    """Masks out fixed jaw shroud edges and outer image border."""
    roi = np.zeros((height, width), dtype=np.uint8)
    y0 = max(border_px, 0)
    y1 = max(y0 + 1, height - max(border_px, int(0.08 * height)))
    x0 = max(border_px, 0)
    x1 = max(x0 + 1, width - border_px)
    roi[y0:y1, x0:x1] = 255
    return roi


def segment_target_hsv(rgb: np.ndarray, target_name: str) -> np.ndarray:
    """Segments target top-face cap from an RGB frame using HSV bounds."""
    if target_name not in TARGET_SPECS:
        raise ValueError(f"Unknown target {target_name!r}")
    hsv = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in TARGET_SPECS[target_name]["hsv_ranges"]:
        mask = cv2.bitwise_or(
            mask,
            cv2.inRange(
                hsv,
                np.asarray(lo, dtype=np.uint8),
                np.asarray(hi, dtype=np.uint8),
            ),
        )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _project_world_point(
    calib: CameraCalib, pt_world: np.ndarray
) -> tuple[float, float] | None:
    p_cam = (
        np.linalg.inv(calib.T_world_cam)
        @ np.array([pt_world[0], pt_world[1], pt_world[2], 1.0], dtype=np.float64)
    )[:3]
    if float(p_cam[2]) <= 1e-6:
        return None
    u = float(calib.cx_px + calib.fx_px * p_cam[0] / p_cam[2])
    v = float(calib.cy_px + calib.fy_px * p_cam[1] / p_cam[2])
    return (u, v)


def estimate_target_pose_from_rgb(
    rgb: np.ndarray,
    target_name: str,
    calib: CameraCalib,
    z_plane_m: float,
    *,
    use_roi: bool = False,
    prev_yaw_rad: float | None = None,
    hover_dist_m: float | None = None,
    approach_axis_ee: np.ndarray | None = None,
    min_area_px: float = 80.0,
    border_margin_px: int = 4,
) -> VisionDetection:
    """Estimates target 3D tabletop pose and PCA axis from RGB frame."""
    h, w = rgb.shape[:2]
    crosshair_uv: tuple[float, float] | None = None
    if hover_dist_m is not None and approach_axis_ee is not None:
        try:
            proj = Ibvs(
                calib.fx_px, calib.fy_px, calib.cx_px, calib.cy_px
            ).project_ee_point(hover_dist_m * approach_axis_ee, calib.T_ee_cam)
            crosshair_uv = (proj["u_px"], proj["v_px"])
        except ValueError:
            crosshair_uv = None

    mask = segment_target_hsv(rgb, target_name)
    roi = build_wrist_roi_mask(w, h, border_px=0) if use_roi else None
    work = np.where(roi > 0, mask, np.uint8(0)) if roi is not None else mask

    contours, _ = cv2.findContours(
        work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    best_cnt: np.ndarray | None = None
    best_area = 0.0
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area >= min_area_px and area > best_area:
            best_area = area
            best_cnt = cnt.reshape(-1, 2)

    if best_cnt is None:
        return VisionDetection(
            status="LOST",
            crosshair_uv=crosshair_uv,
            reason="no_contour_above_min_area",
        )

    if border_margin_px > 0:
        roi_bottom = (h - int(0.08 * h)) if use_roi else h
        x_min, y_min = int(best_cnt[:, 0].min()), int(best_cnt[:, 1].min())
        x_max, y_max = int(best_cnt[:, 0].max()), int(best_cnt[:, 1].max())
        if (
            x_min < border_margin_px
            or y_min < border_margin_px
            or x_max >= (w - border_margin_px)
            or y_max >= (roi_bottom - border_margin_px)
        ):
            return VisionDetection(
                status="LOST",
                contour_uv=best_cnt.astype(np.float64),
                crosshair_uv=crosshair_uv,
                reason="contour_clipped_at_border",
            )

    if use_roi:
        pose = Ibvs.ray_plane_contour_pose(
            mask,
            calib.fx_px,
            calib.fy_px,
            calib.cx_px,
            calib.cy_px,
            calib.T_world_cam,
            z_plane_m,
            min_area_px=min_area_px,
            roi_mask=roi,
            prev_yaw_rad=prev_yaw_rad,
        )
    else:
        pose = rgb_localization.ray_plane_contour_pose(
            mask,
            calib.K,
            calib.T_world_cam,
            z_plane_m,
            min_area_px=min_area_px,
            prev_yaw_rad=prev_yaw_rad,
        )
    if pose is None:
        return VisionDetection(
            status="LOST",
            crosshair_uv=crosshair_uv,
            reason="ray_plane_projection_failed",
        )

    center_w = np.array([pose["x_m"], pose["y_m"], pose["z_m"]], dtype=np.float64)
    center_uv = _project_world_point(calib, center_w)
    u_px = float(pose.get("u_px", center_uv[0] if center_uv else 0.5 * w))
    v_px = float(pose.get("v_px", center_uv[1] if center_uv else 0.5 * h))

    axis_uv: tuple[float, float, float, float] | None = None
    dir_w = np.array(
        [np.cos(pose["yaw_rad"]), np.sin(pose["yaw_rad"]), 0.0],
        dtype=np.float64,
    )
    p_tip = _project_world_point(calib, center_w + 0.03 * dir_w)
    if p_tip is not None:
        axis_uv = (u_px, v_px, p_tip[0], p_tip[1])

    return VisionDetection(
        status="OK",
        x_m=float(pose["x_m"]),
        y_m=float(pose["y_m"]),
        z_m=float(pose["z_m"]),
        yaw_rad=float(pose["yaw_rad"]),
        anisotropy=float(pose["anisotropy"]),
        u_px=u_px,
        v_px=v_px,
        contour_uv=best_cnt.astype(np.float64),
        crosshair_uv=crosshair_uv,
        axis_uv=axis_uv,
        reason="ok",
    )


def annotate_camera_frame(rgb: np.ndarray, det: VisionDetection) -> np.ndarray:
    """Draws contour, target center, PCA axis, and EE crosshair onto an RGB copy."""
    out = np.asarray(rgb, dtype=np.uint8).copy()
    if det.contour_uv is not None and len(det.contour_uv) >= 3:
        pts = np.round(det.contour_uv).astype(np.int32).reshape(-1, 1, 2)
        color = (0, 230, 80) if det.status == "OK" else (240, 60, 60)
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=2)

    if det.crosshair_uv is not None:
        cx, cy = int(round(det.crosshair_uv[0])), int(round(det.crosshair_uv[1]))
        cv2.drawMarker(
            out,
            (cx, cy),
            (255, 220, 40),
            markerType=cv2.MARKER_CROSS,
            markerSize=14,
            thickness=2,
        )

    if det.status == "OK":
        ux, vy = int(round(det.u_px)), int(round(det.v_px))
        cv2.circle(out, (ux, vy), 4, (50, 220, 255), -1)
        if det.anisotropy >= 2.0 and det.axis_uv is not None:
            p0 = (int(round(det.axis_uv[0])), int(round(det.axis_uv[1])))
            p1 = (int(round(det.axis_uv[2])), int(round(det.axis_uv[3])))
            cv2.arrowedLine(out, p0, p1, (255, 110, 220), 2, tipLength=0.25)

    return out


def _project_polyline(
    calib: CameraCalib, pts_world: np.ndarray, img_w: int, img_h: int
) -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    limit = 4.0 * float(max(img_w, img_h, 64))
    for pt in pts_world:
        uv = _project_world_point(calib, pt)
        if uv is None or abs(uv[0]) > limit or abs(uv[1]) > limit:
            continue
        pts.append((int(round(uv[0])), int(round(uv[1]))))
    return pts


def _draw_world_segment(
    out: np.ndarray,
    calib: CameraCalib,
    p_start: np.ndarray,
    p_end: np.ndarray,
    color: tuple[int, int, int],
    thickness: int,
) -> tuple[int, int] | None:
    h, w = out.shape[:2]
    ts = np.linspace(0.0, 1.0, 17, dtype=np.float64)[:, None]
    pts_w = (1.0 - ts) * p_start[None, :] + ts * p_end[None, :]
    pts_px = _project_polyline(calib, pts_w, w, h)
    if len(pts_px) < 2:
        return None
    for idx in range(len(pts_px) - 1):
        cv2.line(out, pts_px[idx], pts_px[idx + 1], color, thickness, cv2.LINE_AA)
    return pts_px[0]


def draw_world_xy_grid(
    rgb: np.ndarray,
    calib: CameraCalib,
    *,
    z_plane_m: float = 0.0,
    x_range: tuple[float, float] = (0.10, 0.28),
    y_range: tuple[float, float] = (-0.22, 0.14),
    step_m: float = 0.02,
    major_every: int = 2,
    show_ee_crosshair: bool = False,
) -> np.ndarray:
    """Projects a calibrated metric (X, Y) tabletop grid and tray outline onto an RGB copy."""
    out = np.asarray(rgb, dtype=np.uint8).copy()
    h, w = out.shape[:2]
    step = max(float(step_m), 1e-3)
    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    z = float(z_plane_m)

    n_x = int(round((x1 - x0) / step))
    for i in range(n_x + 1):
        xv = x0 + i * step
        is_major = (i % max(1, major_every)) == 0
        col = (35, 165, 220) if is_major else (130, 175, 195)
        thick = 2 if is_major else 1
        p0 = _draw_world_segment(
            out,
            calib,
            np.array([xv, y0, z], dtype=np.float64),
            np.array([xv, y1, z], dtype=np.float64),
            col,
            thick,
        )
        if is_major and p0 is not None and 4 <= p0[0] < w - 36 and 12 <= p0[1] < h - 4:
            cv2.putText(
                out,
                f"X{xv:.2f}",
                (p0[0] + 2, p0[1] - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (15, 95, 165),
                1,
                cv2.LINE_AA,
            )

    n_y = int(round((y1 - y0) / step))
    for j in range(n_y + 1):
        yv = y0 + j * step
        is_major = (j % max(1, major_every)) == 0
        col = (35, 165, 220) if is_major else (130, 175, 195)
        thick = 2 if is_major else 1
        p0 = _draw_world_segment(
            out,
            calib,
            np.array([x0, yv, z], dtype=np.float64),
            np.array([x1, yv, z], dtype=np.float64),
            col,
            thick,
        )
        if is_major and p0 is not None and 4 <= p0[0] < w - 12 and 12 <= p0[1] < h - 4:
            label = f"Y{yv:+.2f}"
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
            x_txt = int(np.clip(p0[0] - tw // 2, 2, max(2, w - tw - 2)))
            y_txt = max(11, p0[1] - 4)
            cv2.putText(
                out,
                label,
                (x_txt, y_txt),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (15, 95, 165),
                1,
                cv2.LINE_AA,
            )

    # Static sorting tray footprint (known fixed geometry)
    tx, ty = sb.TRAY_CENTER_XY
    half = 0.063
    corners = [
        np.array([tx - half, ty - half, z], dtype=np.float64),
        np.array([tx + half, ty - half, z], dtype=np.float64),
        np.array([tx + half, ty + half, z], dtype=np.float64),
        np.array([tx - half, ty + half, z], dtype=np.float64),
    ]
    for k in range(4):
        _draw_world_segment(
            out, calib, corners[k], corners[(k + 1) % 4], (240, 190, 40), 2
        )

    if show_ee_crosshair:
        ee_uv = _project_world_point(
            calib, np.array([calib.T_world_ee[0, 3], calib.T_world_ee[1, 3], z], dtype=np.float64)
        )
        if ee_uv is not None and 0 <= ee_uv[0] < w and 0 <= ee_uv[1] < h:
            cv2.drawMarker(
                out,
                (int(round(ee_uv[0])), int(round(ee_uv[1]))),
                (255, 220, 40),
                markerType=cv2.MARKER_CROSS,
                markerSize=14,
                thickness=2,
            )

    return out


def _closest_contour_detection(
    mask: np.ndarray,
    roi: np.ndarray,
    calib: CameraCalib,
    z_plane_m: float,
    hint_xy: Sequence[float],
    max_offset_m: float,
    min_area_px: float,
    max_area_px: float,
    prev_yaw_rad: float | None,
    max_anisotropy: float | None = None,
) -> VisionDetection | None:
    h, w = mask.shape[:2]
    work = np.where(roi > 0, mask, np.uint8(0))
    contours, _ = cv2.findContours(work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hx, hy = float(hint_xy[0]), float(hint_xy[1])
    best_det: VisionDetection | None = None
    best_dist = float("inf")
    roi_bottom = h - int(0.08 * h)
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px or area > max_area_px:
            continue
        pts = cnt.reshape(-1, 2)
        if (
            int(pts[:, 0].min()) < 2
            or int(pts[:, 1].min()) < 2
            or int(pts[:, 0].max()) >= (w - 2)
            or int(pts[:, 1].max()) >= (roi_bottom - 2)
        ):
            continue
        single = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(single, [cnt], -1, 255, thickness=-1)
        pose = Ibvs.ray_plane_contour_pose(
            single,
            calib.fx_px,
            calib.fy_px,
            calib.cx_px,
            calib.cy_px,
            calib.T_world_cam,
            z_plane_m,
            min_area_px=min_area_px,
            roi_mask=roi,
            prev_yaw_rad=prev_yaw_rad,
        )
        if pose is None:
            continue
        if max_anisotropy is not None and float(pose["anisotropy"]) > max_anisotropy:
            continue
        dist = float(np.hypot(float(pose["x_m"]) - hx, float(pose["y_m"]) - hy))
        if dist <= max_offset_m and dist < best_dist:
            best_dist = dist
            best_det = VisionDetection(
                status="OK",
                x_m=float(pose["x_m"]),
                y_m=float(pose["y_m"]),
                z_m=float(pose["z_m"]),
                yaw_rad=float(pose["yaw_rad"]),
                anisotropy=float(pose["anisotropy"]),
                u_px=float(pose.get("u_px", 0.5 * w)),
                v_px=float(pose.get("v_px", 0.5 * h)),
                contour_uv=pts.astype(np.float64),
                reason="ok",
            )
    return best_det


def detect_nearest_object_in_wrist_rgb(
    rgb: np.ndarray,
    calib: CameraCalib,
    hint_xy: Sequence[float],
    *,
    z_default_m: float = 0.015,
    bar_scale: float = 1.0,
    cyl_scale: float = 1.0,
    max_offset_m: float = 0.045,
    prev_yaw_rad: float | None = None,
) -> VisionDetection:
    """Finds the nearest graspable target (colored cap or dark fallen body) to hint_xy."""
    img = np.asarray(rgb, dtype=np.uint8)
    h, w = img.shape[:2]
    roi = build_wrist_roi_mask(w, h, border_px=4)

    # Tier 1: Upright colored top-cap (reject edge-on sideways caps via max_anisotropy)
    hx, hy = float(hint_xy[0]), float(hint_xy[1])
    best_cap: VisionDetection | None = None
    best_cap_dist = float("inf")
    cap_specs = (
        ("target_bar", sb.Z_TABLE + sb.BAR_TOP_Z * float(bar_scale), 180.0, None),
        ("target_cyl", sb.Z_TABLE + sb.CYL_TOP_Z * float(cyl_scale), 140.0, 1.8),
    )
    for tname, z_plane, min_area, max_aniso in cap_specs:
        cap_mask = segment_target_hsv(img, tname)
        det = _closest_contour_detection(
            cap_mask,
            roi,
            calib,
            z_plane,
            hint_xy,
            max_offset_m,
            min_area_px=min_area,
            max_area_px=0.45 * float(w * h),
            prev_yaw_rad=prev_yaw_rad,
            max_anisotropy=max_aniso,
        )
        if det is not None:
            d_xy = float(np.hypot(det.x_m - hx, det.y_m - hy))
            if d_xy < best_cap_dist:
                best_cap_dist = d_xy
                best_cap = det
    if best_cap is not None:
        return best_cap

    # Tier 2: Fallback for tipped dark body (excludes red barrier and yellow robot)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_red = ((h_ch <= 14) | (h_ch >= 166)) & (s_ch >= 75)
    is_yellow = (h_ch >= 15) & (h_ch <= 42) & (s_ch >= 80)
    dark_mask = np.where((v_ch <= 58) & (~is_red) & (~is_yellow), np.uint8(255), np.uint8(0))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
    z_fallback = max(0.012, float(z_default_m))
    det_dark = _closest_contour_detection(
        dark_mask,
        roi,
        calib,
        z_fallback,
        hint_xy,
        max_offset_m,
        min_area_px=140.0,
        max_area_px=0.45 * float(w * h),
        prev_yaw_rad=prev_yaw_rad,
    )
    if det_dark is not None:
        return det_dark

    return VisionDetection(status="LOST", reason="no_wrist_target_near_hint")
