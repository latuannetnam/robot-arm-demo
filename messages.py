"""Shared Event and Snapshot messages between SimPlugin and ViewerPlugin."""

import dataclasses
from typing import Literal
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SceneConfigSnapshot(messages.Snapshot):
    """UI -> sim: scene configuration parameters."""

    seed: int = 0
    bar_scale: float = 1.0
    cyl_scale: float = 1.0
    enable_barrier: bool = False
    active_cam: str = "overhead_cam"


@dataclasses.dataclass(frozen=True)
class ControllerCommandEvent(messages.Event):
    """UI -> sim: discrete controller or scene command."""

    action: Literal[
        "pick_auto",
        "pick_bar",
        "pick_cyl",
        "nudge",
        "randomize",
        "stop",
        "reset",
    ]


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
    """UI -> sim: export the current Python scene to scene.xml."""


@dataclasses.dataclass(frozen=True)
class VisionTelemetrySnapshot(messages.Snapshot):
    """sim -> UI: latest vision overlay, servo error, and FSM telemetry."""

    fsm_state: str = "IDLE"
    target_name: str = ""
    active_cam: str = "overhead_cam"
    xy_err_mm: float = 0.0
    yaw_err_deg: float = 0.0
    anisotropy: float = 1.0
    true_loc_err_mm: float = 0.0
    servo_iter: int = 0
    status_note: str = "Ready"
    img_w: int = 0
    img_h: int = 0
    rgb_bytes: bytes = b""
    contour_uv_flat: tuple[float, ...] = ()
    crosshair_uv: tuple[float, float] | None = None
    axis_uv: tuple[float, float, float, float] | None = None
    err_history_xy: tuple[float, ...] = ()
    err_history_yaw: tuple[float, ...] = ()
    seed: int = 0
    bar_scale: float = 1.0
    cyl_scale: float = 1.0
    enable_barrier: bool = False
    config_revision: int = 0
