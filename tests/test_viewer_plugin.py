import json
import os
import pathlib
import subprocess
import sys

import messages as user_messages
import viewer_plugin as vp


def test_viewer_plugin_caches_telemetry():
    plug = vp.ViewerPlugin()
    assert plug.active_cam == "overhead_cam"
    snap = user_messages.VisionTelemetrySnapshot(
        fsm_state="IBVS_ALIGN",
        target_name="target_bar",
        active_cam="wrist_cam",
        xy_err_mm=0.65,
        yaw_err_deg=1.1,
        anisotropy=4.2,
        true_loc_err_mm=0.4,
        servo_iter=2,
        status_note="IBVS #2",
        img_w=320,
        img_h=240,
        rgb_bytes=b"\x00" * (320 * 240 * 3),
    )
    plug.on_telemetry(snap)
    assert plug.telemetry.fsm_state == "IBVS_ALIGN"
    assert plug.telemetry.xy_err_mm == 0.65
    assert plug.active_cam == "wrist_cam"


def test_viewer_plugin_syncs_scene_config_on_revision_bump():
    plug = vp.ViewerPlugin()
    snap1 = user_messages.VisionTelemetrySnapshot(
        seed=4,
        bar_scale=1.2,
        cyl_scale=0.9,
        enable_barrier=True,
        config_revision=2,
    )
    plug.on_telemetry(snap1)
    assert plug.seed == 4
    assert abs(plug.bar_scale - 1.2) < 1e-6
    assert abs(plug.cyl_scale - 0.9) < 1e-6
    assert plug.enable_barrier is True

    # Local slider edit not overwritten while revision stays unchanged
    plug.seed = 5
    plug.on_telemetry(snap1)
    assert plug.seed == 5


def test_headless_studiod_smoke(tmp_path):
    workspace = pathlib.Path(__file__).resolve().parent.parent
    studiod = pathlib.Path(
        r"C:\Users\latuan\.gemini\config\plugins\robotics\skills\mujoco-studio-sidecar\scripts\studiod.py"
    )
    env = os.environ.copy()
    env["SO101_DISABLE_BRIDGE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(studiod),
            f"--workspace_dir={workspace}",
            f"--runtime_dir={tmp_path}",
            f"--session_file={tmp_path / 'session.json'}",
            "--headless_test_steps=45",
            "--no-scaffold",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    status_file = tmp_path / "status.json"
    assert status_file.is_file()
    status = json.loads(status_file.read_text(encoding="utf-8"))
    assert status.get("ok") is True, status
    for key in ("scene", "messages", "sim_plugin", "viewer_plugin"):
        assert status.get(key, {}).get("ok") is True, f"{key}: {status.get(key)}"
