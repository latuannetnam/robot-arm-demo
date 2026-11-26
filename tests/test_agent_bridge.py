import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

import mujoco
from mujoco.studio import messages as mj_messages

import agent_bridge as ab
import sim_plugin as sp


class _MockHandle:
    def __init__(self) -> None:
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.watch: list[str] = []
        self.sent_to_viewer: list[object] = []
        self.plugin: sp.SimPlugin | None = None

    def set_model(self, spec: mujoco.MjSpec, watch=None) -> None:
        self.watch = list(watch or [])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def send_to_viewer(self, msg: object) -> None:
        self.sent_to_viewer.append(msg)

    def reload(self) -> None:
        assert self.plugin is not None
        self.plugin.on_load_model(mj_messages.LoadModelEvent(path=""))
        assert self.model is not None and self.data is not None
        self.plugin.on_post_model(
            mj_messages.PostModelEvent(model=self.model, data=self.data, path="")
        )

    def dispatch(self, evt: object) -> None:
        del evt


def _http_json(port: int, method: str, path: str, body: dict | None = None):
    raw = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if raw is not None else {}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=raw, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _setup_plugin_and_pump(monkeypatch, port: int = 0):
    monkeypatch.setenv("SO101_DISABLE_BRIDGE", "0")
    plug = sp.SimPlugin()
    handle = _MockHandle()
    handle.plugin = plug
    plug.handle = handle
    plug.on_load_model(mj_messages.LoadModelEvent(path=""))
    assert handle.model is not None and handle.data is not None

    # Use explicit ephemeral server on port=0 and attach plugin
    srv = ab.ensure_bridge(port=port)
    assert srv is not None
    srv.attach_plugin(plug)
    plug._bridge = srv  # type: ignore[attr-defined]
    plug.on_post_model(
        mj_messages.PostModelEvent(model=handle.model, data=handle.data, path="")
    )

    stop_evt = threading.Event()
    lock = threading.Lock()

    def _pump():
        try:
            while not stop_evt.is_set():
                with lock:
                    m, d = handle.model, handle.data
                    if m is not None and d is not None:
                        plug.on_pre_step(mj_messages.PreStepEvent(model=m, data=d))
                        mujoco.mj_step(m, d)
                        plug.on_post_step(mj_messages.PostStepEvent(model=m, data=d))
                time.sleep(0.002)
        finally:
            plug.on_exit(mj_messages.ExitEvent())

    t = threading.Thread(target=_pump, daemon=True)
    t.start()
    return plug, handle, srv, stop_evt, t


def test_bridge_hot_reload_reuses_port_and_observe_has_no_target_gt(tmp_path, monkeypatch):
    srv1 = ab.ensure_bridge(port=0)
    assert srv1 is not None and srv1.port > 0
    try:
        srv2 = ab.ensure_bridge(port=srv1.port)
        assert srv2 is srv1

        plug, handle, _, stop_evt, thread = _setup_plugin_and_pump(
            monkeypatch, port=srv1.port
        )
        try:
            time.sleep(0.05)
            code, data = _http_json(
                srv1.port,
                "POST",
                "/observe",
                {"cam": "both", "grid": True, "grid_z": 0.0, "out_dir": str(tmp_path)},
            )
            assert code == 200
            assert data["ok"] is True
            assert "ee_pos_m" in data and "q_arm_rad" in data
            assert (tmp_path / "overhead_cam.png").is_file()
            assert (tmp_path / "wrist_cam.png").is_file()
            payload_str = json.dumps(data).lower()
            for forbidden in ("target_bar", "target_cyl", "xpos", "xquat", "true_loc_err_mm"):
                assert forbidden not in payload_str
        finally:
            stop_evt.set()
            thread.join(timeout=2.0)
    finally:
        ab.shutdown_bridge(srv1.port)


def test_bridge_detects_sim_paused_and_busy_409(monkeypatch):
    srv = ab.ensure_bridge(port=0)
    assert srv is not None
    try:
        monkeypatch.setenv("SO101_DISABLE_BRIDGE", "0")
        plug = sp.SimPlugin()
        handle = _MockHandle()
        handle.plugin = plug
        plug.handle = handle
        plug.on_load_model(mj_messages.LoadModelEvent(path=""))
        assert handle.model is not None and handle.data is not None
        srv.attach_plugin(plug)
        plug._bridge = srv  # type: ignore[attr-defined]
        plug.on_post_model(
            mj_messages.PostModelEvent(model=handle.model, data=handle.data, path="")
        )

        # A single heavy CPU planning/rendering tick (~0.9s) must not false-trigger sim_paused
        srv._last_sim_tick = time.monotonic() - 0.9
        code_ok, ok_data = _http_json(srv.port, "GET", "/health")
        assert code_ok == 200 and ok_data["sim_alive"] is True

        # Force stale sim tick -> paused 503
        srv._last_sim_tick = time.monotonic() - 1.5
        code_h, h_data = _http_json(srv.port, "GET", "/health")
        assert code_h == 200 and h_data["sim_alive"] is False
        code_o, o_data = _http_json(srv.port, "POST", "/observe", {"cam": "overhead"})
        assert code_o == 503 and o_data["error_code"] == "sim_paused"

        # Now start stepping pump and test busy 409 vs stop preemption
        stop_evt = threading.Event()

        def _pump():
            try:
                while not stop_evt.is_set():
                    plug.on_pre_step(
                        mj_messages.PreStepEvent(model=handle.model, data=handle.data)
                    )
                    mujoco.mj_step(handle.model, handle.data)
                    plug.on_post_step(
                        mj_messages.PostStepEvent(model=handle.model, data=handle.data)
                    )
                    time.sleep(0.002)
            finally:
                plug.on_exit(mj_messages.ExitEvent())

        t = threading.Thread(target=_pump, daemon=True)
        t.start()
        try:
            time.sleep(0.05)
            assert plug.controller is not None
            plug.controller.fsm_state = "MOVE_EE"
            code_b, b_data = _http_json(
                srv.port,
                "POST",
                "/command",
                {"action": "move_ee", "x": 0.20, "y": 0.04, "z": 0.075, "wait": False},
            )
            assert code_b == 409 and b_data["error_code"] == "busy"
            code_s, s_data = _http_json(srv.port, "POST", "/command", {"action": "stop"})
            assert code_s == 200 and s_data["ok"] is True
            assert plug.controller.fsm_state == "IDLE"
        finally:
            stop_evt.set()
            t.join(timeout=2.0)
    finally:
        ab.shutdown_bridge(srv.port)


def test_bridge_reset_preserves_omitted_flags_unless_defaults_and_bumps_revision(monkeypatch):
    srv = ab.ensure_bridge(port=0)
    assert srv is not None
    try:
        plug, handle, _, stop_evt, thread = _setup_plugin_and_pump(
            monkeypatch, port=srv.port
        )
        try:
            time.sleep(0.05)
            c1, d1 = _http_json(
                srv.port,
                "POST",
                "/command",
                {"action": "reset", "seed": 3, "barrier": "on"},
            )
            assert c1 == 200 and d1["ok"] is True
            assert plug.seed == 3 and plug.enable_barrier is True
            rev1 = plug._config_revision  # type: ignore[attr-defined]
            assert rev1 >= 1

            # Empty reset preserves barrier & seed and bumps revision
            c2, d2 = _http_json(srv.port, "POST", "/command", {"action": "reset"})
            assert c2 == 200 and d2["ok"] is True
            assert plug.seed == 3 and plug.enable_barrier is True
            assert plug._config_revision > rev1  # type: ignore[attr-defined]

            # --defaults resets everything back to factory defaults
            c3, d3 = _http_json(
                srv.port, "POST", "/command", {"action": "reset", "defaults": True}
            )
            assert c3 == 200 and d3["ok"] is True
            assert plug.seed == 0
            assert plug.enable_barrier is False
            assert abs(plug.bar_scale - 1.0) < 1e-6
            assert abs(plug.cyl_scale - 1.0) < 1e-6
        finally:
            stop_evt.set()
            thread.join(timeout=2.0)
    finally:
        ab.shutdown_bridge(srv.port)
