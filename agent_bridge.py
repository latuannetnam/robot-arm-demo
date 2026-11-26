"""Loopback HTTP bridge connecting robot_cli.py to SimPlugin safely across threads and hot-reloads."""

import http.server
import json
import os
import pathlib
import queue
import sys
import threading
import time
import types
from typing import Any

import cv2
import numpy as np

_REGISTRY_MOD_NAME = "_so101_agent_bridge_registry"
DEFAULT_BRIDGE_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 8765


def _get_registry() -> dict[int, "AgentBridgeServer"]:
    mod = sys.modules.get(_REGISTRY_MOD_NAME)
    if mod is None:
        mod = types.ModuleType(_REGISTRY_MOD_NAME)
        mod.servers = {}  # type: ignore[attr-defined]
        sys.modules[_REGISTRY_MOD_NAME] = mod
    servers = getattr(mod, "servers", None)
    if servers is None:
        servers = {}
        mod.servers = servers  # type: ignore[attr-defined]
    return servers


def resolve_bridge_port(port: int | None = None) -> int:
    if port is not None:
        return int(port)
    raw = os.environ.get("SO101_BRIDGE_PORT", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return DEFAULT_BRIDGE_PORT


def is_bridge_disabled() -> bool:
    return os.environ.get("SO101_DISABLE_BRIDGE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


class _QueuedRequest:
    def __init__(self, kind: str, payload: dict[str, Any] | None = None) -> None:
        self.kind = kind
        self.payload = payload or {}
        self.event = threading.Event()
        self.http_status: int = 200
        self.result: dict[str, Any] = {}
        self.images_rgb: dict[str, np.ndarray] = {}
        self.reset_done_event: threading.Event | None = None


class AgentBridgeServer:
    """Thread-safe loopback HTTP server dispatching onto SimPlugin's simulation thread."""

    def __init__(
        self, host: str = DEFAULT_BRIDGE_HOST, port: int = DEFAULT_BRIDGE_PORT
    ) -> None:
        self.host = host
        self._plugin_lock = threading.Lock()
        self._plugin: Any = None
        self._last_sim_tick: float = 0.0
        self._sim_time: float = 0.0
        self._cmd_queue: queue.Queue[_QueuedRequest] = queue.Queue()
        self._obs_queue: queue.Queue[_QueuedRequest] = queue.Queue()
        self._reset_wait_event: threading.Event | None = None
        self._reset_epoch: int = 0
        self._running = False

        bridge = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                del fmt, args

            def _send_json(self, status_code: int, data: dict[str, Any]) -> None:
                body = json.dumps(data).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any] | None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    val = json.loads(raw.decode("utf-8"))
                    return val if isinstance(val, dict) else {}
                except json.JSONDecodeError:
                    return None

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send_json(200, bridge.handle_health())
                    return
                if self.path == "/status":
                    code, data = bridge.handle_status()
                    self._send_json(code, data)
                    return
                self._send_json(
                    404,
                    {
                        "ok": False,
                        "error_code": "invalid_args",
                        "message": f"Unknown endpoint: {self.path}",
                    },
                )

            def do_POST(self) -> None:  # noqa: N802
                body = self._read_json()
                if body is None:
                    self._send_json(
                        400,
                        {
                            "ok": False,
                            "error_code": "invalid_args",
                            "message": "Invalid JSON body",
                        },
                    )
                    return
                if self.path == "/observe":
                    code, data = bridge.handle_observe(body)
                    self._send_json(code, data)
                    return
                if self.path == "/command":
                    code, data = bridge.handle_command(body)
                    self._send_json(code, data)
                    return
                self._send_json(
                    404,
                    {
                        "ok": False,
                        "error_code": "invalid_args",
                        "message": f"Unknown endpoint: {self.path}",
                    },
                )

        class _ReuseThreadingServer(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = _ReuseThreadingServer((self.host, int(port)), _Handler)
        self.port: int = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True, name="SO101AgentBridge"
        )

    def start(self) -> None:
        if not self._running:
            self._running = True
            self._thread.start()

    def is_running(self) -> bool:
        return self._running

    def attach_plugin(self, plugin: Any) -> None:
        with self._plugin_lock:
            self._plugin = plugin

    def mark_sim_tick(self, sim_time: float = 0.0) -> None:
        self._last_sim_tick = time.monotonic()
        self._sim_time = float(sim_time)

    def is_sim_alive(self, max_stale_s: float = 1.25) -> bool:
        last = self._last_sim_tick
        return last > 0.0 and (time.monotonic() - last) <= max_stale_s

    def begin_reset_wait(self) -> threading.Event:
        evt = threading.Event()
        with self._plugin_lock:
            self._reset_epoch += 1
            self._reset_wait_event = evt
        return evt

    def notify_post_model(self) -> None:
        self.mark_sim_tick(self._sim_time)
        with self._plugin_lock:
            evt = self._reset_wait_event
            self._reset_wait_event = None
        if evt is not None:
            evt.set()

    def drain_pre_step(self, plugin: Any) -> None:
        while True:
            try:
                req = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            try:
                status, res, reset_evt = plugin.execute_bridge_command(
                    req.kind, req.payload, self
                )
                req.http_status = status
                req.result = res
                req.reset_done_event = reset_evt
            except Exception as exc:  # noqa: BLE001
                req.http_status = 500
                req.result = {
                    "ok": False,
                    "error_code": "planning_failed",
                    "message": str(exc),
                }
            finally:
                req.event.set()

    def drain_post_step(self, plugin: Any, model: Any, data: Any) -> None:
        while True:
            try:
                req = self._obs_queue.get_nowait()
            except queue.Empty:
                break
            try:
                status, res, imgs = plugin.execute_bridge_observe(
                    req.kind, req.payload, model, data, self._sim_time
                )
                req.http_status = status
                req.result = res
                req.images_rgb = imgs
            except Exception as exc:  # noqa: BLE001
                req.http_status = 500
                req.result = {
                    "ok": False,
                    "error_code": "planning_failed",
                    "message": str(exc),
                }
            finally:
                req.event.set()

    def handle_health(self) -> dict[str, Any]:
        with self._plugin_lock:
            plug = self._plugin
        ctrl = getattr(plug, "controller", None)
        return {
            "ok": True,
            "error_code": None,
            "sim_alive": self.is_sim_alive(),
            "fsm_state": ctrl.fsm_state if ctrl is not None else "IDLE",
            "is_busy": bool(ctrl.is_busy()) if ctrl is not None else False,
            "seed": int(getattr(plug, "seed", 0)),
            "enable_barrier": bool(getattr(plug, "enable_barrier", False)),
            "port": self.port,
        }

    def _paused_error(self) -> tuple[int, dict[str, Any]]:
        return (
            503,
            {
                "ok": False,
                "error_code": "sim_paused",
                "message": "MuJoCo Studio simulation is paused or not ticking",
            },
        )

    def handle_status(self) -> tuple[int, dict[str, Any]]:
        if not self.is_sim_alive():
            return self._paused_error()
        req = _QueuedRequest("status")
        self._obs_queue.put(req)
        if not req.event.wait(timeout=2.5):
            return self._paused_error()
        if req.http_status == 200:
            res = dict(req.result)
            with self._plugin_lock:
                res["reset_epoch"] = self._reset_epoch
            return 200, res
        return req.http_status, req.result

    def handle_observe(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not self.is_sim_alive():
            return self._paused_error()
        req = _QueuedRequest("observe", body)
        self._obs_queue.put(req)
        if not req.event.wait(timeout=6.0):
            return self._paused_error()
        if req.http_status != 200:
            return req.http_status, req.result

        out_dir = pathlib.Path(str(body.get("out_dir") or ".agent_captures")).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        images_map: dict[str, str] = {}
        for cam_name, rgb in req.images_rgb.items():
            png_path = out_dir / f"{cam_name}.png"
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok_enc, buf = cv2.imencode(".png", bgr)
            if ok_enc:
                png_path.write_bytes(buf.tobytes())
                images_map[cam_name] = str(png_path)
        res = dict(req.result)
        res["images"] = images_map
        return 200, res

    def _wait_idle(
        self,
        timeout_s: float,
        initial_seq: int | None = None,
        initial_epoch: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        paused_streak = 0
        last_paused: tuple[int, dict[str, Any]] | None = None
        while time.monotonic() < deadline:
            code, st = self.handle_status()
            if code != 200:
                if st.get("error_code") == "sim_paused":
                    last_paused = (code, st)
                    if paused_streak < 8 and time.monotonic() + 0.25 < deadline:
                        paused_streak += 1
                        time.sleep(0.25)
                        continue
                return code, st
            paused_streak = 0
            last_paused = None
            cur_epoch = int(st.get("reset_epoch", 0))
            cur_seq = int(st.get("action_seq", 0))
            if (initial_epoch is not None and cur_epoch != initial_epoch) or (
                initial_seq is not None and cur_seq < initial_seq
            ):
                return (
                    409,
                    {
                        "ok": False,
                        "error_code": "stopped",
                        "message": "Scene was reset while waiting for action",
                    },
                )
            seq_advanced = initial_seq is None or cur_seq > initial_seq
            if not st.get("is_busy", False) and seq_advanced:
                ok = bool(st.get("last_action_ok", True))
                err = st.get("last_error_code")
                res = dict(st)
                res["ok"] = ok
                res["error_code"] = err
                return (200 if ok else 422), res
            time.sleep(0.04)
        if last_paused is not None:
            return last_paused
        return (
            408,
            {
                "ok": False,
                "error_code": "timeout",
                "message": f"Timed out after {timeout_s:.1f}s waiting for robot",
            },
        )

    def handle_command(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not self.is_sim_alive():
            return self._paused_error()
        action = str(body.get("action", "")).strip()
        if not action:
            return (
                400,
                {
                    "ok": False,
                    "error_code": "invalid_args",
                    "message": "Missing action field",
                },
            )
        if action == "wait":
            timeout_s = float(body.get("timeout", 30.0))
            return self._wait_idle(timeout_s=timeout_s, initial_seq=None)

        with self._plugin_lock:
            init_epoch = self._reset_epoch
        req = _QueuedRequest(action, body)
        self._cmd_queue.put(req)
        if not req.event.wait(timeout=5.0):
            return self._paused_error()

        if req.reset_done_event is not None:
            if not req.reset_done_event.wait(timeout=10.0):
                return (
                    408,
                    {
                        "ok": False,
                        "error_code": "timeout",
                        "message": "Timed out waiting for scene reload",
                    },
                )
            code_st, st = self.handle_status()
            if code_st == 200:
                return 200, st
            return code_st, st

        if req.http_status != 200 or not req.result.get("ok", False):
            return req.http_status, req.result

        should_wait = bool(body.get("wait", False))
        if should_wait and action in (
            "move_ee",
            "pick_at",
            "place_at",
            "gripper",
            "pick_named",
        ):
            timeout_s = float(
                body.get("timeout", 120.0 if action == "pick_named" else 30.0)
            )
            init_seq = req.result.get("initial_action_seq")
            return self._wait_idle(
                timeout_s=timeout_s,
                initial_seq=None if init_seq is None else int(init_seq),
                initial_epoch=init_epoch,
            )
        return req.http_status, req.result

    def close(self) -> None:
        if self._running:
            self._running = False
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            try:
                self._httpd.server_close()
            except Exception:
                pass


def ensure_bridge(port: int | None = None) -> AgentBridgeServer | None:
    if is_bridge_disabled():
        return None
    resolved = resolve_bridge_port(port)
    registry = _get_registry()
    if resolved != 0:
        existing = registry.get(resolved)
        if existing is not None and existing.is_running():
            return existing
    srv = AgentBridgeServer(host=DEFAULT_BRIDGE_HOST, port=resolved)
    srv.start()
    registry[srv.port] = srv
    return srv


def shutdown_bridge(port: int | None = None) -> None:
    registry = _get_registry()
    if port is None:
        for key in list(registry.keys()):
            srv = registry.pop(key, None)
            if srv is not None:
                srv.close()
        return
    srv = registry.pop(int(port), None)
    if srv is not None:
        srv.close()
