import ast
import http.server
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_cli(*args: str):
    return subprocess.run(
        [sys.executable, "robot_cli.py", *args],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def test_cli_uses_only_stdlib_imports():
    src = Path("robot_cli.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in sys.stdlib_module_names, f"Non-stdlib import: {top}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top in sys.stdlib_module_names, f"Non-stdlib import: {top}"


def test_cli_subcommands_and_exit_codes(tmp_path):
    requests_seen: list[tuple[str, str, dict]] = []

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            del fmt, args

        def _reply(self, code: int, data: dict):
            raw = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            requests_seen.append(("GET", self.path, {}))
            if self.path == "/health":
                self._reply(200, {"ok": True, "sim_alive": True, "fsm_state": "IDLE"})
                return
            self._reply(200, {"ok": True, "fsm_state": "IDLE", "ee_pos_m": [0.2, 0.0, 0.1]})

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            requests_seen.append(("POST", self.path, body))
            if self.path == "/observe":
                self._reply(
                    200,
                    {
                        "ok": True,
                        "fsm_state": "IDLE",
                        "images": {"overhead_cam": str(tmp_path / "overhead_cam.png")},
                    },
                )
                return
            act = body.get("action")
            if act == "move_ee" and body.get("jaw_yaw") is not None and float(body.get("z", 0)) > 0.088:
                self._reply(
                    400,
                    {
                        "ok": False,
                        "error_code": "invalid_args",
                        "message": "--jaw-yaw requires pitch=down with z <= 0.088 m",
                    },
                )
                return
            if act == "pick_at":
                self._reply(
                    503,
                    {"ok": False, "error_code": "sim_paused", "message": "Paused"},
                )
                return
            self._reply(200, {"ok": True, "error_code": None, "action": act})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        r_h = _run_cli("--port", str(port), "--compact", "health")
        assert r_h.returncode == 0
        assert json.loads(r_h.stdout)["ok"] is True

        r_o = _run_cli(
            "--port", str(port), "observe", "--grid", "--cam", "both", "--out-dir", str(tmp_path)
        )
        assert r_o.returncode == 0
        assert json.loads(r_o.stdout)["ok"] is True
        assert requests_seen[-1][2]["grid"] is True

        r_bad = _run_cli(
            "--port", str(port), "move-ee", "0.20", "0.0", "0.14", "--jaw-yaw", "15"
        )
        assert r_bad.returncode == 1
        assert json.loads(r_bad.stdout)["error_code"] == "invalid_args"

        r_paused = _run_cli("--port", str(port), "pick-at", "0.21", "0.03")
        assert r_paused.returncode == 1
        assert json.loads(r_paused.stdout)["error_code"] == "sim_paused"
        assert requests_seen[-1][2]["refine"] is True

        r_noref = _run_cli("--port", str(port), "pick-at", "0.21", "0.03", "--no-refine")
        assert r_noref.returncode == 1
        assert requests_seen[-1][2]["refine"] is False

        r_rst = _run_cli("--port", str(port), "reset", "--seed", "2", "--barrier", "on")
        assert r_rst.returncode == 0
        assert requests_seen[-1][2]["seed"] == 2 and requests_seen[-1][2]["barrier"] == "on"

        r_syn = _run_cli("--port", str(port), "unknown-cmd")
        assert r_syn.returncode == 2
    finally:
        srv.shutdown()
        srv.server_close()

    unused_port = _free_port()
    r_dead = _run_cli("--port", str(unused_port), "health")
    assert r_dead.returncode == 2
    assert json.loads(r_dead.stdout)["error_code"] == "bridge_unreachable"


def test_agent_discovery_docs_exist_and_valid():
    agents_md = Path("AGENTS.md")
    assert agents_md.is_file()
    agents_lines = agents_md.read_text(encoding="utf-8").splitlines()
    assert len(agents_lines) <= 80
    agents_txt = "\n".join(agents_lines)
    assert "robot_cli.py" in agents_txt
    assert ".agents/skills/so101-robot-control/SKILL.md" in agents_txt

    skill_md = Path(".agents/skills/so101-robot-control/SKILL.md")
    assert skill_md.is_file()
    skill_txt = skill_md.read_text(encoding="utf-8")
    assert skill_txt.startswith("---")
    fm = skill_txt.split("---", 2)[1]
    assert "name: so101-robot-control" in fm
    assert "description:" in fm
