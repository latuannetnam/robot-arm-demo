"""Pure-stdlib CLI client for controlling SO-101 in MuJoCo Studio."""

import argparse
import json
import os
import pathlib
import sys
from typing import Any
import urllib.error
import urllib.request


def _default_port() -> int:
    raw = os.environ.get("SO101_BRIDGE_PORT", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return 8765


def _build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--host", default=argparse.SUPPRESS, help="Bridge host (default: 127.0.0.1)")
    shared.add_argument("--port", type=int, default=argparse.SUPPRESS, help="Bridge port (default: $SO101_BRIDGE_PORT or 8765)")
    shared.add_argument("--compact", action="store_true", default=argparse.SUPPRESS, help="Print single-line JSON")

    parser = argparse.ArgumentParser(
        prog="robot_cli.py",
        parents=[shared],
        description="SO-101 Agent CLI for observing and controlling MuJoCo Studio simulation.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health", parents=[shared], help="Check bridge and simulation health")
    sub.add_parser("status", parents=[shared], help="Read vision-only arm state")

    p_obs = sub.add_parser("observe", parents=[shared], help="Capture camera PNGs and arm state")
    p_obs.add_argument("--cam", choices=("both", "overhead", "wrist"), default="both")
    p_obs.add_argument("--grid", action="store_true", default=False)
    p_obs.add_argument("--grid-z", type=float, default=0.0)
    p_obs.add_argument("--out-dir", default=".agent_captures")

    p_mv = sub.add_parser("move-ee", parents=[shared], help="Move gripperframe safely to (x, y, z)")
    p_mv.add_argument("x", type=float)
    p_mv.add_argument("y", type=float)
    p_mv.add_argument("z", type=float)
    p_mv.add_argument("--jaw-yaw", type=float, default=None)
    p_mv.add_argument("--pitch", choices=("auto", "down", "free"), default="auto")
    p_mv.add_argument("--wait", action=argparse.BooleanOptionalAction, default=True)
    p_mv.add_argument("--timeout", type=float, default=30.0)

    p_pa = sub.add_parser("pick-at", parents=[shared], help="Grasp at world (x, y) and lift")
    p_pa.add_argument("x", type=float)
    p_pa.add_argument("y", type=float)
    p_pa.add_argument("--z", dest="z_grasp", type=float, default=0.014)
    p_pa.add_argument("--jaw-yaw", type=float, default=None)
    p_pa.add_argument("--refine", action=argparse.BooleanOptionalAction, default=True)
    p_pa.add_argument("--wait", action=argparse.BooleanOptionalAction, default=True)
    p_pa.add_argument("--timeout", type=float, default=30.0)

    p_pl = sub.add_parser("place-at", parents=[shared], help="Place held object safely at (x, y)")
    p_pl.add_argument("x", type=float)
    p_pl.add_argument("y", type=float)
    p_pl.add_argument("--z", dest="z_drop", type=float, default=0.032)
    p_pl.add_argument("--wait", action=argparse.BooleanOptionalAction, default=True)
    p_pl.add_argument("--timeout", type=float, default=30.0)

    p_gr = sub.add_parser("gripper", parents=[shared], help="Set gripper opening (0=closed, 100=open)")
    p_gr.add_argument("open_pct", type=float)
    p_gr.add_argument("--wait", action=argparse.BooleanOptionalAction, default=True)
    p_gr.add_argument("--timeout", type=float, default=10.0)

    p_pn = sub.add_parser("pick-named", parents=[shared], help="Run classic HSV+IBVS pick-and-place")
    p_pn.add_argument("target", choices=("bar", "cyl", "auto"))
    p_pn.add_argument("--wait", action=argparse.BooleanOptionalAction, default=True)
    p_pn.add_argument("--timeout", type=float, default=120.0)

    sub.add_parser("nudge", parents=[shared], help="Perturb active target pose on table")

    p_rs = sub.add_parser("reset", parents=[shared], help="Reset scene with optional parameters")
    p_rs.add_argument("--seed", type=int, default=None)
    p_rs.add_argument("--barrier", choices=("on", "off"), default=None)
    p_rs.add_argument("--bar-scale", type=float, default=None)
    p_rs.add_argument("--cyl-scale", type=float, default=None)
    p_rs.add_argument("--defaults", action="store_true", default=False)

    sub.add_parser("stop", parents=[shared], help="Stop current motion immediately")

    p_wt = sub.add_parser("wait", parents=[shared], help="Wait for running robot action to finish")
    p_wt.add_argument("--timeout", type=float, default=30.0)

    return parser


def _request_json(
    host: str, port: int, method: str, path: str, body: dict[str, Any] | None, timeout_s: float
) -> tuple[int, dict[str, Any]]:
    url = f"http://{host}:{port}{path}"
    raw = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if raw is not None else {}
    req = urllib.request.Request(url, data=raw, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            payload = json.loads(exc.read().decode("utf-8"))
        except Exception:
            payload = {"ok": False, "error_code": "invalid_args", "message": str(exc)}
        return int(exc.code), payload


def _print_json(data: dict[str, Any], compact: bool) -> None:
    if compact:
        print(json.dumps(data, separators=(",", ":")))
    else:
        print(json.dumps(data, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    host = getattr(args, "host", "127.0.0.1")
    port = int(getattr(args, "port", _default_port()))
    compact = bool(getattr(args, "compact", False))

    cmd = args.cmd
    http_timeout = 15.0
    try:
        if cmd == "health":
            _, data = _request_json(host, port, "GET", "/health", None, http_timeout)
        elif cmd == "status":
            _, data = _request_json(host, port, "GET", "/status", None, http_timeout)
        elif cmd == "observe":
            out_dir = str(pathlib.Path(args.out_dir).resolve())
            _, data = _request_json(
                host,
                port,
                "POST",
                "/observe",
                {
                    "cam": args.cam,
                    "grid": bool(args.grid),
                    "grid_z": float(args.grid_z),
                    "out_dir": out_dir,
                },
                http_timeout,
            )
        else:
            payload: dict[str, Any]
            if cmd == "move-ee":
                payload = {
                    "action": "move_ee",
                    "x": args.x,
                    "y": args.y,
                    "z": args.z,
                    "jaw_yaw": args.jaw_yaw,
                    "pitch": args.pitch,
                    "wait": bool(args.wait),
                    "timeout": float(args.timeout),
                }
                http_timeout = max(20.0, float(args.timeout) + 15.0)
            elif cmd == "pick-at":
                payload = {
                    "action": "pick_at",
                    "x": args.x,
                    "y": args.y,
                    "z_grasp": float(args.z_grasp),
                    "jaw_yaw": args.jaw_yaw,
                    "refine": bool(args.refine),
                    "wait": bool(args.wait),
                    "timeout": float(args.timeout),
                }
                http_timeout = max(20.0, float(args.timeout) + 15.0)
            elif cmd == "place-at":
                payload = {
                    "action": "place_at",
                    "x": args.x,
                    "y": args.y,
                    "z_drop": float(args.z_drop),
                    "wait": bool(args.wait),
                    "timeout": float(args.timeout),
                }
                http_timeout = max(20.0, float(args.timeout) + 15.0)
            elif cmd == "gripper":
                payload = {
                    "action": "gripper",
                    "open_pct": float(args.open_pct),
                    "wait": bool(args.wait),
                    "timeout": float(args.timeout),
                }
                http_timeout = max(20.0, float(args.timeout) + 15.0)
            elif cmd == "pick-named":
                payload = {
                    "action": "pick_named",
                    "target": args.target,
                    "wait": bool(args.wait),
                    "timeout": float(args.timeout),
                }
                http_timeout = max(20.0, float(args.timeout) + 15.0)
            elif cmd == "nudge":
                payload = {"action": "nudge"}
            elif cmd == "reset":
                payload = {
                    "action": "reset",
                    "seed": args.seed,
                    "barrier": args.barrier,
                    "bar_scale": args.bar_scale,
                    "cyl_scale": args.cyl_scale,
                    "defaults": bool(args.defaults),
                }
                http_timeout = 20.0
            elif cmd == "stop":
                payload = {"action": "stop"}
            elif cmd == "wait":
                payload = {"action": "wait", "timeout": float(args.timeout)}
                http_timeout = max(20.0, float(args.timeout) + 15.0)
            else:
                _print_json(
                    {"ok": False, "error_code": "invalid_args", "message": f"Unknown command {cmd}"},
                    compact,
                )
                return 2
            _, data = _request_json(host, port, "POST", "/command", payload, http_timeout)
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
        _print_json(
            {
                "ok": False,
                "error_code": "bridge_unreachable",
                "message": f"Cannot reach bridge at http://{host}:{port}: {exc}",
            },
            compact,
        )
        return 2

    _print_json(data, compact)
    return 0 if data.get("ok") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
