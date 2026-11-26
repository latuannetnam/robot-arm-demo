# SO-101 Robot Control Workspace

This workspace simulates an **SO-101 6-DOF robot arm** in MuJoCo Studio with dual cameras (`overhead_cam` and `wrist_cam`), two graspable objects (magenta **bar** and cyan **cylinder**), a sorting tray, and an optional 7 cm red barrier wall.

## Agent Control Entrypoint

Control the simulated robot exclusively via `robot_cli.py` (100% Python stdlib, JSON stdout):

```powershell
python robot_cli.py health
```

For full CLI flags, workflows, coordinate frames, and error recovery, read:
- `.agents/skills/so101-robot-control/SKILL.md`

## Core Observe → Reason → Act → Verify Loop

1. **Check bridge health:** Run `python robot_cli.py health`.
   - If `bridge_unreachable` (exit code `2`), start MuJoCo Studio daemon (`studiod.py --workspace_dir=. --no-scaffold`) using `C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe`, wait until `health` returns `"ok": true`, then continue.
2. **Observe visually first:** Run `python robot_cli.py observe --grid` (default saves `.agent_captures/overhead_cam.png` and `.agent_captures/wrist_cam.png`), then **inspect the PNG images with your file/image viewer tool**.
   - **Vision-only contract:** `observe` intentionally omits target object ground-truth poses (`xpos`/`xquat`/`target_*`). Estimate target `(x, y)` coordinates, object shape, and barrier clearance directly from the camera frames and the calibrated metric `(X, Y)` grid overlay.
3. **Act safely:** Choose a single-call command (`pick-named`, `pick-at`, `place-at`, `move-ee`, `gripper`, `nudge`, `reset`, or `stop`). Commands wait for completion by default (`--wait`).
4. **Verify after every action:** Run `python robot_cli.py observe` and visually inspect the updated camera PNGs to confirm grasp/placement/clearance before claiming success.

## Physical Workspace Bounds & Guidelines

- **Tabletop & reachable XY workspace:** `x` in `[0.04, 0.34]` m, `y` in `[-0.25, 0.25]` m, `z` in `[0.015, 0.30]` m (`robot_cli.py` enforces safety bounds and IK feasibility before moving).
- **Sorting tray center:** approximately `(0.17, -0.15)` m; place objects cleanly inside the tray (`z` ~ `0.06`–`0.09` m for drop).
- **Barrier wall (when enabled):** sits around `y = -0.055` m (height `0.07` m). Use `pick-at` / `place-at` (which plan collision-aware transit heights and 3D paths) or ensure `move-ee` transit stays clear above `z >= 0.14` m when crossing `y = -0.055`.
- **Gripper orientation (`--jaw-yaw`):** Align `--jaw-yaw <deg>` perpendicular to the bar's long axis for reliable pincher grasps (`bar` is elongated; `cyl` is symmetric). Use `observe` on `wrist_cam.png` for fine sub-millimeter alignment before `pick-at`.
- **Single-command execution:** Wait for `IDLE` (`wait` or default `--wait`) before issuing the next motion command; run `stop` immediately if you need to abort a motion.

## Startup Snippet (When Bridge Is Offline)

```powershell
C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe C:\Users\latuan\.gemini\config\plugins\robotics\skills\mujoco-studio-sidecar\scripts\studiod.py --workspace_dir=c:\Users\latuan\Programming\robotics\robot-arm-demo --no-scaffold
```
