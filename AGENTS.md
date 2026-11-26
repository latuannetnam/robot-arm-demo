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

- **Reachable workspace & table box:** Radial reach `r = hypot(x, y)` in `[0.13, 0.28]` m, `z` in `[0.010, 0.180]` m; `pick-at`/`place-at` table box requires `x` in `[0.10, 0.27]` m and `y` in `[-0.22, 0.14]` m (`robot_cli.py` checks bounds and IK before moving).
- **Sorting tray center:** approximately `(0.17, -0.15)` m; place objects cleanly inside the tray (`place-at` defaults `--z 0.032` m).
- **Barrier wall (when enabled):** sits around `y = -0.055` m (height `0.07` m). `pick-at`, `place-at`, and `move-ee` plan collision-aware 3D paths over the barrier.
- **Gripper orientation (`--jaw-yaw`):** Align `--jaw-yaw <deg>` perpendicular to the bar's long axis for reliable grasps (`bar` is elongated; `cyl` is symmetric). With `move-ee`, `--jaw-yaw` requires `pitch=down` (or `pitch=auto` with `z <= 0.088` m). Use `observe` on `wrist_cam.png` for fine alignment before `pick-at`.
- **Single-command execution:** Wait for `IDLE` (`wait` or default `--wait`; `pick-named` defaults `--timeout 120`) before issuing the next motion command; run `stop` immediately to abort.

## Startup Snippet (When Bridge Is Offline)

```powershell
C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe C:\Users\latuan\.gemini\config\plugins\robotics\skills\mujoco-studio-sidecar\scripts\studiod.py --workspace_dir=c:\Users\latuan\Programming\robotics\robot-arm-demo --no-scaffold
```
