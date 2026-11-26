---
name: so101-robot-control
description: Control the simulated SO-101 6-DOF robot arm in MuJoCo Studio via robot_cli.py using camera observations, metric XY grids, safe pick/place/move primitives, and error recovery. Use whenever inspecting, picking, placing, moving, or resetting the SO-101 robot simulation.
---

# SO-101 Robot Control (`robot_cli.py`)

Control the SO-101 simulation on `127.0.0.1:8765` (or `$SO101_BRIDGE_PORT`) using `robot_cli.py` (100% Python stdlib, outputs JSON to stdout). Always start by inspecting camera images (`observe --grid`) rather than guessing coordinates.

## 1. Startup & Bridge Check

1. Check connectivity:
   ```powershell
   python robot_cli.py health
   ```
2. If exit code is `2` (`bridge_unreachable`), launch MuJoCo Studio sidecar daemon (outside sandbox on Windows if loopback networking is restricted):
   ```powershell
   C:\Users\latuan\.venvs\mujoco-studio\Scripts\python.exe C:\Users\latuan\.gemini\config\plugins\robotics\skills\mujoco-studio-sidecar\scripts\studiod.py --workspace_dir=c:\Users\latuan\Programming\robotics\robot-arm-demo --no-scaffold
   ```
   Poll `python robot_cli.py health` until `"ok": true`.

## 2. Standard Agent Workflow

1. **Observe with metric grid:**
   ```powershell
   python robot_cli.py observe --grid
   ```
   Open and inspect `.agent_captures/overhead_cam.png` and `.agent_captures/wrist_cam.png` with `read_file` / image viewer.
   - `observe` enforces strict vision-only perception: JSON contains arm joints, gripper percentage, FSM state, and PNG file paths — **no ground-truth target poses**.
2. **Reason from pixels + grid:**
   - On `overhead_cam.png`, read target `(X, Y)` directly from the calibrated cyan/white metric grid lines (labels show world meters `X` and `Y` on `z = grid-z`, default `0.0`).
   - Estimate object orientation (`--jaw-yaw <deg>`) so the parallel jaws straddle the thinner width of the magenta bar (`cyl` is axisymmetric).
   - Check whether the red barrier wall (`y ~ -0.055`, height `7 cm`) is enabled between the spawn zone (`y > 0`) and sorting tray (`(0.17, -0.15)`).
3. **Act using safe primitives (`--wait` is default):**
   - High-level autonomous pick: `pick-named bar`, `pick-named cyl`, or `pick-named auto`.
   - Vision-guided coordinate pick: `pick-at <x> <y> [--z <grasp_z>] [--jaw-yaw <deg>]`.
   - Vision-guided coordinate place: `place-at <x> <y> [--z <drop_z>]`.
   - Fine hover/alignment before grasp: `move-ee <x> <y> <z> [--jaw-yaw <deg>] [--pitch auto|down|free]`.
4. **Verify after action:** Run `python robot_cli.py observe` and inspect the PNGs to verify grasp retention or tray placement before finishing.

## 3. Complete CLI Reference (12 Subcommands)

Global flags (before subcommand):
- `--host <addr>` (default `127.0.0.1`)
- `--port <int>` (default `$SO101_BRIDGE_PORT` or `8765`)
- `--compact` (single-line JSON output)

Subcommands:
1. `health` — Returns bridge status, `fsm_state`, `sim_paused`, `action_seq`, and `last_error_code`.
2. `status` — Detailed arm state (`ee_pos`, `ee_quat`, `gripper_open_pct`, `fsm_state`, `busy`, `joints`, scene config: `seed`, `bar_scale`, `cyl_scale`, `enable_barrier`, `config_revision`).
3. `observe [--cam both|overhead|wrist] [--grid] [--grid-z 0.0] [--out-dir .agent_captures]` — Captures fresh RGB frame(s) and arm state JSON. `--grid` draws calibrated metric `(X, Y)` coordinates on `overhead_cam.png`.
4. `move-ee <x> <y> <z> [--jaw-yaw <deg>] [--pitch auto|down|free] [--wait|--no-wait] [--timeout 30]` — Collision-checked IK move to Cartesian target.
5. `pick-at <x> <y> [--z <grasp_z>] [--jaw-yaw <deg>] [--wait|--no-wait] [--timeout 30]` — Opens gripper, moves above `(x, y)`, descends to `grasp_z` (default `0.025`), closes gripper with slip check, lifts cleanly.
6. `place-at <x> <y> [--z <drop_z>] [--wait|--no-wait] [--timeout 30]` — Transits safely over barrier/obstacles, lowers to `drop_z` (default `0.08`), opens gripper, retreats upward.
7. `gripper <open_pct> [--wait|--no-wait] [--timeout 10]` — Sets gripper opening `0` (closed) to `100` (open).
8. `pick-named <bar|cyl|auto> [--wait|--no-wait] [--timeout 45]` — Runs built-in visual servoing pick-and-place pipeline for `bar`, `cyl`, or `auto`.
9. `nudge` — Slightly perturbs remaining tabletop targets for robustness testing.
10. `reset [--seed <int>] [--barrier on|off] [--bar-scale <f>] [--cyl-scale <f>] [--defaults]` — Reloads scene with optional config overrides synced back to the Studio UI.
11. `stop` — Immediately halts active trajectory/FSM motion (`fsm_state -> IDLE`).
12. `wait [--timeout 30]` — Blocks until the active action finishes (`busy == false`) and returns final action status.

## 4. Coordinate Frame & Metric Grid Guide

- **World axes (`overhead_cam.png`):**
  - `+X`: forward from robot base (`[0.04, 0.34]` m).
  - `+Y`: left side of base (`> 0` is object spawn zone; `< 0` is sorting tray side around `(0.17, -0.15)`).
  - `+Z`: up (`0.0` = tabletop surface).
- **Tray placement coordinates:** `(0.17, -0.15)` is the tray center; offset slightly (`±0.03` m in `x` or `y`) when placing a second object so it does not collide with the first object already in the tray.
- **`wrist_cam` fine alignment:** After moving to hover `z = 0.09–0.12` m above a target, capture `observe --cam wrist` to confirm the target sits near the camera reticle and jaws align with its narrow axis before calling `pick-at`.

## 5. Exit Codes & Error Recovery Playbook

- **Exit `0`**: `"ok": true` (command accepted or completed).
- **Exit `1`**: `"ok": false` with `error.code`:
  - `workspace_out_of_bounds`: Target `(x, y, z)` exceeds safe envelope; re-read grid and clamp within `x in [0.04, 0.34]`, `y in [-0.25, 0.25]`, `z in [0.015, 0.30]`.
  - `ik_infeasible`: Requested pose + `--jaw-yaw` / `--pitch` unreachable; retry with `--pitch auto` or `--pitch free`, or adjust `(x, y, z)`.
  - `planning_failed`: Obstacle-free path could not be found (often too close to barrier at `y = -0.055`); raise hover `z` or shift `place-at` closer to `(0.17, -0.15)`.
  - `grasp_slip`: Gripper closed with zero grasped width (object missed/slipped); run `observe --grid`, re-center `(x, y)` using `wrist_cam`, adjust `--jaw-yaw`, and retry `pick-at`.
  - `sim_paused`: Simulation is paused in Studio UI; unpause simulation in Studio or restart `studiod.py`, then retry.
  - `busy`: Another action is in flight; run `python robot_cli.py wait` (or `stop` to cancel) before retrying.
  - `timeout`: Action exceeded `--timeout`; run `wait --timeout 30` or `status` to check progress, or `stop` to abort.
  - `stopped`: Aborted via `stop`.
  - `invalid_args`: Fix CLI argument types/ranges (`gripper` expects `0..100`).
- **Exit `2`**: `bridge_unreachable` or CLI syntax error; verify `studiod.py` is running and listening on `127.0.0.1:8765`.
