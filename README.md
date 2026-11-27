# SO-101 Robot Arm Demo — Classical Visual Servoing & Hybrid-Brain AI Agent Control

Interactive **MuJoCo Studio** simulation of an **SO-101 6-DOF robot arm** with dual RGB cameras (`overhead_cam` and `wrist_cam`), two graspable objects (magenta bar and cyan cylinder), a sorting tray, an optional 7 cm barrier wall, and a **Hybrid-Brain** AI Agent CLI (`robot_cli.py`) designed for CPU-only Windows/desktop environments.

## Architecture Overview

- **Hybrid-Brain Control Split:**
  - **High-Level Brain (AI Agent — Antigravity / Codex):** Observes real camera frames overlaid with calibrated metric `(X, Y)` grids (`observe --grid`), reasons about object placement, barrier clearance, failure recovery, and sequences safe CLI actions (`pick-named`, `pick-at`, `place-at`, `move-ee`).
  - **Low-Level Reflex & Kinematics (Classical Robotics):** 5-DoF damped least-squares IK, 3D collision-aware joint-space path planning over the 7 cm barrier wall, closed-loop `wrist_cam` IBVS, and color-agnostic local visual refinement (`pick-at --refine`) supporting both upright targets and fallen dark-body recovery.
  - **Strict Vision-Only Contract:** Neither the vision pipeline nor `robot_cli.py observe`/`status` reads simulator ground-truth target poses (`xpos`/`xquat`), enforced by AST anti-cheat and payload tests.

## Repository Structure

| File | Purpose |
| --- | --- |
| `scene_builder.py` | Procedural MuJoCo scene (`MjSpec`), SO-101 attachment, cameras, tray, optional barrier, and jaw grip friction tuning |
| `vision_pipeline.py` | HSV cap segmentation, ray-plane 3D localization, calibrated world `(X, Y)` grid overlay, EE crosshair, and dark-body fallback detector |
| `arm_controller.py` | 5-DoF IK solver, collision-aware 3D planner, closed-loop IBVS FSM, and `pick-at --refine` state machine |
| `sim_plugin.py` | MuJoCo Studio simulation plugin bridging physics stepping, offscreen `Renderer` instances, and loopback HTTP queues |
| `viewer_plugin.py` | Dear ImGui / ImPlot MuJoCo Studio UI panel with two-way config sync (`seed`, scales, barrier toggle) |
| `agent_bridge.py` | Hot-reload-safe loopback HTTP server (`127.0.0.1:8765`) dispatching onto the Simulation Thread |
| `robot_cli.py` | Zero-dependency Python stdlib CLI (`health`, `status`, `observe`, `move-ee`, `pick-at`, `place-at`, `gripper`, `pick-named`, `nudge`, `reset`, `stop`, `wait`) |
| `AGENTS.md` & `.agents/skills/so101-robot-control/SKILL.md` | Agent auto-discovery instructions and CLI playbook for Antigravity and Codex |
| `tests/` | Automated unit & integration test suite (`47` tests covering IK, collision planning, IBVS, AST anti-cheat, grid projection, bridge, and CLI) |

## Quick Start

1. **Run the automated test suite:**
   ```powershell
   pytest tests/ -v
   ```

2. **Launch MuJoCo Studio sidecar (`studiod.py`) in the project directory:**
   ```powershell
   python <path-to-mujoco-studio-sidecar>/scripts/studiod.py --workspace_dir=. --no-scaffold
   ```

3. **Control the robot via `robot_cli.py` (pure Python stdlib):**
   ```powershell
   python robot_cli.py health
   python robot_cli.py reset --seed 0 --barrier on
   python robot_cli.py observe --grid --grid-z 0.030
   python robot_cli.py pick-named bar --timeout 180
   python robot_cli.py pick-at 0.242 0.032 --z 0.014 --timeout 90
   python robot_cli.py place-at 0.145 -0.140 --z 0.032 --timeout 90
   python robot_cli.py observe --grid
   ```

See [`AGENTS.md`](AGENTS.md) and [`.agents/skills/so101-robot-control/SKILL.md`](.agents/skills/so101-robot-control/SKILL.md) for full flags, workspace bounds, and error recovery codes.
