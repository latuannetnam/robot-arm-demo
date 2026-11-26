# Thiết kế Chi tiết: Giao diện CLI Điều khiển SO-101 cho AI Agent (Giai đoạn 1)

- **Ngày lập:** 2026-11-26
- **Thư mục dự án:** `c:\Users\latuan\Programming\robotics\robot-arm-demo`
- **Quy mô dự án:** Dự án cỡ vừa (mở rộng kiến trúc Agent-in-the-Loop trên nền mô phỏng SO-101 hiện có trên MuJoCo Studio)

---

## 1. Mục đích & Bối cảnh (Intent & Why)

Dự án bổ sung một giao diện **CLI cục bộ (`robot_cli.py`)** kết nối trực tiếp tới mô phỏng cánh tay robot **SO-101** đang chạy trên **MuJoCo Studio** (`studiod.py`), cho phép các AI Agent (**Antigravity** và **Codex**) quan sát ảnh camera và điều khiển robot bằng ngôn ngữ tự nhiên ngay trên máy **Windows CPU-only (không có NVIDIA GPU)**.

Kiến trúc tuân theo nguyên lý phân tầng **"Não AI chậm (Cloud) + Tiểu não thuật toán nhanh (Local CPU)"**:
1. **Tầng trên (`0.2–1 Hz` — AI Agent trên Cloud):** Đọc ảnh PNG từ `overhead_cam` / `wrist_cam` (có tùy chọn phủ lưới tọa độ mét) cùng JSON trạng thái cánh tay, suy luận thứ tự gắp–thả, ước lượng tọa độ tự do từ ảnh và tự kiểm chứng kết quả sau khi thực thi.
2. **Tầng dưới (`50 Hz` — Thuần CPU local trong [arm_controller.py](file:///c:/Users/latuan/Programming/robotics/robot-arm-demo/arm_controller.py)):** Giữ nguyên toàn bộ động học ngược 5-DOF (`solve_so101_ik`), lập quỹ đạo tránh va chạm (`plan_safe_move`), kẹp mượt, phát hiện trượt và fail-closed — bảo đảm dù AI Agent đưa ra tọa độ chưa hợp lý, cánh tay vẫn bị chặn an toàn trước khi va vào bàn hoặc vách ngăn.

---

## 2. Mục tiêu, Phi mục tiêu & Phản mục tiêu (Goals, Non-Goals, Anti-Goals)

### Mục tiêu (Goals)
- **CLI chuẩn đa Agent (`robot_cli.py`):** Dùng 100% thư viện chuẩn Python (chạy được với bất kỳ Python `>= 3.10` nào mà không cần kích hoạt virtualenv `~/.venvs/mujoco-studio`), xuất JSON có cấu trúc và mã thoát rõ ràng (`0` = thành công, `1` = lỗi thực thi/lập quỹ đạo/trượt kẹp/tạm dừng/hết giờ, `2` = sai cú pháp hoặc không kết nối được bridge).
- **Điều khiển Mức B (nhiệm vụ cấp cao + kỹ năng tọa độ tự do):**
  - Nhóm quan sát: `health`, `status`, `observe` (xuất `overhead_cam.png`, `wrist_cam.png` + hỗ trợ `--grid` phủ lưới tọa độ mét `(X, Y)`).
  - Nhóm hành động cấp cao sẵn có: `pick-named <bar|cyl|auto>`, `nudge`, `reset`, `stop`.
  - Nhóm kỹ năng tọa độ tự do (an toàn qua IK + `plan_safe_move`): `move-ee`, `pick-at`, `place-at`, `gripper`.
- **Chờ đồng bộ theo mặc định (`--wait`):** Mọi lệnh chuyển động mặc định đợi tới khi robot dừng hẳn (`fsm_state == IDLE` và hàng đợi quỹ đạo rỗng) mới trả JSON kết quả (có `--no-wait`, `--timeout`, và lệnh `wait` riêng) để AI Agent không tốn thêm lượt gọi chỉ để hỏi trạng thái.
- **Tự động nhận diện khi khởi chạy Agent (Agent Auto-Discovery):** Cung cấp sẵn `AGENTS.md` ở gốc dự án và workspace skill `.agents/skills/so101-robot-control/SKILL.md` để cả **Antigravity** và **Codex** đều tự động biết quy trình điều khiển robot ngay khi mở phiên mới trong workspace mà không cần nhắc lại hướng dẫn.
- **Giữ nguyên cảnh và giao diện Studio hiện tại:** Chạy song song trên cảnh hiện có (`target_bar`, `target_cyl`, `sorting_tray`, tùy chọn `barrier_wall` 7 cm) và đồng bộ trạng thái 2 chiều với bảng Dear ImGui `SO-101 Visual Servoing Lab`.

### Phi mục tiêu (Non-Goals)
- Chưa bọc thành **MCP Server** trong Giai đoạn 1 (sẽ dựng ở bước sau trên chính giao thức HTTP/JSON này).
- Chưa thêm vật thể mới, chưa thay đổi vật lý xếp chồng nhiều khối hay kết nối phần cứng SO-101 thật.
- Không dùng GPU/PyTorch/VLM cục bộ; không chỉnh sửa các file trong `studiod` hệ thống.

### Phản mục tiêu (Anti-Goals)
- **`observe` thuần thị giác:** Tuyệt đối **không** trả tọa độ thật (`target_bar`, `target_cyl` `xpos`/`xquat`/`freejoint`) trong payload của `observe`, `status` hay bất kỳ kết quả lệnh CLI nào — AI Agent phải tự quan sát ảnh camera để xác định vị trí vật và kiểm chứng thành công.
- **Không vi phạm thread-affinity OpenGL (WGL trên Windows):** Tuyệt đối không gọi `mujoco.Renderer` hay đọc/sửa `MjData` trực tiếp từ luồng HTTP server; mọi thao tác render và điều khiển phải đi qua hàng đợi về luồng mô phỏng (`on_pre_step` / `on_post_step`).
- **Không làm hỏng hot-reload của `SimPlugin`:** Không mở socket mới đè cổng đang lắng nghe gây `WinError 10048` (`Address already in use`) khi sửa code hot-reload.

---

## 3. Ràng buộc Kỹ thuật (Constraints)

- **Môi trường vận hành:** Windows, CPU-only; mô phỏng chạy trong `~/.venvs/mujoco-studio` (`mujoco==4.0.1`), còn `robot_cli.py` chạy thuần Python stdlib.
- **Đặt cầu nối trong workspace:** File `studiod/control.py` thuộc plugin đã cài (chỉ đọc), nên HTTP bridge phải đặt trong workspace (`agent_bridge.py` + `sim_plugin.py`).
- **Đặc thù luồng OpenGL Windows:** `mujoco.Renderer` gắn với luồng Sim tạo ra nó. Lệnh `observe` đưa yêu cầu vào queue và nhận lại bộ đệm RGB ngay ở cuối `on_post_step`, sau đó mã hóa PNG ở luồng HTTP (hoặc bằng `cv2.imencode` sau khi nhận numpy array).
- **Giới hạn động học SO-101 5-DOF:** Khớp `wrist_flex` có giới hạn trên `+1.658 rad`, khiến tư thế tiếp cận chúc thẳng đứng `approach_dir_world=(0, 0, -1)` chỉ đạt được ở `z <= 0.085–0.091 m`. Các điểm bay cao (`z > 0.090 m`) và giai đoạn hạ thả dài từ `z = 0.135 m` phải dùng `approach_dir_world=None` kèm `q_posture` liên tục để tránh lật nhánh `wrist_roll`.
- **Trạng thái tạm dừng mô phỏng (Paused Studio):** Nếu người dùng bấm Pause trong MuJoCo Studio, `on_pre_step` / `on_post_step` ngừng chạy. Bridge theo dõi thời gian tick mô phỏng (`last_sim_tick_monotonic`); nếu quá `0.5 s` chưa có bước vật lý nào trôi qua khi đang có request cần mô phỏng, trả ngay `503` với `error_code: "sim_paused"`.
- **Sandbox khi Agent gọi CLI:** `robot_cli.py` kết nối loopback `127.0.0.1:8765`, nên khi chạy trong agent sandbox cần quyền loopback một lần theo prefix lệnh CLI.

---

## 4. Các Phương án Kiến trúc đã Cân nhắc (Approaches)

| Phương án | Mô tả | Ưu điểm | Nhược điểm / Lý do chọn hoặc loại |
| :--- | :--- | :--- | :--- |
| **Hướng 1: Loopback HTTP Bridge trong `SimPlugin` + `robot_cli.py` (Đã chọn)** | `agent_bridge.py` chạy `ThreadingHTTPServer` trên `127.0.0.1:8765`, giao tiếp qua `queue.Queue` với luồng Sim của `SimPlugin`; `robot_cli.py` gọi HTTP stdlib (`urllib.request`). | Quan sát trực tiếp robot 3D theo thời gian thực trên Studio; độ trễ `< 50 ms`; không bị lỗi khóa file Windows; dễ nâng lên MCP Server sau này. | Cần mô phỏng không Pause và cần quyền loopback localhost trong sandbox. |
| **Hướng 2: File-based IPC (`.agent_ipc/`)** | CLI ghi JSON yêu cầu ra ổ đĩa; `SimPlugin` quét thư mục và ghi file ảnh/kết quả. | Không dùng socket mạng. | Độ trễ polling cao, dễ đụng `PermissionError` khi ghi/đọc đồng thời trên Windows, phức tạp việc dọn file rác. |
| **Hướng 3: Chạy headless độc lập tách khỏi Studio** | `robot_cli.py` tự khởi tạo tiến trình MuJoCo riêng. | Không phụ thuộc vòng đời cửa sổ Studio. | Không xem được cánh tay chuyển động trực tiếp trên MuJoCo Studio lúc Agent điều khiển. |

---

## 5. Thiết kế Chi tiết Từng Thành phần

### 5.1. Kiến trúc tổng thể & Danh sách file

```text
Antigravity / Codex
       │  (subprocess CLI + đọc file .png)
       ▼
  robot_cli.py  (100% Python stdlib: argparse, urllib.request, json)
       │  HTTP JSON trên 127.0.0.1:8765
       ▼
  agent_bridge.py  (ThreadingHTTPServer bền qua hot-reload + queue an toàn luồng)
       │  dispatch trong on_pre_step / on_post_step (Sim thread)
       ▼
  sim_plugin.py ──► arm_controller.py (5-DOF IK, plan_safe_move, primitives, FSM)
       │        └──► vision_pipeline.py (HSV/IBVS + draw_world_xy_grid)
       ▼
  MuJoCo Studio WebViewer (hiển thị 3D thời gian thực tại http://localhost:8080/)
```

| File | Trạng thái | Vai trò chính |
| :--- | :--- | :--- |
| `agent_bridge.py` | **Mới** | Server HTTP loopback bền qua hot-reload, hàng đợi đồng bộ luồng, phát hiện `sim_paused`, lưu ảnh `.png` |
| `robot_cli.py` | **Mới** | Giao diện dòng lệnh stdlib-only cho Antigravity / Codex (`observe`, `move-ee`, `pick-at`, `place-at`, ...) |
| [arm_controller.py](file:///c:/Users/latuan/Programming/robotics/robot-arm-demo/arm_controller.py) | **Mở rộng** | Thêm 4 kỹ năng tọa độ tự do, rào chắn workspace/IK, và theo dõi `action_seq` / `last_error_code` |
| [vision_pipeline.py](file:///c:/Users/latuan/Programming/robotics/robot-arm-demo/vision_pipeline.py) | **Mở rộng** | Thêm `draw_world_xy_grid` phủ lưới tọa độ mét `(X, Y)` hiệu chuẩn lên ảnh camera |
| [sim_plugin.py](file:///c:/Users/latuan/Programming/robotics/robot-arm-demo/sim_plugin.py) | **Mở rộng** | Khởi tạo/gắn lại `agent_bridge`, xử lý lệnh từ queue trong `on_pre_step` / `on_post_step`, đồng bộ config khi `reset`, đóng khi `on_exit` |
| [messages.py](file:///c:/Users/latuan/Programming/robotics/robot-arm-demo/messages.py) | **Mở rộng** | Bổ sung các trường cấu hình cảnh (`seed`, `bar_scale`, `cyl_scale`, `enable_barrier`) vào `VisionTelemetrySnapshot` để UI đồng bộ theo CLI `reset` |
| [viewer_plugin.py](file:///c:/Users/latuan/Programming/robotics/robot-arm-demo/viewer_plugin.py) | **Mở rộng** | Đồng bộ lại trạng thái UI trong `on_telemetry` khi CLI thay đổi `seed` / `barrier` / `scale`, tránh UI ghi đè cấu hình mới |
| `AGENTS.md` | **Mới** | Hướng dẫn khởi chạy mặc định (always-on) cho cả **Antigravity** và **Codex** |
| `.agents/skills/so101-robot-control/SKILL.md` | **Mới** | Workspace skill hướng dẫn chi tiết CLI, hệ tọa độ, `--jaw-yaw` và cách xử lý lỗi cho cả **Antigravity** và **Codex** |
| `.gitignore` | **Cập nhật** | Thêm `.agent_captures/` để không đẩy ảnh chụp tạm lên git |
| `tests/test_*.py` | **Bổ sung** | Test unit/integration cho bridge, primitives tọa độ tự do, lưới tọa độ, `robot_cli.py` và cấu trúc `AGENTS.md` / `SKILL.md` |

### 5.2. Hợp đồng CLI (`robot_cli.py`)

- **Tùy chọn toàn cục (trước hoặc chung cho các lệnh):**
  - `--host` (mặc định `127.0.0.1`)
  - `--port` (mặc định đọc biến môi trường `SO101_BRIDGE_PORT`, fallback `8765`)
  - `--compact` (in JSON 1 dòng thay vì indent, giúp Agent tiết kiệm token khi cần)
- **Các lệnh con:**
  1. `health` → kiểm tra bridge sống & mô phỏng có đang tick hay tạm dừng.
  2. `status` → trả JSON trạng thái hiện tại của cánh tay (không chụp ảnh).
  3. `observe [--cam both|overhead|wrist] [--grid] [--grid-z 0.0] [--out-dir .agent_captures]`
     - Chụp ảnh mới từ mô phỏng, ghi ra `<out-dir>/overhead_cam.png` và/hoặc `<out-dir>/wrist_cam.png`, trả JSON gồm trạng thái cánh tay và đường dẫn tuyệt đối tới các file PNG.
     - Mặc định `--cam both`, tắt `--grid`. Khi bật `--grid`, vẽ lưới tọa độ bàn ở độ cao `--grid-z` (mặc định `0.0 m`).
  4. `move-ee <x> <y> <z> [--jaw-yaw <deg>] [--pitch auto|down|free] [--wait|--no-wait] [--timeout 30]`
     - Di chuyển tâm kẹp `gripperframe` tới `(x, y, z)` (đơn vị mét).
     - `--pitch auto` (mặc định): dùng chúc thẳng đứng `down` khi `z <= 0.088 m`, tự chuyển sang `free` (`approach_dir_world=None`) khi `z > 0.088 m`.
     - *(Quyết định của thiết kế)* `--jaw-yaw <deg>`: góc của **trục đóng mở giữa 2 má kẹp (`closing_axis_ee`)** trong mặt phẳng XY thế giới (độ, ngược chiều kim đồng hồ từ `+X`, tương ứng `jaw_yaw_rad` trong `solve_so101_ik`; `0°` = hai má kẹp mở dọc trục `±X`, song song với `barrier_wall`; muốn kẹp ngang một thanh dài có trục dài nghiêng góc `θ`, truyền `--jaw-yaw (θ + 90°)`). Nếu người dùng truyền `--jaw-yaw` kèm `--pitch free` hoặc `--pitch auto` ở `z > 0.088 m`, CLI/bridge từ chối ngay với mã `invalid_args` (giải thích rõ cần `z <= 0.088 m` với `pitch=down` trên tay 5-DOF) thay vì lặng lẽ bỏ qua góc xoay.
  5. `pick-at <x> <y> [--z <grasp_z>] [--jaw-yaw <deg>] [--wait|--no-wait] [--timeout 30]`
     - Bay tới điểm chờ phía trên `(x, y)`, mở kẹp, hạ thẳng đứng xuống `z_grasp` (mặc định `0.014 m`), khép kẹp kiểm tra trượt, rồi nhấc lên `z = 0.135 m`. Tham số `--jaw-yaw <deg>` dùng cùng quy ước góc trục đóng kẹp như `move-ee`.
  6. `place-at <x> <y> [--z <drop_z>] [--wait|--no-wait] [--timeout 30]`
     - Mang vật né vách ngăn tới `[x, y, 0.135]` (`held_clearance_z=0.025`), hạ mượt xuống `z_drop` (mặc định `0.032 m`), mở kẹp `0.46 s`, rồi rút lên `z = 0.135 m`.
  7. `gripper <open_pct> [--wait|--no-wait] [--timeout 10]`
     - Điều chỉnh độ mở kẹp (`0.0` = đóng sát, `100.0` = mở hết; mức kẹp chuẩn đang dùng là `2.0` và mở chuẩn là `85.0`).
  8. `pick-named <bar|cyl|auto> [--wait|--no-wait] [--timeout 45]`
     - Kích hoạt pipeline HSV + IBVS cổ điển hiện có.
  9. `nudge` → tạo nhiễu đẩy nhẹ một vật trên bàn (tương đương nút `Nudge Object`).
  10. `reset [--seed <int>] [--barrier on|off] [--bar-scale <f>] [--cyl-scale <f>] [--defaults]`
     - *(Quyết định của thiết kế)* Giữ nguyên các tham số không truyền cờ (ví dụ đang bật `barrier on` rồi chạy `reset --seed 3` sẽ giữ nguyên `barrier on`); truyền `--defaults` để đưa toàn bộ về mặc định gốc `(seed=0, barrier=off, bar_scale=1.0, cyl_scale=1.0)`. Đợi model load lại xong (`on_post_model`) rồi trả trạng thái sạch.
  11. `stop` → dừng khẩn cấp hàng đợi chuyển động hiện tại về `IDLE`.
  12. `wait [--timeout 30]` → chờ hành động bất đồng bộ (`--no-wait`) đang chạy hoàn tất.

- **Ví dụ JSON đầu ra của `observe --grid` (tất cả là JSON thuần thị giác):**
```json
{
  "ok": true,
  "error_code": null,
  "sim_time": 12.48,
  "fsm_state": "IDLE",
  "status_note": "Ready",
  "ee_pos_m": [0.062, -0.201, 0.104],
  "q_arm_rad": [1.45, -1.45, 1.4, 0.55, 0.0],
  "gripper_meas_pct": 85.0,
  "enable_barrier": true,
  "seed": 0,
  "images": {
    "overhead_cam": "C:/.../robot-arm-demo/.agent_captures/overhead_cam.png",
    "wrist_cam": "C:/.../robot-arm-demo/.agent_captures/wrist_cam.png"
  }
}
```

- **Mã lỗi chuẩn (`error_code`) & exit code:**
  - Exit `0`: `"ok": true`.
  - Exit `1`: `"ok": false` kèm một trong các mã: `workspace_out_of_bounds`, `ik_infeasible`, `planning_failed`, `grasp_slip`, `sim_paused`, `busy`, `timeout`, `stopped`.
  - Exit `2`: `"ok": false` với `bridge_unreachable` hoặc `invalid_args`.

### 5.3. Cầu nối HTTP cục bộ (`agent_bridge.py`) & Tích hợp `sim_plugin.py`

- **Cổng & Bảo mật:** Chỉ bind `127.0.0.1` (`SO101_BRIDGE_PORT`, mặc định `8765`). Nếu `SO101_DISABLE_BRIDGE=1` (ví dụ khi chạy test headless không cần mở cổng), không khởi chạy HTTP server.
- **Endpoint nội bộ:**
  - `GET /health`: trả trạng thái server, `sim_alive` (tính từ tuổi tick mô phỏng cuối `<= 0.5 s`), `seed`, `fsm_state`.
  - `GET /status`: gọi qua hàng đợi đọc `status` hoặc dùng snapshot an toàn nhất từ luồng Sim.
  - `POST /observe`: gửi yêu cầu chụp ảnh vào queue kèm `{cam, grid, grid_z, out_dir}`. Ở `on_post_step` của luồng Sim, `SimPlugin` render frame `640×480` (`overhead_cam`) và/hoặc `320×240` (`wrist_cam`), vẽ lưới nếu `grid=True`, trả `(rgb_array, state_dict)` qua `threading.Event`. Luồng HTTP encode thành PNG bằng `cv2.imencode('.png', bgr)` và ghi ra `<out_dir>`. Nếu quá `0.5 s` không nhận được tick mô phỏng, trả HTTP `503` (`sim_paused`).
  - `POST /command`: nhận lệnh hành động (`move_ee`, `pick_at`, `place_at`, `gripper`, `pick_named`, `nudge`, `reset`, `stop`), đẩy qua queue cho `on_pre_step` / handler điều phối.
  - *(Quyết định của thiết kế — điều kiện rảnh & `pick-named`)* Trạng thái robot được coi là rảnh hoàn toàn cho `--wait` và kiểm tra `busy` khi `fsm_state == "IDLE"` **và** không còn quỹ đạo chờ (`not controller.has_pending_trajectory()`). Nhờ vậy `pick-named --wait` chờ robot thu hẳn về `LOOK_POSE_ARM` xong mới trả kết quả (tránh tay robot che camera khi Agent gọi `observe` ngay sau đó), trong khi vẫn giữ nguyên toàn bộ test đơn vị hiện có trên `fsm_state == "IDLE"`. Nếu đang có chuyển động khác mà nhận lệnh mới (trừ `stop`, `reset`), bridge trả HTTP `409` (`busy`). Ngoài ra, `pick-named` giữ nguyên cơ chế thử lại khi trượt của `start_pick` (bị chặn thời gian tối đa bởi `--timeout 45`), còn `pick-at` chạy một lần duy nhất và báo lỗi `grasp_slip` ngay nếu trượt.
- **Tái sử dụng socket khi hot-reload:** `agent_bridge.py` lưu instance `AgentBridgeServer` trong registry theo cổng ở mức module/process để khi `SimPlugin` hot-reload hoặc `LoadModelEvent` chạy lại, nó chỉ gọi `bridge.attach_plugin(self)` mà không đóng/bind lại socket đang phục vụ. Chỉ đóng server khi `on_exit` (kết thúc tiến trình).
- **Đồng bộ `reset` hai chiều với giao diện Studio:** *(Quyết định của thiết kế)* Khi CLI gọi `reset`, `SimPlugin` cập nhật các cờ cấu hình (`seed`, `enable_barrier`, `bar_scale`, `cyl_scale`), bật `randomize_requested = True`, gọi `self.handle.reload()`, và giữ `threading.Event` chờ tới khi `on_post_model` hoàn tất nạp model mới trước khi trả về CLI. Đồng thời, `VisionTelemetrySnapshot` ([messages.py](file:///c:/Users/latuan/Programming/robotics/robot-arm-demo/messages.py)) mang theo 4 trường cấu hình này để [viewer_plugin.py](file:///c:/Users/latuan/Programming/robotics/robot-arm-demo/viewer_plugin.py) tự đồng bộ state UI khi chúng thay đổi từ phía Sim — tránh trường hợp người dùng bấm đổi camera trên Studio làm ghi đè ngược cấu hình CLI vừa đặt.

### 5.4. Các kỹ năng tọa độ tự do & Rào chắn an toàn (`arm_controller.py`)

- **Kiểm tra giới hạn không gian làm việc (Fail-closed):**
  - Toàn bộ lệnh tọa độ (`move-ee`, `pick-at`, `place-at`): `r = hypot(x, y) ∈ [0.13, 0.28] m` và `z ∈ [0.010, 0.180] m`.
  - Riêng `pick-at` và `place-at` giới hạn thêm vùng bàn thao tác: `x ∈ [0.10, 0.27] m`, `y ∈ [-0.22, 0.14] m`. Vượt ngưỡng -> từ chối ngay với `workspace_out_of_bounds`.
- **Kiểm tra tính khả thi IK:** Giải `solve_so101_ik`; nếu sai số vị trí sau IK `>= 0.008 m` (hoặc hướng tiếp cận lệch quá `0.15 rad` khi buộc `pitch="down"`), từ chối ngay với `ik_infeasible` thay vì cố chạy.
- **Chu trình thực thi từng kỹ năng:**
  - `start_move_ee(x, y, z, yaw_deg, pitch)`: Dùng `plan_safe_move` đi từ vị trí hiện tại tới `q_goal` (tránh bàn, khay, `barrier_wall`). Nếu `solved=False` → trả `planning_failed`.
  - `start_pick_at(x, y, z_grasp=0.014, yaw_deg=None)`:
    1. Nếu đang ở gần mặt bàn (`z < 0.09`), nhấc thẳng đứng lên `0.115 m` trước.
    2. Mở kẹp (`GRIPPER_OPEN_CMD = 85.0`) và dùng `plan_safe_move` bay tới hover `(x, y, z_hover = min(max(z_grasp + 0.055, 0.068), 0.082))` với `approach_dir_world=(0, 0, -1)` và góc yaw (nếu bật barrier và không truyền `yaw_deg`, dùng `yaw = 0.0` song song với vách ngăn).
    3. Hạ thẳng đứng xuống `(x, y, z_grasp)`, khép kẹp mượt `0.30 s` → `0.60 s` giữ.
    4. Kiểm tra kẹp trượt (`gripper_cmd_meas < 8.0` → báo `grasp_slip` về `IDLE`).
    5. Nhấc thẳng đứng lên `z = 0.135 m` và kiểm tra lại trượt sau khi nhấc.
  - `start_place_at(x, y, z_drop=0.032)`:
    1. *(Quyết định của thiết kế — an toàn khi gọi độc lập)* Nếu đầu kẹp đang ở thấp (`ee_pos[2] < 0.09 m`), tự động nhấc thẳng đứng lên `0.115 m` trước khi di chuyển.
    2. Khi giải `q_above` tại `(x, y, 0.135)`, chỉ dùng `q_posture=q_arm_meas` nếu cổ tay hiện tại đang hướng xuống đất (`(r_ee @ approach_axis_ee)[2] < -0.5`); ngược lại (ví dụ gọi `place-at` trực tiếp từ `LOOK_POSE_ARM` hoặc sau `move-ee --pitch free`), dùng tư thế mồi hướng xuống trung tính (`wrist_roll = 0.0`) rồi lập quỹ đạo `plan_safe_move` với `held_clearance_z=0.025`. Nhờ vậy phần cổ tay và `camera_mount` không bị kéo lê hay đụng thành khay.
    3. Hạ mượt bằng `approach_dir_world=None` xuống `(x, y, z_drop)` (không lật nhánh `wrist_roll`).
    4. Mở kẹp `0.46 s`, rồi rút thẳng đứng lên `z = 0.135 m`.
  - `start_gripper(open_pct)`: Đổi mượt `_g_cmd` từ giá trị hiện tại tới `clip(open_pct, 0.0, 100.0)` trong `0.30 s` + giữ ổn định `0.16 s`.
- **Theo dõi kết quả cho `--wait`:** Thêm bộ đếm `action_seq`, `last_action_ok: bool`, `last_error_code: str | None` trong `VisualServoController` (cập nhật mỗi khi kết thúc hành động hoặc gặp lỗi như `planning_failed`, `grasp_slip`, `stopped`), giúp `wait` và `--wait` biết chính xác lệnh vừa xong thành công hay thất bại.

### 5.5. Phủ lưới tọa độ mét hiệu chuẩn (`vision_pipeline.py`)

- Hàm mới `draw_world_xy_grid(rgb, calib, *, z_plane_m=0.0, step_m=0.02, major_every=2)`:
  - Dùng `calib.K` và `np.linalg.inv(calib.T_world_cam)` (tính từ khớp đo được, không dùng ground-truth) chiếu các đoạn thẳng lưới trong vùng `x ∈ [0.10, 0.28] m`, `y ∈ [-0.22, 0.14] m` tại độ cao `z_plane_m` lên ảnh `overhead_cam` và `wrist_cam`.
  - Vẽ nét mảnh mỗi `2 cm`, nét đậm hơn và ghi nhãn mét (`0.16`, `0.20`, ..., `0.00`, `-0.16`) tại các mốc `4 cm` ở rìa lưới, kèm đánh dấu mờ vùng lòng khay `sorting_tray` (tọa độ tĩnh đã biết của khay).
  - Giữ nguyên kiểm tra AST chống đọc tọa độ vật thể tự do (`target_*`) trong [vision_pipeline.py](file:///c:/Users/latuan/Programming/robotics/robot-arm-demo/vision_pipeline.py).

### 5.6. Tự động nhận diện cho Antigravity & Codex khi khởi chạy

Để cả **Antigravity** và **Codex** biết ngay cách sử dụng CLI điều khiển robot ngay khi mở một phiên làm việc mới trong workspace `robot-arm-demo`:

1. **`AGENTS.md` (gốc repository — nạp tự động `always-on` bởi cả Antigravity và Codex):**
   - Khai báo ngắn gọn (`~40–60` dòng để không tốn context nền):
     - Cách kiểm tra cầu nối (`python robot_cli.py health`) và đường dẫn khởi chạy `studiod.py` nếu bridge chưa chạy.
     - Vòng lặp chuẩn **Observe → Reason → Act → Verify** (`observe --grid` → đọc file PNG → chọn tọa độ/góc `--jaw-yaw` → gọi `pick-at` / `place-at` / `move-ee` → gọi lại `observe` để kiểm chứng bằng mắt).
     - Quy ước tọa độ bàn, vị trí khay (`[0.17, -0.15]`), ranh giới vách ngăn (`y = -0.055`), quy ước `--jaw-yaw`, và nguyên tắc nghiêm cấm đọc ground-truth từ simulator khi đang điều khiển robot.
     - Con trỏ dẫn tới skill chi tiết `.agents/skills/so101-robot-control/SKILL.md`.
2. **`.agents/skills/so101-robot-control/SKILL.md` (workspace skill dùng chung cho cả Antigravity và Codex — nạp theo nhu cầu / progressive disclosure):**
   - Có YAML frontmatter chuẩn `name: so101-robot-control` và `description` rõ các từ khóa kích hoạt (`SO-101`, `robot_cli.py`, `observe`, `pick-at`, `place-at`, `move-ee`, điều khiển cánh tay robot).
   - Chứa tài liệu tham chiếu đầy đủ 12 lệnh con của `robot_cli.py`, bảng xử lý mã lỗi (`sim_paused`, `workspace_out_of_bounds`, `ik_infeasible`, `grasp_slip`, `planning_failed`, `bridge_unreachable`), chiến thuật đọc lưới tọa độ trên `overhead_cam.png` và tinh chỉnh lại bằng `wrist_cam.png`.

### 5.7. Chiến lược Kiểm thử (Testing Strategy)

- `tests/test_agent_bridge.py`: Test start/stop `AgentBridgeServer` trên cổng tạm (`port=0`), kiểm tra tái gắn plugin qua hot-reload không gây trùng cổng, phát hiện `sim_paused`, `busy` (409), giữ nguyên tham số khi `reset` bỏ qua cờ, đồng bộ `ViewerPlugin` với config từ CLI, và xác nhận JSON trả về từ `/observe` và `/status` tuyệt đối không chứa ground-truth của vật thể.
- `tests/test_arm_primitives.py`: Test vật lý khép kín trên MuJoCo cho `start_move_ee`, `start_pick_at` + `start_place_at` (cả khi bật `Barrier Wall` và khi gọi `place-at` độc lập từ `LOOK_POSE_ARM`), kiểm tra chặn biên `workspace_out_of_bounds`, `ik_infeasible`, `--jaw-yaw` với `pitch=free`, `grasp_slip` khi gắp khoảng không, `--wait` chờ hết quỹ đạo `pick-named`, và giữ nguyên AST anti-cheat.
- `tests/test_vision_grid.py`: Test `draw_world_xy_grid` chiếu đúng tọa độ `(0.20, 0.00, 0.0)` vào đúng pixel tương ứng của `overhead_cam` và không thay đổi frame gốc (trả bản sao mới).
- `tests/test_robot_cli.py`: Chạy `robot_cli.py` như tiến trình con độc lập với mock HTTP server cục bộ để xác minh parsing tham số, in JSON sạch, và mã thoát (`0`, `1`, `2`), kèm kiểm tra sự tồn tại và YAML frontmatter hợp lệ của `AGENTS.md` và `.agents/skills/so101-robot-control/SKILL.md`.
- Toàn bộ **27 test hiện có** tiếp tục chạy xanh hoàn toàn.

---

## 6. Các phần giao cho người triển khai (Left to the Builder)

- Chi tiết thẩm mỹ của lưới tọa độ (màu sắc, độ trong suốt/nét vẽ, cỡ chữ OpenCV `FONT_HERSHEY_SIMPLEX`) miễn dễ đọc trên nền caro xám bàn.
- Chu kỳ polling nội bộ phía HTTP khi `--wait=True` (gợi ý ~`50 ms`) và cách đặt tên/ghi đè an toàn file `.png` trong `.agent_captures/`.
- Cách tổ chức các hàm helper nội bộ giữa `agent_bridge.py` và `sim_plugin.py` để tránh trùng lặp code và giữ hàm ngắn gọn, dễ test.
