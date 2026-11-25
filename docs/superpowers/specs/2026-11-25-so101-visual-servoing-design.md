# Thiết kế Chi tiết: Mô phỏng SO-101 Eye-in-Hand Visual Servoing trên MuJoCo Studio (Phương án A)

- **Ngày lập:** 2026-11-25
- **Thư mục dự án:** `c:\Users\latuan\Programming\robotics\robot-arm-demo`
- **Quy mô dự án:** Dự án độc lập cỡ vừa (mô phỏng tương tác hoàn chỉnh trên CPU với hot-reload)

---

## 1. Tổng quan, Mục đích & Động lực (Intent & Why)

Dự án xây dựng một phòng thí nghiệm mô phỏng tương tác thời gian thực trên **MuJoCo Studio** (thông qua Web Sidecar daemon `studiod` có hỗ trợ hot-reload trực tiếp) cho cánh tay robot để bàn **SO-101** thực hiện bài toán **Gắp–thả vật thể ngẫu nhiên bằng Camera gắn trên cổ tay (Eye-in-Hand Visual Servoing)**.

Mục tiêu cốt lõi là giúp người dùng trải nghiệm và kiểm chứng trọn vẹn quy trình Robotics chuẩn Sim-to-Real hoàn toàn trên CPU Windows:

1. **Cảm nhận ảnh RGB (`mujoco-rendering`)**: Thu ảnh từ camera toàn cảnh (`overhead_cam`) và camera gắn cổ tay (`wrist_cam`) bằng `mujoco.Renderer`.
2. **Định vị 3D (`rgb-object-localization`)**: Chiếu tia từ đường bao 2D xuống mặt phẳng bàn làm việc để ước lượng tọa độ và trục chính của vật thể.
3. **Động học ngược & Lập quỹ đạo (`motion-planning`)**: Giải IK 5-DOF phù hợp cấu trúc cơ khí SO-101 và lập quỹ đạo tránh va chạm với mặt bàn, khay và vật cản.
4. **Tinh chỉnh vòng kín (`visual-servoing`)**: Dùng **Analytical Hover-Plane IBVS** căn chỉnh tâm kẹp và góc xoay cổ tay dưới `1.0 mm` ngay cả khi vật thể bị dịch chuyển giữa chừng.
5. **Giám sát & Tương tác trực tiếp (`mujoco-studio`, `mujoco-gui`)**: Quan sát luồng ảnh camera cổ tay có lớp phủ thị giác, đồ thị hội tụ sai số theo thời gian và nút gây nhiễu trực tiếp ngay trong trình duyệt.

---

## 2. Mục tiêu, Phi mục tiêu & Phản mục tiêu (Goals, Non-Goals, Anti-Goals)

### Mục tiêu (Goals)
- **Cảnh vật chân thực chuẩn Menagerie:** Tải mô hình gốc `robotstudio_so101/so101.xml` cùng các file mesh `.stl` từ MuJoCo Menagerie vào `assets/robotstudio_so101/`, gắn lên mặt bàn thao tác có khay phân loại rỗng (cấu tạo từ 5 tấm hộp mỏng: 1 đáy + 4 thành để khoang bên trong thông thoáng, không lấp đặc), **tùy chọn bật/tắt vách ngăn vật cản (`Barrier Wall`)** giữa vùng gắp và khay, và 2 vật thể mẫu dùng nắp màu định danh trên mặt phẳng đỉnh (**Top-face Cap**, khử hoàn toàn sai số thị sai thành bên xuống `< 0.3 mm`):
  1. **Thanh chữ nhật dài (`target_bar`)**: kích thước `6.0 cm × 2.0 cm × 2.0 cm`, thân xám tối mờ, mặt trên phủ lớp màu tím hồng (magenta) nổi bật dày `1 mm`, tỷ lệ dị hướng `anisotropy >= 2.0`, buộc robot tự động xoay khớp `wrist_roll` sao cho hai má kẹp vuông góc với trục dài của thanh.
  2. **Khối trụ tròn đứng (`target_cyl`)**: bán kính `1.5 cm`, cao `3.0 cm`, thân xám tối mờ, mặt trên phủ lớp màu xanh ngọc nổi bật dày `1 mm`, `anisotropy < 2.0`, minh họa robot tự nhận biết vật đối xứng tròn và giữ góc cổ tay trung tính khi căn tâm XY.
- **Vòng lặp thị giác 2 giai đoạn 100% CPU:**
  1. `overhead_cam` chụp toàn cảnh bàn, phân đoạn màu HSV và gọi `rgb_localization.ray_plane_contour_pose` để ước lượng tọa độ thô `(x_0, y_0, yaw_0)`.
  2. Cánh tay di chuyển tới độ cao lơ lửng tối ưu `h_hover` tính bằng `Ibvs.principal_ray_hover_distance(T_ee_cam, approach_axis_ee)`. Sau đó `wrist_cam` chạy vòng lặp đóng **Hover-Plane IBVS** (`Ibvs.ray_plane_contour_pose` kèm `roi_mask` che phần hàm kẹp ở rìa ảnh) để tinh chỉnh `(x, y, jaw_yaw)` cho tới khi `||e_xy|| < 1.0 mm` (và `|e_yaw| < 2.0°` nếu `anisotropy >= 2.0`) trong `2` khung hình liên tiếp rồi hạ thẳng đứng xuống gắp và thả vào khay.
- **Phản ứng động với nhiễu thời gian thực:**
  - Người dùng có thể bấm nút **Nudge Object** (đẩy dịch vị trí `2–4 cm` và xoay góc vật ngẫu nhiên) hoặc dùng chuột kéo lệch vật trực tiếp trong khung nhìn 3D của MuJoCo Studio.
  - Nếu vật dịch chuyển vẫn nằm trong vùng nhìn `wrist_cam`, vòng lặp IBVS tự bám theo; nếu vật lọt khỏi khung hình (`None` hoặc chạm biên ảnh `< 4 px`), cánh tay tự động rút thẳng lên `+4 cm` để mở rộng trường nhìn; nếu vẫn mất dấu, robot quay về `LOOK_POSE` để định vị lại bằng `overhead_cam`.
- **Bảng điều khiển Dear ImGui (`SO-101 Visual Servoing Lab`):**
  - Bộ chọn nhanh **`View: Wrist Cam | Overhead Cam`** hiển thị luồng ảnh trực tiếp từ camera đang chọn kèm lớp phủ: đường bao contour phát hiện được, trục chính PCA (khi `anisotropy >= 2.0`), và tâm ngắm điểm kẹp chiếu lên mặt phẳng ảnh.
  - Hiển thị pha máy trạng thái (FSM), sai số thị giác `||e_xy||` (mm), `|e_yaw|` (độ), `anisotropy`, số bước servo, và **sai số đối chiếu thực tế** (Ground-Truth Monitor — chỉ đọc để quan sát trực quan, tách biệt hoàn toàn khỏi bộ điều khiển).
  - Đồ thị ImPlot (hoặc vẽ đường ImGui nếu cần dự phòng) theo dõi sai số `||e_xy||` và `|e_yaw|` theo thời gian.
  - Các nút thao tác: `Auto Pick & Place`, `Pick Bar`, `Pick Cylinder`, `Nudge Object`, `Randomize Scene`, `Stop`, `Reset`, hộp kiểm **`Barrier Wall`** (bật/tắt vách ngăn giữa vùng gắp và khay, mặc định tắt), thanh trượt tham số cảnh (`Seed`, `Bar Scale`, `Cylinder Scale`), và `Bake to scene.xml`.

### Phi mục tiêu (Non-Goals)
- Không kết nối phần cứng thật qua cổng COM/USB (servo Feetech STS3215 hoặc webcam ngoài).
- Không huấn luyện Học tăng cường (RL) trên GPU, không dùng PyTorch/Kornia và không phụ thuộc API đám mây (`GEMINI_API_KEY`).

### Phản mục tiêu (Anti-Goals)
- **Cấm tuyệt đối "ăn gian" tọa độ vật lý trong điều khiển:** Hai module `vision_pipeline.py` và `arm_controller.py` tuyệt đối không được đọc `data.body('target_*').xpos`, `xquat` hay `qpos` của các vật thể tự do (`freejoint`). Đầu vào duy nhất của bộ điều khiển là ảnh RGB từ `mujoco.Renderer`, góc khớp robot đo được `q_actual`, ma trận nội tham số `K` từ thông số camera của model và độ cao mặt bàn đã biết `z_table_m`. (Việc đọc vị trí thật chỉ được phép thực hiện ở lớp telemetry hiển thị nhãn *Ground-Truth Error* riêng biệt trong `sim_plugin.py`).
- Không làm nghẽn luồng giao diện `WebViewer` (chạy I/O hoặc compile `MjSpec` trong `UpdateEvent` / `BuildGuiEvent`) và không gây xung đột OpenGL đa luồng trên Windows.

---

## 3. Ràng buộc Kỹ thuật & Đặc thù Động học SO-101 (Constraints)

### Môi trường vận hành
- Hệ điều hành **Windows**, Python **3.12**, `uv`, **CPU-only** (không có GPU NVIDIA).
- Cài đặt thư viện vào môi trường ảo ngoài thư mục dự án: `~/.venvs/mujoco-studio` (theo quy chuẩn `mujoco-studio-sidecar` để giữ thư mục mã nguồn sạch sẽ), gồm: `mujoco>=4.0.1`, `opencv-python-headless`, `scipy`, `numpy`.
- Không lưu file trạng thái runtime (`status.json`, `latest_snapshot.json`) trong thư mục dự án (do `studiod` tự quản lý trong `runtime_dir`).

### Đặc thù Động học 5-DOF thân + 1-DOF hàm kẹp của SO-101
- **Cấu trúc khớp:**
  - `5` khớp định vị/định hướng thân (đơn vị `rad` trong MJCF): `shoulder_pan` (xoay đế quanh trục Z), `shoulder_lift`, `elbow_flex`, `wrist_flex` (3 khớp gập trong mặt phẳng đứng hướng tâm), và `wrist_roll` (xoay cổ tay quanh trục tiếp cận của kẹp).
  - `1` khớp kẹp: `gripper` (kẹp bất đối xứng gồm 1 má tĩnh và 1 má động). Quy ước điều khiển chuẩn hóa `[0.0, 100.0]` (với `85.0` = mở, `12.0` = đóng) được ánh xạ tuyến tính vào `ctrlrange` của khớp `gripper` trong MJCF.
- **Hệ quả thiết kế đối với IK & IBVS:**
  - Vì chỉ có 5 bậc tự do trên thân, cánh tay SO-101 không thể tự do nghiêng cổ tay ngang (roll/tilt lệch khỏi mặt phẳng đứng hướng tâm) độc lập với vị trí `(x, y, z)`.
  - Tuy nhiên, tư thế **tiếp cận thẳng đứng từ trên xuống** (`approach_dir_world = (0, 0, -1)`) kèm **góc xoay hàm kẹp quanh trục thẳng đứng `jaw_yaw_rad`** tiêu thụ đúng `5` ràng buộc độc lập (`3` tọa độ vị trí + `1` phương chúc xuống trong mặt phẳng hướng tâm + `1` góc `wrist_roll`) — khớp chính xác với 5 bậc tự do của SO-101!
  - Vì vậy:
    1. Sử dụng bộ giải **Damped Least-Squares Site IK 5-DOF** (tham khảo thuật toán `solve_site_ik` trong `playground_sim2real.py`) với hàm mục tiêu gồm `e_pos`, sai số trục tiếp cận `r_cur @ approach_axis_ee -> (0, 0, -1)` và góc xoay kẹp `jaw_yaw_rad` (khi có yêu cầu hướng), kết hợp chuẩn hóa không gian rỗng hướng về `q_posture` và kẹp giới hạn `[q_min, q_max]`.
    2. Sử dụng **Analytical Hover-Plane IBVS** (`Ibvs.ray_plane_contour_pose`) thay cho tích phân xoắn 6-DOF tự do (`se3_exp`) để tránh sinh ra lệnh nghiêng bất khả thi đối với tay 5-DOF.
    3. Vì hàm kẹp SO-101 bất đối xứng (1 ngón cố định, 1 ngón động), khi khởi tạo model sẽ dùng `mj_kinematics` ở mức mở kẹp trung bình để xác định chính xác `ee_site` (tâm giữa hai má kẹp) và `approach_axis_ee` / `closing_axis_ee`, bảo đảm căn tâm kẹp trùng với tâm vật thể.

### Không gian làm việc trên mặt bàn (Workspace Envelope)
- SO-101 có kích thước để bàn nhỏ gọn; tầm với tối ưu khi tiếp cận thẳng đứng từ trên xuống nằm trong bán kính mặt phẳng `r ∈ [0.15 m, 0.27 m]` tính từ gốc chân đế.
- Chân đế robot đặt tại `[0.0, 0.0, z_table]`, hướng mặt về `+X`.
- Vùng sinh ngẫu nhiên vật thể giới hạn trong `x ∈ [0.16, 0.25] m`, `y ∈ [0.00, +0.11] m` (ràng buộc `0.16 m <= hypot(x, y) <= 0.26 m`, hai vật cách nhau tối thiểu `6.5 cm` để không kẹt lẫn nhau khi kẹp mở và tách khỏi vùng vách ngăn tại `y = -0.055 m`).
- Khay phân loại đặt cố định tại `[0.17, -0.15, z_table]` (`r ≈ 0.227 m`, nằm gọn trong vùng với thoải mái, tách biệt hoàn toàn với vùng sinh vật).
- Khi bật **`Barrier Wall`**, vách ngăn cao `7.0 cm` đặt tại `[0.18, -0.055, 0.035]` (`size = [0.065, 0.005, 0.035]`) chắn giữa vùng sinh vật và khay phân loại để `RobotArmPlanner.plan_arm` phải tính đường vòng nâng vượt chướng ngại vật.

### Đa luồng MuJoCo Studio & OpenGL trên Windows
- `SimPlugin` chạy trên luồng Sim; `ViewerPlugin` chạy trên luồng Viewer. Tuyệt đối không chia sẻ `MjModel`, `MjData` hoặc `mujoco.Renderer` giữa 2 luồng; mọi trao đổi đi qua `messages.py` (`Snapshot` và `Event`).
- Trên Windows (WGL), ngữ cảnh OpenGL của `mujoco.Renderer` gắn chặt với luồng tạo ra nó:
  - Không tạo `Renderer` trong `__init__` hay trên luồng Viewer; chỉ khởi tạo lười (lazy-init) ngay bên trong handler của luồng Sim (`on_pre_step` / `on_post_step`).
  - Khi nhận `PostModelEvent` (model thay đổi/hot-reload), đóng `Renderer` cũ (nếu có) và đặt cờ khởi tạo lại với `model` mới.
  - Khi nhận `ExitEvent`, giải phóng sạch `Renderer` và luôn `return False` để sự kiện thoát lan tỏa tới toàn bộ plugin khác.
  - Thiết lập `spec.visual.global_.offwidth = 640`, `spec.visual.global_.offheight = 480` trong `scene_builder.py` để đủ bộ đệm cho cả `overhead_cam` (`640×480`) và `wrist_cam` (`320×240`).
- **Ngân sách CPU & WebSocket:** Mô phỏng chạy với `timestep = 0.002 s`. Vòng điều khiển khớp cập nhật ở `50 Hz` (mỗi `10` bước vật lý); chụp và xử lý ảnh `wrist_cam` ở `~12.5 Hz` (mỗi `40` bước vật lý) để bảo đảm CPU nhẹ và không làm nghẽn băng thông truyền ảnh sang trình duyệt `WebViewer`.

---

## 4. Các Phương án Kiến trúc đã Cân nhắc (Approaches)

| Phương án | Mô tả | Ưu điểm | Nhược điểm / Lý do chọn hoặc loại |
| :--- | :--- | :--- | :--- |
| **Phương án A (Đã chọn)** | Mô hình 3D `robotstudio_so101` từ MuJoCo Menagerie + `studiod` Sidecar thuần Python + ghép trực tiếp `rgb_localization.py`, `ibvs.py`, `motion_planner.py` | Hình ảnh & động học SO-101 chân thực; cài đặt nhẹ trên Windows CPU; hot-reload tức thì khi sửa từng file | Chạy trực tiếp trên `SimPlugin` thay vì bọc `DeviceLayer` của `mujoco_playground` (có thể nâng cấp sau nếu gắn phần cứng thật) |
| **Phương án B (Loại)** | Dựng cánh tay từ khối hình học cơ bản (`capsule`/`box`) bằng `MjSpec` | Không cần tải mesh ngoài | Thiếu hình học hàm kẹp lệch và góc gắn camera đặc trưng của SO-101 |
| **Phương án C (Loại)** | Cài nguyên khối `mujoco_playground` (`PlaygroundSim2Real` + `reaf-sim` + `mink` + `daqp`) | Dùng chung code với robot thật qua 50 Hz `DeviceLayer` | Nặng và dễ gặp lỗi biên dịch phụ thuộc C++/Linux trên Windows thuần khi mục tiêu trước mắt là thử nghiệm mô phỏng |

---

## 5. Thiết kế Chi tiết Từng Thành phần

### 5.1. Cấu trúc Thư mục Dự án

```text
c:\Users\latuan\Programming\robotics\robot-arm-demo\
├── assets/
│   └── robotstudio_so101/          # so101.xml và toàn bộ mesh STL gốc từ MuJoCo Menagerie
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-11-25-so101-visual-servoing-design.md
├── messages.py                     # @dataclass(frozen=True) Snapshot & Event giữa Sim và Viewer
├── scene_builder.py                # Xây dựng MjSpec (bàn, khay rỗng, 2 vật thể, SO-101, 2 camera)
├── vision_pipeline.py              # Phân đoạn HSV + roi_mask, chiếu tia 3D, IBVS & vẽ lớp phủ
├── arm_controller.py               # IK 5-DOF, lập quỹ đạo tránh va chạm, FSM gắp–thả & phục hồi
├── sim_plugin.py                   # SimPlugin: quản lý model, Renderer, bước điều khiển & hot-reload
└── viewer_plugin.py                # ViewerPlugin: Dear ImGui / ImPlot bảng điều khiển & xem camera
```

### 5.2. Xây dựng Cảnh & Camera (`scene_builder.py`)

- **Bàn thao tác & Ánh sáng:**
  - `spec.option`: `timestep = 0.002`, `integrator = mjINT_IMPLICITFAST`, `cone = mjCONE_ELLIPTIC`, `impratio = 10.0`.
  - Mặt bàn phẳng đặt tại cao độ `z_table = 0.0` (hoặc bệ bàn `box` có mặt trên ở `z_table = 0.0`), vật liệu sáng trung tính ít nhiễu màu để phân đoạn HSV sắc nét.
  - Ánh sáng: kết hợp 1 đèn hướng (`directional`) phía trên cùng headlight vừa phải để tránh bóng đổ quá gắt làm sai lệch đường bao.
- **Gắn cánh tay SO-101 & Tinh chỉnh tiếp xúc:**
  - Nạp `so101.xml` bằng `mujoco.MjSpec.from_file(...)`, gắn lên `worldbody` tại `[0.0, 0.0, 0.0]`.
  - Cài đặt vị trí servos (`set_to_position`), bộ lọc va chạm và ma sát hàm kẹp (`condim = 4`, `friction = [1.2, 0.02, 0.0001]`) để gắp chắc khối trụ và thanh chữ nhật mà không trượt.
- **Khay phân loại rỗng (`tray`):**
  - Đặt tại `[0.17, -0.15, 0.0]`, kích thước lòng trong `11.0 cm × 11.0 cm`, chiều cao thành `3.0 cm`, độ dày vách `0.8 cm`.
  - Ghép từ **5 tấm `mjGEOM_BOX` tĩnh riêng biệt** (1 đáy + 4 thành) để khoang bên trong hoàn toàn rỗng.
- **2 Vật thể mục tiêu (có `freejoint`, `condim = 6` để dừng hẳn trên bàn, dùng Top-face Cap chống thị sai 3D):**
  - `target_bar`: thân hộp xám tối mờ (`rgba = [0.22, 0.24, 0.27, 1.0]`, `size = [0.030, 0.010, 0.0095]`) ghép cứng thêm tấm nắp đỉnh dày `1 mm` phủ trọn mặt trên (`size = [0.030, 0.010, 0.0005]`, tâm tại `z_local = +0.0095`), màu tím hồng (magenta) nổi bật (`rgba = [0.82, 0.10, 0.86, 1.0]`), tổng kích thước `6.0 × 2.0 × 2.0 cm`.
  - `target_cyl`: thân trụ xám tối mờ (`rgba = [0.22, 0.24, 0.27, 1.0]`, `size = [0.015, 0.0145]`) ghép cứng thêm đĩa nắp đỉnh dày `1 mm` (`size = [0.015, 0.0005]`, tâm tại `z_local = +0.0145`), màu xanh ngọc nổi bật (`rgba = [0.10, 0.72, 0.78, 1.0]`), tổng đường kính `3.0 cm`, cao `3.0 cm`.
- **Vách ngăn vật cản tùy chọn (`barrier_wall`, chỉ sinh khi `enable_barrier = True`):**
  - Tấm hộp đứng tĩnh tại `pos = [0.18, -0.055, 0.035]`, `size = [0.065, 0.005, 0.035]` (rộng `13.0 cm`, dày `1.0 cm`, cao `7.0 cm`), màu đỏ cảnh báo nhạt.
- **2 Camera cảm biến:**
  - `overhead_cam`: gắn trên `worldbody` tại khoảng `[0.20, 0.0, 0.52]`, nhìn thẳng xuống bàn (`fovy = 50°`), bao quát toàn bộ vùng sinh vật và khay phân loại.
  - `wrist_cam`: gắn vào thân cố định của cụm kẹp (`fixed_jaw` / thân cổ tay sau khớp `wrist_roll` của `so101`), dịch ra ngoài khỏi trục tâm kẹp khoảng `~3.5 cm` và nghiêng vào trong `~15–20°` về phía trục tiếp cận `approach_axis_ee` sao cho `Ibvs.principal_ray_hover_distance(T_ee_cam, approach_axis_ee)` cho khoảng cách giao cắt `h* ≈ 0.10–0.12 m` phía trước mũi kẹp. Nhờ góc nghiêng nhẹ này, khi robot lơ lửng tại `h_hover`, vật thể nằm ngay gần tâm ảnh của `wrist_cam` và không bị các ngón kẹp che khuất.
- **Theo dõi hot-reload tài sản và module phụ trợ:** Trả về danh sách đường dẫn `watch` (gồm `so101.xml`, `scene_builder.py`, `vision_pipeline.py`, `arm_controller.py`) để `sim_plugin.py` truyền vào `self.handle.set_model(spec, watch=...)` giúp mọi lần sửa code ở bất kỳ module nào đều hot-reload tức thì.

### 5.3. Đường ống Thị giác CPU (`vision_pipeline.py`)

Sử dụng trực tiếp các hàm từ `rgb_localization.py` và `ibvs.py` (không cài đặt lại thuật toán hình học đã có):

- **Tính ma trận nội/ngoại tham số chuẩn từ model:**
  - Lấy ma trận nội tham số `K = (fx, fy, cx, cy)` khớp chuẩn với phép chiếu của `mujoco.Renderer` (theo công thức trong `playground_sim2real.py:camera_intrinsics_from_model`).
  - Lấy tư thế camera ở hệ quy chiếu OpenCV (`+X` phải, `+Y` xuống, `+Z` nhìn tới) bằng cách nhân đổi trục `R_cv = cam_xmat @ diag([1, -1, -1])` sau khi gọi `mj_kinematics` + `mj_camlight` với góc khớp đo thực tế `q_actual`.
- **Phân đoạn màu & `roi_mask`:**
  - Chuyển ảnh RGB sang không gian HSV (`cv2.cvtColor`), lọc theo dải ngưỡng riêng cho `target_bar` và `target_cyl`, áp dụng mở/đóng hình thái học (`morphologyEx`) để khử nhiễu hạt nhỏ.
  - Với `wrist_cam`, tạo `roi_mask` cố định loại bỏ vùng pixel ở mép dưới/mép bên nơi vỏ ngón kẹp SO-101 luôn xuất hiện trong góc nhìn.
- **Định vị thô (`localize_coarse`) & Tinh chỉnh IBVS (`compute_hover_alignment`):**
  - Chiếu đường bao contour xuống mặt phẳng nằm ngang tại cao độ mặt trên/tâm vật (`z_plane_m = z_table + h_target_surface`) bằng `ray_plane_contour_pose` / `Ibvs.ray_plane_contour_pose` (có `prev_yaw_rad` để giữ tính liên tục góc tránh nhảy `±180°`).
  - Kiểm tra **mất dấu / chạm biên**: nếu hàm trả về `None`, diện tích contour `< min_area_px`, hoặc hộp bao contour chạm sát rìa ảnh trong biên `4 px`, trả về trạng thái `LOST` để bộ điều khiển kích hoạt cơ chế rút lùi phục hồi.
  - Xác định xem có cần căn góc cổ tay hay không dựa trên `anisotropy`: nếu `anisotropy >= 2.0`, tính `jaw_yaw_target` vuông góc với trục dài của vật (để hai má kẹp kẹp vào cạnh hẹp `2.0 cm`); nếu `anisotropy < 2.0`, giữ nguyên góc cổ tay hiện tại.
- **Vẽ lớp phủ trực quan (`render_debug_overlay`):**
  - Vẽ đường bao xanh lá quanh vật, tâm ngắm chữ thập tại hình chiếu của điểm mục tiêu kẹp (`Ibvs.project_ee_point`), mũi tên hướng kẹp / trục chính PCA lên bản sao ảnh RGB gửi về `ViewerPlugin`.

### 5.4. Bộ điều khiển, IK 5-DOF & Máy trạng thái (`arm_controller.py`)

- **IK 5-DOF & Lập quỹ đạo (`motion-planning`):**
  - Bộ giải `solve_arm_ik` dùng Damped Least-Squares theo `ee_site` (đa điểm khởi tạo, ưu tiên `q_posture`, kẹp `[q_min, q_max]`), bám đồng thời vị trí `(x, y, z)`, hướng chúc xuống `(0, 0, -1)` và góc `jaw_yaw_rad` (khi được chỉ định).
  - Tích hợp kiểm tra va chạm với bàn, thành khay và vật còn lại bằng `motion_planner.Scene3D` + `RobotArmPlanner` (`plan_arm` cho chuyển động tự do giữa các điểm trung gian an toàn, `plan_cartesian_stroke` cho các đoạn hạ/nhấc thẳng đứng `max_joint_vel_rad_s <= 0.5`).
- **Máy trạng thái điều khiển (FSM):**

```text
  [IDLE (LOOK_POSE)]
         │ (Pick Bar / Pick Cyl / Auto Pick)
         ▼
  [LOCALIZE_COARSE] ──(Không thấy vật / IK bất khả thi)──► [IDLE (báo lỗi)]
         │ (Tìm thấy (x0, y0, yaw0))
         ▼
  [MOVE_TO_HOVER]  (Điểm lơ lửng z = z_obj + h*, kẹp mở 85%)
         │
         ▼
  [IBVS_ALIGN] ◄─────────────────────────────┐
    │   │                                    │
    │   ├─(Mất dấu / Chạm biên ảnh)──► [RECOVER_RETRACT] (+4 cm, tối đa 2 lần;
    │   │                               nếu vẫn mất -> quay về LOCALIZE_COARSE)
    │   │
    │   └─(||e_xy|| < 1.0 mm & |e_yaw| < 2.0° trong 2 frame liên tiếp, <= 10 bước)
    ▼
  [DESCEND_AND_GRASP]
    │   ├─(Nửa đầu quãng hạ: vật bị đẩy lệch > 3 mm)──► quay lại [IBVS_ALIGN]
    │   └─(Tới cao độ gắp -> đóng kẹp 12.0, giữ 0.45 s)
    ▼
  (Kiểm tra khớp gripper: nếu đóng khít < 14.0 -> trượt vật -> quay lại LOCALIZE_COARSE)
    │ (Gắp trúng vật)
    ▼
  [LIFT_AND_PLACE] (Nhấc +10 cm -> bay tới trên khay -> hạ vào khay -> mở kẹp 0.45 s -> rút lên)
         │
         ▼
  [IDLE] (hoặc tự động chuyển sang vật thứ 2 nếu đang bật Auto Pick & Place)
```

### 5.5. Giao thức Truyền thông & Hai Plugin Studio (`messages.py`, `sim_plugin.py`, `viewer_plugin.py`)

- **`messages.py` (chỉ gồm `@dataclass(frozen=True)`):**
  - `SceneConfigSnapshot(messages.Snapshot)`: `seed: int = 0`, `bar_scale: float = 1.0`, `cyl_scale: float = 1.0`, `enable_barrier: bool = False`, `active_cam: str = 'wrist_cam'`.
  - `ControllerCommandEvent(messages.Event)`: `action: Literal['pick_auto', 'pick_bar', 'pick_cyl', 'nudge', 'randomize', 'stop', 'reset']`.
  - `BakeEvent(messages.Event)`: xuất `spec.to_xml()` ra `scene.xml` khi người dùng yêu cầu.
  - `VisionTelemetrySnapshot(messages.Snapshot)`: `fsm_state`, `target_name`, `active_cam`, `xy_err_mm`, `yaw_err_deg`, `anisotropy`, `true_loc_err_mm`, `servo_iter`, `status_note`, `img_w`, `img_h`, `rgb_bytes`, `contour_uv_flat`, `crosshair_uv`, `axis_uv`, `err_history_xy`, `err_history_yaw`.
- **`sim_plugin.py` (`SimPlugin`):**
  - Xử lý `LoadModelEvent` (trả về `False` nếu `event.path` đã có sẵn `scene.xml`; khi dựng bằng Python thì nạp lại module phụ trợ, dựng `spec` và gọi `self.handle.set_model(spec, watch=...)`), `PostModelEvent` (reset `Renderer` an toàn trên luồng Sim; đồng thời kiểm tra cờ `randomize_requested` ở mức ưu tiên mặc định — chạy sau `Priority.CRITICAL` của `DaemonSimPlugin` — để áp vị trí sinh mới khi người dùng bấm `Randomize Scene`, còn khi hot-reload code bình thường thì giữ nguyên tư thế đang đứng), `PreStepEvent` (cập nhật lệnh `data.ctrl` từ `arm_controller`), `PostStepEvent` (chụp ảnh ở `12.5 Hz` từ `active_cam`, nhưng luôn chụp `wrist_cam`/`overhead_cam` theo yêu cầu FSM, chạy `vision_pipeline`, gửi `VisionTelemetrySnapshot`), `ExitEvent` (đóng `Renderer`, luôn `return False`), và `HotReloadEvent` (`importlib.reload` các module con rồi gọi `self.handle.reload()`).
  - Xử lý `nudge` bằng cách áp dịch chuyển ngang `2–4 cm` + xoay góc nhẹ cho vật đang được nhắm (làm ngay trên luồng Sim trong `PreStepEvent` với giới hạn vẫn nằm trong vùng bàn).
- **`viewer_plugin.py` (`ViewerPlugin`):**
  - Thiết kế tuân thủ `mujoco-gui` (`build_gui` tách biệt, dùng `###` ổn định ID cửa sổ/nút, `Begin`/`End` cân đối trong `try...finally`).
  - Có nút chuyển nhanh **`Wrist Cam | Overhead Cam`** và hộp kiểm **`Barrier Wall`** đồng bộ qua `SceneConfigSnapshot`.
  - Tại `UpdateEvent`, nạp ảnh `rgb_bytes` vào texture hiển thị qua cơ chế upload ảnh của MuJoCo Studio (`self.viewer.upload_image` nếu khả dụng) để hiển thị trong `BuildGuiEvent` bằng `imgui.Image`; đồng thời trang bị lớp vẽ dự phòng bằng `imgui.GetWindowDrawList()` (vẽ khung FOV camera đang xem, đa giác contour vật, điểm ngắm và trục chính theo đúng tỷ lệ pixel) nếu phiên bản `mujoco.studio` hiện hành có chữ ký upload texture khác, bảo đảm UI không bao giờ lỗi.
  - Hiển thị biểu đồ hội tụ sai số `||e_xy||` và `|e_yaw|` bằng ImPlot (nếu `implot` có trong `app_plugins`) hoặc đường gấp khúc ImGui tối giản.

---

## 6. Phân định Quyết định Thiết kế

### Quyết định của Người dùng (Đã chốt)
- Bài toán: **Hướng 2 — Eye-in-Hand Visual Servoing** (gắp thả vật ngẫu nhiên không đọc tọa độ thật của vật lý).
- Kiến trúc: **Phương án A** (tài sản chuẩn MuJoCo Menagerie + `studiod` Sidecar thuần Python, gọn nhẹ trên CPU Windows).
- Cánh tay robot: **SO-101** (`robotstudio_so101`).
- Khử thị sai thành bên: **Hướng 1A (Top-face Cap)** — thân vật màu tối trung tính, mặt trên cùng phủ nắp màu định danh dày `1 mm` để `ray_plane_contour_pose` đạt `< 0.3 mm`.
- Giao diện & Kịch bản mở rộng: Bổ sung nút chuyển nhanh **`View: Wrist Cam | Overhead Cam`** và hộp kiểm **`Barrier Wall`** (mặc định tắt) trên bảng điều khiển.

### Các Quyết định Kỹ thuật do Agent đề xuất (Agent's Calls)
1. **Phân đoạn ảnh bằng HSV + OpenCV thuần CPU** (không dùng `GEMINI_API_KEY` hay PyTorch/Kornia) để bảo đảm vòng lặp thị giác `12.5 Hz` ổn định, ngoại tuyến và mượt trên Windows CPU.
2. **Đặt đồng thời 2 vật thể khác hình thái (`target_bar` bất đối xứng và `target_cyl` đối xứng) + 1 khay rỗng** trong tầm với `[16 cm, 26 cm]` (`y ∈ [0.00, 0.11] m`) của SO-101 để minh họa cả hai hành vi: tự xoay góc `wrist_roll` và giữ góc cổ tay trung tính.
3. **Chọn Hover-Plane IBVS + IK 5-DOF tiếp cận thẳng đứng `(0, 0, -1)`** thay cho điều khiển vận tốc xoắn 6-DOF tự do (`se3_exp`) để khớp đúng 5 bậc tự do thân của SO-101 mà không gây lỗi suy biến khớp.
4. **Bổ sung nút `Nudge Object` và bảng đối chiếu `Ground-Truth Error`** trên giao diện Studio để người dùng tự kiểm chứng trực tiếp khả năng bám đuổi và phục hồi khi mất dấu của Visual Servoing.
5. **Tải `mujoco.Renderer` lười (lazy-init) trên luồng Sim với tần suất chụp `12.5 Hz`** và có lớp vẽ 2D dự phòng cho khung camera trong `ViewerPlugin` để tránh xung đột ngữ cảnh OpenGL WGL trên Windows và bảo đảm UI luôn hiển thị ổn định.
6. **Đăng ký `watch=[...]` cho toàn bộ module phụ trợ và cờ `randomize_requested` trong `PostModelEvent`** để giữ nguyên tư thế khi sửa code nhưng vẫn reset vị trí mới khi bấm `Randomize Scene` (không bị `DaemonSimPlugin` ghi đè).

### Phần dành cho Bước Lập trình (Left to the Builder)
- Kiểm tra trực tiếp cây body/site/joint/actuator bên trong `so101.xml` sau khi tải về để xác định tên chính xác và căn chỉnh `pos`/`quat` của `wrist_cam` sao cho `Ibvs.principal_ray_hover_distance` đạt `~10–12 cm` phía trước kẹp mà không vướng mesh ngón kẹp.
- Tinh chỉnh dải ngưỡng HSV cho 2 vật thể dưới ánh sáng Filament PBR của cảnh, hệ số `gain` / `damping` của IK & IBVS, và giá trị tọa độ khớp của `LOOK_POSE` sao cho cánh tay nằm gọn ngoài vùng nhìn `overhead_cam`.
