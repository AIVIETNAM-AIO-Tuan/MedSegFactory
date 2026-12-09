# Kế hoạch Next Phase — Khóa sổ bộ sinh (`RQ1`), xử lý sai số giải phẫu và cổng sang `Phase 3` (`RQ2`/`RQ3`)

> **Trạng thái:** Bản kế hoạch v3 (2026-11-30), đã tích hợp đầy đủ các góp ý kiểm định (Codex `N01–N13` và review vòng 2) vào nội dung chính, không để marker. Đã ghi nhận chốt của nhà nghiên cứu: **dùng `E4` để giám sát `rET` / `ID 3`** (chỉ chạy sau khi Phiên 0 đo lỗi baseline của `K1` trên thiết kế `R/N`). Chưa sửa code, chưa mở Phase 3, chưa đụng tập test RHUH hay 8 ca LUMIERE cùng tuần thuộc tập test thứ hai. Mọi ngưỡng số dưới đây là **đề xuất kỹ thuật**, cần chốt trước khi đóng băng trong Experiment Card tương ứng.
>
> **Cập nhật 2026-12-09:** phạm vi tạm thời là ảnh hậu phẫu trong 1 tuần sau mổ, LUMIERE cùng tuần là nguồn ảnh thêm, kiểm tra 0 chạy trước card bridge; một câu hỏi mở về 4 ca `rET` của đợt bác sĩ gán nhãn. Xem §5.

---

## 1. Bối cảnh và nguyên tắc triển khai

Từ chuỗi kết quả `EXP-2026-001` → `EXP-2026-010` (gồm cả `eval_K1_r1` vừa hoàn tất trong `notebooks/RHUH_GBM_Colab_k1_eval.ipynb`):

1. **Bảo toàn vùng ngoài `E` và giả thuyết về sàn sai số nền:**
   - `drift_ratio` (`1.013–1.058`) đo độ lệch cường độ thô ngoài vùng chỉnh sửa `E` so với lỗi vòng lặp VAE; còn bảo toàn chính xác từng voxel ngoài `E` sau ghép ảnh đến từ phép ghép (`compose_edit`). Kết luận về hình học cần kiểm tra thêm vùng chuyển tiếp và mốc giải phẫu.
   - Sàn sai số nền ở vùng não lành (`median 0.095` trong phân tích thăm dò 27 ca RHUH gồm 24 train + 3 val; `median 0.059` trên 7 ca phát triển ở E-eval) còn lẫn nhiều yếu tố: khác biệt giữa 2 phiên chụp, sai số đăng ký, chuẩn hóa cường độ, thay đổi thật ở xa vùng mổ và sàn nội suy (`~0.009`). Việc nguồn nào chiếm ưu thế là **giả thuyết mà Bước 1B sẽ kiểm chứng**.
2. **`K1` đạt `PROMOTE` cho cơ chế làm tối theo `ID 1`:**
   - Dưới chế độ `fixed-mask` trên 7 ca phát triển (`test_r1`), nhãn `ID 1` làm tối vùng nhân trên `7/7` ca (`pooled_delta = +0.1196`, 95% CI `[0.0885, 0.1455]`, cả trên 4 ca LUMIERE chưa thấy khi train).
   - Trên 3 ca RHUH val, phép đo mức tín hiệu `f` cho sai số trung bình `0.24` ở `K1`, `0.87` ở `E0`, và `0.16` ở tô tối đơn giản (`scaffold`).
3. **Chế độ vận hành `fixed-mask` và phân tầng thước đo `RQ1`:**
   - Dùng **nhất quán ảnh–nhãn theo kịch bản** làm tiêu chí chính cho phép thử cơ chế; **giữ `paired MAE` làm số đo phụ** có khai báo rõ kịch bản và đối chiếu `scaffold` để định lượng giá trị tăng thêm.
   - Với `fixed-mask`, bộ sinh nhận hình học 3D do kịch bản cung cấp, dựng **chỉ từ dữ liệu tiền phẫu và kịch bản** (chốt rõ vị trí, thể tích, provenance và quy tắc khi hình học không khả thi). Mask hậu phẫu thật chỉ dùng làm tham chiếu đánh giá; bất kỳ nhánh nào được cấp mask hậu phẫu thật lúc suy luận phải gắn nhãn riêng là **`oracle`**.
   - Vì pipeline trả lại đúng mask đầu vào ở chế độ `fixed-mask`, sự trùng khớp của mask đầu ra là hệ quả của thiết kế — bắt buộc chấm dấu hiệu **trên ảnh độc lập với overlay mask**.
4. **Giữ nguyên tắc 1 thay đổi / 1 thí nghiệm và yêu cầu lỗi baseline đã đo:** `EXP-2026-011` (`K1 + E4`) giữ nguyên `export_v1` để so thẳng với `E0` và `K1`, và chỉ bắt đầu huấn luyện sau khi **Phiên 0** đo lỗi baseline của `K1` trên đúng thiết kế `R/N`.

**Cổng đủ điều kiện cho bộ sinh trước khi bước sang nhánh diffusion của `RQ3`:**
1. **Diện mạo khoang mổ (`ID 1`):** Ở chế độ `fixed-mask`, hình học do kịch bản quyết định nên cổng của bộ sinh chỉ chấm **diện mạo** (phân bố `f` trong lõi, độ dị biệt trong lõi, độ dốc cường độ qua biên so với lõi `K` trên ảnh hậu phẫu thật và `scaffold`), được đo trực tiếp từ ảnh `Arm A` đã lưu ở Phiên 0. Khi có nhãn bác sĩ trên đúng phân vai (chỉ `6` ca dev của `r2`; **niêm phong `8` ca cùng tuần không có mask tiền phẫu** cho bước test khóa), đối chiếu riêng cả nhãn mềm hiện tại và hình học suy ra từ tiền phẫu với hốc thật.
2. **Nhất quán u tồn dư (`ID 3`) & không ổ sáng giả:** Ảnh sáng/ngấm thuốc đúng vị trí khi mask ghi `ID 3` (độc lập với tắt/bật `ID 1`), và trên kịch bản không tồn dư (`Arm A`), độ sáng `T1ce` ở vùng thành/lõi không vượt phân bố của ảnh hậu phẫu thật không tồn dư (lưu ý: ngấm thuốc viền mỏng lành tính gặp ở `50.8%` ca chụp trong 48 giờ đầu theo Rykkje et al. 2023).
3. **Tính lặp lại của huấn luyện:** Mỗi cấu hình hiện chỉ có 1 lần train; một quyết định `PROMOTE` ban đầu chỉ là **tạm**, cần **seed train thứ hai** trước khi chốt dùng cho `RQ3`.

---

## 2. Lộ trình thực hiện

```mermaid
flowchart TD
    S0["Bước 0: Chốt sổ K1\n(0 GPU, Docs)"] --> P0["Phiên 0 (~1h G4):\nĐo K1 trên R/N + lưu ảnh A/B (ID1=0.8, f=0.5)"]
    S0 --> S1B["Bước 1B (CPU, 0 GPU):\nThiết kế 2x2 trên 24+4 ca train RHUH\n(Rigid/Affine x p1-p99/split-half S_p)"]
    P0 --> S1A["Bước 1A (Colab CPU, tùy chọn):\nĐo độ mượt trục z trên ảnh fixed-mask Phiên 0"]
    P0 --> G0{"K1 đã đạt ngưỡng\nR/N & Cổng 1?"}
    G0 -- "CHƯA ĐẠT (có lỗi baseline)" --> S2["Bước 2: EXP-2026-011 (K1 + E4)\nKiểm VAE -> Phiên 1 train (~70-80p + cache)\n-> Phiên 2 R/N -> Phiên 3 guardrails"]
    G0 -- "ĐẠT" --> Seed2["Kiểm seed train thứ 2"]
    S1B --> P2{"Cứu được ca / giảm mạnh\nsàn nền trên train?"}
    P2 -- "CÓ" --> V2["Tùy chọn: Đóng băng Policy v2\n(nhớ hệ quả: val/test đổi & train lại baseline)"]
    P2 -- "KHÔNG ĐÁNG KỂ" --> KeepV1["Giữ nguyên export_v1"]
    S2 --> G{"Qua cổng ID 1 + ID 3\n+ ảnh sạch?"}
    G -- "ĐẠT" --> Seed2
    Seed2 --> S3["Bước 3 (Chờ duyệt): Phase 3\nRQ2 (đăng ký inference-safe) + RQ3"]
    G -- "YẾU TÍN HIỆU" --> E1["Tùy chọn: E1\n(Tách/ghi rõ 2 thành phần: t<=501 + ROI loss)"]
    E1 --> G
```

---

### Bước 0 — Chốt sổ hồ sơ `EXP-2026-010` (0 giờ GPU)

Ghi nhận chính thức kết quả `eval_K1_r1` vào `experiments/registry/EXP-2026-010.md`, `Event.md`, và `Progress.md`:
- Quyết định cuối: `PROMOTE` cho cơ chế, `PASS` cho guardrails, `INCONCLUSIVE` cho `MAE` so với `E0`; `drift_ratio = 1.013–1.058`.
- **So với `scaffold`:** `value_over_scaffold = -0.0019` (`95% CI [-0.0062, +0.0031]`), `K1` thua `scaffold` trên `6/7` ca, `adds_value = false`.
- **W4 free-mask & diễn giải:** Tỷ lệ lõi giải mã thành cavity (`core_share_decoded`) bằng `0` ở **`20/21` lượt** ở độ chính xác báo cáo và **`0.0001` (`0.01%`) ở `1/21` lượt** (`V6 seed 11`). Lưu ý `W4` không bao giờ gọi đến lớp khoang (`start_empty`), nên E-eval không kiểm được năng lực mới của `K1`.
- **W7:** `run_mean = 0.155` so với `E0 = 0.114` (`comparator = 0.112`), nhưng cần ghi rõ `W7` rất nhiễu (chênh lệch giữa 2 seed `E0s` và `E0` có ca tới `~0.14`).
- **Cảnh báo học thuộc (`common_rhuh`):** `K1` có `6/906` lượt, so với `E0` (`2`), `E0s` (`4`), `E3m` (`4`), `copy` (`4/302`), `scaffold` (`0/302`); vị trí các cảnh báo mới chưa được kiểm tra chi tiết.
- **Quan sát `V2/V3/V7`:** Ghi nhận chênh lệch `MAE` của `V2/V3/V7` dưới dạng **quan sát**; nêu rõ giả thuyết về tác động của `start_empty` là **chưa kiểm chứng** (vì `W4` dùng cùng cấu hình giữa các ca, còn phép `A/B` đồng thời thay đổi ảnh khởi tạo, prompt và chế độ mask so với `W4`).
- Không sửa các file config/record đã đóng băng.

---

### Bước 1 — Hai chẩn đoán CPU không tốn GPU (0 giờ GPU)

#### 1A. Đo độ liên tục liên lát theo trục `z` (Tùy chọn, Colab CPU — không chặn `EXP-2026-011`)
- **Lưu ý dữ liệu:** Máy local không có stack `W4` nào (kể cả `E0`, `E0s`, `E3m`) và export của 4 ca LUMIERE dev cũng chỉ nằm trên Drive, nên bước này cần một notebook **Colab CPU** có kiểm kê stack và metadata trên Drive trước khi chạy.
- **Thời điểm & đối tượng đo:** Vì chỉ số lát kề đã từng được hoãn ngày 25/11 và `W4` chỉ đại diện cho công thức mask rỗng, nếu mở lại bước này thì ưu tiên đo trên **các stack `fixed-mask` đã lưu từ Phiên 0 (`A/B`, `R/N`)** thay vì chỉ đo `W4`.
- **Thiết kế đo:** Dùng các cặp lát kề nhau cùng có vùng phủ hợp lệ trong hệ tọa độ đã căn chỉnh; báo cáo **theo từng bệnh nhân**, khoảng cách lát theo `mm`, phần đuôi phân bố sai phân (p90/p95/max), và ảnh mặt cắt **coronal/sagittal tại biên `E`** (lưu ý `scaffold` tô đều nên sai phân thấp có thể là quá trơn).

#### 1B. Chẩn đoán & hướng giải quyết sai số giải phẫu / sàn nền (CPU, chỉ trên tập train RHUH)
- **Phân định mẫu:** Lấy lại baseline trên đúng **`24` ca RHUH train được chấp nhận**, và báo cáo riêng **`4` ca train bị loại theo Policy v1** (`2 quarantine`, `2 affine_pending`; con số `5/28` trước đó là số ca từng bị gắn cờ trước khi chấp nhận lại 1 ca). Chỉ đưa **số tổng hợp** lên fork, không đưa số theo từng bệnh nhân.
- **Sửa lỗi vòng tròn khi chuẩn hóa theo `S_p`:** Vì `S_p` chính là vùng đo sàn `stable_mae` (`rhuh_synthesis/evaluation.py:331`), không được fit chuẩn hóa trên `S_p` rồi đo lại trên chính `S_p`. Thay vào đó: **fit trên một nửa `S_p` và đo trên nửa còn lại** (split-half `S_p`), hoặc so trung vị cường độ theo từng lớp mô.
- **Thiết kế giai thừa `2 x 2`: `(Rigid / Affine)` x `(p1–p99 / split-half S_p)`** trên các ca đo được:
  - Dùng cùng vùng phủ chung, báo cáo tỷ lệ mất vùng phủ, cùng phép nội suy, và đối chiếu **QC landmark độc lập** với metric tối ưu đăng ký.
  - Báo cáo hiệu ứng chính có điều kiện và tương tác giữa 2 yếu tố; diễn giải đúng rằng mức giảm `MAE` sau đổi thang chỉ định lượng tác động của phép chuẩn hóa thử nghiệm chứ chưa tự chứng minh nguyên nhân là mất phần u sáng làm dịch `p99`.
- **3 ràng buộc ghi rõ trước khi chạy:**
  1. Chốt trước liệu `Policy v2` có áp cho val/test hay không (nếu áp, 3 ca dev RHUH hiện tại có thể thay đổi).
  2. Nếu chuyển sang `export_v2`, phải **train lại toàn bộ baseline** để so sánh công bằng.
  3. `Policy v1` không ghi lý do `quarantine`, nên `Affine` chưa chắc cứu được 2 ca đó; chốt trước tiêu chí cứu ca và giới hạn `scale/shear` (1 luồng ITK cố định).
- **Điều kiện mở Masked Deformable:** Chỉ xét sau kết quả `Affine`; bắt buộc khóa `Jacobian > 0`, giới hạn mức biến dạng và QC giải phẫu độc lập.

---

### Bước 2 — Phiên 0 (Đo baseline `K1`) & `EXP-2026-011` (`K1 + E4` giám sát `rET`)

#### 2.1 Phiên 0 — Đo lỗi baseline `K1` & Cổng diện mạo `ID 1` trước khi train `E4` (~1 giờ G4)
- **Lý do (`AGENTS.md` §9):** Lỗi `ID 3` trước đây mới đo trên `r2` ở `D2`, chưa từng đo trên `K1` với thiết kế `R/N`.
- **Nội dung Phiên 0 trên `K1` (7 ca phát triển, `f = 0.5`, `ID 1 = 0.8` nằm trong miền train `p <= 0.8`):**
  1. Chạy thiết kế **`Arm R / Arm N`** trên `K1` và lưu ảnh: nếu `K1` đã đạt ngưỡng `R/N` thì không cần train `E4`; nếu không đạt, ta có lỗi baseline đúng thiết kế (và Phiên 2 **không cần chạy lại `R/N` cho `K1`**, nên tổng GPU ròng chỉ tăng ~30 phút). Đồng thời kiểm tra xem `K1` có làm tối cả mảnh `ID 3` hay không (nếu `R - N` của `K1` âm thì DiD sẽ bị phóng đại -> bắt buộc đọc cả tương phản tuyệt đối).
  2. Chạy lại **`Arm A / Arm B`** tại `ID 1 = 0.8`, `f = 0.5` và **lưu toàn bộ ảnh (`K11`)**:
     - Thiết lập mốc `cavity retention` khớp giá trị `0.8` cho `EXP-2026-011`.
     - Dùng ảnh `Arm A` (lõi = khoang, không có `ID 3`) để chấm **Cổng 1 (`ID 1`)**: phân bố `f` trong lõi, độ dị biệt trong lõi, độ dốc biên so với lõi `K` hậu phẫu thật và `scaffold`; và chấm **ổ sáng giả trên ảnh `T1ce`** (xem mục 2.3).

#### 2.2 Kiểm VAE trước khi train & thiết kế huấn luyện `EXP-2026-011` (`K1 + E4`)
- **Kiểm VAE trước (0 GPU / vài phút GPU, khắc phục `K08`):** Kiểm tra round-trip VAE xem mảnh `ID 3` nhỏ nằm sát kênh `ID 1` mềm (`0.8`) có còn giữ nguyên được hình dạng và ngưỡng decode không trước khi đốt giờ train.
- **Khởi tạo công bằng:** Dùng **cùng checkpoint bước 0**, optimizer mới, seed `2026`, `1,000` bước và effective batch như `K1` (nếu resume từ `K1` phải có nhánh `K1` train tiếp cùng ngân sách).
- **Một thay đổi (`E4` — công thức trộn trên `24` ca RHUH train):**
  - Xây cache `E4` chỉ từ `24` ca RHUH train (`1,086` lát `pre-op` có `ID 3`); lưu manifest số lượt theo ca, config/hash mapping và danh sách tensor đã dùng.
  - Chốt trước cách lấy mẫu giữa bệnh nhân, tỷ lệ trộn (`20–25%`), trọng số loss theo dòng, và ghi nhận số lượt thực tế của mỗi nhóm/lớp (ghi rõ tác động giảm lượt hậu phẫu dưới ngân sách cố định).
- **Xử lý trùng nghĩa `ID 1` trên dòng `pre-op` (`E4`):**
  - Chốt xóa `pre-op ID 1` (hoại tử) về nền `0` trước khi encode (đồng thời chốt quy tắc cho `ID 2` và prompt `"preoperative"` với `z_pre / m_pre = 0`).
  - **Ghi rõ tác dụng phụ cần theo dõi:** Vì hoại tử tiền phẫu vốn tối trên `T1ce`, xóa `pre-op ID 1 -> 0` có thể dạy mô hình *"lõi tối = nền `0`"*, làm `Arm B` tối đi và giảm phản hồi `B - A`. Guardrail `cavity retention` sẽ phát hiện trực tiếp lỗi này; nếu vượt biên cho phép, phương án dự phòng là không tính loss trên kênh `ID 1` ở các dòng `pre-op`.

#### 2.3 Phép thử cơ chế `R/N`, định nghĩa thước đo ảnh & Guardrails
- **Tách sạch `ID 3` khỏi `ID 1` (trên 7 ca phát triển — bằng chứng pilot):**
  - Trên 12-slice slab có mảnh `ID 3` từ `scaffold.residual_pieces` (chốt trước seed, kích thước, số mảnh, độ phủ tối thiểu và quy tắc mảnh ngoài slab), dùng ảnh khởi tạo **`f = 0.5`** (đồng nhất với `A/B`, tránh bão hòa sàn tối `f = 0`) và giữ hình học `ID 1 = 0.8` **giống hệt nhau giữa `R` và `N`** bằng cách chừa sẵn vị trí mảnh ở cả hai arm:
    - Tại vị trí mảnh: `Arm R` mang **`ID 3`**, `Arm N` mang **nền (`0`)**.
    - Khóa **cùng prompt theo lát**, cùng CFG, cùng support, cùng ảnh khởi tạo, cùng timestep (`501`) và cùng noise giữa hai arm và các checkpoint.
  - Phép thay thế trực tiếp `ID 1` bằng `ID 3` giữ làm **kiểm tra kịch bản phụ**.
- **Định nghĩa thước đo & luật quyết định (chốt ngưỡng cụ thể trong `EXP-2026-011.md`):**
  - **Ngưỡng `R/N`:** Biểu diễn theo đơn vị chuẩn hóa riêng từng bệnh nhân (`f`), hiệu chuẩn ngưỡng thực tiễn bằng độ tương phản `rET` thật trên `7` ca RHUH train có `rET`. Đọc đồng thời hiệu ghép cặp `R - N` (stratified patient bootstrap, `n = 7`), **tương phản tuyệt đối của `R` so với mô lân cận**, và **vùng đối chứng ngoài mảnh** (tránh trường hợp kéo sáng đều cả khoang).
  - **Luật quyết định (`K07`):** Khoảng tin cậy 95% chứa ngưỡng thực tiễn -> kết luận **`INCONCLUSIVE`** (không ép `REJECT` trên điểm trung bình). Khóa rõ cách gộp seed theo bệnh nhân và xử lý NA/ca lỗi.
  - **Kiểm tra ổ sáng giả trên ảnh `Arm A` (no-residual safety):** Vì ảnh sinh chỉ có **`T1ce`** (không có `T1` hậu phẫu nên không chạy trực tiếp hiệu `z(T1ce) - z(T1)` của `core_signal.wall_*`), chấm độ vượt cường độ đơn chuỗi **`z(T1ce)`** so với mô lành xa khối u và đối chiếu với **phân bố `z(T1ce)` trên 17 ca RHUH train không tồn dư** (tiêu chí là *không vượt phân bố ảnh thật không tồn dư*, không đòi *không sáng chút nào* vì viền sáng lành tính phổ biến trong 48h đầu).
  - **Cavity retention:** Chạy lại `A/B` tại `ID 1 = 0.8`, `f = 0.5` và so với bản ghi Phiên 0 của `K1` trong biên cho phép.
  - **Đọc ảnh ẩn mask trước (`K11`) & Memorization mở rộng:** Lưu toàn bộ ảnh `Arm R / Arm N / Arm A / Arm B`; xem ảnh ẩn mask trước khi phủ biên; giữ bank RHUH hậu phẫu chung và thêm bank kiểm tra trên chính tập lát tiền phẫu `E4`.

#### 2.4 Ngân sách GPU thực tế & nhánh dự phòng `E1`
- **Phiên 0 (~1 giờ G4):** Chạy `R/N` + `A/B` (tại `ID 1 = 0.8`, `f = 0.5`) cho `K1` và lưu ảnh.
- **Phiên 1 (~70–80 phút G4 + thời gian dựng cache `E4`):** Kiểm VAE + smoke test + train `K1+E4` (ước lượng thực tế từ mốc `3,994 s` ~67 phút của `K1` trên A100).
- **Phiên 2 (Cổng dừng sớm, ~30–40 phút G4):** Chạy `R/N` cho `K1+E4` (tái dùng `R/N` của `K1` từ Phiên 0). **Dừng trước Phiên 3 nếu không qua tiêu chí.**
- **Phiên 3 (~90–120 phút G4, chỉ chạy khi Phiên 2 đạt):** Chạy `A/B` (`cavity retention`) + `W4`/guardrails + memorization; chỉ tái dùng đối chứng cũ khi khớp chính xác recipe.
- **Nhánh dự phòng `E1` (nếu `K1+E4` đúng hướng nhưng tương phản yếu):** Ghi rõ `E1` gồm **2 thành phần** (giới hạn timestep `t <= 501` và trọng số loss không gian `<= 10 mm`); nên tách riêng hoặc khai báo rõ thử nghiệm gộp, và lưu ý gradient vẫn đi qua tầng dùng chung và attention hai luồng.

---

### Bước 3 — Cổng sang `Phase 3` (`RQ2` & `RQ3` — Tạm chờ bạn kích hoạt)

1. **`RQ2` (`H5`, độc lập với `E4`):**
   - **Chặn rò rỉ đăng ký:** `rhuh_synthesis/registration.py:57–61` dùng `post["labels"]` để tạo `moving_mask`. **Cấm tái dùng transform v1 cho `RQ2`!** Phải khóa đường đăng ký chỉ dùng dữ liệu có sẵn lúc suy luận (ảnh hậu phẫu quan sát được + ảnh/nhãn tiền phẫu), áp thống nhất cho cả `pre-op prior` thật và đối chứng `wrong-patient`, và khóa hệ tọa độ đánh giá.
2. **`RQ3` (`H4`, mở từng phần không cần chờ trọn bộ sinh):**
   - Các nhánh **`Real-only`**, **`Real + conventional augmentation`** và **`Real + W1r`** không phụ thuộc `E4` — khi mở Phase 3 có thể dựng `Real-only` song song với `EXP-2026-011`; chỉ nhánh **diffusion (`Real + K1+E4`)** chờ bộ sinh qua cổng `ID 1 + ID 3` + seed train thứ 2.
   - **Mở rộng quy tắc chống rò rỉ (`N12`) sang `RQ3`:** Mọi ảnh hậu phẫu thật đưa vào segmenter phải qua tiền xử lý không đọc nhãn. Nên **chấm điểm trên hệ tọa độ hậu phẫu gốc** vì các ổ `rET` rất nhỏ (thành phần 2D trung vị `34 mm²`) dễ sai lệch khi nội suy nhãn.
   - **So sánh ngang hàng:** `W1r` và diffusion dùng cùng bệnh nhân tiền phẫu, hình học, kịch bản và nhãn tổng hợp; khóa số ca thật, số mẫu bổ sung, số lần gặp ca thật và ngân sách huấn luyện. Chốt patient-level Dice, lesion-wise recall và FP/ca (báo cáo riêng ca `rET` nhỏ và rỗng).
   - **Cỡ mẫu & độ chính xác:** Tập test RHUH bị niêm phong chỉ có **`6` ca (`2` ca có `rET`)** (`PHASE2_PLAN.md:74`). Thẻ Phase 3 phải ước lượng trước độ rộng khoảng tin cậy và ghi rõ không thấy khác biệt là **`INCONCLUSIVE`**, không phải bằng chứng tương đương.
3. **Đánh giá ngoại vi trên LUMIERE (tách rõ 2 tầng & niêm phong):**
   - Nhóm `~55` ca LUMIERE gồm **`47` ca tầng tuần sau hoặc muộn hơn (`>= 7 ngày` sau pre-op)** và **`8` ca cùng tuần không có mask tiền phẫu** — phần lớn không phải hậu phẫu sớm, nên bắt buộc **báo cáo tách 2 tầng riêng** dưới endpoint `CRET/PRET` mức bệnh nhân (không tuyên bố Dice ngoại vi hay kiểm chứng `<=72 h` nếu không có nhãn voxel/bằng chứng thời điểm tương ứng).
   - Đợt `14` ca bác sĩ gán nhãn gồm `6` ca dev của `r2` (`V4–V7` nằm trong số này, đã dùng cho các quyết định E/K1) và `8` ca cùng tuần thuộc tập test thứ hai -> **niêm phong tuyệt đối nhãn của `8` ca này đến bước test khóa**, chỉ dùng tối đa `6` ca dev cho kiểm tra kiểu `N03`.

---

## 3. Các hạng mục tạm hoãn (Backlog)

| Hạng mục | Lý do tạm hoãn | Điều kiện mở lại |
|---|---|---|
| **2.5D / Local 3D patch** | Chưa có số liệu giật lát trục `z` trên ảnh `fixed-mask` | Bước 1A (trên stack Phiên 0) thấy lệch lát trục `z` lớn, hoặc `RQ3` bị ảnh hưởng bởi sọc trục `z` |
| **Masked Deformable / Brain-shift** | Cần kết quả thiết kế `2x2` ở Bước 1B trước | Bước 1B cho thấy lệch hình học lớn sau Affine; kèm giới hạn biến dạng + `Jacobian > 0` + QC giải phẫu |
| **Nhãn mềm phù (`T2/FLAIR`)** | RHUH đã có nhãn phù chuyên gia; ước lượng mô tả post hoc trên `T1ce` là `<= 0.005` (`Event.md`) | Khi mở rộng sang sinh `FLAIR/T2` hoặc cần nhãn phù trên LUMIERE |
| **Sinh kèm `T1` (`EXP-2026-009` B/C)** | Packing VAE FAIL (`1.80x`); `T1` gốc dày `5 mm`; lớp máu bị `STOP` | Nếu `RQ3` chỉ ra lỗi false positive chính đến từ khoang sáng `T1` (máu tụ) |

---

## 4. Trạng thái chốt quyết định (`D1–D5`)

| # | Quyết định | Trạng thái / Ghi chú |
|---|---|---|
| **D1** | Ghi nhận `eval_K1_r1` (`PROMOTE`, kèm đủ `value_over_scaffold`, `W7`, memorization, `W4` 20/21 bằng 0) vào `EXP-2026-010.md`, `Event.md`, `Progress.md` | **Đã chốt: Có** |
| **D2** | Chạy `Bước 1B` (CPU, thiết kế `2x2` sửa lỗi vòng tròn bằng split-half `S_p` trên `24+4` ca train RHUH); `Bước 1A` nếu mở lại sẽ đo trên stack `fixed-mask` của Phiên 0 (Colab CPU) | **Đã chốt: Có (làm 1B; 1A đo trên Phiên 0)** |
| **D3** | Dùng `E4` trên `24` ca RHUH train; xóa `pre-op ID 1` về `0` (ghi rõ tác dụng phụ có thể làm tối `Arm B`, kiểm bằng `cavity retention`, có dự phòng mask loss kênh `ID 1`) | **Đã chốt: Có (chạy sau Phiên 0)** |
| **D4** | Soạn bản thảo Experiment Card `EXP-2026-011.md` song song với Bước 0 (mục lỗi baseline lấy từ kết quả Phiên 0) | **Đã chốt: Có** |
| **D5** | Mở nhánh `Real-only` của `RQ3` song song với `EXP-2026-011` hay tạm chờ sau Phiên 0? | **Chờ nhà nghiên cứu chốt** |

---

## 5. Cập nhật 2026-12-09 — phạm vi bộ sinh, dữ liệu LUMIERE và kiểm tra 0

Ghi theo quyết định của nhà nghiên cứu ngày 2026-12-09. Mục 1–4 ở trên giữ nguyên; mục này nói chỗ nào đã đổi.

- **Phạm vi tạm thời:** sinh ảnh hậu phẫu trong 1 tuần (≤ 7 ngày) sau mổ. Thời điểm không phải đầu vào của model. AGENTS.md §1 và §3 đã sửa theo. Manifest vẫn ghi tầng thời điểm của từng ảnh (`<=48 h`, `>48–72 h`, `>72 h–7 d`, `same-week, day unknown`), và kết quả được báo cáo tách theo tầng.
- **Nguồn ảnh huấn luyện:** RHUH-GBM (ngày 0–3 sau mổ) và cặp LUMIERE cùng tuần (0–6 ngày sau ảnh tiền phẫu; < 72 h theo protocol của trung tâm; ngày cụ thể không công bố). Export `r2` có 25 cặp LUMIERE vai train đã qua kiểm (19 CRET, 6 PRET) và 4 cặp dev. Tầng tuần sau vẫn ngoài phạm vi.
- **Nhãn tiền phẫu LUMIERE** (DeepBraTumIA, đã đổi mã sang RHUH) dùng được làm đầu vào tiền phẫu, provenance `public automated`. Nhãn voxel hậu phẫu của LUMIERE vẫn chưa được chứng minh.
- **6 ca PRET vai train:** việc gán nhãn để sang giai đoạn sau.
- **Dự định của nhà nghiên cứu, chưa áp dụng:** khi bác sĩ gán xong đợt 14 ca, dùng ngay 4 ca có `rET` (PRET) trong đợt này, rồi gán thêm ca mới để bù tập đánh giá. Dự định này đụng mục 3 của Bước 3 ở trên, nên cần chốt trước khi làm:
  - 2 ca thuộc 6 ca dev của `r2` và có ảnh tiền phẫu. Dùng để train thì 2 ca này rời tập dev cho tới khi được bù.
  - 2 ca thuộc 8 ca cùng tuần đang niêm phong. Các ca này thiếu một chuỗi ảnh tiền phẫu nên không có mask tiền phẫu. Hai ca này không làm cặp cho bộ sinh hiện tại được, và mở nhãn của chúng là phá niêm phong của bước test khóa.
- **Kiểm tra 0** (`EXP-2026-015-INFERENCE-CHECK`, chỉ suy luận, không train): đã duyệt và hiện thực (mã `77266e3`, notebook `ed86d72`), chưa chạy GPU. Nhãn nháp của nó quyết định card `EXP-2026-016` (bridge hoặc bộ lấy mẫu nhiều bước) sẽ thử gì.
- **D5** vẫn chờ nhà nghiên cứu chốt.
