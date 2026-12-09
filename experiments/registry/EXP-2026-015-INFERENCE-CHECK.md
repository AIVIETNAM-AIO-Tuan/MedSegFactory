# EXP-2026-015-INFERENCE-CHECK — Phép kiểm 0: ảnh RAW của EXP-015 r1 mờ do cách đọc một bước, do backbone I12 hay do điểm xuất phát PRE-fill?

## Identifiers

- ID / ngày / owner / người soạn / trạng thái: EXP-2026-015-INFERENCE-CHECK / 2026-12-09 (Asia/Saigon) / researcher / Claude soạn và triển khai; chưa có reviewer độc lập / **APPROVED**. Researcher duyệt "Kiểm 0 trước đi" ngày 2026-12-09. Đã triển khai, chưa chạy.
- Phạm vi: RQ1 (sinh ảnh), phép chẩn đoán cơ chế trên ca TRAIN. Không thêm giả thuyết H mới, không phải validation, không chọn checkpoint, không train.
- Parent:
  - EXP-2026-015, run `EXP-2026-015_prefill_translation_r1`, backend `82110d05472f609aa53aea6e0fe17161cbc9f8fa`. Notebook đã chạy có SHA256 `0fc54b4e430ceb75a7153befe92277db6b89f9879587cf8c066cf552279ce3b5`.
  - Trọng số: I12 bước 500 (`image_only_r2`). Init chung của r1 là I12 với cột kênh 11 của conv_in đặt về 0. Hash init chung được đọc từ `p0/models.json` của r1.
- Bằng chứng nền: EXP-2026-014-A1-GENERATOR-DIAGNOSTICS r1 (D2, D3), `data/RHUH-GBM/qc/generator_diagnostics_r1_review_20261207_r1/REVIEW.md`.
- Mã, cấu hình và notebook: branch `exp-2026-015-inference-check`; commit ghi ở §Run evidence. Cấu hình: `configs/experiments/EXP-2026-015-INFERENCE-CHECK.json`.

## Scientific claim and critical review

### 1. Lỗi đã đo dẫn tới phép kiểm này

Run r1 đã chạy đủ: 4 nhánh × 500 update và 100/100 đơn vị. Cả bốn cổng tiện ích đều FAIL. Ảnh RAW bị mờ trên toàn crop, cả trong lẫn ngoài vùng sửa F.

Tôi đo nhanh trên PNG gallery (chỉ hàng RAW; đây là ước lượng trên ảnh hiển thị, không phải metric đã khóa):
- |Laplacian| của RAW khoảng 0,01, của PRE-fill 0,06–0,12, của V0 = decode(Y) 0,03–0,04.
- Tỉ số gradient z / trong lát: RAW khoảng 2,0–2,5, PRE-fill khoảng 1,1.

Mỗi đơn vị r1 chỉ là **một** lần forward ở t = 501: x = a·S + b·ε, rồi Y_hat = (x − b·h)/a. Ước lượng x0 một bước ở mức nhiễu cao là trung bình có điều kiện của các POST có thể có, nên mờ là điều dự đoán được.

Bộ lấy mẫu I12 nhiều bước cũng từng làm mất chi tiết (EXP-014-A1 diagnostics r1, D3). Lượt đó chạy 26 bước DDIM, neo PRE ngoài vùng sửa ở mỗi bước, dùng nhiễu AR(1) theo z:
- Từ FILL: SSIM vùng lõi so với POST chỉ 0,13–0,18.
- Từ khởi tạo oracle (POST thêm nhiễu): 0,47–0,49, trong khi decode không qua diffusion (Q0) đạt 0,95–0,96.
- Montage có sọc và mất chi tiết.

Vì D3 còn lẫn neo và nhiễu AR(1), chưa tách được nguyên nhân. Phép kiểm này bỏ cả hai.

### 2. Giả thuyết và các giải thích thay thế

| Mã | Phát biểu | Dự đoán |
|---|---|---|
| H_READOUT | Mờ chủ yếu do đọc một bước | Cùng trọng số, đầu vào và nhiễu: DDIM 20 bước từ cùng x_501 cho chi tiết gần POST thật; một bước vẫn mờ |
| H_BACKBONE | Backbone I12 (500 update từ K1, 24 ca TRAIN) không tạo được chi tiết | DDIM mờ, kể cả khi xuất phát từ POST (oracle) |
| H_INIT | Backbone tạo được chi tiết từ điểm xuất phát giống POST, nhưng không từ PRE-fill S | DDIM từ S mờ, DDIM từ Y rõ |
| H_TRAIN | Train EXP-015 (loss chỉ trong O, đích lệch) làm mạng mờ thêm | Latent nhánh B của r1 mờ hơn hẳn một bước trên init chung |

Phép bác bỏ rẻ nhất là chính phép kiểm này: chỉ suy luận, không train.

### 3. Một thay đổi, phần giữ nguyên

- Chỉ đổi **cách đọc đầu ra** (bộ lấy mẫu).
- Giữ nguyên:
  - trọng số: init chung của r1;
  - đầu vào: latent P, S, phân số nhãn PRE, kênh mặt nạ sửa đọc từ cache P1 của r1, kiểm bằng hash;
  - điều kiện ảnh: P (điều kiện gốc của I12);
  - prompt rỗng;
  - nhiễu ε của từng (ca, seed), giống r1;
  - VAE và quy tắc decode không clamp.

### 4. Năm cách đọc

| Mã | Trọng số | Nguồn ở t0 | t0 | Số bước | Vai trò |
|---|---|---|---|---:|---|
| ONE_PASS_T501 | init chung | S | 501 | 1 | chính |
| DDIM20_T501 | init chung | S | 501 | 20 | chính |
| ORACLE_DDIM20_T501 | init chung | Y (POST thật) | 501 | 20 | đối chứng oracle, dùng trong luật quyết định |
| ONE_PASS_T201 | init chung | S | 201 | 1 | mô tả |
| B_R1 | nhánh B của r1 | S | 501 | 1 | mô tả: latent r1 đọc từ Drive, decode lại ở đây |

**DDIM:**
- Deterministic (η = 0), chỉ forward có điều kiện: không CFG, không neo ngoài vùng sửa, không clamp.
- Các bước t_i = t0 − ⌊i·t0/n⌋, i = 0…n−1. Với t0 = 501, n = 20: 501, 476, …, 26.
- Mỗi bước: x0 = (x − b_t·h)/a_t, rồi x ← a_{t'}·x0 + b_{t'}·h. Bước cuối trả về x0.
- Với n = 1, công thức trùng đúng với `translate` của EXP-015.

### 5. Đầu vào có sẵn lúc suy luận

- Bốn cách đọc không phải oracle chỉ dùng đầu vào từ PRE.
- ORACLE_DDIM20_T501 nhận Y = latent POST đã đăng ký. Đây là đối chứng chẩn đoán trên TRAIN, không triển khai được.

### 6. Rủi ro khi diễn giải

- **Đã thấy khi train.** Cả 8 ca là TRAIN mà K1/I12 đã học. Oracle có thể rõ nhờ nhớ ca: đó là cận trên.
- **Đích lệch.** POST đã đăng ký còn lệch khoảng 1 mm (trung vị ngoài vùng mổ, `brain_shift_cohort_20261204_r2`), và nội suy làm V0 mờ đi. Vì vậy mốc là tỉ số của chính V0, không phải 1.
- **Metric không phân biệt giải phẫu với nhiễu.** Chi tiết cao có thể là nhiễu: có cờ OVERSHARP_OR_NOISY, và vẫn cần xem ảnh.
- **GPU không tất định.** Hash và phép so `translate` ở §Cohort chặn sai lệch đầu vào; số GPU có thể khác r1 ở mức làm tròn.

## Cohort and controls

- **Dữ liệu:** RHUH-GBM TRAIN, giấy phép TCIA Restricted. POST ngày 0–3 sau mổ, nằm trong phạm vi tạm thời ≤ 1 tuần (quyết định 2026-12-09).
- **8 ca:** pilot T15, T16 (fit) và dev nội bộ T02, T06, T11, T12, T13, T21 (rET+ 3 / rET− 3). Giống r1.
- **Seed:** 11, 22, 33, luồng nhiễu `EXP-2026-015|generate|` của r1.
- **Đơn vị:** 5 cách đọc × 8 ca × 3 seed = 120 (96 sinh mới, 24 đọc từ r1).
- **Kiểm khớp với r1.** Sai một điều là BLOCKED, không đo:
  1. `config.json` của r1 bằng config EXP-015 tại commit này.
  2. Hash init chung dựng lại bằng `common_init_sha256` trong `p0/models.json` của r1.
  3. Tensor cache P1 có hash khớp `p1/lock.json` của r1.
  4. Hình học PRE-only dựng lại (family, mặt nạ sửa, E) khớp lock.
  5. SHA256 nhiễu của từng (ca, seed) bằng `noise_sha256` trong record đơn vị B của r1.
  6. File latent B: SHA256 file và SHA256 tensor bằng record r1.
  7. DDIM 1 bước bằng `translate` với sai lệch tối đa ≤ 1e-5 (kỳ vọng 0), trên đơn vị đầu tiên.
- **Run r1 trên Drive chỉ được đọc:** chỉ tải về bằng ID và kiểm MD5, không bao giờ upload vào thư mục r1.
- **Ngân sách:**
  - Không train.
  - GPU ước lượng 1–1,5 giờ trên A100; GPU khác chậm hơn. Đây là ước lượng, chưa đo.
  - Drive mới khoảng 0,5 GB latent (ước lượng) cùng record và PNG.

## Frozen evaluation before final test

**Không gian đo:**
- Crop decode được trả về frame 1 mm bằng box average (`to_frame`), chỉ trong slab.
- Voxel hợp lệ = vùng crop dự đoán ∩ POST hợp lệ (FOV, foreground, hữu hạn).

**Vùng đo:**
- TISSUE = G ∪ (ngoài F). Đây là nơi bộ khởi tạo giữ PRE thật, S = PRE.
- CORE = lõi PRE.
- G và ngoài F được báo riêng để mô tả.

**Thước đo chi tiết** (đã có và đã test trong `generator_diagnostics_regions.Comparison`, công thức EXP-012/013):
- detail_yx = trung vị |f − (f_trước + f_sau)/2| theo hai trục trong lát.
- roughness_z = cùng công thức theo z.
- Chỉ tính trên voxel có đủ 6 láng giềng hợp lệ.
- Tỉ số bị NA khi mốc dưới 0,001.

**Đại lượng:**

| Ký hiệu | Định nghĩa |
|---|---|
| r_X(c) | trung bình qua seed của tỉ số detail_yx(cách đọc X) / detail_yx(FV0) trong TISSUE, với FV0 = decode(S) |
| r_post(c) | detail_yx(V0) / detail_yx(FV0) trong TISSUE, với V0 = decode(Y) |
| R_X, R_POST | trung vị qua 8 ca |
| z_X(c), Z_X | cùng cách tính với roughness_z |

Mô tả thêm (không có ngưỡng): MAE so FV0 trong TISSUE, MAE/SSIM so V0 trong CORE, tỉ số chi tiết so V0 trong CORE.

**Luật quyết định** (ngưỡng kỹ thuật, khóa trước khi chạy; không phải ngưỡng lâm sàng):

| Nhãn | Điều kiện |
|---|---|
| ONE_STEP_READOUT | R_DDIM ≥ 0,7·R_POST, R_DDIM ≥ 2·R_ONE, ít nhất 6/8 ca có r_DDIM(c) ≥ 2·r_ONE(c), và R_DDIM ≤ 1,5·max(1, R_POST) |
| BACKBONE_BLUR | R_DDIM < 0,5·R_POST và R_ORACLE < 0,5·R_POST |
| INIT_GAP | R_DDIM < 0,5·R_POST, R_ORACLE ≥ 0,7·R_POST và R_ORACLE ≤ 1,5·max(1, R_POST) |
| MIXED | mọi trường hợp còn lại |
| BLOCKED | một kiểm khớp sai, hoặc chưa đủ 8 ca có đủ đơn vị và số đo |

Ở đây R_ONE là R của ONE_PASS_T501, R_DDIM của DDIM20_T501, R_ORACLE của ORACLE_DDIM20_T501.

**Cờ (không đổi nhãn, trừ chỗ đã ghi trong bảng):**
- OVERSHARP_OR_NOISY: R_DDIM > 1,5·max(1, R_POST).
- Z_ROUGH: Z_DDIM > 1,5·max(1, Z_POST), tức sọc theo z.
- TRAINING_BLUR: R_B_R1 < 0,5·R_ONE.

**Hệ quả của từng nhãn** (đề xuất, researcher quyết):
- ONE_STEP_READOUT: card bridge hoặc bộ lấy mẫu nhiều bước (EXP-2026-016) khởi tạo từ I12.
- INIT_GAP: bridge học vận chuyển S → Y vẫn hợp lý; phép kiểm này là baseline của nó.
- BACKBONE_BLUR: sửa backbone trước, không đặt bridge lên I12 hiện tại.
- MIXED: researcher xem số và ảnh rồi chọn.

**Ảnh:**
- Mỗi ca một PNG chỉ có ảnh sinh ở seed 11: 5 cách đọc × 6 cột, giống cột gallery r1. Ba cột đầu là axial, coronal, sagittal qua tâm lõi PRE; ba cột sau là lát axial ở phân vị z 0,25 / 0,5 / 0,75 của lõi PRE.
- Ảnh mốc (PRE thật, FV0, V0, POST thật) để ở PNG riêng. Notebook chỉ hiện ảnh sinh và biểu đồ; ảnh mốc chỉ được liệt kê đường dẫn trên Drive.

**Thống kê:** n = 8 ca TRAIN, không có khoảng tin cậy. Đây là phép chẩn đoán có ngưỡng khóa trước, không phải phép thử hiệu quả.

## Run evidence and decision (complete after experiments)

- Files changed, configs, run IDs, Git SHAs, environment: mã, cấu hình và card ở commit `77266e3`. Notebook `notebooks/RHUH_GBM_Colab_prefill_inference_check.ipynb` ở commit `ed86d72`, ghim vào `77266e3011d06b2cffe6c1752042dd4590b4888e`, RUN_TAG `EXP-2026-015_inference_check_r1`. Branch `exp-2026-015-inference-check` trên fork. Chưa chạy GPU, chưa có run ID.
- Tests actually run with results; any tests NOT run: xem Progress.md ngày 2026-12-09.
- Cohort denominators, attempted / valid / accepted generations: chưa chạy.
- Patient-level baseline-vs-new effect and 95% CI: không áp dụng (n = 8, chẩn đoán).
- Worst cases, false positives, anatomy/label artifacts, ablations: chưa chạy.
- Reviewer/verifier criticism and response: chưa có reviewer độc lập.
- Final decision, limitations, next smallest discriminating experiment: chưa chạy.
