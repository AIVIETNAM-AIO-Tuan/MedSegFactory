# Prompt cho Claude Code · EXP021 r2 và phần tiền kiểm độc lập

Hãy hiện thực EXP021 r2 trong repo MedSegFactory. Ưu tiên bàn giao một đường chạy Colab có thể kiểm tra, khôi phục và chấm lại. Làm song song các kiểm tra độc lập của 022 và 023 khi không ảnh hưởng tới r2. Phạm vi lần này là code, test CPU, chuẩn bị notebook và báo cáo. Không tự chạy training thật, mở DEV/TEST, mount Drive, push, phát hành hay gửi dữ liệu ra ngoài.

## Đọc và xác định đúng cây mã

- Từ workspace gốc kiểm `git worktree list` và `git status --short` ở cả hai cây. Backend hiện có tại `data/_worktrees/generator-diagnostics/`, nhánh `exp-2026-017-skeleton-fixes`. Nếu đang đứng ở backend thì dùng ngay thư mục đó. Tìm theo `rhuh_synthesis/k1_021_run.py` nếu bố cục đã đổi. Giữ thay đổi sẵn có của người dùng. Đường dẫn dưới đây tính từ gốc cây tương ứng.
- Đọc `AGENTS.md`, cuối `Progress.md` và `Event.md`, [hợp đồng chung](K1_JOINT_HANDOFF.md) và [EXP021](../experiments/registry/EXP-2026-021.md), nhất là A4–A5. A4 là kết quả r1 đã chấm lại, A5 là đặc tả r2. Ghi chú cũ “chưa chạy GPU” có trước A4. Các đề xuất review chưa duyệt không thay đổi quy tắc. Không sửa lịch sử để hợp thức hóa kết quả.
- Trước khi sửa, nêu ngắn giả thuyết, null, đối chứng, thước đo, điều kiện dừng và các file cần đổi. Sau đó làm tới khi có code và test. Nếu thiếu dữ liệu riêng, ghi rõ phần bị chặn và tiếp tục các fixture độc lập.

## Ưu tiên 1 · EXP021 r2

1. Thực hiện đúng A5. Chỉ J3 chặn gradient trực tiếp qua trung bình vành rET trong loss tương phản. Giữ công thức xuôi J2, MSE, CE, kiến trúc, sampler, nguồn dữ liệu và A2. Không tạo nhãn rET đầu ra bằng quy tắc. Không chọn seed hay hạ ngưỡng. R1 viết hoa là biến thể đọc nhãn, r1 viết thường là revision.
2. Rà `rhuh_synthesis/k1_component_loss.py` từ `variant_spec` tới `contrast_loss` và `variant_loss`. Kiểm `k1_021_metrics.py` ở bảng arm, đối chứng, `variant_reading`, `j_step_effects`, `run_reading`. Rà `k1_021_run.py`, `scripts/run_k1_021.py` và config từ validator, kế hoạch, nhận dạng, huấn luyện, lưu, resume đến chấm lại, tạo bảng, hình và đồng bộ. Tìm cả nhãn “five variants”, số đếm cố định, đường dẫn config duy nhất và vòng lặp chỉ biết 5 arm. Dùng chung logic khi có thể, tránh sao chép runner. Ràng buộc cấu hình theo revision, mặc định cũ vẫn đọc r1. Không cho sửa tùy ý đường dẫn config hoặc khớp tag chỉ bằng tiền tố.
3. Viết test trước cho các ca A5.4. Tận dụng `tests/test_k1_021.py`, kiểm cả đường huấn luyện và báo cáo cuối. Dùng pytest trên fixture CPU, kiểm các bộ liên quan của 020, 021, Drive nếu chạm tới, ruff nếu có. Chạy CLI `--check` và `--preflight` cho từng revision. Lưu kết quả thật, bao gồm lỗi và lệnh tái hiện. Kiểm hash harness riêng vì `tests/` có thể bị Git bỏ qua.
4. Tạo launcher r2 mới theo A5.2. Notebook chỉ điều phối qua module Python. Tách thư mục, tag, snapshot, khóa và hành vi resume. Hiển thị bảng quyết định gồm L, κ, khoảng cách tới ngưỡng và lý do trượt từng ảnh ngay trong notebook. Kiểm đường ghi → đọc → hiển thị → resume → rescore bằng dữ liệu giả, bao gồm gián đoạn sau ghi NPZ. Hình xám, overlay và dữ liệu thật chỉ ở vùng được phép.
5. Đối chiếu SHA backend thực sự chứa r2. Nếu chưa có commit r2 khả dụng cho Colab, báo rõ bước pin còn thiếu và chặn chạy nhầm r1. Không bịa SHA. Không ghi đè notebook r1 đã chạy ở workspace chính. Chỉ đồng bộ launcher r2 sạch về workspace chính khi có đủ điều kiện. Báo rõ trạng thái chạy được trên local và Colab riêng biệt.

## Ưu tiên 2 · Hai phần có thể làm độc lập

**[EXP022 B1](../experiments/registry/EXP-2026-022.md).** Hiện thực tách bundle PRE, K0/K1s, F/α, coverage, dải z và fixture ghép tile 3D theo B1. Giữ ổ nhỏ khi co khung, không vẽ ID3. Thay hoặc cấm đọc POST của query phải giữ nguyên hình học, noise, cache và kết quả mô phỏng. Chỉ evaluator TRAIN được đọc đích sau khi khóa phần PRE. Kiểm phantom một tile, seam, biên lẻ, gốc cuối, thứ tự tile, ghép r0/logits trước softmax. Không học B, không tạo hàng loạt nền, không nạp checkpoint hai patch làm khởi tạo cho B.

**[EXP023 C1](../experiments/registry/EXP-2026-023.md).** Làm kiểm kê chuỗi TRAIN, QC hình học và subtraction đúng dấu, thống kê R_ce/R_sub cùng lý do thiếu. Viết test ngân hàng giả, loại mọi visit và dẫn xuất của bệnh nhân truy vấn trước chuẩn hóa gộp, xếp hạng và tạo khóa cache truy vấn. Đổi POST của query không được đổi prior. Kiểm trùng alias, thiếu chuỗi, thiếu donor và nhánh không có prior. Không nhận ảnh thiếu bằng zero, không dùng subtraction làm nhãn, không fit encoder hay adapter. Encoder dự kiến ở C là VAE K1 đóng băng. Ghi `pending` cho QC cần người đọc.

**[EXP024](../experiments/registry/EXP-2026-024.md)** giữ đóng. Chỉ xem xét khi C đạt lợi ích E2 và có tác dụng phụ định vị được theo D0. Lỗi khoang ở A chưa kiểm nghiệm prior. Nếu các phần độc lập vướng dữ liệu hay quyền, bàn giao riêng từng trạng thái, không để chúng chặn r2.

## Báo cáo khi bàn giao lại

- Liệt kê file sửa theo cây, đối chiếu số đơn vị r1/r2, test thật đã chạy và chưa chạy, xác nhận fixture gradient và hồi quy, lỗi còn lại, bước chạy trên Colab trong phạm vi đã được duyệt. Ghi nối tiếp Progress và Event của cây triển khai. Không ghi nhận smoke thành kết quả nghiên cứu.
- Phân biệt rõ ba trạng thái hoàn thành code, xác minh trên CPU và chờ chạy thật. Không mở học B–D từ một lần smoke. Sau này nếu A đạt và được xem xét, B dùng config riêng. Trước khi học C cần B qua cổng, có checkpoint xác định và đủ bằng chứng khoang theo B1.
