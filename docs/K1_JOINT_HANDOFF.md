# K1 và bộ đồng sinh 3D — bàn giao triển khai cho Claude

> Rà soát độc lập của Claude (13/12/2026) nằm ở §8 cuối tài liệu. Văn bản r1 của Codex giữ nguyên; dấu *[review → H-xx]* chỉ trỏ tới mục rà soát. Các mục "Đề xuất" ở §8 **chưa được duyệt**.

Bản đề xuất r1 · 12/12/2026 · RQ1 · người soạn Codex · người triển khai dự kiến Claude · người duyệt là researcher. Chưa chạy các thí nghiệm dưới đây. Lệnh giao hiện tại là soạn kế hoạch. Các tên file mới, hệ số, ngưỡng, kích thước thử nghiệm và tên run bên dưới là đặc tả đề xuất, chưa phải kết quả hoặc lệnh chạy GPU. Đọc cùng AGENTS.md và các card. Không tự đánh dấu đã duyệt.

## 1. Đích nghiên cứu và thứ tự thực hiện

Giữ nhận dạng giải phẫu của PRE. Người dùng điều khiển vùng mổ thô và yêu cầu có hoặc không có rET. Từ một lần lấy mẫu, mô hình trả về MRI T1ce tổng hợp và bản đồ lớp cùng lưới. Người dùng không phải vẽ rET. Mạng không nhận vị trí, biên hay số mảnh rET cuối. Mỗi ảnh là một kịch bản giả định. POST thật chỉ có vai trò cụ thể được ghi trong từng phép thử.

| Gói | Đọc trước | Một câu hỏi quyết định | Việc được chuẩn bị độc lập | Điều kiện chuyển bước |
|---|---|---|---|---|
| A | [EXP-2026-021](../experiments/registry/EXP-2026-021.md) | Mạng có thể học cả mảnh nhỏ và tín hiệu ảnh trên chính hai patch TRAIN không? | Đối chiếu 020, cấu hình, loss, fixtures và chấm lại | Chỉ chuyển công thức qua B khi qua cổng đồng sinh. Xác minh khoang là kết quả riêng. |
| B | [EXP-2026-022](../experiments/registry/EXP-2026-022.md) | Khi loại oracle của ca truy vấn, K và cờ rET còn điều khiển được ảnh và nhãn không? | Kiểm tra chỉ dùng PRE, độ phủ và phép ghép 3D trước GPU | Đường PRE-only có kiểm soát, giữ nền và đủ bằng chứng khoang mới dùng làm mốc cho C. |
| C | [EXP-2026-023](../experiments/registry/EXP-2026-023.md) | Đặc trưng TRAIN, retrieval và subtraction đóng góp gì ngoài vùng mổ? | Kiểm kê chuỗi, QC subtraction, phép loại bệnh nhân, test bank giả | So từng nguồn với đối chứng cùng điều kiện. Không đạt thì giữ B. |
| D | [EXP-2026-024](../experiments/registry/EXP-2026-024.md) | Nếu prior hữu ích nhưng thay đổi sai vùng, gate không gian có giảm tác dụng phụ? | Viết test can thiệp và bộ đọc kết quả chung ngay từ B | Chỉ xây gate mới khi có dấu hiệu cụ thể ở C. |

Mỗi card là một thí nghiệm, mỗi so sánh thay đúng yếu tố ghi trong card. Khi một cổng trượt, dừng các lần học phụ thuộc và ghi lý do. Tiếp tục các kiểm tra độc lập. Không bắt GPU chờ một hạng mục ngoài giả thuyết như R-dec của Track C. Không đưa thêm VAE mới, GAN, trường biến dạng, loss khác, dữ liệu ngoài, nhãn dựng sẵn hoặc đổi số bước để cứu kết quả. *[review → H-07]*

**Thứ tự công việc đầu tiên cho Claude.** Xác nhận đúng cây, đọc 020 và A, chốt bảng khác biệt. Bắt đầu bằng test hợp đồng, tái lập loss và xử lý lỗi ở §5. Triển khai A trước. Trả diff, bảng test, danh sách đơn vị, kết quả kiểm tra đầu vào và lệnh chạy cho researcher. Không chạy cả chuỗi bằng một nút Run all. Với máy không có dữ liệu, vẫn chạy fixture qua đường lưu, đọc, báo cáo và resume.

## 2. Nơi làm việc và những gì đã biết

- Cây có mã thật nằm ở `data/_worktrees/generator-diagnostics/` tính từ workspace chính. Nhánh hiện thấy `exp-2026-017-skeleton-fixes`, HEAD khi soạn `03142440fc0f9aa9429bd32828aa7caa45cdc37d`. Repo gốc có notebook đã chạy và tài liệu, thiếu một số module K1 mới. Các đường dẫn code dưới đây tính từ cây có mã. Hai cây có cùng nội dung bàn giao khi xuất bản. Chọn một bản làm nguồn khi sửa, kiểm diff trước khi đồng bộ. Không reset, ghi đè sửa đổi D3, xóa file chưa track hay làm mất output notebook cũ.
- Mốc chạy 020 dùng backend `caf280ff075ea14325bc6fe60903faefff5c6c6d`. Đọc [card 020](../experiments/registry/EXP-2026-020.md), `configs/experiments/EXP-2026-020.json` và bản gốc của `rhuh_synthesis/k1_joint_refine_{geometry,model,metrics,run}.py`, `joint_pixel3d.py`, `skeleton_fixes.py`, `localized_wiring.py`, `model.py`, `sampling.py`. Đọc test `tests/test_k1_joint_refine_geometry_metrics.py`, `tests/test_k1_joint_refine_model_run.py`. Đọc phụ thuộc thực tế từ import. Ghi hash của cả thay đổi chưa commit. Không dựa vào việc một tên file có mặt ở cả hai nhánh.
- Mốc K1 là EXP010 `K1_r1` bước 1000. Giữ nguyên nhánh C của EXP017. Hai luồng dùng chung điều kiện 4 kênh z_PRE và 3 kênh m_PRE, mỗi luồng thêm 4 kênh latent. Khung K thành ID 1 ở luồng mask cố định và chọn lát prompt khoang. U giới hạn vùng nhiễu ảnh. Ngoài U neo theo PRE trong latent. Không hứa ảnh ngoài U bằng PRE từng pixel sau VAE. Không biến K thành một kênh PRE-mask mới.
- Bộ tinh chỉnh nhận 4 kênh cố định theo thứ tự [ảnh nền B, PRE, K, α] và trạng thái nhiễu [phần dư, lớp 0, 1, 2, 3]. Thực hiện `cat([state, condition], dim=1)` thành 9 kênh. Cờ presence [B,1] chỉ cộng vào embedding thời gian. Hai đầu r0 và logits cùng bước. Trong F ảnh bằng B + α·r0, nhãn lấy argmax ở bước cuối. Ngoài F ảnh đúng B, nhãn là scaffold không chứa ID3. Không dùng mask dự đoán làm đầu vào của một lượt sinh ảnh thứ hai. Không vẽ, ép, xóa hay chỉnh rET sau sinh để đạt điểm.
- Mọi nhận định dưới đây giới hạn ở tổng hợp ảnh. Không dùng ảnh hay nhãn sinh làm ground truth lâm sàng, không kết luận về RQ2/RQ3, không thêm synthetic vào huấn luyện segmenter.

### Bằng chứng dẫn đến quyết định

| Nguồn cục bộ, có thể kiểm tra lại ở workspace chính | Điều đã thấy | Giới hạn |
|---|---|---|
| `EXP-2026-019_trackA_r1_1`, notebook Track A r1, D3 bổ sung `EXP-2026-019_trackA_r1_1_D3_recovered_20261212T144514186711Z` | w=12 vẫn dưới ngưỡng tăng cục bộ ở 5/5. D2 không đạt LABEL_USED ở 7 TRAIN và 2 DEV. Researcher báo D3 xác minh 20/20, NO_READ | D3 tối đa 2/7 TRAIN đạt Dice 0,30. Chưa có điểm JSON từng ca tại máy. 20/20 là hoàn tất kỹ thuật. D3 khác D-read. *[review → H-05]* |
| `EXP-2026-019_trackC_r1`, [card 019](../experiments/registry/EXP-2026-019.md) | VAE R0 giữ 31/32 mảnh dày ≥3 mm. Chỉ có hai mảnh dưới ngưỡng | Không suy ra hiệu quả sinh ảnh từ round trip. Chưa chốt R-dec và K. |
| `EXP-2026-020_capacity_r1`, `data/EXP-2026-020_capacity_r1/scores_session1.json`, `outputs/`, `data/RHUH-GBM/qc/exp020_capacity_r1_notebook_review_20261212/{scores_review,probability_review}.md` | D-read và D-joint trượt cặp. P1 có Dice gộp cao nhưng mất mảnh 3 voxel, điểm ID3 tối đa ngay tại mảnh là 0,1704 và 0,0851. D-joint giảm MAE P1 khoảng 68% nhưng tương phản mảnh 41 voxel chỉ còn 6,6–13,9% POST | Một lần học, hai patch TRAIN, oracle. Kết quả cũ “giữ khoang” không dùng được khi cả 6 nền đều không đạt điều kiện đánh giá. *[review → H-02]* |
| `brain_shift_cohort_20261204_r2`, `geometry_signal_20261204_r2`, hồ sơ ngày 04/12 trong Progress.md gốc | 11/23 ca mới đủ điểm ghép. Chênh sai số cục bộ so với vùng xa 0,434 mm, KTC 95% [−0,021, 0,703]. Co hướng tâm đều không có lợi ích rõ | Không coi tín hiệu subtraction là trường dịch chuyển. Không ép mọi não có cùng mức biến dạng. |

## 3. Hợp đồng chung cho mọi card

### 3.1. Nguồn và phân tách

| Đối tượng | Chuẩn đối chiếu |
|---|---|
| SHA-256 cấu hình EXP020 theo byte văn bản chuẩn LF | `b8bd43c1a6a8fd2411444a2e90b9142a33cc5cd81de7626d767429efcc5abd85` |
| Split theo SHA-256 LF | `5c54b1714e36ed23fe3d3e3a410d2fd8f1fa547961f124df52bf106d822ff55b` |
| Acceptance policy SHA-256 | `bbcbf543f0938758e99a7fac95bf9c5710de7acca0622a47ab418207f7b8d301` |
| Trọng số K1 | `7b52215cd14c398a10888ada651fae82c97f4ddac2b1c1245342886d5533c507` |
| Hồ sơ K1 | `365501817fb08a2e786cdfb9aa9c0dc82969fb58f1721bed866d9ae702296855` |

Đối chiếu thêm `parent.pilot`, mọi hash nguồn, cấu hình cha, lineage và thống kê khoang của K1 theo 020. Phân biệt byte thật, văn bản LF và JSON chuẩn hóa. File nhị phân tính trên byte thật. Ghi cả ba loại hash khi có nghĩa. Sai khác chưa lý giải thì BLOCKED. *[review → H-01]*

- RHUH-GBM nội bộ, đúng quyền trên máy và Drive được duyệt. Cùng policy đã đóng băng. TRAIN đủ điều kiện 24 người, 7 có ID3 với 14 mảnh gốc, 17 không có ID3 theo nhãn đã kiểm. DEV dự kiến 6 người, 2 có và 4 không có ID3. Xác minh lại theo manifest, đếm bệnh nhân, lần mổ, study, volume, mảnh và lát riêng. Không suy roster từ glob hay thứ tự thư mục. Không có ca test, LUMIERE, người bị policy loại, dữ liệu trùng, nghiên cứu khác hay con cháu synthetic trong bank. DEV đã được xem qua nhiều lần, chỉ có tính thăm dò.
- RHUH thuộc ngày 0–3 sau mổ. Kiểm ca mổ, chuỗi, quyền, nguồn nhãn và ngày thực tế. Ghi phân tầng theo AGENTS.md khi đủ giờ, nếu chỉ có ngày thì ghi rõ độ chính xác và khoảng có thể, không tự điền giờ. Không đủ bằng chứng thuộc cửa sổ ≤7 ngày thì không nạp. Không đưa thời gian làm condition. Thiếu nhãn hoặc thiếu T1ce không phải âm tính.
- Đơn vị chia là bệnh nhân gồm mọi visit, alias, ảnh dẫn xuất. Khóa tập trước mọi fit. Không chọn checkpoint, chuẩn hóa, donor, threshold hoặc crop từ DEV. Không dùng bất kỳ dữ liệu TEST nào, kể cả để kiểm thử. Ghi số kỳ vọng, loại trước và sau QC, lý do từng ca. Roster khác kỳ vọng phải được giải trình trước khi khóa lại. Báo cáo thiếu tuyệt đối không thay bằng 0.
- Chỉ lưu dữ liệu ca, tensor, đặc trưng và manifest thật ở vùng riêng được phép. Không đưa lên Git, log công khai, external tracker, dịch vụ LLM, hay đưa hình thật vào prompt. Không ghi token, ID gốc, đường dẫn thật vào báo cáo chia sẻ. Hình PRE/POST thật chỉ để researcher và người đọc được phép xem trong vùng riêng. Xóa output chỉ trên bản sao launcher mới dành cho chia sẻ. Không sửa bản đã chạy.

### 3.2. Hình học, kiểu dữ liệu và mức tách

- Sau chuyển đổi đã đăng ký, frame RAS có spacing 1 mm, tensor [B,C,Z,Y,X], mask lớp [B,Z,Y,X], affine NIfTI theo XYZ. Dùng hàm chuyển trục cũ và kiểm bằng phantom bất đối xứng có mốc trái/phải. Không chấp nhận hoán đổi, flip, spacing sai, qform/sform xung đột, shape lệch, affine không khả nghịch, mất đơn vị hoặc crop lệch gốc. Đọc lại NIfTI và kiểm tọa độ các góc và mốc giữa trong 10⁻⁴ mm. Dữ liệu native khác spacing chỉ qua transform được khai báo, lưu chiều nghịch, linear cho ảnh và nearest cho lớp. Từ chối grid lạ ở đường 1 mm. Không tự resize cho vừa.
- PRE ID1 và POST ID1 khác nghĩa. POST ID1 là khoang yếu theo quy tắc, ID2/3 theo ontology của export. Không biến vùng ignore thành nền. Ảnh và xác suất float32 hữu hạn. Nhãn xuất uint8 thuộc 0–3. Phân biệt ảnh [0,1] của export, thang f của K1, p_khoang mềm, α vùng sửa và alpha_bar của lịch khuếch tán. Kiểm xác suất trên trục lớp, tổng sai ≤10⁻⁵, không âm hay vượt 1 ngoài sai số. Không clamp ảnh trước tính điểm.
- Tách các đối tượng Python `PreCase`, `Scenario`, `DonorSummary`, `TrainTargets`, `EvalReference`, `OracleCase`. Đường PRE-only chỉ nhận ba đối tượng đầu, seed và model đã khóa. Dùng allowlist khóa có kiểu, không truyền dict tổng rồi bỏ qua POST, không cấp handle thư mục query-POST, không load pickle từ nguồn tùy ý. File export hỗn hợp cần module tách riêng, xuất bundle PRE có schema, hash và test truy cập tệp. Tách cả xử lý chọn lát, crop, normalization, prompt, seed, cache. Không có POST gián tiếp qua mask hợp lệ hoặc metadata.
- Chốt cấu hình bằng validator nghiêm, không nhận khóa dư hoặc thiếu, bool giả số nguyên, NaN/Inf, trùng alias, seed hay đơn vị. Đường `training`, `oracle_capacity`, `pre_scenario`, `rescore` có quyền đọc riêng. Đường chấm mở tham chiếu sau khi khóa manifest dự đoán, không được cập nhật model, bank hoặc ROI của generator.

## 4. Hợp đồng kỹ thuật, Colab và khôi phục

**File dự kiến.** Giữ `rhuh_synthesis/` như hiện tại. Tách module theo card. Config mới `configs/experiments/EXP-2026-NNN.json`, runner Python và CLI mỏng `scripts/run_k1_NNN.py`, notebook mới `notebooks/RHUH_GBM_Colab_k1_NNN_r1.ipynb`. NNN là 021, 022, 023 hoặc 024. CLI cần hỗ trợ `--check`, `--preflight`, `--phase`, `--rescore PATH` và resume đích danh. Đây là API cần viết. Không có CLI nào mặc định train hoặc mount Drive. Không cần viết framework dùng chung trước khi tái sử dụng thực sự.

1. **Khóa trước khi chạy.** Mỗi config ghi card và revision đã duyệt, ID cha, hash, cohort, mục tiêu, phép đối chứng, các hằng, ngưỡng, thứ tự gate, seed và output root. Run prefix `EXP-2026-NNN_`. Snapshot config effective. Pin backend 40 ký tự checkout detached, không dùng HEAD trôi. Kiểm mọi module và file config khai báo bắt buộc có mặt trong checkout sạch. Ghi Python, torch, CUDA, scheduler, thiết bị, dtype, chế độ deterministic, TF32, môi trường, băm của launcher và của mã. Không tự lấy bản thay thế khi tải lỗi. SHA launcher ở manifest ngoài, tránh băm tự tham chiếu.
2. **Chạy từng pha.** Notebook chỉ setup, mount, auth, kiểm phiên bản, gọi hàm Python và hiển thị. Kiểm toàn bộ nguồn, checksum, số ca và kế hoạch đơn vị trước CUDA. Chạy fixture rồi một đơn vị thật đi hết đường lưu → đọc → in → resume → xác nhận đồng bộ trước vòng lặp dài. Khóa lại config nếu phải đổi cách tính hoặc lịch. Không tự khởi chạy thí nghiệm kế tiếp. Ghi thời gian, VRAM và OOM đã quan sát, không ước lượng chi phí. *[review → H-06]*
3. **Định danh.** Khóa logic gồm experiment + revision + run + phase + arm + mode + split + alias + scenario + presence + train_seed + noise_seed + base_seed + scope/patch_id. Ghi thêm hash model, input, donor bank, draw stream, geometry, preprocessing và config trong identity cần khớp. Session chỉ là lần thử. Không tạo alias từ ID thật. Dành giá trị null có schema cho trường không áp dụng. Không cho hai hàng trùng, kể cả khi qua session khác.
4. **Ghi và đồng bộ.** Dùng file staging duy nhất, đóng và đọc lại, xác thực schema, shape, dtype, finite, giá trị, checksum và đủ cả ảnh lẫn nhãn. Đổi tên nội bộ sau xác minh. Trên Drive kiểm ID thư mục và hash server, chống trùng tên, backoff hữu hạn cho quota. Dùng trạng thái tách biệt `STARTED → LOCAL_VERIFIED → REMOTE_VERIFIED`. Chế độ local khai báo trước chỉ đòi LOCAL_VERIFIED. Không suy đủ file từ log text hoặc return code. Lỗi hiển thị sau lưu là DISPLAY_ERROR, lỗi upload là SYNC_PENDING, lỗi trước commit là FAILED. Không ghi FAILED đè lên một unit đã xác minh. Lỗi báo cáo phải chặn phát hành summary chính thức cho tới khi dựng lại thành công. *[review → H-03]*
5. **Tiếp tục.** Chỉ dùng run tag chính xác và đúng identity. In alias run, nguồn, số unit mong đợi, hiện có, hợp lệ, thiếu và dư ở cell đầu. Không tự dò sang r1 hay r1_1. Nhật ký thiếu nhưng có file thì đối chiếu sidecar, danh mục, hash, dòng lịch sử và parent. Chỉ dựng chỉ mục khôi phục riêng nếu chứng minh đủ. Cùng key khác hash thì cách ly, không chọn file mới nhất. File rỗng, cũ hoặc sai shape không được tái sử dụng. Checkpoint giữa chừng phải có optimizer, RNG mọi thiết bị, generator CPU, bước, model và hash draw tiếp theo. Thiếu trạng thái thì replay arm từ đầu sang attempt mới ở cùng cấu hình, không ghi đè. Đổi phương pháp, cohort, budget, seed hoặc code ảnh hưởng tính toán cần ID mới.
6. **Quyết định.** Mỗi pha có tập key đã khóa. `attempted=0`, thiếu một đơn vị chính, không hữu hạn, sai split hoặc lỗi code đều BLOCKED. Ngoại lệ duy nhất là nhánh chưa đến lượt theo điều kiện ghi trước, ghi NOT_RUN và lý do. Thiếu mô tả làm báo cáo INCOMPLETE, không xóa kết quả chính. Đầu vào hợp lệ nhưng không đủ đo là INCONCLUSIVE có lý do. Không dùng `all([])`, ép null sang true hay bool của chuỗi. Báo theo từng guard `pass|fail|na`, tử, mẫu đủ đo, số NA và mẫu dự kiến.
7. **Gói bằng chứng.** Lưu manifest/hash, lock, danh sách planned, journal append-only, trace lỗi, config, checkpoint cuối, hình học/crop, transforms, seed/noise hash, thống kê bank, output NPZ, cặp NIfTI và sidecar nguồn synthetic, bảng điểm từng seed/ca/mảnh, bảng can thiệp, báo cáo quyết định và hình ba mặt phẳng cửa sổ chung. NPZ tối thiểu có `residual, mask_probs, refiner_labels, image, labels, affine, alpha, edit`, tham chiếu hash ảnh nền và provenance từng lớp. Lưu thông tin ngoài F riêng với xác suất thô. Không dùng hình đã window hay ảnh làm tròn để chấm.
8. **Chấm độc lập.** `--rescore` trên máy sạch CPU không cần tải checkpoint lên GPU. Mở lại toàn bộ đầu ra và lock, kiểm hash, dựng lại từ residual + B, đối chiếu NIfTI với mảng, tính điểm lại và so khóa, trạng thái, NA, quyết định. Yêu cầu sai số tuyệt đối ≤10⁻⁹ khi tính cùng hàm float64 trên cùng mảng đã lưu. Kiểm ảnh compose float32 ≤10⁻⁶, nhãn và ngoài F phải khớp tuyệt đối. Sai lệch giữa hai phần cứng là kiểm tra tái lập riêng, không dùng ngưỡng 10⁻⁹ cho hai lần sinh độc lập.

## 5. Test phải viết trước khi ghép vào notebook

Tên test là gợi ý. Test chỉ dùng fixture phi nhạy cảm, chạy từ cây thật. `tests/` hiện bị ignore. Lưu harness kiểm thử nội bộ kèm hash, chạy lại với checkout backend sạch, không cho rằng Git đã mang test lên Colab. Theo dõi lỗi thực sự trước sửa và kết quả sau sửa. *[review → H-04]*

| ID | Fixture hoặc thao tác | Kết quả bắt buộc |
|---|---|---|
| Q01 | Roster 0/0, thiếu alias, ca trùng qua visit, trùng hash khác tên, sai policy/LF, sai parent | Chặn trước GPU, log rõ trường sai |
| Q02 | Tắt quyền đọc POST của query, thay POST, nhãn, support, vị trí patch POST bằng sentinel | PRE-only giữ nguyên hash từ crop đến ảnh, nhãn và danh sách donor. Oracle phải khai báo trước. |
| Q03 | Đảo trái/phải, hoán trục trên volume có shape bằng nhau, affine lệch, spacing dị hướng, qform và sform mâu thuẫn, NaN ở crop | Reject hoặc chỉ qua đường native hợp lệ đã ghi. Kiểm world-coordinate và round trip. |
| Q04 | Thiếu T1, thiếu T1ce, timepoint tráo, thiếu label, không thấy bundle K1 hoặc code member | Chỉ chặn pha phụ thuộc. Có lý do, không tự bù chuỗi. |
| Q05 | Mảnh 1/3 voxel, chạm chéo, ngoài F, bị cắt, chạm ignore, shell 19/20, tương phản âm/0/sát ngưỡng, hai mảnh gộp hoặc một mảnh tách | Liên thông 26, ghép 1–1, đúng NA, không giấu bỏ sót, không NaN |
| Q06 | α ở biên frame/patch, F rỗng, F khác U, K rỗng, patch padding và tile giao nhau | α tính trên frame, ngoài F giữ B, zero residual trả đúng B, phát hiện lỗ và đường ghép |
| Q07 | Tắt mọi thay đổi, preset seed, batch toàn âm và hỗn hợp, forward/backward, checkpoint reload | Baseline cũ bất biến, loss, gradient và mẫu hữu hạn, kiểm head thật sự nhận gradient theo từng arm |
| Q08 | Giả NaN ở bước DDIM giữa, logits sai thứ tự, softmax sai trục, rò ID3 qua scaffold hoặc cache | Chặn trước publish. Không clip để cứu. |
| Q09 | 6/6 cavity NA, mẫu hỗn hợp pass và NA, toàn trượt, thiếu primary, đảo cặp seed 44, dư key | Không tổng hợp nhầm bảo toàn khoang. Chỉ key chính mới ảnh hưởng quyết định. |
| Q10 | JSON list thay dict, chuỗi thay record, scalar NumPy, mảng ngoài schema, external process dừng sau ghi NPZ, journal hỏng, in log ném TypeError sau lưu | Test schema cả writer, reader, formatter, cell cuối. Không xử lý từng ký tự chuỗi như đối tượng, không mất unit đã xong. |
| Q11 | Drive giả có 2 thư mục trùng tên, mount trễ, 429, mất mạng, sai hash, 0 file, index cũ, retry hai lần | Không ghép run, idempotent, resume chỉ chạy lại phần thực thiếu, không nhân đôi mẫu |
| Q12 | Ba pha CLI, notebook khởi động kernel sạch trên mock, crash/reload và CPU rescore | Cùng số unit và quyết định với chạy liền. Test sạch chặn import từ cây khác. |
| Q13 | Sai donor, hoán đổi prior, nhánh null, gates bão hòa, đổi một nguồn từng lần | Thực thi mọi bất biến của B–D, test cả một mô hình giả bỏ qua condition và một mô hình giả phụ thuộc prior tuyệt đối |
| Q14 | Mẫu hình giả không đồng vị trí, đổi ID3 giữa hai seed và dịch mask có chủ ý | Bộ đo cặp phải phân biệt đối chứng có sai khác xác định. Hai mask giống nhau thì phép tráo NA. |
| Q15 | Khóa giả cutoff hợp lệ, thiếu modality ở một arm, lỗi có chủ đích ở một ca DEV | Không thay mẫu số hoặc âm thầm chọn giao tập sau kết quả. Báo cả attempted ban đầu và giao tập đã khóa. |

**Lệnh nghiệm thu dự kiến** ở thư mục backend sau khi tạo file. Chạy test cũ liên quan, test mới, lint trên diff, smoke Colab giả, một batch thật khi đủ điều kiện, rồi CPU rescore cả thư mục riêng. Không tuyên bố đã chạy khi chỉ kiểm cú pháp.

```sh
python -m pytest -q tests/test_k1_joint_refine_geometry_metrics.py tests/test_k1_joint_refine_model_run.py
python -m pytest -q tests/test_k1_021.py
python scripts/run_k1_021.py --check
python scripts/run_k1_021.py --preflight --config configs/experiments/EXP-2026-021.json
python scripts/run_k1_021.py --rescore PRIVATE_RUN_DIR
```

Đổi 021 thành số card tương ứng sau khi CLI đó tồn tại. Không gắn đường dẫn thật vào tài liệu. Lưu sơ đồ phụ thuộc và log command trong gói private.

### Đặc tả trả kết quả để Claude tự kiểm

Tệp `plan.json` có danh sách key định trước, lý do nhánh chưa chạy và fingerprint. `status.json` chỉ là snapshot dựng lại được từ sự kiện. `unit.json` theo key giữ đường dẫn tương đối, SHA-256, vai trò, min/max, dtype, shape và nguồn. Không cho đường dẫn tuyệt đối hay thoát thư mục run trong sidecar. `report.json` ghi map trạng thái theo card, số lượng dự kiến, hoàn tất, lỗi, đủ đánh giá, đạt và NA cùng danh sách key. Không dùng dấu phẩy thập phân trong JSON. Ví dụ tối thiểu cho một chỉ số chưa đo được trong tình huống sáu nền 020 trượt.

```json
{"metric":"cavity_preserved","attempted":6,"technical_complete":6,"evaluable":0,"passed":0,"na":6,"value":null,"reason":"CAVITY_GUARD_UNEVALUATED"}
```

Kiểm `planned = not_started + in_progress + technical_complete + failed` theo key cuối đã đối chiếu. Giữ lịch sử attempt riêng. Với từng chỉ số, `technical_complete = evaluable + na` ở các unit thuộc phạm vi chỉ số và `passed ≤ evaluable`. Khi mẫu số bằng 0, value phải null. Các chỉ số cấp cặp dùng danh mục key cặp, không gộp số hàng ảnh. Kết luận tách technical completion, đáp ứng kịch bản, bằng chứng cặp và đọc mù. Kết quả từng card kèm bảng lý do không chuyển bước. Mọi giá trị NaN/Inf bị chặn trước serialize.

## 6. Báo cáo cuối mỗi mốc

Ghi rõ thay đổi, lý do, mã và hash, test thật đã chạy, so sánh ghép cặp, mọi ca thất bại, giới hạn, tệp thay đổi và phép thử tiếp. Ghi Progress.md và Event.md của cây làm việc khi triển khai. Không sửa lịch sử. Reviewer độc lập chấm lại tối thiểu 1 ca dương + 1 âm, ca xấu nhất và các trường hợp sát ngưỡng. Trước bất kỳ diễn giải y khoa nào, người đọc được duyệt xem cặp đã làm mù arm, cố định cửa sổ và seed, thứ tự ngẫu nhiên lưu khóa. Chấm hình thái ngoài vùng mổ, khoang, rET có bằng chứng ảnh, tổn hại vùng xa và artefact theo đạt / không đạt / không chắc. Báo cả các mẫu bị loại, số người đọc, bất đồng và phân xử. Chưa có đọc độc lập thì ghi chưa đánh giá. Không có quyết định PROMOTE, không mở test hoặc suy ra ích lợi lâm sàng trong bốn card.

## 7. Sổ nguồn cho phương pháp

- Kế thừa mã và cách chấm của [EXP018](../experiments/registry/EXP-2026-018.md), [EXP019](../experiments/registry/EXP-2026-019.md) và [EXP020](../experiments/registry/EXP-2026-020.md). Ngưỡng mới ở A–D là lựa chọn kỹ thuật của kế hoạch. Không coi chúng là tiêu chuẩn lâm sàng.
- B. Kang và cộng sự, [Pre-to-Post Operative MRI Generation with Retrieval-based Visual In-Context Learning, MICCAI 2025](https://papers.miccai.org/miccai-2025/0716-Paper3978.html), [phương pháp §2 và dữ liệu §3](https://papers.miccai.org/miccai-2025/paper/3978_paper.pdf). DOI `10.1007/978-3-032-04927-8_51`. Dùng cặp PRE–POST của người khác được truy xuất theo u cho bài toán ảnh trên LUMIERE (71 cặp trong bài). C chỉ mượn ý tưởng truy xuất, không dùng mã hay trọng số bài báo, không tái lập hoặc suy ra tác dụng với nhãn rET.
- F. Sanvito và cộng sự, [Standardized brain tumor imaging protocols for clinical trials](https://www.frontiersin.org/journals/radiology/articles/10.3389/fradi.2023.1267615/full), Frontiers in Radiology 2023, DOI `10.3389/fradi.2023.1267615`. Bài tổng quan phương pháp, đối chiếu thông số, căn chỉnh và chuẩn hóa T1 trước/sau tiêm khi tính subtraction.
- A. Garcia-Ruiz và cộng sự, [Precise enhancement quantification in post-operative MRI](https://pmc.ncbi.nlm.nih.gov/articles/PMC7804103/), Scientific Reports 2021, DOI `10.1038/s41598-020-79829-3`. Nghiên cứu 144 người, phân tích vùng tăng tín hiệu trên ảnh thật bằng T1 và T1ce. Không dùng màu dương làm lớp rET hay thay cho ground truth. Đây là nguồn phương pháp xử lý tín hiệu, không phải bằng chứng về khả năng sinh. Không dùng mã hoặc trọng số ngoài từ hai nguồn này.

## 8. Rà soát độc lập của Claude — 13/12/2026 (đề xuất, chưa duyệt)

**Trạng thái.** Researcher yêu cầu triển khai 021 trước (13/12/2026), không triển khai đồng thời B–D. Rà soát từng card nằm ở cuối mỗi card (C21-xx … C24-xx). Mục dưới đây chỉ gồm điểm của chính tài liệu bàn giao. Các mục **Đề xuất** chưa được duyệt; mục **Khi triển khai** ghi cách Claude đọc chỗ chưa rõ để viết code 021.

**H-01 · nguồn · nên sửa, đã kiểm.** Đã băm lại: cấu hình EXP020 theo LF là `b8bd43c1…` (khớp; byte thật là `1de25888…`); split theo LF là `5c54b171…` (khớp; byte thật `1230d9c1…`). Hàng acceptance policy `bbcbf543…` là hash **byte thật** (theo LF là `ce5d6b4a…`), nhưng hàng không ghi loại. Hash trọng số K1 `7b52215c…` và hồ sơ K1 `36550181…` khớp config 020; Claude chưa băm lại chính các file đó trong phiên này. *Đề xuất:* ghi rõ loại hash ở từng hàng của bảng §3.1, đúng như quy tắc ngay dưới bảng.

**H-02 · bằng chứng · nên sửa.** Hàng 020 ở §2 thiếu hai thông tin ảnh hưởng tới 021 và 022. (1) Thiết bị: notebook 020 chạy trên NVIDIA RTX PRO 6000 Blackwell Server Edition (95 GiB), batch 6; pha G 115 s, mỗi nền 16 lát 88 s, mỗi arm học 19 s, pha CAPACITY 205 s. (2) Độ sát ngưỡng: D-joint có mảnh 41 voxel recall 20/41, 21/41, 21/41 ở ba seed chính, ngưỡng nằm giữa 20 và 21 voxel. *Đề xuất:* thêm hai điểm này vào bảng bằng chứng.

**H-03 · trạng thái đơn vị · khi triển khai.** Runner 020 ghi COMPLETE/LOCKED vào nhật ký; §4.4 đòi STARTED → LOCAL_VERIFIED → REMOTE_VERIFIED. 021 dùng lại hàm pha G và BASE của 020. *Khi triển khai:* 021 ghi trạng thái riêng của nó theo §4.4; một đơn vị do hàm 020 ghi COMPLETE (đã đọc lại và băm tại máy) được tính là LOCAL_VERIFIED, và chỉ thành REMOTE_VERIFIED sau khi Drive xác nhận MD5 trên server.

**H-04 · phạm vi test · ghi chú.** Q13 chỉ thuộc B–D. Ở 021, Q02 nghĩa là config phải khai báo vai trò oracle (không có đường PRE-only); Q03/Q04 đi qua kiểm của loader pilot; Q11 dùng lại test Drive sẵn có. Test nằm trong `tests/` bị ignore, không lên Git, như §5 đã ghi.

**H-05 · bằng chứng · ghi chú.** Claude chưa kiểm câu "D3 xác minh 20/20" vì máy chưa có điểm JSON từng ca. Giữ nguyên là lời báo của researcher.

**H-06 · quy trình · nên sửa.** §4.2 cấm ước lượng chi phí, nhưng duyệt card cần một ngân sách trước khi chạy: B có thể cần khoảng 15–26 giờ GPU chỉ cho nền K1 (C22-01, ước lượng thô). *Đề xuất:* cho phép ước lượng có ghi rõ "ước lượng" trong card và kế hoạch; nhật ký run chỉ ghi số đã đo.

**H-07 · điều kiện chuyển bước · cần quyết trước khi chạy 021.** B chỉ mở khi A đạt JOINT_CAPACITY_ONLY. Với quy tắc drift hiện tại, A có khả năng kết thúc BLOCKED chỉ vì nhiễu GPU ở các phép đọc sát ngưỡng (C21-02), khi đó B–D chờ một quyết định về drift chứ không phải về năng lực. *Đề xuất:* researcher chốt cách xử lý drift (giữ nguyên, hoặc thêm BORDERLINE_DRIFT) trước khi chạy 021. Quyết định này áp lại được bằng CPU rescore sau khi chạy, không cần chạy lại GPU.
