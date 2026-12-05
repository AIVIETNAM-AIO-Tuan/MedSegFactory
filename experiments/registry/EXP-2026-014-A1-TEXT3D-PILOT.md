# EXP-2026-014-A1-TEXT3D-PILOT — Điều khiển vị trí vùng can thiệp bằng text và SDF 3D

> **Trạng thái 05/12/2026:** Đã audit 24/24 TRAIN. Các số đếm tương thích với C_ref cũ không đánh giá độ đúng scaffold và không tự mở training. Rút cách hiểu “chỉ5/24ca sẵn sàng”; C_ref cũ bị giới hạnPRE chính là phần cần sửa. Xem§16–17; P2–P5 chưa chạy.

Ngày 05/12/2026. Owner: người nghiên cứu; soạn: Codex; review độc lập: latest_cavity_design_audit, brainshift_range_primary, text3d_plan_skeptic. **PLAN ONLY — chưa sửa code model, chưa train, chưa generate theo kế hoạch này; đã kiểm clipping CPU khi review.** Người nghiên cứu yêu cầu một pilot dùng dải biên độ tham khảo y văn, giữ thiết kế hình thái cavity mới nhất. Việc phê duyệt soạn kế hoạch không tự mở lại các gate lịch sử hay cho phép chạy training dài.

RQ1, phần điều khiển không gian của H2. Đây là một phần xử lý cavity, không phải mô hình brain shift toàn não, mô hình lực hay phương pháp dự đoán kết quả phẫu thuật thật.

## 1. Trả lời câu hỏi kiến trúc

**Phần định lượng được tích hợp vào điều kiện 3D.** Về tổ chức code, nó là một hàm dựng kịch bản trước model; không cần mạng định lượng riêng, graph encoder hay một nhánh diffusion mới trong vòng đầu.

```mermaid
flowchart LR
    T[Text người dùng] --> C[Bộ dựng kịch bản có kiểm tra]
    C --> N[Hướng, biên độ hoặc khoảng, seed]
    P[PRE MRI và mask PRE] --> M[Hình học A1 hiện tại]
    N --> D[Vector delta trong hệ RAS]
    M --> R[Dịch vùng can thiệp rồi tính SDF 3D]
    D --> R
    C --> L[Prompt MRI và trạng thái rET cho CLIP]
    R --> G[MSF hai luồng ảnh và mask]
    L --> G
    P --> G
    G --> O[MRI và mask sinh tự do]
```

CLIP tiếp tục nhận ngữ nghĩa MRI/cavity/rET. Câu lệnh định lượng được chuyển thành delta rồi thành SDF. **Không tuyên bố CLIP tự hiểu millimet hoặc tự hiệu chuẩn từ “nhẹ”.** Vector, hệ tọa độ, seed và quy tắc chọn biên độ vẫn được lưu cạnh SDF để kiểm toán. Nếu SDF thể hiện vị trí đủ rõ, không cần đưa thêm ba kênh delta vào UNet.

Hai câu hỏi phải chấm riêng:

1. Người dùng yêu cầu một hướng/biên độ: module có dựng đúng điều kiện và model có đáp ứng không?
2. Chỉ có PRE của bệnh nhân mới: một prior có chọn được vector hợp lý không?

**Pilot này trả lời câu 1.** Dải y văn chỉ cho các kịch bản thử. Học prior theo bệnh nhân là bước sau, không được coi là đã giải quyết nhờ câu lệnh text.

> #commentfromcodex: 2026-12-05 — **Sửa phạm vi kết luận theo phản biện của người nghiên cứu.** P1 hiện chỉ kiểm text/schema được cung cấp → vector RAS → R/SDF. Chưa chạy kiểm đáp ứng sinh MRI/mask của MSF và chưa học prior từ PRE để chọn độ dời riêng cho bệnh nhân mới. Không được suy từ các minh họa này rằng một bệnh nhân “không đủ điều kiện”. Một lệnh vượt clipping/support chỉ không hợp lệ cho lệnh hoặc phép đo cụ thể; một điểm POST chưa chắc chỉ làm phân tích anchor đó NA. Roster vẫn giữ nguyên 24 ca, không đổi split/policy. Kịch bản giả định khác POST thật không phải lý do loại bệnh nhân khỏi inference. Thiếu prior PRE-only không chặn phép thử điều khiển bằng lệnh đã cho.


## 2. Thiết kế hình thái được kế thừa, không thiết kế lại

Nguồn chính là [EXP-2026-014-A1](EXP-2026-014-A1.md), nhất là §3–6, bản đóng băng trong `configs/experiments/EXP-2026-014-A1.json`, cùng cập nhật ontology RC ngày 05/12 trong [CREF](EXP-2026-014-A1-CREF.md). Header A1 cũ còn ghi draft; trạng thái phê duyệt triển khai nằm trong config và các quyết định sau đó. Không sửa lịch sử này.

| Thành phần | Giữ nguyên trong pilot |
|---|---|
| Lõi tiền phẫu K | Mask PRE ID1 ∪ ID3. Giữ hình dạng voxel thực tế, không thay bằng cầu hoặc convex hull. |
| Vùng điều kiện R | Vùng dự kiến can thiệp; không phải mask cavity đầu ra bắt buộc. |
| Hình thái/size | Vòng đầu khóa q=1 để chỉ khảo sát vị trí. Các q=.65/1/1.32 của A1 chỉ được ghép lại sau khi phép dịch đã qua kiểm tra riêng. q là hệ số thể tích template PRE, không phải phần trăm lấy u hoặc tỷ lệ sụp thật. |
| Nới biên | 5 mm cố định như A1; không nới từng ca theo POST để đạt coverage. |
| SDF | EDT 3D theo spacing vật lý, âm trong R, clip ±10 mm rồi chia 10; không qua VAE. |
| Khởi tạo ảnh | Fill f=.5 trong **K gốc cố định**. Không dịch patch fill theo delta giữa các nhánh. |
| Đầu ra | Giữ JCA và hai luồng MRI–mask. Mask tự do trên toàn U, không neo về nền ngoài R và không chép scaffold thành nhãn sinh. |
| Cavity appearance | Full RC có thể gồm dịch và thành phần xám đậm bên trong; không ép toàn khoang thành đen đồng nhất. |
| rET | Giữ kịch bản có/không rET, ontology và các readout của A1. Pilot dịch chuyển ban đầu giữ một cờ rET cố định để tránh thay hai biến cùng lúc. |
| Nhất quán z | Giữ AR(1) rho=.9, không TV, DDIM như A1; không đồng thời đổi phương pháp giảm sọc. |

> #commentfromcodex: 2026-12-05 — Đây là mở rộng tham số vị trí của khung A1. Không thêm mô phỏng lực, thay hình thái cavity bằng mesh, tạo mask cavity GT mới, đổi codec/loss hoặc coi vùng xám là lỗi chỉ vì nó không đen. `p/C_ref` hiện là nhãn yếu giống dịch, bị giới hạn theo PRE; không phải full RC đã được bác sĩ xác nhận. Patient-003 chỉ là tham khảo ontology, không được dùng train/chọn ngưỡng/chấm model.

Baseline nguồn tại commit `471e383b0f46a7c94a9ba2518f7865482922fbb6`, nhánh **`codex/geometry-signal`**, worktree `data/_worktrees/geometry-signal`. Đây là nơi triển khai dự kiến. Bản plan ở root phục vụ đọc/review; root đang ở nhánh khác và có thay đổi của người nghiên cứu/Claude, không tự chuyển nhánh hay giả định đã có đủ module.

Các SHA256 Windows raw-byte dưới đây giữ như lịch sử snapshot, **không dùng làm check xuyên hệ điều hành**:

- A1 plan SHA256 `a712ae1e11e2fc9deca314bda873724808030bb9a110b49b0a228633b4c53d87`.
- A1 config SHA256 `830f8c11dd01d8c17c54495babb2b50f44907f1a8ae9bfccf462d80e2ae97a0d`.
- `localized_wiring.py` SHA256 `f1c53a0fabd517e6802fd63222bc86e07407bc895c45de21a108b0db1355bf5d`.
- `scaffold_conditioning.py` SHA256 `ce2f823a8a183388222b08a37c6f7e19d6a208b11ee9056c73a7135229e24d98`.

Khóa kiểm trên Colab bằng Git commit/blob và SHA256 của **văn bản UTF-8 chuẩn hóa LF**, không yêu cầu raw bytes CRLF bằng LF:

| File | SHA256 UTF-8 LF |
|---|---|
| `experiments/registry/EXP-2026-014-A1.md` | `fd95edc9f8c4e9c6fc62d912218c4b972c8b13997a44db4f72214da830f8ce63` |
| `configs/experiments/EXP-2026-014-A1.json` | `4209f9cc18c49ef00b28bd6d2972ae0fe949f1f1efafbf39e7e268bcb999cc9d` |
| `rhuh_synthesis/localized_wiring.py` | `9b2b345cd62a005c92065ccdc405dc4492c99b8a153810bad0ecabca5fbf8267` |
| `rhuh_synthesis/scaffold_conditioning.py` | `d66d7be2f70a58d03ed2e4d55761bb62098a3e3a4e87b1b8681ea9d412953951` |
| `rhuh_synthesis/scaffold_conditioning_preop.py` | `5f5d43caa4133ebc717231cdf9feba62778acdf3acb40f157a08ed5dbad681d6` |

Canonical: đọc UTF-8, bỏ BOM nếu có, CRLF/CR thành LF rồi encode UTF-8; không strip khoảng trắng hoặc đổi nội dung. Chỉ áp dụng cho source text. MRI/checkpoint/split/cache vẫn kiểm raw-byte hash. Run triển khai phải ghi SHA mới thực chạy, cấu hình và mọi dependency, kể cả cavity_targets/codec/training/sampler; hash trên không chứng minh training đã chạy.

> #commentfromcodex: 2026-12-05 — Chấp nhận lỗi portability: đã tính lại raw/LF và Git blobs, xác nhận bốn hash cũ phụ thuộc CRLF. Thêm scaffold_conditioning_preop vì nó kiểm tương thích target. Không sửa raw files hoặc identity cũ để ép khớp hash.

## 3. Vì sao chưa gọi dải y văn là “khoảng tin cậy”?

Đại lượng của ta là **độ dời từ tâm lõi PRE đến một điểm đại diện cavity giả định**. Phần lớn y văn đo chuyển động của các mốc mô còn lại, bề mặt vỏ não hoặc bờ u trong mổ. Không lấy mean ± SD của các đại lượng đó làm CI 95% cho cavity RHUH, không gộp các cohort trùng nhau và không suy hướng của bệnh nhân mới từ chúng.

| Nguồn sơ cấp | Đo gì, khi nào | Số liệu dùng để chọn thang thử | Giới hạn |
|---|---|---|---|
| [Dumpuri et al., 2010, IEEE TBME](https://pubmed.ncbi.nlm.nih.gov/20172796/), DOI 10.1109/TBME.2009.2039643 | 8 bệnh nhân; mốc mô tương ứng giữa PRE và POST sớm; đo bề mặt/dưới bề mặt | Dịch dưới bề mặt được báo 3.1±0.6 mm | Không phải tâm cavity; mean±SD không phải khoảng dự đoán cá nhân. |
| [Chen et al., 2011, IEEE TBME](https://pmc.ncbi.nlm.nih.gov/articles/PMC3864010/), DOI 10.1109/TBME.2010.2093896 | Bài so sánh đo trong mổ và POST ngày 1–2; 5 ca POST trùng cohort nghiên cứu trước | Table II: mean POST surface shift từng ca 8.2/9.2/5.4/5.3/5.3 mm; maxima 12.2/11.6/7.0/6.8/7.1 mm | Không phải 5 ca xác nhận độc lập; không phải độ dời u→cavity. |
| [Nimsky et al., 2000, Neurosurgery](https://pubmed.ncbi.nlm.nih.gov/11063099/), DOI 10.1097/00006123-200011000-00008 | 64 bệnh nhân; PRE/intraoperative MRI sau căn rigid | Dịch vỏ não tới 24 mm; bờ u sâu >3 mm trong 66% ca | Chỉ dùng để đặt mức stress; không diễn giải như mức POST thường gặp. |
| [Trantakis et al., 2003, Neurological Research](https://pubmed.ncbi.nlm.nih.gov/12564118/), DOI 10.1179/016164103101200923 | 6 ca u nội sọ; MRI 3D nối tiếp trong mổ | Dịch lớn nhất tới 25 mm | Không cung cấp xác suất, hướng hoặc CI cho cavity POST. |

Đây là **conceptual adaptation** của thang biên độ, không phải reproduction các mô hình cơ học trong những bài trên. Tài liệu về cavity từ POST sớm tới MRI lập kế hoạch xạ trị nhiều ngày sau không được dùng làm prior PRE→POST sớm.

### 3.1 Dải kịch bản khóa cho pilot

| Nhóm | Biên độ | Cách dùng |
|---|---|---|
| No-op | 0 mm | Đối chứng không dịch, phải chính xác ở đường hình học. |
| Thử chính | 3, 6, 10 mm | Sweep kỹ thuật cố định để kiểm đáp ứng; không gán xác suất sinh học. |
| Stress | 15, 20, 25 mm | Chỉ dựng hình học trước. Chạy neural sau nếu vòng chính đủ bằng chứng và còn ngân sách đã duyệt. |
| Ngoại suy kỹ thuật | 30 mm | Chỉ fixture/geometry để thử thang gần ví dụ T03 khoảng 26 mm; không gọi là mức “bình thường” từ y văn. |

Các hướng là ±R, ±A, ±S trong RAS. “Superior” không đồng nghĩa trọng lực. “Về đường giữa” chỉ mở khi reference/side được định nghĩa tin cậy từ PRE; chưa dùng proxy chèn ép cũ để suy lực/hướng.

Trong mode nhập khoảng, có thể lấy mẫu đều một biên độ trong khoảng người dùng khai báo thuộc [0,10] mm, với seed lưu lại. Phân bố đều chỉ là bộ sinh kịch bản kỹ thuật. Sweep cố định trên là phép kiểm chính, không thay bằng best-of-N ngẫu nhiên.

Nếu cần tên “nhẹ/vừa/lớn” trong giao diện thử: ánh xạ tường minh lần lượt vào D3/D6/D10, luôn hiển thị số mm và nhãn `engineering_level`. Đây không phải phân loại lâm sàng. Câu thiếu biên độ hoặc mơ hồ về hệ trục phải báo `NEEDS_EXPLICIT_SCENARIO`, không để CLIP/LLM tự bịa con số.

> #commentfromcodex: 2026-12-05 — Các mm công bố trong y văn thuộc hệ giải phẫu của bệnh nhân. RHUH hiện ở lưới SRI24/registered export; thiếu đầy đủ lịch sử scaling nên chỉ kiểm được numerical control trong frame khai báo. Dải trên không phải CI RHUH, không phải biên an toàn phẫu thuật và không làm 13.16/26.31 mm của hai điểm giả định trở thành số đo dịch mô thật.

## 4. Contract đầu vào và đường định lượng vào model

### 4.1 Bộ dựng kịch bản, không thêm mạng học mới

Input gồm PRE MRI, mask PRE, affine/spacing, source hashes, câu lệnh và seed. Output có tối thiểu:

- `frame=registered_common_RAS_mm`, tên phép căn đã chấp nhận; không refit registration.
- `direction_RAS_unit`, `magnitude_mm` hoặc `magnitude_range_mm`, vector `delta_RAS_mm` đã lấy mẫu.
- `q`, margin 5 mm, rET_flag, geometry_seed và image_noise_seed tách riêng.
- Prompt gốc, schema đã parse, prompt canonical gửi CLIP, version của bảng quy ước.
- `R_raw`, `R_valid`, SDF frame/latent, F/weight, U, crop/slice list, validity và clipping denominators.

Ví dụ: “dịch lên trên 6 mm, không rET” -> delta=(0,0,+6) trong RAS. Đây là lựa chọn kịch bản của người sinh. Nếu người dùng muốn một khoảng, cùng seed phải tái tạo đúng cùng vector. Không lấy T1/T2/nhãn/caption POST của ca inference để hoàn thành schema.

Canonical prompt CLIP của vòng đầu giữ nội dung A1 về MRI/cavity/rET; số và hướng đi vào SDF. Vì vậy kết quả chỉ chứng minh **giao diện text điều khiển bộ dựng hình học**, không chứng minh CLIP đã học arithmetic hoặc ngôn ngữ định lượng. Thử học trực tiếp câu định lượng qua CLIP là ablation riêng sau này.

### 4.2 Hình học và các miền R/F/U

Gọi Kq là K co/giãn quanh tâm vật lý theo q^(1/3). Áp dụng một phép dịch vật lý:

`K(q,delta)=Translate_RAS(Kq,delta)`.

Giữ cả bản không clip. Sau đó dựng R theo chính margin/support của A1, tính SDF trong 3D, rồi mới crop/đưa xuống latent. Chỉ đổi delta, khóa q=1. Clip = `1 - n_template_trong_frame_và_support / n_template_trước_clip`; không nhân nhiều tỷ lệ clip 5% độc lập. Ngưỡng vẫn ≤0.05, không làm tròn 5.06% thành 5% để cho qua. Phần mất của dilation 5 mm chỉ báo riêng như parent.

**pre_foreground không phải mặt pia/biên nội sọ đã được xác nhận.** Nó bắt nguồn từ foreground cường độ của ảnh rồi được resample. Chỉ gọi hướng đạt là khả thi theo support hiện tại; không suy hướng đó là hướng sụp thật, hướng vào vỏ não hoặc biên an toàn lâm sàng.

Trước khi sinh một family kịch bản, cố định:

`R_union = R(1,0) union tất cả R(1,delta) đã khai báo`;

`F = dilate_mm(R_union,10) intersect pre_foreground`.

Giữ cùng F, trọng số ghép, crop, dải z + 2 lát đệm mỗi đầu, source fill K gốc và base noise cho mọi delta, flag và arm trong family. Giữ R(1,0) để vị trí u gốc vẫn nằm trong miền được phép sửa. Không thay F theo delta hoặc dựng F từ ảnh/mask sinh.

U vẫn là crop coverage × dải lát sinh của A1; mask raw tự do trên U. R là điều kiện không gian, F là miền chỉnh ảnh, U là miền mask tự do. Báo vi phạm trên raw mask; không clip output vào R rồi tính containment.

### 4.3 Điểm riêng của T03 và T12

- T03: 61.15% template ngoài support PRE ở pilot cũ không đồng nghĩa 61.15% cavity thật bị bỏ sót. Phân biệt frame/FOV thiếu dữ liệu, nền đã không cần chỉnh, vùng nội sọ chưa được support và mô cần sinh. Lưu raw/valid riêng; không suy toàn bộ nền đen là cavity. Giữ nguyên record/gate cũ. Nếu chưa phân biệt được, chỉ báo geometry và `NOT_EVALUABLE_UNDER_CURRENT_SUPPORT` cho neural endpoint; không tuyên bố template đặt sai.
- T12: không nới margin từ 5 lên 12 mm trong card mới để giữ nhãn thật. Báo coverage ID3 bởi R_delta và F riêng. Kịch bản inference “không rET” không bắt buộc giống outcome thật; nhưng một TRAIN target có ID3 thì condition/caption phải tương thích target đó. F rộng không tự làm điều kiện R hẹp trở nên tương thích.

Thay support hoặc bỏ containment rET là amendment riêng; không làm lẫn với phép thử text+SDF.

### 4.4 Cặp lệnh khả thi, khóa từ PRE trước mọi output

Với mỗi bệnh nhân và axis, kiểm riêng 0, +10u, -10u theo cùng clip/FOV/latent-support rules; không đọc POST hay ảnh sinh để chọn:

1. Zero và hai dấu đều hợp lệ: cặp chính `(-10u,+10u)`, loại `symmetric`, span lệnh 20 mm.
2. Zero hợp lệ và đúng một dấu hợp lệ: cặp `(0,s*10u)`, loại `one_sided`, span 10 mm. s là dấu khả thi, không gọi mặc định là “inward”.
3. Zero hoặc cả hai dấu không hợp lệ: axis `INPUT_INELIGIBLE`, giữ lý do trong bảng toàn cohort. Không giảm biên độ hoặc chọn hướng theo output đẹp.

Mỗi axis có một cặp chính, giống nhau cho H11/H12. Cả hai loại dùng projected response ≥3 mm ở §8.2; báo loại cặp, span và gain riêng, không khẳng định độ khó bằng nhau. d=3/6 là secondary với tập eligible riêng khóa trước, không thay hàng d=10 thất bại. Mọi lệnh, kể cả không hợp lệ, có trong geometry report; common F/crop/U cố định trước output.

**Đo kiểm lại comment, không phải chạy P1 đầy đủ:** audit CPU trên 24 TRAIN + 3 RHUH DEV, 486 hướng, 1.458 đối chiếu direct-helper với phép đẩy voxel độc lập đều PASS; 27 NPZ khớp hash sidecar. Với q=1 và dịch số nguyên trên frame 1 mm, đo full-template clip như trên:

| Biên độ | TRAIN lỗi cặp đối xứng R / A / S | TRAIN lỗi ít nhất một axis |
|---|---|---|
| 3 mm | 1 / 0 / 0 | 1/24 |
| 6 mm | 4 / 1 / 4 | 7/24 |
| 10 mm | 13 / 5 / 10 | 15/24 |

D2 chọn positive T16 rồi negative T15: -10R clip lần lượt 15.10% và 7.01%; -10S lần lượt 9.36% và 0.27%. Vì thế “first D2” ở đây là **T16**, không phải alias-sorted T15. Với S10 ở RHUH DEV: V1 +S clip 28.52%, -S 0%; V2 hai dấu 0%; V3 -S 5.06%, +S 0%. Luật đối xứng cũ chỉ giữ 1/3 RHUH, trần 5/7 dù cả bốn LUMIERE đạt. Luật một phía giữ được cả ba RHUH ở bước clip S10 (V1 dùng -S, V3 dùng +S); **chưa xác nhận** FOV/crop/latent và eligibility toàn bộ DEV/LUMIERE.

> #commentfromcodex: 2026-12-05 — Chấp nhận kiểm theo hướng khả thi và giữ gate support 5%. Sửa cách đọc số: 7/24 ở 6 mm, 1/24 ở 3 mm là bất kỳ axis; riêng S là 4/24 và 0/24. Không nhận ngưỡng một phía 1.5–2 mm khi chưa hiệu chuẩn, cũng không dùng khái quát chưa kiểm chứng “GBM chủ yếu superficial/cortical”. Latent pitch 3 mm không phải giới hạn lượng tử tuyệt đối của centroid; 3 mm chỉ là coarse-response kỹ thuật. Evidence riêng tại `data/qc/text3d_comment_review_20261205_r1/clipping_verification.json`, không chứa trong public Git.

## 5. Mô hình và vấn đề giám sát không được bỏ qua

### 5.1 Cổng điều kiện có sẵn

H11 có 4 kênh noisy latent + 4 PRE latent + 3 PRE label fractions. `ScenarioSampler.conditions(sdf)` trong `localized_wiring.py` thêm 1 kênh SDF sạch để thành H12, áp dụng cho cả hai luồng và CFG như A1. Không cần graph để truyền một vector tịnh tiến.

Khởi tạo từ đúng K1_r1 step 1000 đã có ontology của pipeline cavity, hash/model-config/codec cùng lineage. Tạo H12 bằng cách giữ các cột cũ và zero-init cột SDF theo đường đã kiểm. Không dùng frozen Stage5r2 với ID1=necrosis rồi gọi đó là MSF đã học điều kiện cavity mới.

### 5.2 Y văn cho lệnh thử, không cung cấp target training

**Không lấy một delta ngẫu nhiên từ dải y văn, gán vào R/text, rồi giữ nguyên POST thật làm target cho mọi delta.** Điều đó tạo nhiều điều kiện mâu thuẫn cho cùng ảnh, có thể dạy model bỏ qua SDF.

Để train điều kiện dịch mới trên cặp thật, mỗi ca TRAIN chỉ có điều kiện phù hợp với POST quan sát được:

Đây là amendment về **condition training** so với A1 chỉ dựng khung tại PRE, không phải thay thiết kế hình thái. Không gọi delta_train lấy từ POST là thông tin PRE-only; nó hợp lệ ở vai trò supervision TRAIN, không hợp lệ như đầu vào triển khai của bệnh nhân mới.

1. Đặt một điểm đại diện POST theo cùng protocol ba mặt phẳng; ghi nguồn `engineer_approximate`, độ bất định và repeat placement trên một subset. Không gọi nó là centroid thể tích nếu không có mask đầy đủ.
2. delta_train = điểm POST đã khai báo − tâm K. Dữ liệu POST chỉ được đọc ở bước dựng supervision TRAIN, không nằm trong cache/inference condition của bệnh nhân mới.
3. q_train=1. R_delta phải qua kiểm tương thích của target theo parent: full denominator của ID3, weak reference và source support. Không xóa loss ở phần target bị bỏ sót để che mâu thuẫn. Không dùng C_ref bị cắt theo PRE để tự xác nhận full cavity.

> #commentfromcodex: 2026-12-05 — **CORRECTION sau phản biện của người nghiên cứu: C_ref cũ là một phần vấn đề cần sửa.** p bị giới hạn theo PRE nên containment100% sau dịch không được dùng làm chuẩn đúng/sai giải phẫu của scaffold, không được chỉnh anchor/R để ép bao p. Tiêu chí này chỉ đo việc condition mới còn khớp target yếu cũ hay không. Trước kia C_ref nằm trongK+2 và được kiểm trongK+5 là invariant nguồn/lưới; đem invariant đó áp choRđãdịch không tạo ra chuẩn cavity độc lập. Giữ nguyên số đo của run đã khóa, nhưng rút cách diễn giải “chỉ5/24ca sẵn sàng” hoặc dùng nó để bác bỏ hướng dịch. Thiết kế mới phải xử lý/thay supervision bị giới hạn PRE; việc bỏ một check không tự làm nhãn cũ đúng. Chưa có bằng chứng đủ để coi C_ref là full cavityGT.

4. Nếu không có điều kiện khớp hoặc target/codec không đạt, ca giữ nguyên trong bảng attempted với lý do. Không tự loại nó khỏi cohort train A1 để tuyên bố thành công. Một diagnostic subset chỉ có thể là một amendment được phê duyệt riêng và không đại diện toàn cohort.

**Audit bắt buộc trước P3, trên đủ 24 TRAIN:** với delta_train có provenance hợp lệ, đo clipping, coverage toàn bộ ID3/C_ref bởi R_delta, phần R_delta ngoài vùng tìm p cũ, p-positive/support từng vùng và coverage bởi F riêng. ID3 rỗng ghi NA cho coverage; C_ref rỗng theo luật parent là target chưa đủ. Ca chưa có điểm POST chuẩn hóa ghi `MISSING_TRAIN_ANCHOR`, không suy điểm từ p bị giới hạn bởi PRE. Hiện chỉ có điểm kỹ sư xấp xỉ T03/T12 của pilot trước, chưa đủ delta_train cho 24 ca.

`cavity_targets.frame_target` dùng `dilate(K_pre,2 mm)` với config EXP-010 hiện tại, còn giao scored/support đa chuỗi và official label=0. Ngoài vùng này p=0; grid_target xóa p trên voxel official label khác 0. A1 audit đòi **toàn bộ C_ref** trong R và ID3 coverage ≥.95. Chỉ dịch R nhưng giữ p cũ có thể làm điều kiện mâu thuẫn giám sát cavity. C_ref cũ không xác nhận full cavity ở vị trí mới.

**Dependency cần giải quyết:** parent target amendment định nghĩa vùng tìm weak reference phù hợp từ TRAIN, kiểm với MRI/cavity evidence, rồi kiểm lại codec/representation/provenance. Không chuyển p cũ sang chỗ mới hoặc tự đổi 0 thành cavity. p tái tính vẫn là nhãn yếu giống dịch, không trở thành full RC GT. Nếu thiếu target phù hợp, dừng P3 ở `BLOCKED_PARENT_TARGET`, không chỉ sửa R để vượt audit.

Có thể đo geometry-only `dilate(K_pre union K_shifted,5 mm)` trong P1 để thấy trade-off coverage/thể tích; **chưa thay R condition bằng union**. Union giữ cả hai vị trí, tăng vùng, thay nghĩa điều khiển/tâm và không tạo cavity supervision ngoài K + 2 mm. Nếu chọn union hoặc vùng riêng cavity/rET, cần amendment condition/containment/readout trước training. T12 ID3 coverage 16.89% ở R dịch + 5 mm là xung đột đã đo của ca đó, không phải quy luật rET luôn cố định ở thành u PRE.

> #commentfromcodex: 2026-12-05 — Chấp nhận cảnh báo target và audit 24 ca. p=0 tạo giám sát background có thật, nhưng không phải hard clamp bảo đảm model không bao giờ sinh ở đó. Không coi union hay p tái tính là đã giải quyết full cavity.

Chưa chuẩn hóa điểm TRAIN vẫn làm P0/P1; y văn không thay target. Một outcome/bệnh nhân cho phép học thuộc patient→outcome; train-overfit/sensitivity không chứng minh tổng quát hóa. Giữ DEV tách biệt và within-patient thay SDF với mọi input khác cố định.

Augmentation đồng thời PRE/POST/nhãn/support/condition có thể kiểm equivariance tọa độ, nhưng giữ nguyên độ dời tương đối, không tạo outcome mới. Dịch riêng toàn POST+nhãn làm mô ổn định lệch khỏi PRE, có thể tạo target sai/shortcut biên ảnh. Local transplant còn phải xử lý vùng bỏ lại và vẫn là target tổng hợp. Chỉ xem các ý này như ablation riêng khi có thất bại cụ thể, không đưa vào P3 mặc định.

> #commentfromcodex: 2026-12-05 — Chấp nhận nguy cơ học thuộc; chưa nhận synchronous shift là cách sửa trực tiếp. Phân biệt augmentation tọa độ với thay đổi hậu phẫu tương đối.

### 5.3 Gate lịch sử vẫn tồn tại

A1 D2/CREF chưa qua: soft VAE đạt 14/24 cavity geometry, binary-before-crop 22/24 nhưng T08/T12 vẫn lỗi; MAE giữa codec không so trực tiếp. Card mới không tự đổi p/codec hoặc mở D3 A1. Trước neural training phải có bản target/representation được chấp nhận hoặc một amendment chẩn đoán có phạm vi và mẫu số rõ.

> #commentfromcodex: 2026-12-05 — Đây là dependency thực, không phải kết luận brain shift không tồn tại hoặc displacement không hữu ích. Thất bại ở nhãn yếu/VAE phải trả về đúng owner của morphology/supervision. Hình thái và giám sát vẫn theo nguồn mới nhất đã duyệt; phần dịch chuyển không âm thầm sửa chúng để chạy được GPU.

### 5.4 Gate sampler thực trước training dài

ScenarioSampler khởi tạo mask từ latent rỗng noised ở t501; mask sau đó **free trên U**, không bị ép về rỗng mỗi bước. Beta schedule hiện có cho sqrt(alpha_bar501)≈0.5244, t981≈0.0760. Đây là hệ số latent, không phải 52% giải phẫu/parenchyma chắc chắn được giữ.

EXP-010 E-eval ghi cavity decoded share **trong ROI core** bằng 0 ở 20/21 lượt, rất nhỏ ở một lượt. Không phải xác nhận toàn U rỗng; chưa tách nguyên nhân start/prompt/codec/training/mask mode. H12 có SDF và prompt cavity khác W4; không suy mọi P4 chắc chắn thất bại.

Sau target/representation gate, P2 chạy **đúng full sampler**, seed 11, full family z + halo trên hai TRAIN overfit đã chọn; tối đa 100 update mỗi arm với ngân sách ghép cặp, không chỉ xem denoising loss. Finite/ontology/input identity được kiểm ở cả H11/H12. **Gate cavity không rỗng và đáp ứng lệnh áp dụng cho H12 sau overfit SDF**: với condition khớp target đủ để đo, mỗi ca sinh raw cavity ≥0.1 mL, containment hợp lệ, có MRI evidence khi review không overlay. Thêm cặp support-feasible khóa trước để đo mask response và MRI checks §8.4; H12 rỗng, MRI–mask tách rời hoặc hoàn toàn không có đáp ứng vượt repeat floor => SAMPLER_PREFLIGHT_FAIL, chẩn đoán trước P3. **H11 được kỳ vọng không đáp ứng lệnh**; ghi thể tích/ảnh/mask và mọi thất bại của baseline, không dừng vì nó không di chuyển. Nếu H11 đổi theo delta vượt repeat floor dù input giống nhau, kiểm leakage/RNG/implementation. Không yêu cầu counterfactual 100-update trùng POST thật hay coi overfit pass là generalization. Target quá nhỏ để đo thì báo không đủ điều kiện, không phóng target hoặc đổi ca theo output. Fail P2 chỉ dừng recipe/pilot hiện tại, không bác bỏ mọi MSF.

Fallback dự kiến là **recipe riêng**, chỉ sau khi loại lỗi target/wiring: joint t_start=981 cho cả image + mask trên cùng hai TRAIN cases, H11/H12, seed, condition. DDIM 50 hỗ trợ 981 với 50 bước thay vì 26 ở 501. Profile runtime/safety; nếu được chọn phải khóa recipe chung trước P3/P4, giữ thất bại 501 và không chọn theo DEV. 981 vẫn source-noised, không phải pure noise. Không tự chuyển riêng một arm/ca.

**Không thêm mask_t_start 981/image 501 trong vòng này:** sampler hiện chỉ có một t_start/lịch bước chung. Hai lịch cần đổi sampler/timestep-conditioning và kiểm riêng; không phải một tham số sẵn có. Cả hai recipe fail thì giữ P3 chưa chạy, trả về supervision/codec, không tăng step/CFG mù.

> #commentfromcodex: 2026-12-05 — Nhận gate sampler và fallback joint 981 có điều kiện; không nhận “20/21 toàn mask rỗng vì empty start” hoặc H12 chắc chắn thất bại. Thử sampler TRAIN này chẩn đoán recipe, chưa xác nhận nguyên nhân hay hiệu quả trên DEV.

## 6. Các pha thực hiện và giới hạn ngân sách

| Pha | Việc làm | Điều kiện đi tiếp / fail |
|---|---|---|
| **P0 — CPU, không bệnh nhân** | Parser có schema, alias kỹ thuật, mode exact/range, tọa độ và hình học fixture. Kiểm tất cả 6 hướng ở 0/3/6/10 mm; stress 15/20/25 và ngoại suy 30 mm chỉ ở fixture. | Tất cả fixture bắt buộc PASS. Lỗi hệ trục/đơn vị/zero-identity dừng, chưa đọc MRI. |
| **P1 — geometry TRAIN** | Đọc đủ 24 accepted TRAIN export có hash; dựng R/SDF/F/U, geometry/feasible-pair table và audit delta_train–ID3–p tại §5.2. Ca chưa có anchor giữ MISSING_TRAIN_ANCHOR; không suy từ weak p. | Tách GEOMETRY_READY, SUPPORT_LIMITED, TARGET_NOT_READY. Geometry clipping audit 05/12 chỉ là một phần đã kiểm, chưa hoàn tất P1. Không nới 5 mm, không đổi split. |
| **P2 — target/model preflight** | Check checkpoint/ontology/parent VAE, parity/gradient/save-reload; overfit tối đa 100 update, **positive T16 rồi negative T15**, theo D2. Thực chạy full sampler và MRI-side checks §5.4/§8.4 trước P3. | Parent target/representation chưa giải quyết => BLOCKED. Cặp chọn trước không đủ điều kiện thì báo, không thay bằng ca tạo ảnh đẹp. Không dùng loss giảm thay bằng chứng sampler. |
| **P3 — matched small training** | Chỉ sau P2: H11 và H12, cùng input/target/order/noise/timestep/budget. TRAIN geometry là target-compatible; lệnh counterfactual ngẫu nhiên chỉ xuất hiện ở evaluation. | Dừng NaN/OOM/gradient không vào SDF hoặc provenance sai. Không tăng số step vì một arm trông xấu. |
| **P4a — đọc điều kiện trên TRAIN** | Hai ca P2, seed 11, q1, rET flag theo target và cố định. Slab 12 lát chỉ debug trục R, zero + các dấu 10 mm hợp lệ theo §4.4. Theo clip audit hiện tại T16/T15 chỉ dùng 0/+10R: **8 output slab** cho 2 arms; xác nhận thêm crop/latent trước khi chạy. | Không chấm centroid 3D hoặc dịch S từ slab. Lỗi wiring/finite/identity dừng. Không chọn lại lát theo output, không gọi vắng cavity trong slab là vắng cả volume. |
| **P4a-3D — xác nhận đủ dải z** | Ca đầu D2 là **T16 positive-first**. Full family z + halo, seed 11, zero và lệnh S10 khả thi: hiện 0/+10S, 2 arms => **4 output**. Sau pass mới chạy các dấu 6 mm đã đủ điều kiện, thêm tối đa 4 output. | Common extent/validity. Nếu không còn cặp khả thi thì input-ineligible, không đổi sang T15 theo kết quả; sửa protocol cần amendment. Profile một cặp full inference trước P4b. |
| **P4b — DEV, model đã khóa** | Roster gốc dự kiến 3 RHUH + 4 LUMIERE, không fit DEV. q1, flag 0, seed 11; full z-family + halo. Bắt đầu S10, dùng §4.4 và sinh zero + các dấu đủ điều kiện. Clip hiện tại cần 14 RHUH output; LUMIERE tối đa 24 => **trần 38 output** trước exclusions khác. Chỉ sau pass mới mở R/A, seeds 22/33. | Khóa eligible set trước output; ghi symmetric/one-sided riêng. Có <6 dev với ít nhất 1 eligible axis hoặc thiếu một cohort => INCONCLUSIVE theo A1. Chưa xác nhận 4 LUMIERE; không lấy test để đủ số. |
| **P5 — ghép hình thái** | Sau khi đã hiểu phản ứng dịch ở q1, ghép lại q=.65/1/1.32 và flag 0/1 theo A1, giữ cùng F/crop/noise trong family mới. | Chỉ kiểm tương tác, không coi q là mức sụp đã học. Có xung đột => giữ kết quả q1 và mở card riêng. |


> #commentfromcodex: 2026-12-05 — **Sửa phạm vi kết luận theo phản biện của người nghiên cứu.** P1 hiện chỉ kiểm text/schema được cung cấp → vector RAS → R/SDF. Chưa chạy kiểm đáp ứng sinh MRI/mask của MSF và chưa học prior từ PRE để chọn độ dời riêng cho bệnh nhân mới. Không được suy từ các minh họa này rằng một bệnh nhân “không đủ điều kiện”. Một lệnh vượt clipping/support chỉ không hợp lệ cho lệnh hoặc phép đo cụ thể; một điểm POST chưa chắc chỉ làm phân tích anchor đó NA. Roster vẫn giữ nguyên 24 ca, không đổi split/policy. Kịch bản giả định khác POST thật không phải lý do loại bệnh nhân khỏi inference. Thiếu prior PRE-only không chặn phép thử điều khiển bằng lệnh đã cho.

T03/T12 được xem nhiều lần để thiết kế nên là ca minh họa/phân tích lỗi, không chứng minh generalization. K1 có thể đã thấy các TRAIN case; không gọi một TRAIN overlay “unseen patient” dù không dùng trong 100 update diagnostic. Test thật và 8 LUMIERE test tiếp tục khóa.

Eligibility thời gian và role giữ theo manifest đã khóa. Audit A1 ghi giờ hậu phẫu chính xác còn unknown cho cohort RHUH; ngày lịch không tự chứng minh mọi ca ≤72 giờ. Báo strata xác minh/unknown, không biến pilot kỹ thuật thành bằng chứng lâm sàng cho một cửa sổ giờ chưa được xác nhận.

Mỗi family chính dựng common F từ toàn bộ lệnh R/A/S 0/3/6/10 mm đã khai báo trước dù chạy progressive. Nếu mở stress hoặc ghép q làm F/extent đổi, tạo family/run mới và sinh lại zero/control ghép cặp; không so một output cũ từ F nhỏ với output mới từ F lớn như chỉ khác delta.

P3 kế thừa: train seed 2026, AdamW LR 1e−5/WD .01, 500 update mỗi arm, bf16, effective batch 20; 4×5 hoặc fallback 2×10 giống nhau cho cả hai. Chọn step 500 trước; checkpoint 250/500 theo policy A1. Không thay loss hoặc oversampling. Profile 20 update để dự toán thời gian/VRAM trước khi chạy 500, không hứa số giờ từ một GPU khác.

Recipe mặc định giữ DDIM 50 cấu hình/26 bước từ t501, CFG 7.5, eta 0, rho .9, không TV, seed 11 rồi 22/33. Fallback joint 981 chỉ theo §5.4, 50 bước và profile riêng; khóa cùng một recipe cho cả hai arm trước DEV. User tự chọn accelerator trong Colab; notebook không đóng metadata G4/A100 hay loại GPU cố định. Data/checkpoint ở storage được phép, không upload MRI lên dịch vụ text bên ngoài.

## 7. Baseline và đối chứng để nhận đúng cơ chế

- **H11:** PRE + mask PRE + prompt ngữ nghĩa, không SDF. Giữ chung family/source/crop/F/noise như H12. Nó không được nhận delta ẩn qua source fill hoặc compositor.
- **H12:** input như H11 + SDF dựng từ câu lệnh. Chỉ khác một đường điều kiện không gian đã được train.
- **Zero command:** R/SDF của delta 0, không phải xóa condition. Kiểm so với cùng source từ PRE.
- **Wrong SDF trong paired-loss diagnostic:** trên TRAIN có target-compatible condition, thay bằng SDF sai/đảo dấu để kiểm prediction/loss với cùng target. Chỉ là diagnostic, không dùng điều kiện sai làm nhãn train.
- **Opposite-direction SDF trong counterfactual generation:** -delta là một lệnh hợp lệ khác, không phải “sai” so với outcome thật. Chấm nó theo chính kịch bản được yêu cầu.
- **Text paraphrase cùng schema:** các câu cùng lệnh phải cho cùng numerical condition, cùng canonical CLIP prompt và cùng noise; không được có thay đổi âm thầm từ renderer.
- **Câu mâu thuẫn:** text một hướng/schema một hướng khác phải bị reject trước sampler. Không đặt lời text khác SDF rồi đoán model “tin ai”.

Không thêm graph trong vòng đầu. Nếu không đổi numerical condition, thay câu đồng nghĩa không phải phép thử CLIP có hiểu mm. Nếu sau này muốn so text-only định lượng, cần arm được train bằng caption định lượng khớp target và ngân sách ngang nhau.

H11 không nhận delta và có canonical CLIP prompt/source/noise giống nhau nên đầu ra bất động theo lệnh là điều được kỳ vọng theo cấu trúc. Nó là baseline không có điều kiện không gian, không phải bằng chứng một model text-only đã được train định lượng vẫn thất bại. H12–H11 ở đây chỉ đánh giá ích lợi của đường SDF và chi phí chất lượng đi kèm.

## 8. Readout, ngưỡng và cách diễn giải

Các ngưỡng mới dưới đây là **đề xuất kỹ thuật để khóa trước khi chạy**, không phải tiêu chuẩn lâm sàng. Gate codec/rET và rubric chất lượng A1 giữ nguyên. Chấm chính trên raw output rồi báo composed riêng; không cleanup thành phần hoặc cắt nhãn vào R trước khi chấm.

### 8.1 Hình học quyết định và đường điều kiện

| Readout | Ngưỡng đề xuất | Ý nghĩa / fail |
|---|---|---|
| Command zero | R/SDF bằng baseline từng phần tử; mapping identity đúng | Sai => lỗi triển khai, dừng. |
| Vector sau rasterization | Lỗi tâm template ≤1 mm ở frame 1 mm; đúng dấu/đơn vị cho cả 6 hướng | Chỉ đo toán tử dựng điều kiện, không phải độ chính xác tâm cavity sinh. |
| Clip/FOV | Đầy đủ voxel trước/sau frame/support, tỷ lệ và lý do; áp dụng chính sách parent, không xóa denominator | Điều kiện không hợp lệ => không neural-score trường hợp đó. |
| Latent SDF | Mỗi thành phần R hợp lệ có ≥1 ô latent âm; điều kiện đối hướng 6/10 mm có hash khác sau crop/downsample | Không phân biệt => `CONDITION_COLLISION`, chưa train; kiểm aliasing/crop trước khi thêm kênh mới. |
| Parity zero-init | Theo tolerance fixture A1 đã khóa; kiểm riêng float32/precision thực chạy | Fail => không dùng output đó đánh giá ý tưởng. |
| Sensitivity | Cùng input lặp lại lập repeat floor; đúng/wrong SDF phải tạo thay đổi lớn hơn floor theo A1 §9.4 tại t101/301/501, từng stream | Nhạy với input chỉ là điều kiện cần; không phải ảnh hậu phẫu đúng. |

Lưới latent 64 cho crop 192 mm có pitch xấp xỉ 3 mm. Không đặt ngưỡng tâm cavity sinh ≤1 mm từ ngưỡng hình học trên.

### 8.2 Điều khiển vị trí trong khi cavity vẫn được sinh tự do

SDF là vùng can thiệp, không phải centre target cứng. Không yêu cầu cavity output bằng template hoặc tâm đúng tuyệt đối theo delta. Chấm phản ứng có hướng khi đổi điều kiện, đồng thời bảo toàn hình thái/ảnh.

Với mỗi patient/seed/axis, tính tâm của **toàn bộ** nhãn cavity raw hợp lệ trên U, không chọn riêng thành phần thuận lợi. Báo thể tích/số thành phần. Nếu cavity <0.1 mL thì centroid không đủ ổn định cho readout này: ghi `CAVITY_TOO_SMALL_OR_EMPTY` và tính là không có bằng chứng điều khiển, không gán tâm 0. Mốc 0.1 mL là noise floor kỹ thuật đề xuất, không kết luận cavity thật nhỏ hơn là sai.

Với u là unit RAS và c là tâm raw cavity:

- Symmetric: `response = dot(c(+10u)-c(-10u), u)`, command_span=20 mm.
- One-sided: `response = dot(c(s*10u)-c(0), s*u)`, command_span=10 mm.
- Báo thêm `gain=response/command_span`, response mm, thể tích và loại cặp. Không gộp gain như thể endpoint của hai strata hoàn toàn tương đương.

Coarse-response pass khi response ≥3 mm, không đảo dấu, cavity containment ≥.95 trong R tương ứng của cả hai output, output kỹ thuật hợp lệ, qua automatic MRI non-response screen §8.4 và không có lỗi MRI–mask rõ ở engineering review. Không yêu cầu output dịch đúng 10/20 mm hoặc đồng nhất mask với template. Ở secondary 0/6/10 cùng hướng, báo projection từ zero và đảo thứ tự lớn hơn tolerance 3 mm; output bất động không được pass chỉ nhờ monotonicity.

**Estimator equal-patient:** gọi A_i là tập axis eligible của bệnh nhân i, khóa trước output và chung cho H11/H12. Với từng arm h, `s_i(h)=sum(pass_ia(h), a in A_i)/|A_i|`; `S(h)=mean_i(s_i(h))` trên N bệnh nhân có |A_i|≥1; paired difference `Delta=mean_i(s_i(H12)-s_i(H11))`. Không lấy tổng passed_axes/tổng eligible_axes vì sẽ tăng trọng số bệnh nhân nhiều hướng khả thi. Báo riêng từng axis và symmetric/one-sided, kèm toàn bộ cohort intended, input exclusions và số bệnh nhân có 0 eligible axis.

Mỗi patient-axis đã eligible mà một lệnh sinh cavity rỗng/<0.1 mL, mask lỗi, model error hoặc thiếu output là **non-pass**, không bỏ khỏi denominator của arm. MRI readout thiếu vì ROI cố định quá nhỏ phải được xác định trước output; ghi lý do và giữ tỷ lệ input eligibility. Không dùng absence của MRI evidence như bằng chứng đã khớp.

Seed 11 primary; 22/33 replication báo riêng/tổng hợp trong patient, không tăng N độc lập. Mọi centroid/containment 3D dùng full z-family + halo, không slab 12 lát. Vòng S chỉ kết luận về S; muốn gọi điều khiển 3D cần báo R/A/S.

Ngưỡng development giữ S(H12)≥.80, Delta≥.20, không fail guards. **Primary bootstrap chỉ dùng seed 11**: paired patient bootstrap 95% CI, 10.000 lần, bootstrap seed 20261205, phân tầng cohort, giữ toàn bộ axis trong patient. Tóm tắt/CI ghép seeds 22/33 là secondary replication riêng, không đưa vào primary hoặc tăng N. Với N≤7, CI chỉ mô tả bất định pilot, có thể suy biến; không dùng cận bootstrap dương như bằng chứng suy luận đủ.

**Small-N exact bổ sung:** `d_i=s_i(H12)-s_i(H11)`, b=#d_i>0, c=#d_i<0, ties báo riêng. Exact sign test hai phía trên b+c cặp khác 0: `p=min(1,2*sum_{k=0}^{min(b,c)} C(b+c,k)/2^(b+c))`; tất cả ties thì p=1, không có bằng chứng hướng. Đây kiểm xu hướng dấu paired difference, không kiểm trực tiếp mean Delta; một axis với endpoint nhị phân tương ứng exact discordance. Không test độc lập từng axis rồi chọn p nhỏ.

Muốn gọi robust improvement cần N≥6/hai cohort, effect + safety, CI không chứa 0, exact p≤.05 và replication; nếu chỉ qua functional/effect criteria thì `MECHANISM_SUGGESTIVE/INCONCLUSIVE`, vẫn có thể đề xuất bước development nhỏ. Với ≤5 cặp khác 0, p hai phía nhỏ nhất=.0625; không hạ gate để promote và không coi thiếu power là bác bỏ cơ chế. Bootstrap này không phải CI độ dời sinh học.

> #commentfromcodex: 2026-12-05 — Nhận equal-patient formula/exact check; sửa cụm “patient-axis rate” vốn chưa định nghĩa rõ trọng số. Giữ output failures trong mẫu số chung. Ngưỡng ≥3 mm một phía không phải kết quả clinical calibration và được báo riêng đối xứng.

### 8.3 Safety và bằng chứng ảnh

- MRI composed ngoài F phải giữ PRE trong tolerance 1e−6; source/crop/weight giữa các arm phải có cùng hash. Đạt guard này do compositor không chứng minh raw generator bảo toàn giải phẫu; báo raw changes riêng trong ROI của A1.
- Cavity/rET containment tính trên U với toàn bộ raw predicted voxels; giữ số voxel/mL ngoài R, kể cả ngoài F. Cavity đẹp nhưng mask ở nơi khác vẫn fail image–mask evidence.
- Giữ roughness/z và preservation/spillover guards của A1, không tối ưu lại noise/TV để cứu một arm. Báo thêm dấu hiệu sọc, viền sáng bất thường và thay đổi vị trí u cũ.
- Không dùng trung vị “đen hơn” làm tiêu chí thành công cavity. Đọc đồng thời MRI ba mặt phẳng không overlay trước, rồi mask/R/SDF; full RC có thể chứa tín hiệu xám.
- rET flag được giữ cố định trong phép dịch chính. Sau đó mới so flag 0/1 theo A1; endpoint phát hiện/FP/ảnh–mask không đổi. Không chấm một counterfactual no-rET bằng Dice so với residual thật như thể đó là target bắt buộc.
- Nếu có hai bác sĩ đọc theo phạm vi hợp đồng: giữ rubric/blinding A1 và quyền export. Nếu không có, chỉ báo engineering review, `CLINICAL_REALISM_NOT_ASSESSED`; không dùng đồng thuận agent thay chuyên môn.

### 8.4 Readout MRI tự động, tách khỏi tâm mask

Các ROI dựng từ PRE và condition đã khóa, không từ output. Với cặp (a,b), đặt `Q0=(R_a union R_b) intersect pre_foreground` **trước khi giao crop/FOV/dải sinh**; `W_input` là validity/FOV từ PRE input geometry, không dùng POST DEV. Đặt `Q=Q0 intersect U intersect F intersect W_input`; `excluded_fraction=1-|Q|/|Q0|`. Đây là coverage của vùng intended-valid-support, không tính phần dilation ngoài pre_foreground lần thứ hai; template clip đã có gate riêng §4.2. Q0 rỗng, Q<500 voxel hoặc excluded_fraction>0.05 làm MRI endpoint input-ineligible trước sinh. Lobes `L_a=(R_a minus R_b) intersect Q`, `L_b=(R_b minus R_a) intersect Q`; lobe<500 voxel chỉ NA cho readout lobe. Báo cả full/valid counts. Dùng f=(X-mu)/(brain-mu), levels PRE chung từ source_image như A1; denominator≤0/nonfinite thì input invalid. Không fit scale từng output.

1. **MRI có phản ứng hay không:** `D_MRI=mean_Q(abs(f(X_b)-f(X_a)))`, báo thêm median/p95 và số voxel. Đo riêng raw/composed. Với mỗi ca/arm, chạy repeat cùng condition + seed thêm một lần tại endpoint a; repeat floor là lớn nhất của D_repeat_raw/composed. Ngưỡng phát hiện kỹ thuật `tau=max(1e-6,10*repeatfloor)` trong đơn vị f, khóa trước. Nếu mask đạt response nhưng raw hoặc composed D_MRI≤tau, gắn `MASK_ONLY_RESPONSE/MRI_NO_DETECTABLE_RESPONSE`, non-pass. Vượt tau chỉ chứng minh pixel phản ứng, **không chứng minh cavity di chuyển đúng**; engineering/clinical review vẫn cần. Repeat thiếu/error sau khi input eligible thì không chứng nhận pass và giữ failure trong mẫu số.
2. **Phản ứng ở các lobe:** báo median signed `f(X_b)-f(X_a)` và mean absolute tại L_a, L_b; kèm p95, voxels. Không khóa dấu “phải tối hơn” làm cavity-success gate: full RC có thể xám, viền/mô thay đổi có thể triệt tiêu median.
3. **Vùng u gốc bỏ lại:** `V_delta=K(0) minus R_delta`, giao common coverage/F/support. Khi ≥500 voxel, báo MAE so PRE, MAE so source initialization và median|f(X)-.5|; riêng phần interior K thật được fill để không nhầm transition band. Tương tự repeat floor, output gần như y nguồn gắn `RETAINED_INITIALIZATION_REVIEW`. Đây là cờ xem lại ghosting/fill, không phải bằng chứng mô học sai hoặc yêu cầu mọi mô phải trở lại healthy brain.
4. Lưu bản đồ difference cùng phép đo, xem MRI không overlay trước, rồi mask. Không dùng POST thật của DEV để chọn delta/ROI/tau hay tuyên bố các counterfactual phải giống outcome đó.

Chi phí repeat thêm một output/eligible patient-axis/arm; zero có thể tái sử dụng trong cùng family/seed/arm nếu identity trùng. Trong vòng S, tối đa 14 repeat outputs thêm vào trần 38 primary outputs, tổng ≤52 trước fallback/replication. Profile trước DEV; không âm thầm bỏ repeat để tiết kiệm rồi gọi thay đổi rất nhỏ là đáp ứng.

> #commentfromcodex: 2026-12-05 — Nhận readout MRI và ghosting tự động, nhưng từ chối dùng độ tối hoặc sự giống PRE làm chuẩn cavity. Mục này chỉ phát hiện pixel không đổi/giữ khởi tạo; image–mask correspondence vẫn chưa có automated ground truth.

## 9. Xử lý từng nhóm thất bại

| Tình huống | Xử lý đã định trước |
|---|---|
| Text mơ hồ về mm/hướng | Reject trước dựng hình; dùng schema/canonical command rõ. Không tự điền từ POST hay CLIP. |
| Geometry đúng nhưng latent SDF trùng | Gắn condition collision; kiểm crop/downsampling. Chỉ mở đề xuất tăng representation sau bằng chứng này; không thêm graph ngay. |
| Model không nhạy với SDF | Kiểm channel/CFG/gradient/checkpoint và target compatibility trước, không tăng CFG mù. |
| Model nhạy nhưng cavity không di chuyển | `SENSITIVITY_WITHOUT_CONTROL`; kiểm model đang dùng SDF cho texture/mask noise hay vị trí. Không gọi là thành công 3D. |
| Cavity mask di chuyển nhưng MRI không khớp | Dùng repeat/lobe checks §8.4 và review; MASK_ONLY_RESPONSE tính non-pass. Không promote hoặc cắt mask để giấu. |
| Hình còn u PRE sáng dù R dịch | Kiểm nguồn K cố định, target/codec và learned path; không kết luận mọi MSF không làm được từ frozen weights. |
| T03 support/FOV chưa đủ căn cứ | Geometry vẫn báo; neural endpoint NA với lý do. Giữ raw/valid evidence, không nới hay cắt theo POST. |
| TRAIN delta/R không khớp target | Không ghép sai; dừng target compatibility. Coverage giữ full mẫu số, không xóa voxel/loss bên ngoài. |
| VAE/ontology/target vẫn lỗi | Chỉ giao P0/P1 và audit coverage; chờ parent amendment. UnionR không tự tạo p phù hợp; không lấy Stage5 necrosis làm cavity-trained model. |
| Sampler t501 không sinh cavity phù hợp trên TRAIN diagnostic | Giữ record fail, kiểm target/wiring rồi mới joint981 theo §5.4. Không tự thêm mask-only timestep hoặc thử tới khi chọn được ảnh đẹp. |
| d3 không khác nhưng d10 có đáp ứng | Báo resolution limited, chưa xác nhận “mức nhẹ”; giữ số mm trên UI. |
| Primary pass nhưng stress fail | Giới hạn claim vào dải đã thử; không tăng range hoặc gọi stress fail là thiếu generalization toàn mô hình. |
| Chỉ một axis hoặc TRAIN pass | Claim theo axis/engineering memorization; không gọi là 3D generalization. |
| Thiếu bác sĩ/dev hợp lệ | Clinical/cohort endpoint INCONCLUSIVE; giữ output và mẫu số, không lấy thêm test. |
| OOM/runtime ngắt | Cùng fallback batch cho hai arm, seed/RNG và tag mới nếu identity đổi; không ghi đè records. |

## 10. Code/notebook dự kiến khi được triển khai

Chưa tạo các file sau trong lượt lập kế hoạch:

- `rhuh_synthesis/text3d_scenarios.py`: schema/parser/canonicalization, aliases, numerical scenario và seed.
- `rhuh_synthesis/text3d_condition_probe.py`: orchestration, input isolation, đúng/wrong SDF, matched sampling và report; dùng lại `centroid_geometry.py`, `scaffold_conditioning.py`, `localized_wiring.py`, sampler/metrics hiện có.
- Config có version cho lệnh, dải, budget và threshold; không hardcode trong notebook.
- `notebooks/RHUH_GBM_Colab_text3d_displacement.ipynb`: clone SHA/mount approved Drive/check dependency/call function/view/export. Không upload code thủ công, không model/loss/loop trong cell, không cố định GPU metadata.
- Tests fixture có bất đẳng hướng/oblique/flipped RAS-LPS/missing FOV/component nhỏ/empty core/zero/seed replay/schema ambiguity; poison POST để xác nhận inference không đọc target; model one-batch/gradient/reload và metadata NIfTI.

Mỗi run lưu config/schema/git/split hash/checkpoint hash, condition SDF hash, seed, frame/affine, nguồn scaffold, raw + composed MRI và raw mask NIfTI, clipping/FOV/validity, thời gian/VRAM, tất cả failure trace. Source images/curated labels/splits/checkpoints cũ bất biến. Public Git chỉ có code/config/plan/notebook sạch; private points/manifests/MRI/weights ở storage được phép.

Gói báo cáo có một bảng đơn giản mỗi case: PRE thật; R/SDF không dịch; R/SDF dịch từng hướng; MRI/mask sinh hai arm; raw/composed label; lệnh và số mm. PNG/HTML nhúng ảnh/ZIP và NIfTI có affine để mở Slicer. Cấm gọi slab 12 lát là cả volume đã sinh.

## 11. Quyết định và sản phẩm bàn giao

- `GEOMETRY_CONTROL_READY`: compiler + 3D geometry đúng; chưa chứng minh neural generation.
- `BLOCKED_PARENT_REPRESENTATION/TARGET`: phần định lượng vẫn có artifact, neural training chưa được phép đi qua dependency.
- `MECHANISM_SUGGESTIVE`: có phản ứng có hướng nhưng thiếu độ bền/CI/review hoặc thiếu axis.
- `READY_FOR_NEXT_DEVELOPMENT`: qua functional and safety gate trong phạm vi đã thử; không đồng nghĩa clinical PROMOTE, RQ3 utility hay true-outcome prediction.
- `REJECT_CURRENT_WIRING`: lỗi/shortcut/không đọc condition sau kiểm đúng implementation; không bác bỏ mọi MSF/scaffold.
- `INCONCLUSIVE`: mẫu số/độ bất định/nhãn không cho kết luận, không ép thành đạt hoặc không có brain shift.

Sản phẩm vòng đầu là bản kiểm thử text → numeric → SDF, ảnh geometry trên TRAIN, một bảng dependency rõ, rồi mới lượt matched MSF đủ điều kiện. Không làm force field/tissue collapse, không thêm graph, không fit prior PRE-only, không thay thiết kế hình thái cùng lúc.

## 12. Review và trạng thái thực hiện

> #commentfromcodex: 2026-12-05 — Independent skeptic: ≤1 mm thuộc phép dịch template, không thuộc cavity output vì SDF chỉ là envelope. Common F/source fill phải cố định; các kịch bản ngẫu nhiên không được đi với POST target không đổi. Dải y văn không xác lập lực, hướng hay khoảng tin cậy của RHUH. Các điều này đã được giữ trong kế hoạch.

> #commentfromcodex: 2026-12-05 — Final review fixes incorporated before execution: slab 12 lát không thể đánh giá dịch ±10 mm theo S; mọi readout 3D cần full family extent. Mẫu số input-based chung giữ mọi lỗi output là non-pass, primary seed 11 riêng replication. Phân biệt wrong condition trong paired-loss probe với lệnh đối hướng hợp lệ của counterfactual. Đây là sửa kế hoạch trước chạy, không phải kết quả thực nghiệm mới.

Bản soạn ban đầu chỉ đọc tài liệu/code/config và y văn. Review ngày 05/12 bổ sung phép đo clipping CPU độc lập ở §4.4: 27 case, 486 direction rows, 1.458 đối chiếu PASS; không đọc MRI intensity hoặc chạy GPU. Đây chỉ xác minh comment hình học, **chưa hoàn tất P0–P5, chưa thêm module/config/notebook thực thi TEXT3D, chưa đo hiệu quả model text + SDF**. Các kết quả 41 tests/735 checks/75 giây trong CENTROID-PILOT thuộc thí nghiệm trước, không được ghi thành validation của card này. Bước tiếp nhỏ nhất là review/khóa card rồi hiện thực P0/P1; training phải giải quyết dependency P2 trước.

> #commentfromcodex: 2026-12-05 — Revision sau nhận xét bên ngoài: nhận feasibility-per-ray, dependency p/ID3, sampler gate, canonical hashes, MRI-side diagnostics và equal-patient/exact statistics. Không nhận tự động hạ 1.5–2 mm, union R như lời giải target, POST-only shift augmentation như cặp thật, mask 981/image 501 như API hiện hữu, hay kết luận “H12 sẽ luôn rỗng”. Đây là sửa **đề xuất plan**, chưa phê duyệt/triển khai thay model, targets, sampler hoặc gate parent. PRE-only geometry DEV đã xem cho protocol feasibility; không dùng output DEV/test để chọn recipe.

## 13. Citation ledger cho phần biên độ

Các bài sau cung cấp số đo/timing, không cung cấp MRI–mask target, graph hay weights cho MSF. Không tái lập thuật toán cơ học của chúng; status của cách dùng là **conceptual adaptation of amplitude scale**. Điểm đo mô tương ứng và điều kiện intraoperative/postoperative của nguồn không trở thành input khả dụng PRE-only của ta.

1. Dumpuri P., Thompson R.C., Cao A., Ding S., Garg I., Dawant B.M., Miga M.I. *A fast and efficient method to compensate for brain shift for tumor resection therapies measured between preoperative and postoperative tomograms.* IEEE TBME 57(6):1285–1296, 2010. DOI 10.1109/TBME.2009.2039643. Giám sát/validation bằng mốc mô tương ứng; dùng ở đây chỉ cho thang PRE–POST sớm.
2. Chen I., Coffey A.M., Ding S., Dumpuri P., Dawant B.M., Thompson R.C., Miga M.I. *Intraoperative Brain Shift Compensation: Accounting for Dural Septa.* IEEE TBME 58(3):499–508, 2011. DOI 10.1109/TBME.2010.2093896. Table II và discussion về POST ngày 1–2; nhóm POST trùng nguồn trước, không gộp như cohort mới.
3. Nimsky C., Ganslandt O., Cerny S., Hastreiter P., Greiner G., Fahlbusch R. *Quantification of, visualization of, and compensation for brain shift using intraoperative magnetic resonance imaging.* Neurosurgery 47(5):1070–1079, 2000. DOI 10.1097/00006123-200011000-00008. Chỉ hỗ trợ upper stress scale intraoperative, không phải cavity-anchor prior.
4. Trantakis C., Tittgemeyer M., Schneider J.P., Lindner D., Winkler D., Strauss G., Meixensberger J. *Investigation of time-dependency of intracranial brain shift and its relation to the extent of tumor removal using intra-operative MRI.* Neurological Research 25(1):9–12, 2003. DOI 10.1179/016164103101200923. Serial intraoperative MRI, n=6; chỉ hỗ trợ mức stress 25 mm.

## 14. Implementation P0/P1 — 05/12/2026

> #commentfromcodex: 2026-12-05 — Theo yêu cầu “bắt đầu triển khai kế hoạch”, đã code phần có thể kiểm chứng độc lập với gate target/codec còn đóng. Đây là hiện thực P0/P1, không phải thông báo model đã học hoặc parent gate đã đạt.

- `text3d_scenarios.py`: compiler text/schema hạn chế, xác minh mâu thuẫn, hướng/mm, seed exact/range; canonical CLIP prompts chỉ giữ ngữ nghĩa A1.
- `text3d_geometry.py`: giữ hình voxel K, q1, dịch RAS, full-template clip, SDF 3D→latent, common F/source/crop/U, kiểm negative support/collision và cặp khả thi. Padded dilation được tính trước frame clipping; đúng 5% được chấp nhận.
- `text3d_target_audit.py`: kiểm anchor private gắn đúng source hash, coverage toàn ID3/C_ref và xung đột p bị giới hạn K+2 mm. Thiếu anchor vẫn báo số đếm/coverage quanh K gốc; không tự tạo delta_train. Geometry hợp lệ không mở gate training.
- `text3d_probe.py`/`text3d_figures.py`: chạy frozen accepted TRAIN, P0 trước MRI, lưu từng attempted case/error, NIfTI có affine/mm, latent SDF, CSV, ảnh ba mặt phẳng cùng tọa độ, HTML nhúng ảnh và ZIP. Không đọc POST để dựng condition; official POST label chỉ đọc trong audit TRAIN riêng.
- Config `EXP-2026-014-A1-TEXT3D-PILOT.json` đóng băng phạm vi P0/P1. Notebook `RHUH_GBM_Colab_text3d_displacement.ipynb` clone commit backend, cài dependency CPU, mount/đồng bộ Drive qua API và xác nhận MD5. Không metadata GPU cố định, không upload mã Python thủ công. Có `COMMAND_TEXT` thật để xuất condition `requested`.
- Lượt đầu có thể để anchors/reference run là None: geometry vẫn chạy, dependencies được báo; template anchor có centre/uncertainty=null, chưa phải annotation. Chỉ điền từ POST TRAIN theo protocol kỹ sư, lưu private JSON mới và RUN_TAG mới. Không tự dùng điểm legacy hoặc nhãn bác sĩ reference-only.
- Kiểm thử local trên synthetic fixtures/phantoms: **164 focused tests PASS**, gồm 34 regression centroid hiện có; Ruff PASS sau sắp xếp imports. Kiểm NIfTI readback/affine/mm, HTML nhúng PNG, ZIP CRC/hash, fresh-run refusal, poisoned POST, exact clip boundary và mock Drive wiring. Hình phantom đã xem trực tiếp.
- **Chưa chạy cohort thật bằng code mới, chưa chạy Colab/live Drive, VAE/UNet, training, inference hoặc DEV/test.** P2–P5 chưa có executable implementation trong notebook này. Parent target/representation amendment và sampler preflight vẫn phải được thực hiện trước neural phases.

Bước kế tiếp: người nghiên cứu chạy notebook CPU đủ24 TRAIN trên Colab, gửi lại report/CSV; hoàn thiện anchor/target audit và quyết định amendment target/representation dựa trên bằng chứng. Không ghép delta ngẫu nhiên vào POST target không đổi để mở training.


## 15. P1 target audit and engineer anchor protocol — 05/12/2026

> #commentfromcodex: 2026-12-05 — Người nghiên cứu yêu cầu “hoàn thành P1” sau khi đọc run text3d_cpu_r1. Tiếp tục audit24TRAIN bằng frozenp đã có và đặt điểm kỹ sư từ ảnh POST. Không sửa target/codec, không mở P2/P3 hoặc tự nhập điểm legacy. Các tiêu chí dưới đây khóa trước khi đặt điểm/chấm coverage mới.

- Hypothesis kỹ thuật: điều kiện đặt theo một điểm đại diện POST có thể kiểm tương thích với supervision hiện có; null là p bị cắt theo PRE hoặc ID3/support khiến R dịch không khớp. Baseline giữ R tại PRE; coverage dùng đầy đủ ID3/C_ref, biên5mm/clip5% giữ nguyên.
- Nguồn geometry: run tải về text3d_cpu_r1 đã có hash xác minh. Chỉ đọc frozen accepted24TRAIN exports, split/policy nguyên bản; kiểm exactNPZhash với run. Sourcep từ cpu_preflight_20261203_r1, kiểm sourceaudit/config/alias và maskstatistics trước khi dùng; không tạo p mới.
- Point protocolv1: ảnh POST T1ce registered thật, cùng frame RAS-mm. Dùng PREcore chỉ làm localizer để mở cửa sổ xem; **không xem p/C_ref, coverage outcome, nhãn rET hay điểm T03/T12 cũ** khi đặt. Xem stack axial/coronal/sagittal sạch tại offset−24..+24mm, bước6mm, và contextPRE/POST. FOV không quan sát được hiển thị riêng.
- Điểm là vị trí đại diện trung tâm của resectionbed nhìn được ở cả3mặt, có thể gồm phần đen/xám trong bed; không tuyên bố centroid thể tích hoặc mô học. Không được dùng darkestvoxel/centroidp để suy điểm. Nếu không phân biệt được bed với cấu trúc khác hoặc nhiều compartment mơ hồ, lưu UNCERTAIN với lý do và để targetrowNA; không tự vẽ fullcavitytruth.
- Provenance bắt buộc engineer_approximate, sourceNPZhash, evidencePNGhash, uncertainty_mm≥4 cho độ phân giải stack/đánh giá kỹ sư. Đây là engineeringuncertainty, không phải CI được hiệu chuẩn lâm sàng. Điểm đã chốt không thay theo coverage.
- Repeat subset định trước T03,T08,T10,T12,T15,T16: một reviewerđộc lập đặt điểm trên cùng ảnh sạch, không biết điểmprimary. Ghi cảhai điểm và khoảng cách. Khoảng cách>6mm hoặc mộtreviewerUNCERTAIN => REQUIRES_ANCHOR_REVIEW, không tự lấy trung bình hay điều chỉnh để coverage đẹp. Chỉđược cập nhật pointversion mới trước khi scoring và có lý do ảnh.
- Kiểm lại điểmprimary qua3mặt cắt đi qua đúngtọađộ trước khi khóa anchorsmanifest. Targetaudit riêng táidùng commonF/affineNIfTI đãlưu; không đo lại sweep hoặc dùng POST làm inferencecondition. Báo audit_complete riêng data_ready; hoàn tất audit có thể kết thúc bằng TARGET_INCOMPATIBLE/UNCERTAIN, không tự đổi threshold để gọiP1PASS.
- Sản phẩm: anchorsprivateversioned, ảnhbằngchứng, targetCSV/report24rows, binding/hashes và independentverification. P2 vẫn đòi target/representationamendment và samplerpreflight theo§5.3–5.4.


> #commentfromcodex: 2026-12-05 - P1 anchor protocol deviation recorded before target scoring: no fresh no-context reader could be allocated. Repeat placement uses an existing agent with primary coordinates hidden, but inherited project/image context remains; this is an engineering reread, not formal clinical blinding or independent clinical validation. Primary proposals are immutable before repeat integration. The predefined disagreement rule is retained: T16 primary-repeat distance 8.246 mm exceeds 6 mm, so its anchor remains REQUIRES_ANCHOR_REVIEW/NA without averaging. This records uncertainty rather than authorizing a target change.


## 16. P1 completed audit — 05/12/2026

> #commentfromcodex: 2026-12-05 — **Measured finding, not a target amendment or training approval.** Đã hoàn tất audit `text3d_p1_20261205_r1` trên đủ24 accepted TRAIN, tái dùng geometry từ Colab `text3d_cpu_r1`. Code thực chạy `54fb9684485160bd389b4f2dddbbe1df33bf707f`; CPU203.01s. P1 audit_complete=True, data_ready=False, training_enabled=False. P2–P5 chưa chạy.

| Hạng mục | Kết quả / mẫu số |
|---|---|
| Downloaded geometry nguồn | Manifest514files đã khớp; 24/24 source exports/split/policy có binding |
| Frozen weak p | 24/24 khớp array hashes của r2 audit và CREF identity; fingerprint/alias khớp; không tái tạo p |
| Engineer anchors | 18/24 usable; 5UNCERTAIN(T03,T07,T08,T09,T24); 1REQUIRES_ANCHOR_REVIEW(T16) |
| Repeat6 | T03/T08 đềuUNCERTAIN; T10=3.162mm,T12=1.732mm,T15=3.317mm; T16=8.246mm vượt6mm, giữNA |
| Qua các kiểm tra hợp đồng target yếu cũ | 5/24: T05,T11,T18,T20,T22; cả5 không có ID3/rET thật |
| Weak C_ref không nằm hết trong R đã dịch | 13/18 ca có anchor usable (13/24 attempted); flags không loại trừ nhau |
| rET | 7ca ID3dương: 3NA(T08,T09,T16); trong4ca đo được, T02/T12/T19 giữ100%, T13=0/763voxels |
| F/U đã lưu | T13 có1881voxelR ngoàiF; 18/18 R đo được đều trongU. Không nới F/U |
| Clipping template | 18/18 đo được đều≤5%; giữ5% như cũ |
| Old search diagnostic | 16/18 có phần template mới ngoài PREcore+2mm chỉ có supervision cavity bằng0; đây là warning, không phải cavity GT |
| Verification | 174focused/regression tests PASS20.94s; RuffPASS. Independent direct-voxel/physical-ball verifier4058checks PASS22.93s, zero mismatch; private delivery137checks PASS |

> #commentfromcodex: 2026-12-05 — **CORRECTION sau phản biện của người nghiên cứu: C_ref cũ là một phần vấn đề cần sửa.** p bị giới hạn theo PRE nên containment100% sau dịch không được dùng làm chuẩn đúng/sai giải phẫu của scaffold, không được chỉnh anchor/R để ép bao p. Tiêu chí này chỉ đo việc condition mới còn khớp target yếu cũ hay không. Trước kia C_ref nằm trongK+2 và được kiểm trongK+5 là invariant nguồn/lưới; đem invariant đó áp choRđãdịch không tạo ra chuẩn cavity độc lập. Giữ nguyên số đo của run đã khóa, nhưng rút cách diễn giải “chỉ5/24ca sẵn sàng” hoặc dùng nó để bác bỏ hướng dịch. Thiết kế mới phải xử lý/thay supervision bị giới hạn PRE; việc bỏ một check không tự làm nhãn cũ đúng. Chưa có bằng chứng đủ để coi C_ref là full cavityGT.


> #commentfromcodex: 2026-12-05 — **Interpretation and limitation.** Coverage là tỷ lệ voxel reference nằm trong R, không phải Dice/độ đúng cavity. Ngưỡng100%C_ref rất nghiêm: T12 còn217/220(98.64%), chỉ thiếu3voxel; ID3 vẫn296/296. Vì vậy 5/24 không có nghĩa19ảnh kém hoặc19nhãn thật sai. Điểm là đại diện resectionbed do kỹ sư đọc, uncertainty4–6mm không phải CI; có thể khác centroid thể tích. Các độ dời là khoảng cách PRE-core centroid→điểm POST đại diện, chưa phải tissue correspondence, trường brain shift hoặc prior PRE-only. Không điều chỉnh điểm theo coverage đã chấm.

Baseline R tại PRE giữ≥95%ID3 ở7/7ca dương và chứa100%C_ref ở24/24. C_ref cũ bị giới hạn quanhPRE(+2mm, cộng foreground/nhãnfilter) nên không xác nhận fullRC. Warning supervision bằng0 ngoài vùng đó không tự chứng minh những voxel ấy phải là cavity: R vẫn là vùng dự kiến can thiệp. T13 cho thấy dịch nguyênK để đặt bed có thể không giữ được residual/F cũ; không tự đổi điểm hay nới vùng để ép tương thích.

Sản phẩm private (giữ ngoài Git): `data/RHUH-GBM/qc/text3d_p1_20261205_r1/` có identity/per-case/targets.csv/report/hashes; anchors và ảnh exact-plane ở `text3d_p1_anchor_review_20261205_r1`; verification ở `text3d_p1_20261205_r1_verification`; bản dễ đọc và HTML nhúng đủ24ảnh ở `text3d_p1_20261205_r1_delivery/` (`INTERPRETATION_vi.md`, `REVIEW_vi.md`, `table_readable.csv`, `gallery_standalone.html`). Run geometry, ảnh/nhãn/p/split/checkpoints cũ không đổi; notebook Colab đã lưu output không bị sửa.

> #commentfromcodex: 2026-12-05 — **Next smallest step / proposal only.** P1 đã đóng phần đo, kết quả `P1_AUDIT_COMPLETE_TARGET_NOT_READY`. Cần amendment target/representation theo§5.3 và review anchorT16 vì đây là positive-case đã khóa choP2. Phân biệt fullRC supervision với weakpPRE-limited; giữ báo coverage liên tục, toàn bộ ID3 và giới hạnF/U. Không tự hạ100%, đổi cặpT16/T15 hay lấy5ca âm làm cohortmới. Sau khi dependency được giải quyết mới chạy preflight MSF theo§5.4; audit này chưa đánh giá chất lượng sinh MRI.

Chạy lại audit bằng module (tag output mới, dữ liệu/points private gắn đúng hash):

```bash
python -m scripts.text3d_p1_audit --run-cpu-path <saved_cpu_run> --dataset-root <EXP-2026-001> --reference-run <cpu_preflight_20261203_r1> --anchors-path <anchors_train_v1.json> --output-dir <fresh_p1_run>
```

Code và CLI ở nhánh `codex/geometry-signal`; mọi logic audit nằm trong `.py`. Không cần chạy lại sweep19conditions để hoàn tất target audit. Local tests vẫn ignore theo yêu cầu của người nghiên cứu; archive+JUnit+hashes lưu private dưới `data/_runtime/text3d_p1_*20261205*`.


## 17. Sửa cách diễn giải: C_ref cũ không phải chuẩn để chấm scaffold — 05/12/2026

> #commentfromcodex: 2026-12-05 — **Sửa nhận định khoa học; không đổi run hoặc phê duyệt training mới.** Người nghiên cứu chỉ ra rằng giới hạn vị trí của C_ref cũ chính là vấn đề cần sửa. Phản biện này đúng: không dùng một reference bị cắt quanh PRE để buộc phương pháp sửa phải quay về reference đó. Rút cách diễn giải “chỉ 5/24 ca sẵn sàng”. Con số đã đo có nghĩa **5/24 ca qua các kiểm tra hợp đồng target yếu cũ (5/18 ca có điểm dùng được)**; nó chưa đánh giá độ đúng scaffold, nhãn cavity hoặc khả năng học của mô hình. Tên field trong JSON cũ được giữ để tái lập, nhưng báo cáo phải giải thích đúng nghĩa.

- **Phân biệt hai đối tượng.** `C_ref_old = (p_old >= 0.5)` là tham chiếu yếu cũ, được giữ nguyên trong P1. `R0` là lõi u PRE nới 5 mm và giao support PRE; `R_delta` là vùng can thiệp theo template PRE đã dịch, nới 5 mm và giao support. P1 chưa tạo hoặc dịch C_ref mới. R không phải nhãn cavity đầy đủ.
- **Vì sao reference cũ có thể thiếu.** Code lịch sử `cavity_targets.py` ghi rõ `rule_derived`, không phải ground truth. Nó chỉ chấm trong lõi PRE (IDs 1/3) nới 2 mm, giao các vùng hợp lệ và nhãn POST bằng 0; ngoài đó p bằng 0. Điểm T1/T2 chưa được hiệu chuẩn thành xác suất cavity. Phần khoang thật ngoài vùng tìm kiếm không thể xuất hiện trong p.
- **Giới hạn của số đo.** 13/18 ca có ít nhất một voxel C_ref cũ nằm ngoài R đã dịch. Đây là **không đạt phép bao trọn theo hợp đồng cũ**, chưa chứng minh hình học sai, mô hình không thể học hoặc bên nào đúng. Mask stream còn có miền U; R là điều kiện vùng can thiệp. T12 thiếu 3 voxel và T13 thiếu 1.962 voxel cần được trình bày riêng về mức độ.
- **Tránh vòng lặp.** R0 chứa toàn bộ C_ref cũ ở 24/24 ca phần lớn do cách dựng reference. Kết quả đó không chứng minh R0 mô tả khoang mổ tốt hơn. Không chỉnh điểm hoặc hình học để tăng overlap với p cũ; dùng p cũ làm đối chứng để quan sát bias và sửa supervision.
- **Đánh giá đúng mục tiêu.** Tách việc hình học thực hiện đúng lệnh; vùng can thiệp khả thi từ PRE; đối chiếu vùng mổ độc lập trên POST TRAIN có ghi bất định; nhãn rET thật đã QC; và sự tương ứng MRI–mask sau sinh. Chưa có reference độc lập đáng tin cho toàn cavity thì ghi “chưa xác minh”, không thay bằng C_ref cũ để tuyên bố đạt/trượt lâm sàng.
- **Bước tiếp.** Sửa hợp đồng supervision cavity theo mục tiêu mới và kiểm tra representation tương ứng. Không buộc R mới chứa 100% p cũ để được nghiên cứu tiếp. Đồng thời, bỏ một check không tự làm target cũ hoặc scaffold mới đúng; thay target/loss/recipe cần amendment trước run mới. P2 chưa chạy, không xóa hoặc đổi số của run cũ.

Ảnh bổ sung ở `data/RHUH-GBM/qc/text3d_p1_overlays_20261205_r1/`: POST thật sạch, C_ref cũ riêng, R0/R_delta và các voxel C_ref cũ bị rơi trên cùng tọa độ. Có lát đi qua voxel bị rơi để thấy được ba voxel của T12. Ảnh minh họa phép đo đã khóa; không tạo ground truth hoặc chỉnh lại điểm. Gallery chỉ hiển thị điểm trước đây thiếu bằng chứng trực quan cho nhận định containment.


## 18. Phân biệt điều khiển theo lệnh và prior theo bệnh nhân — 05/12/2026

> #commentfromcodex: 2026-12-05 — **Đính chính phạm vi P1, không đổi số đo hoặc thực hiện training mới.** Người nghiên cứu chỉ ra rằng minh họa điều khiển không đồng nghĩa đã tổng quát hóa quy luật dịch chuyển cho từng ca. Nhận xét đúng; rút mọi cách diễn giải từ P1 thành kết luận bệnh nhân không đủ điều kiện.

| Câu hỏi | Trạng thái thực tế |
|---|---|
| Text/schema đã cho có được chuyển đúng thành delta và R/SDF không? | Đã kiểm CPU. Đây là bộ dựng điều kiện có quy tắc, không phải CLIP tự học mm. |
| MSF có sinh MRI và mask đáp ứng điều kiện đó không? | Chưa chạy P2–P5; chưa có bằng chứng neural control từ lượt này. |
| Chỉ có PRE, hệ thống có tự chọn được hướng và biên độ hợp lý cho bệnh nhân mới không? | Chưa triển khai/học/đánh giá prior đó. Đây là câu hỏi riêng, theo§1. |

Cohort vẫn là 24 accepted TRAIN với split/policy đã khóa. CPU report ghi intended/selected/completed/geometry_ready đều24 và errors0. Không có quyết định loại thêm bệnh nhân do P1. Kết quả “5/24” chỉ là các check hợp đồng target cũ theo§17, không phải số ca dùng được cho mọi thí nghiệm.

Phân biệt đơn vị của nhận định:

- **Lệnh cụ thể:** ví dụ +6mm theo S bị clipping ở T03/T10/T11 theo support và quy tắc hiện tại. Ghi lệnh đó không hợp lệ trong cấu hình này; không suy ra toàn bệnh nhân không dùng được. Giữ các lệnh khả thi khác và toàn bộ ca trong report.
- **Phân tích cụ thể:** sáu điểm TRAIN chưa chắc khiến delta_train theo cách đặt điểm đó chưa đo được. Không biến NA của phép đo thành loại ca khỏi thí nghiệm hình học hoặc suy luận kịch bản.
- **Cặp train có supervision:** khi dùng POST thật làm target, condition đi cùng phải có định nghĩa phù hợp với target và provenance rõ. Đây là yêu cầu của cặp train; không biến mọi kịch bản giả định khác outcome thật thành sai.
- **Suy luận giả định:** người dùng chọn lệnh, mô hình cần thể hiện đúng lệnh và giữ anatomy theo giới hạn đã khai báo. Không yêu cầu nó tái tạo outcome thực tế đã xảy ra. Prior PRE-only chưa có không làm bài toán điều khiển theo lệnh mất ý nghĩa.

Bước neural tiếp theo của pilot là kiểm MSF đáp ứng các điều kiện được cung cấp; học prior bệnh nhân không phải điều kiện phải hoàn tất trước phép thử này. Vấn đề supervision/representation được giải quyết theo đúng vai trò của nó, không dùng phép khớp C_ref cũ hoặc độ giống outcome thật để đánh tráo thành đánh giá generalization theo bệnh nhân.

Bản giải thích thay thế cho cách đọc báo cáo cũ: `data/RHUH-GBM/qc/text3d_p1_20261205_r1_delivery/INTERPRETATION_vi_r2.md`. Bản v1 và các record đo được giữ nguyên để truy vết.


## 19. P2: dùng text để sinh kịch bản hợp lý, không tái hiện outcome thật — 05/12/2026

> #commentfromcodex: 2026-12-05 — **Chỉ đạo mới của người nghiên cứu:** chuyển sang P2 sinh ảnh, tập trung tính chân thực và cách dùng text; không mở nhánh học prior theo bệnh nhân ở bước này. P1 đã kiểm tác động lên hình học/SDF. P2 sẽ kiểm tác động lên MRI và mask qua neural model; không gọi kiểm tra hình học là bằng chứng MSF đã đáp ứng. Mục này làm rõ chính sách text và phạm vi P2 trước khi ghép runner; chưa phải kết quả train/generate.

### 19.1 Hai vai trò dữ liệu, một mục tiêu sinh

| Khi nào | Chọn điều kiện thế nào? | POST được phép dùng thế nào? |
|---|---|---|
| Học trên cặp TRAIN thật | Dùng mô tả thực tế và điểm/độ dời đại diện được đo từ chính ca TRAIN, ghi provenance và bất định. Không gán lệnh ngẫu nhiên khác nhau cho cùng target thật rồi kỳ vọng model học vị trí. | Supervision TRAIN cho quan hệ điều kiện–appearance. Không gọi là predictor PRE-only, không coi điểm là chuyển động mô đo được. |
| Sinh và kiểm điều khiển | Dùng kịch bản người dùng cung cấp. Thử thang chung 0/3/6/10 mm trong các hướng RAS rõ ràng; kiểm hình học từ PRE của ca đó. Không chọn hướng/mức để tăng giống POST thật. | POST của ca query không được dùng để chọn câu lệnh, vector, vùng sửa hoặc seed. Nếu là TRAIN diagnostic, POST có thể xem riêng để hiểu appearance, không dùng làm outcome bắt buộc cho counterfactual. |

Thang 0/3/6/10 mm là liều thử kỹ thuật đã có trong card, tham khảo thang biên độ y văn. Nó không phải khoảng tin cậy, phân phối độ dời thật hoặc lời tiên đoán tự nhiên cho mọi bệnh nhân. Hình dạng/vị trí nền của scaffold vẫn lấy từ PRE riêng của ca. Giới hạn support áp cho từng lệnh, không loại cả bệnh nhân. Trước tiên dùng mức cố định để tách tác động điều kiện khỏi RNG; mode lấy mẫu trong khoảng đã khai báo chỉ dùng sau kiểm tra cơ bản.

### 19.2 Text đi vào model thế nào?

Dùng template factual ngắn như đã duyệt, không VLM/caption dài trong P2:

- CLIP nhận ngữ nghĩa: T1ce hậu phẫu, cavity, và có/không rET. Prompt image và mask dùng đúng template A1 hiện có.
- Hướng và số mm được compiler chuyển thành vector RAS rồi SDF 3D của scaffold PRE đã dịch. Không yêu cầu CLIP tự hiểu hoặc hiệu chuẩn mm.
- Ví dụ lệnh `dịch lên trên 6 mm, không rET` cho vector `[0,0,6]`; CLIP nhận `Postoperative contrast-enhanced T1-weighted brain MRI. Resection cavity. Residual enhancing tumor in this volume: absent.`
- Khi so 0/3/6/10 mm trong một ca, giữ rET flag, q, source/fill, F/crop/full-z và seed giống nhau theo family. Không cùng lúc đổi caption, mức rET và hình thái rồi quy mọi thay đổi cho độ dịch.
- Chưa dùng mô tả cần anatomy chưa được xác định, như “về phía não thất”; dùng hướng RAS rõ ràng. Số đo TRAIN không tự biến thành prior cho bệnh nhân PRE-only mới.

### 19.3 Lượt neural P2 cần chứng minh gì?

Giữ preflight nhỏ theo§5.4: hai TRAIN diagnostic đã chọn, H11/H12 từ cùng K1, train ngắn ghép cặp trước khi đọc phản ứng SDF, rồi sinh đủ dải z bằng sampler thật trên Colab. Không lấy H12 mới zero-init và chưa học kênh SDF để bác bỏ khả năng điều khiển. Runner cần ghép API hiện có; không gọi `run_d2` cũ nguyên trạng vì nó chỉ overfit H12 và dùng các scenario scale cũ.

Đọc MRI sạch trước, rồi overlay mask: ảnh có appearance hậu phẫu hợp lý, giữ nhận dạng/anatomy ngoài vùng được phép, có tính liên tục 3D và MRI–mask tương ứng; xem thay lệnh có đổi đúng vùng cần đổi không. Độ giống outcome POST thật của cùng bệnh nhân không phải mục tiêu chính; một outcome là một ví dụ trong nhiều kịch bản có thể sinh. Điểm tái tạo paired nếu báo phải để riêng, không dùng nó phủ quyết một kịch bản khác đã khai báo.

C_ref cũ vẫn là reference yếu cần sửa theo§17, không là chuẩn ép geometry hoặc xác nhận full cavity đúng. Chính sách text này không âm thầm đổi target/loss/codec: recipe supervision của lượt neural phải được ghi tường minh cùng run. Không dùng prior PRE-only còn thiếu để hoãn phép thử điều khiển theo lệnh. Notebook GPU chỉ điều phối gọi hàm Python; người nghiên cứu tự chọn accelerator. Chưa có run neural P2 được thực hiện trong lượt chốt text này.


## 20. Main GPU run thay cho overfit riêng — 05/12/2026

> #commentfromcodex: 2026-12-05 — **Yêu cầu mới của người nghiên cứu thay bước overfit 100 update riêng:** dựng notebook để người nghiên cứu chạy Colab GPU, đi thẳng vào lượt train/generate chính. Dùng ngân sách main đã có: H11/H12 mỗi arm 500 update trên cùng 24 TRAIN và cùng draws, checkpoint 250/500, rồi sinh MRI/mask 3D. Kiểm finite/shape/gradient/parity tích hợp lúc khởi động không cập nhật optimizer; không phải một thí nghiệm overfit hoặc gate C_ref mới. Không tự chạy GPU local.

- Giữ 24 accepted TRAIN và split/policy. Dùng 19 điểm primary đã khóa trước coverage làm điều kiện TRAIN yếu, gồm T16 với ghi rõ bất đồng 8,246 mm. Không tuyên bố T16 đã được xác nhận. Năm ca chưa có điểm vẫn tham gia cả hai arm với kênh SDF bằng 0 làm sentinel thiếu điều kiện, khác SDF của delta 0. Không bịa độ dịch hoặc loại cả ca.
- MRI POST thật là target appearance. Mask teacher K1 từ p yếu được giữ làm **baseline thăm dò**, chưa phải full cavity GT và chưa sửa bias của teacher. Không dùng containment 100% để ép R hoặc từ chối bệnh nhân. Mask kém chưa tách được lỗi condition khỏi lỗi teacher. Không âm thầm thêm nhãn hoặc đổi loss để giả vờ đã sửa target.
- SDF TRAIN dùng điểm và crop PRE riêng; báo phần support/crop bị mất, không chỉnh geometry theo p để ép khớp. Cả hai arm học cùng target/crop. Điểm POST chỉ phục vụ TRAIN, không trở thành predictor PRE-only.
- Sinh trực tiếp trên T16/T15, seed 11, q1: `zero` và `requested`. Ô `COMMAND_TEXTS` trong notebook là lệnh thật, compiler đọc hướng/mm/rET trước khi load model. Mặc định +10S, T16 có rET và T15 không rET; user có thể khai báo lệnh khác trong 0–10 mm. Zero/requested cùng flag, source, F/crop/full-z và noise. Family PRE chứa ladder 3/6/10 mm cộng requested trước khi sinh; không dùng POST query để chọn lệnh. Lệnh vượt support được ghi riêng, không loại bệnh nhân.
- Cùng K1 đã lưu; H12 thêm cột SDF zero-init rồi học 500 update. VAE/CLIP frozen; DDIM t501, rho .9 theo recipe hiện có. Không thêm graph/VLM/prior/loss mới hoặc tự fallback981 theo ảnh xấu. Hai arm lấy mẫu giống nhau; báo hash draws/exposure và batch inference thực dùng.
- Lưu compact weights 250/500 lên Drive, full optimizer/resume state và feature cache chỉ local. Output có MRI/mask NIfTI với affine, ảnh sạch/overlay, gallery nhúng và provenance. User tự chọn GPU, không đóng metadata G4/A100.
- Mọi logic ở Python. Notebook chỉ clone commit, cài môi trường, mount/auth Drive, nạp private bundle và gọi hàm. ZIP riêng khoảng 4,13 MiB gồm điểm/p đã có, không có MRI/weights/Python và không được đưa lên Git. Đọc từ Drive nếu đã có; nếu chưa, user chọn ZIP một lần trong Colab.

Recipe `text3d-main-gpu-v1` được ghi trước implementation. Phiên Codex không có kết nối trực tiếp với Colab; user bấm Run all. Chuẩn bị notebook chưa phải kết quả train/generate.

## 21. GPU notebook implementation handoff — 05/12/2026

> #commentfromcodex: 2026-12-05 — **Đã hiện thực, chưa chạy GPU.** `text3d_gpu_data.py` xây cache TRAIN có provenance; `text3d_gpu_run.py` chạy 500 update/arm và sampler thật; `text3d_gpu_launch.py` load model, K1 và đồng bộ Drive. Notebook `RHUH_GBM_Colab_text3d_gpu.ipynb` chỉ điều phối, có lệnh text thật và tự đọc ZIP từ Drive hoặc chọn file private. Không thay notebook cũ đã có kết quả.

Kiểm thử thực chạy: **42 CPU tests PASS (13,69 s)** với CUDA bị tắt, gồm dummy encoder cache đủ 24 ca trên grid 512, sentinel missing, nguồn/ZIP tamper, mock đúng 500 update và 10.000 draws/arm, checkpoints 250/500, thư mục preflight rỗng, parity TF32-off, lệnh thay hướng/mm thực sự đổi SDF, generation PRE-only, raw/composed NIfTI readback và mock launcher/Drive. Ruff PASS; notebook không có output, định nghĩa model/train loop hay metadata loại GPU. ZIP private có 285 kiểm tra nguồn/hash PASS và production loader smoke PASS.

Giới hạn: các tests dùng model giả/CPU, không phải huấn luyện model thật. Local tests dùng torch 2.11 và diffusers 0.27.2; Colab cài đúng package list GPU hiện có của dự án (diffusers 0.40.0, transformers 5.17.0). Live Colab/model download/GPU throughput/VRAM và chất lượng ảnh **chưa được xác minh**. Không có clinical acceptance hoặc prior theo bệnh nhân từ lượt bàn giao code này.


## 22. K1 hash compatibility repair ? 05/12/2026

> #commentfromcodex: 2026-12-05 ? **Measured implementation defect; no research recipe change.** Colab stopped before loading/training the model because the new launcher compared K1 canonical-JSON hashes with bundle raw-file hashes. A fixture using the original `e_series.make_lineage` reproduces the same rejection. The previous mock used identical hash conventions and missed it.

The repair first verifies original split/policy bytes against the private bundle and frozen config, then derives canonical JSON hashes from those exact documents for K1. Exact patient-to-export mapping, TRAIN membership, no LUMIERE, lineage digest, step and binary weights remain checked. Do not bypass provenance checks, change the private bundle or rewrite historical K1 records.

Verification: 52 focused CPU tests PASS (21.61 s), including valid original-producer lineage and negative tamper/membership controls; Ruff PASS. Schema replay with the actual frozen split/policy and 24 source identities PASS. The saved K1 record was not available locally; this is producer/schema replay, not a real checkpoint/GPU run. Training, targets, clinical claims and budgets are unchanged.


## 23. Vendored UNet checkpoint API compatibility ? 05/12/2026

> #commentfromcodex: 2026-12-05 ? **Measured integration defect; no scientific recipe change.** Modern Diffusers calls `_set_gradient_checkpointing(enable=True, ...)`; the vendored UNet exposes the legacy `(module, value=False)` hook. Earlier fake-model tests on the older local stack did not cover this boundary. The runner now chooses the legacy hook by signature, traverses every nested block, verifies all checkpoint flags and records its mode. Native APIs and unrelated errors retain their original behavior; checkpointing is not disabled to hide the error.

Verification uses a separately installed exact notebook stack: Diffusers 0.40.0 and Transformers 5.17.0. Combined **59 CPU tests PASS (13.64 s)**; Ruff PASS. Actual small random-weight 11/12-channel vendored UNets reproduce the original error before the adapter; afterward each enables 9 flags and backpropagates through 4 JCA processors with 240 finite gradient tensors. Checkpoint on/off loss and maximum gradient differences are both 0 in these fixtures. This supports implementation compatibility, not synthesis quality or a research effect.

The actual Colab Python 3.13/full checkpoint/GPU500-update run remains unverified here. No split, target, private ZIP, weights, architecture, loss or budget was changed; preserve failed records and run under a new tag. API reference: [Diffusers ModelMixin](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/modeling_utils.py).


## 24. Low-I/O Drive publishing - 05/12/2026

> #commentfromcodex: 2026-12-05 - **Approved operational change requested by the researcher before implementation.** Repeated rateLimitExceeded/timeouts motivate reducing requests, not changing model versions or the research recipe. Skip TEXT3D quota/probe preflight entirely; do not query Drive capacity. Share session-scoped complete directory inventories across output and K1 reads, with pagination. Reuse upload-response MD5 instead of redundant per-file metadata queries.

Publish only the changed group supplied by the runner, plus pending failed files; retain old no-argument sync for existing callers. Group generated outputs per patient/arm. Final confirmation refreshes each relevant directory once per verification round and still requires authoritative matching MD5 for every local output. Fresh-run refusal remains a fresh leaf check for an existing destination. No private cache/resume file or path outside the output root may be uploaded. Failed uploads remain local/pending and do not stop model training.

Hypothesis: repeated metadata calls fall substantially versus the current whole-tree sync; null is no reduction or stale metadata causing a false success. Verify with a counting fake Drive service: unchanged sync makes zero network requests, grouped fetch lists a folder once per page, changed logs update the same ID, pending failures retry, malformed MD5 fails, final refresh detects remote changes, and existing run data remains protected. Count and report actual calls; no claim of a live Drive quota fix before the user runs it. Training data, targets, splits, model, seeds and budgets remain unchanged.


> #commentfromcodex: 2026-12-05 - **Implementation evidence for §24.** `drive_api.py` now provides session/account-scoped `DriveInventory`, selective `sync(paths)`, pending retries and fresh final confirmation; `text3d_gpu_launch.py` shares the inventory, skips preflight/quota and forwards changed paths. Generation publishes once per patient/arm. Failure publishing retains partial logs. Legacy explicit preflight returns `free_gib=None` without an account-capacity query.

Verification: **85 focused CPU tests PASS (20.73 s)** with unchanged Diffusers 0.40.0 / Transformers 5.17.0; Ruff PASS. Eighteen Drive tests cover grouped/paginated listings, same-ID updates, metadata/ambiguous-create failures, pending-path revalidation, MD5 mismatch, fresh final reads and existing-run refusal. On the matched 8-group/40-file fake service, metadata listings fell 52→10 and total counted requests 100→58; media uploads remained 40 and all outputs remained identical by MD5. This is a simulated request-count result, not live Drive latency or a promise that rate limits disappear. No GPU run or scientific-performance claim.


## 25. Posthoc r3 readout and clear comparison cell - 06/12/2026

> #commentfromcodex: 2026-12-06 - **Researcher-requested reporting repair, not a new generation/training experiment.** The saved notebook confirms gpu_main_r3/backend6e68c9a completed H11/H12 500updates each and all8 generations; Drive confirmed149files. The renderer shows source/raw/composed, with no real PRE/POST comparison, and the runner omitted MAE/SSIM/Dice. Preserve the executed notebook and original run; read saved outputs only and deliver one pasteable CPU analysis cell.

Use existing common-core/support conventions (minimum500voxels, excluded fraction≤5%) for normalized-intensity MAE and axial-window SSIM against registered realPOST, with PRE-copy and fixed-source baselines on identical voxels. OfficialID3 rET Dice requires positive realGT fully inside generated slices/U; negative realGT instead reports FPmL/components and empty/empty Dice is NA. No full-cavity GT exists here: do not call C_ref cavity truth. Requested translations compared with realPOST are explicitly counterfactual-reference diagnostics, never a required outcome or selection rule. Stable/source preservation and inferred-label volumes are separate descriptive readouts.

Render realPRE, realPOST, sourceinitializer, H11zero, H12zero, H11requested and H12requested at common PRE-selected physical planes; distinguish raw and composed images and name cavity/ID2/rET colors. Existing rows are exploratory TRAIN diagnostics (2patients,1seed), no pooled CI/promotion/clinical-quality claim. Source/output/geometry hashes and affine/slab extents must bind before scoring; report missing/NA explicitly. New analysis folder only; no raw/checkpoint/oldrun edits, retraining, regeneration or GPU needed. Test on phantoms and saved-output fixtures; live r3 full volumes remain on the user's runtime/Drive.


> #commentfromcodex: 2026-12-06 - **Implemented reporting repair; no new generation.** `text3d_review.py`, `text3d_review_figures.py` and `text3d_review_colab.py` read the original completed r3, preserve config/source/geometry/unit bindings, compute reference-only metrics and present real PRE/POST next to generated images. One pasteable cell calls these Python functions. Local output is reused; optional Drive reads/publication use shared inventories and no quota/probe. All analysis writes go to a new folder.

Verification: 16 focused CPU tests PASS (15.97s), Ruff PASS; importing the core reader loads no model framework. Phantom tests cover exact metrics, NA/emptyGT, hashes/geometry, raw quantization, inclusive5%coverage, rendering and one-cell storage/display. Returned notebook proves r3 completion, but full r3 output volumes are not locally available for numerical scoring. No actual patient MAE/SSIM/Dice values or clinical/generation-quality success are claimed from PNG extraction alone. Executed notebook and original run remain unchanged.
