# EXP-2026-014-A1-TEXT3D-PILOT — Điều khiển vị trí vùng can thiệp bằng text và SDF 3D

Ngày 05/12/2026. Owner: người nghiên cứu; soạn: Codex; review độc lập: latest_cavity_design_audit, brainshift_range_primary, text3d_plan_skeptic. **PLAN ONLY — chưa viết code, chưa train, chưa generate theo kế hoạch này.** Người nghiên cứu yêu cầu một pilot dùng dải biên độ tham khảo y văn, giữ thiết kế hình thái cavity mới nhất. Việc phê duyệt soạn kế hoạch không tự mở lại các gate lịch sử hay cho phép chạy training dài.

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

Baseline mã nguồn để đối chiếu lúc soạn:

- A1 plan SHA256 `a712ae1e11e2fc9deca314bda873724808030bb9a110b49b0a228633b4c53d87`.
- A1 config SHA256 `830f8c11dd01d8c17c54495babb2b50f44907f1a8ae9bfccf462d80e2ae97a0d`.
- `localized_wiring.py` SHA256 `f1c53a0fabd517e6802fd63222bc86e07407bc895c45de21a108b0db1355bf5d`.
- `scaffold_conditioning.py` SHA256 `ce2f823a8a183388222b08a37c6f7e19d6a208b11ee9056c73a7135229e24d98`.

Khi triển khai phải đối chiếu lại nguồn và ghi Git SHA thực chạy; hash trên không chứng minh một training mới đã chạy.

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

Giữ cả bản không clip. Sau đó dựng R theo chính margin/support của A1, tính SDF trong 3D, rồi mới crop/đưa xuống latent. Chỉ đổi delta trong vòng đầu, khóa q=1. Đo clipping trên toàn template trước giao frame/support; không nhân nhiều tỷ lệ clip 5% độc lập.

Trước khi sinh một family kịch bản, cố định:

`R_union = R(1,0) union tất cả R(1,delta) đã khai báo`;

`F = dilate_mm(R_union,10) intersect pre_foreground`.

Giữ cùng F, trọng số ghép, crop, dải z + 2 lát đệm mỗi đầu, source fill K gốc và base noise cho mọi delta, flag và arm trong family. Giữ R(1,0) để vị trí u gốc vẫn nằm trong miền được phép sửa. Không thay F theo delta hoặc dựng F từ ảnh/mask sinh.

U vẫn là crop coverage × dải lát sinh của A1; mask raw tự do trên U. R là điều kiện không gian, F là miền chỉnh ảnh, U là miền mask tự do. Báo vi phạm trên raw mask; không clip output vào R rồi tính containment.

### 4.3 Điểm riêng của T03 và T12

- T03: 61.15% template ngoài support PRE ở pilot cũ không đồng nghĩa 61.15% cavity thật bị bỏ sót. Phân biệt frame/FOV thiếu dữ liệu, nền đã không cần chỉnh, vùng nội sọ chưa được support và mô cần sinh. Lưu raw/valid riêng; không suy toàn bộ nền đen là cavity. Giữ nguyên record/gate cũ. Nếu chưa phân biệt được, chỉ báo geometry và `NOT_EVALUABLE_UNDER_CURRENT_SUPPORT` cho neural endpoint; không tuyên bố template đặt sai.
- T12: không nới margin từ 5 lên 12 mm trong card mới để giữ nhãn thật. Báo coverage ID3 bởi R_delta và F riêng. Kịch bản inference “không rET” không bắt buộc giống outcome thật; nhưng một TRAIN target có ID3 thì condition/caption phải tương thích target đó. F rộng không tự làm điều kiện R hẹp trở nên tương thích.

Thay support hoặc bỏ containment rET là amendment riêng; không làm lẫn với phép thử text+SDF.

## 5. Mô hình và vấn đề giám sát không được bỏ qua

### 5.1 Cổng điều kiện có sẵn

H11 có 4 kênh noisy latent + 4 PRE latent + 3 PRE label fractions. `ScenarioSampler.conditions(sdf)` trong `localized_wiring.py` thêm 1 kênh SDF sạch để thành H12, áp dụng cho cả hai luồng và CFG như A1. Không cần graph để truyền một vector tịnh tiến.

Khởi tạo từ đúng K1_r1 step1000 đã có ontology của pipeline cavity, hash/model-config/codec cùng lineage. Tạo H12 bằng cách giữ các cột cũ và zero-init cột SDF theo đường đã kiểm. Không dùng frozen Stage5r2 với ID1=necrosis rồi gọi đó là MSF đã học điều kiện cavity mới.

### 5.2 Y văn cho lệnh thử, không cung cấp target training

**Không lấy một delta ngẫu nhiên từ dải y văn, gán vào R/text, rồi giữ nguyên POST thật làm target cho mọi delta.** Điều đó tạo nhiều điều kiện mâu thuẫn cho cùng ảnh, có thể dạy model bỏ qua SDF.

Để train điều kiện dịch mới trên cặp thật, mỗi ca TRAIN chỉ có điều kiện phù hợp với POST quan sát được:

Đây là amendment về **condition training** so với A1 chỉ dựng khung tại PRE, không phải thay thiết kế hình thái. Không gọi delta_train lấy từ POST là thông tin PRE-only; nó hợp lệ ở vai trò supervision TRAIN, không hợp lệ như đầu vào triển khai của bệnh nhân mới.

1. Đặt một điểm đại diện POST theo cùng protocol ba mặt phẳng; ghi nguồn `engineer_approximate`, độ bất định và repeat placement trên một subset. Không gọi nó là centroid thể tích nếu không có mask đầy đủ.
2. delta_train = điểm POST đã khai báo − tâm K. Dữ liệu POST chỉ được đọc ở bước dựng supervision TRAIN, không nằm trong cache/inference condition của bệnh nhân mới.
3. q_train=1. R_delta phải qua kiểm tương thích của target theo parent: full denominator của ID3, weak reference và source support. Không xóa loss ở phần target bị bỏ sót để che mâu thuẫn. Không dùng C_ref bị cắt theo PRE để tự xác nhận full cavity.
4. Nếu không có điều kiện khớp hoặc target/codec không đạt, ca giữ nguyên trong bảng attempted với lý do. Không tự loại nó khỏi cohort train A1 để tuyên bố thành công. Một diagnostic subset chỉ có thể là một amendment được phê duyệt riêng và không đại diện toàn cohort.

Nếu chưa chuẩn hóa được điểm TRAIN, vẫn làm được compiler/geometry ở P0/P1. Không có cách hợp lệ để y văn thay thế target supervision còn thiếu. Biến đổi đồng thời ảnh POST + mask chỉ là một nhánh target tổng hợp phụ, chưa thuộc vòng này.

### 5.3 Gate lịch sử vẫn tồn tại

A1 D2/CREF chưa qua: soft VAE đạt 14/24 cavity geometry, binary-before-crop 22/24 nhưng T08/T12 vẫn lỗi; MAE giữa codec không so trực tiếp. Card mới không tự đổi p/codec hoặc mở D3 A1. Trước neural training phải có bản target/representation được chấp nhận hoặc một amendment chẩn đoán có phạm vi và mẫu số rõ.

> #commentfromcodex: 2026-12-05 — Đây là dependency thực, không phải kết luận brain shift không tồn tại hoặc displacement không hữu ích. Thất bại ở nhãn yếu/VAE phải trả về đúng owner của morphology/supervision. Hình thái và giám sát vẫn theo nguồn mới nhất đã duyệt; phần dịch chuyển không âm thầm sửa chúng để chạy được GPU.

## 6. Các pha thực hiện và giới hạn ngân sách

| Pha | Việc làm | Điều kiện đi tiếp / fail |
|---|---|---|
| **P0 — CPU, không bệnh nhân** | Parser có schema, alias kỹ thuật, mode exact/range, tọa độ và hình học fixture. Kiểm tất cả 6 hướng ở 0/3/6/10 mm; stress 15/20/25 và ngoại suy 30 mm chỉ ở fixture. | Tất cả fixture bắt buộc PASS. Lỗi hệ trục/đơn vị/zero-identity dừng, chưa đọc MRI. |
| **P1 — geometry TRAIN** | Đọc accepted 24 TRAIN export với hash; dựng family R/SDF/F/U. Hiển thị raw trước support, valid sau support và giữ T03/T12 làm ví dụ đã biết, không gọi là unseen. | Tách `GEOMETRY_READY`, `SUPPORT_LIMITED`, `TARGET_NOT_READY`. Không nới 5 mm hoặc chuyển test sang dev. Xuất bảng 24/24 kể cả fail. |
| **P2 — target/model preflight** | Xác minh checkpoint/ontology, parent VAE gate, parity H11/H12 với cột SDF zero, một forward/backward, gradient SDF, lưu/nạp. Overfit tối đa 100 update hai ca TRAIN theo luật chọn trước của A1; bỏ weights diagnostic sau đó. | Parent gate chưa được giải quyết => `BLOCKED_PARENT_REPRESENTATION` cho training, vẫn giao P0/P1. Không dùng một ảnh sinh ngẫu nhiên để thay gate. |
| **P3 — matched small training** | Chỉ sau P2: H11 và H12, cùng input/target/order/noise/timestep/budget. TRAIN geometry là target-compatible; lệnh counterfactual ngẫu nhiên chỉ xuất hiện ở evaluation. | Dừng NaN/OOM/gradient không vào SDF hoặc provenance sai. Không tăng số step vì một arm trông xấu. |
| **P4a — đọc điều kiện trên TRAIN** | Hai ca P2, seed 11, q=1, cờ rET bằng cờ target TRAIN của từng ca và giữ nguyên trong family. Slab 12 lát chỉ dùng 0/±10 mm trục R: 2 ca × 3 lệnh × 2 arms = 12 output slab, để debug sensitivity và xem đáp ứng trong mặt phẳng. | Không chấm centroid 3D hoặc dịch trục S từ slab này. Lỗi wiring/finite/identity => dừng. Không chọn lại lát theo output đẹp và không coi vắng cavity trong một slab là vắng cavity cả volume. |
| **P4a-3D — xác nhận đủ dải z** | Trước khi mở DEV, chọn ca đầu tiên theo thứ tự D2 đã khóa; sinh 0/±10 mm trục S, seed 11, hai arms: 6 output trên **toàn dải z của family + halo**. Nếu qua mới thêm ±6 mm trục S, thêm 4 output. | Mọi arm/lệnh phải có cùng extent và validity. Không đủ FOV cho cả cặp đối hướng => input-ineligible, không cắt còn slab để tính tâm. Profile một cặp inference đầy đủ trước khi duyệt ngân sách P4b. |
| **P4b — DEV, sau khi khóa model** | Dùng danh sách dev gốc, dự kiến 3 RHUH + 4 LUMIERE; không fit trên dev. q=1, cờ rET=0 là kịch bản chính cho mọi lệnh. Sinh đủ dải z của family + halo, trước tiên 0/±10 mm trục S, seed 11, hai arms: tối đa 42 output nếu đủ 7 ca. Chỉ khi đạt kỹ thuật mới mở R/A và seed 22/33. | Mẫu số endpoint được khóa trước, full attempts báo riêng. Có <6 dev hoặc thiếu một cohort => `INCONCLUSIVE` cho so sánh cohort theo A1. Không kéo test vào để đủ số. |
| **P5 — ghép hình thái** | Sau khi đã hiểu phản ứng dịch ở q1, ghép lại q=.65/1/1.32 và flag 0/1 theo A1, giữ cùng F/crop/noise trong family mới. | Chỉ kiểm tương tác, không coi q là mức sụp đã học. Có xung đột => giữ kết quả q1 và mở card riêng. |

T03/T12 được xem nhiều lần để thiết kế nên là ca minh họa/phân tích lỗi, không chứng minh generalization. K1 có thể đã thấy các TRAIN case; không gọi một TRAIN overlay “unseen patient” dù không dùng trong 100 update diagnostic. Test thật và 8 LUMIERE test tiếp tục khóa.

Eligibility thời gian và role giữ theo manifest đã khóa. Audit A1 ghi giờ hậu phẫu chính xác còn unknown cho cohort RHUH; ngày lịch không tự chứng minh mọi ca ≤72 giờ. Báo strata xác minh/unknown, không biến pilot kỹ thuật thành bằng chứng lâm sàng cho một cửa sổ giờ chưa được xác nhận.

Mỗi family chính dựng common F từ toàn bộ lệnh R/A/S 0/3/6/10 mm đã khai báo trước dù chạy progressive. Nếu mở stress hoặc ghép q làm F/extent đổi, tạo family/run mới và sinh lại zero/control ghép cặp; không so một output cũ từ F nhỏ với output mới từ F lớn như chỉ khác delta.

P3 kế thừa: train seed 2026, AdamW LR 1e−5/WD .01, 500 update mỗi arm, bf16, effective batch 20; 4×5 hoặc fallback 2×10 giống nhau cho cả hai. Chọn step 500 trước; checkpoint 250/500 theo policy A1. Không thay loss hoặc oversampling. Profile 20 update để dự toán thời gian/VRAM trước khi chạy 500, không hứa số giờ từ một GPU khác.

Sampler giữ DDIM 50 bước cấu hình/26 bước từ t501, CFG 7.5, eta 0, rho .9, không TV, seed 11 trước rồi 22/33. User tự chọn accelerator trong Colab; notebook không đóng metadata G4/A100 hay loại GPU cố định. Data/checkpoint ở storage được phép, không upload MRI lên dịch vụ text bên ngoài.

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

Với u là hướng đơn vị:

`separation = dot(cavity_centre(+10u) - cavity_centre(-10u),u)`.

Đề xuất coarse-response pass khi separation ≥3 mm, không đảo dấu, cavity containment ≥.95 trong R tương ứng, output kỹ thuật hợp lệ và không có lỗi MRI–mask rõ trong review kỹ thuật. Không yêu cầu độ dài separation=20 mm. Khi khảo sát 0/6/10 cùng hướng, báo từng projection so với 0 và số lần đảo thứ tự lớn hơn tolerance 3 mm; monotonicity một mình không đủ vì đầu ra bất động cũng có thể trông đơn điệu.

Primary kỹ thuật trên DEV là tỷ lệ **patient-axis** qua coarse-response; mỗi bệnh nhân được weight bằng nhau. Eligibility của patient-axis được xác định từ PRE và hai điều kiện đối hướng **trước mọi output**, giống nhau cho H11/H12. Mỗi patient-axis đã eligible nhưng một lệnh có cavity rỗng/<0.1 mL, mask lỗi, lỗi model hoặc thiếu output đều tính **non-pass**, kèm lý do; không loại khỏi mẫu số của arm. Báo input exclusions riêng và bảng đầy đủ cả cohort dự kiến.

Seed 11 là primary đã khóa. Seeds 22/33 là replication báo riêng rồi tổng hợp trong patient, không thêm thành bệnh nhân hoặc mẫu patient-axis độc lập. Mọi centroid/containment 3D chính dùng full family z extent + halo, không dùng slab 12 lát. Vòng đầu trục S chỉ được kết luận về trục S; muốn gọi là điều khiển 3D cần kết quả R/A/S riêng.

Đề xuất mức đủ để tiếp tục development: ≥80% toàn bộ patient-axis có input eligible ở mẫu số chung có coarse-response ở H12, H12 hơn H11 ít nhất 20 điểm phần trăm, không fail các guard bắt buộc. Với n nhỏ, báo paired patient bootstrap 95% CI, 10000 lần, seed 20261205, cluster mọi axis trong patient và phân tầng cohort; CI chưa tách 0 => `MECHANISM_SUGGESTIVE/INCONCLUSIVE`, không tuyên bố robust improvement. Khoảng bootstrap này mô tả endpoint pilot, không phải CI của độ dời sinh học. Không hạ tiêu chí sau khi xem ảnh.

### 8.3 Safety và bằng chứng ảnh

- MRI composed ngoài F phải giữ PRE trong tolerance 1e−6; source/crop/weight giữa các arm phải có cùng hash. Đạt guard này do compositor không chứng minh raw generator bảo toàn giải phẫu; báo raw changes riêng trong ROI của A1.
- Cavity/rET containment tính trên U với toàn bộ raw predicted voxels; giữ số voxel/mL ngoài R, kể cả ngoài F. Cavity đẹp nhưng mask ở nơi khác vẫn fail image–mask evidence.
- Giữ roughness/z và preservation/spillover guards của A1, không tối ưu lại noise/TV để cứu một arm. Báo thêm dấu hiệu sọc, viền sáng bất thường và thay đổi vị trí u cũ.
- Không dùng trung vị “đen hơn” làm tiêu chí thành công cavity. Đọc đồng thời MRI ba mặt phẳng không overlay trước, rồi mask/R/SDF; full RC có thể chứa tín hiệu xám.
- rET flag được giữ cố định trong phép dịch chính. Sau đó mới so flag 0/1 theo A1; endpoint phát hiện/FP/ảnh–mask không đổi. Không chấm một counterfactual no-rET bằng Dice so với residual thật như thể đó là target bắt buộc.
- Nếu có hai bác sĩ đọc theo phạm vi hợp đồng: giữ rubric/blinding A1 và quyền export. Nếu không có, chỉ báo engineering review, `CLINICAL_REALISM_NOT_ASSESSED`; không dùng đồng thuận agent thay chuyên môn.

## 9. Xử lý từng nhóm thất bại

| Tình huống | Xử lý đã định trước |
|---|---|
| Text mơ hồ về mm/hướng | Reject trước dựng hình; dùng schema/canonical command rõ. Không tự điền từ POST hay CLIP. |
| Geometry đúng nhưng latent SDF trùng | Gắn condition collision; kiểm crop/downsampling. Chỉ mở đề xuất tăng representation sau bằng chứng này; không thêm graph ngay. |
| Model không nhạy với SDF | Kiểm channel/CFG/gradient/checkpoint và target compatibility trước, không tăng CFG mù. |
| Model nhạy nhưng cavity không di chuyển | `SENSITIVITY_WITHOUT_CONTROL`; kiểm model đang dùng SDF cho texture/mask noise hay vị trí. Không gọi là thành công 3D. |
| Cavity mask di chuyển nhưng MRI không khớp | `MASK_ONLY_RESPONSE`; không promote. Trả về joint appearance/supervision, không cắt mask để giấu. |
| Hình còn u PRE sáng dù R dịch | Kiểm nguồn K cố định, target/codec và learned path; không kết luận mọi MSF không làm được từ frozen weights. |
| T03 support/FOV chưa đủ căn cứ | Geometry vẫn báo; neural endpoint NA với lý do. Giữ raw/valid evidence, không nới hay cắt theo POST. |
| TRAIN delta/R không khớp target | Không ghép sai; dừng target compatibility. Coverage giữ full mẫu số, không xóa voxel/loss bên ngoài. |
| VAE/ontology vẫn lỗi | Chỉ giao P0/P1, chờ parent amendment; không lấy Stage5 necrosis làm cavity-trained model. |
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

> #commentfromcodex: 2026-12-05 — Final review fixes incorporated before execution: slab 12 lát không thể đánh giá dịch ±10 mm theo S; mọi readout 3D cần full family extent. Mẫu số input-based chung giữ mọi lỗi output là non-pass, primary seed11 riêng replication. Phân biệt wrong condition trong paired-loss probe với lệnh đối hướng hợp lệ của counterfactual. Đây là sửa kế hoạch trước chạy, không phải kết quả thực nghiệm mới.

Chỉ đọc tài liệu/code/config và y văn để soạn. **Chưa chạy P0–P5, chưa thêm module/config/notebook thực thi, chưa đo hiệu quả của text + SDF mới.** Các kết quả 41 tests/735 checks/75 giây trong CENTROID-PILOT thuộc thí nghiệm trước, không được ghi thành validation của card này. Bước tiếp nhỏ nhất là review/khóa card rồi hiện thực P0/P1; training phải giải quyết dependency P2 trước.

## 13. Citation ledger cho phần biên độ

Các bài sau cung cấp số đo/timing, không cung cấp MRI–mask target, graph hay weights cho MSF. Không tái lập thuật toán cơ học của chúng; status của cách dùng là **conceptual adaptation of amplitude scale**. Điểm đo mô tương ứng và điều kiện intraoperative/postoperative của nguồn không trở thành input khả dụng PRE-only của ta.

1. Dumpuri P., Thompson R.C., Cao A., Ding S., Garg I., Dawant B.M., Miga M.I. *A fast and efficient method to compensate for brain shift for tumor resection therapies measured between preoperative and postoperative tomograms.* IEEE TBME57(6):1285–1296,2010. DOI10.1109/TBME.2009.2039643. Giám sát/validation bằng mốc mô tương ứng; dùng ở đây chỉ cho thang PRE–POST sớm.
2. Chen I., Coffey A.M., Ding S., Dumpuri P., Dawant B.M., Thompson R.C., Miga M.I. *Intraoperative Brain Shift Compensation: Accounting for Dural Septa.* IEEE TBME58(3):499–508,2011. DOI10.1109/TBME.2010.2093896. TableII và discussion về POST ngày1–2; nhóm POST trùng nguồn trước, không gộp như cohort mới.
3. Nimsky C., Ganslandt O., Cerny S., Hastreiter P., Greiner G., Fahlbusch R. *Quantification of, visualization of, and compensation for brain shift using intraoperative magnetic resonance imaging.* Neurosurgery47(5):1070–1079,2000. DOI10.1097/00006123-200011000-00008. Chỉ hỗ trợ upper stress scale intraoperative, không phải cavity-anchor prior.
4. Trantakis C., Tittgemeyer M., Schneider J.P., Lindner D., Winkler D., Strauss G., Meixensberger J. *Investigation of time-dependency of intracranial brain shift and its relation to the extent of tumor removal using intra-operative MRI.* Neurological Research25(1):9–12,2003. DOI10.1179/016164103101200923. Serial intraoperative MRI, n=6; chỉ hỗ trợ mức stress25mm.
