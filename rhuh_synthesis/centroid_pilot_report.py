"""Private reporting for a two-case oracle centroid pilot; never a metric owner."""
import argparse
import base64
import html
import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np

from .brain_support_sources import file_sha256


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def generation_grid(geometry_dir, generation_dir, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    geometry_dir,generation_dir=Path(geometry_dir),Path(generation_dir)
    record=_read(generation_dir/"record.json")
    if record.get("status") != "ENGINEERING_IMAGE_ONLY_REVIEW_REQUIRED":
        return None
    with np.load(geometry_dir/"generation_inputs.npz",allow_pickle=False) as archive:
        pre,post,zero_start,plus_start=(archive[name] for name in ("pre_image","post_image","ZERO_start","PLUS_start"))
        core0,core1=(archive[name] for name in ("ZERO_core","PLUS_core"))
    generated={arm:np.asarray(nib.load(generation_dir/(arm+"_generated_mri.nii.gz")).dataobj).transpose(2,1,0)
               for arm in ("ZERO","PLUS")}
    zs=record["slice_indices"]
    rows=(("PRE source",pre),("Observed POST (reference only)",post),
          ("ZERO initialization (deterministic)",zero_start),("PLUS initialization (deterministic)",plus_start),
          ("ZERO diffusion output",generated["ZERO"]),("PLUS diffusion output",generated["PLUS"]))
    fig,axes=plt.subplots(6,len(zs),figsize=(4*len(zs),18),squeeze=False)
    fig.subplots_adjust(top=.94,bottom=.025,hspace=.2,wspace=.03)
    for row,(name,volume) in enumerate(rows):
        for col,z in enumerate(zs):
            axis=axes[row,col]
            axis.imshow(volume[z,::-1,::-1],cmap="gray",vmin=0,vmax=1)
            mask=core0 if row in (0,2,4) else core1
            if row >=2 and mask[z].any():
                axis.contour(mask[z,::-1,::-1],levels=[.5],colors=["magenta"],linewidths=.6)
            axis.set_title(f"{name} | axial z={z}",fontsize=9)
            axis.axis("off")
    fig.suptitle("T12 | ORACLE geometry / frozen Stage5-r2 initialization pilot\n"
                 f"Only {len(zs)} slices generated; remaining volume copies PRE. Magenta is a synthetic condition, not a generated label.",fontsize=11)
    path=Path(output)/"T12_diffusion_comparison.png"
    fig.savefig(path,dpi=115);plt.close(fig)
    return path


def build_report(geometry_run, output_dir, generation_dir=None):
    source,out=Path(geometry_run).resolve(),Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Preserve report; choose a fresh report tag")
    out.mkdir(parents=True,exist_ok=True)
    report=_read(source/"report.json")
    if source.name != "centroid_pilot_20261205_r2" or set(report.get("cases",{})) != {"T03","T12"}:
        raise ValueError("This dated narrative belongs only to the verified two-case r2 run")
    direct_path=source.parent/(source.name+"_direct_cref_points.json")
    direct=_read(direct_path) if direct_path.exists() else {}
    verification_path=source.parent/(source.name+"_verification.json")
    verification=_read(verification_path)
    if verification.get("all_checks_passed") is not True:
        raise ValueError("Independent saved-volume verification has not passed")
    generated=None
    if generation_dir is not None and (Path(generation_dir)/"record.json").is_file():
        generated=_read(Path(generation_dir)/"record.json")
        generation_grid(source/"cases/T12",generation_dir,out)
    sections=[]
    images={}
    for alias in ("T03","T12"):
        path=source/"cases"/alias/"geometry_comparison.png"
        images[alias+"_geometry.png"]=path.read_bytes()
    gen_png=out/"T12_diffusion_comparison.png"
    if gen_png.exists():images[gen_png.name]=gen_png.read_bytes()
    for name,data in images.items():
        if not (out/name).exists():(out/name).write_bytes(data)
        encoded=base64.b64encode(data).decode("ascii")
        sections.append(f'<h2>{html.escape(name)}</h2><img style="width:100%" src="data:image/png;base64,{encoded}">')
    g_status="NOT_RUN" if generated is None else generated.get("status","UNKNOWN")
    valid_gen=generated is not None and g_status=="ENGINEERING_IMAGE_ONLY_REVIEW_REQUIRED"
    if not valid_gen or generated.get("case") != "T12" or generated.get("slice_indices") != [82,83,84]:
        raise ValueError("The dated completed-run narrative requires the actual T12 82-84 smoke record")
    for name,digest in generated["files"].items():
        if file_sha256(Path(generation_dir)/name) != digest:
            raise ValueError("Saved generation differs from the completed run: "+name)
    gen_text=(f"Đã sinh hai nhánh ZERO/PLUS cho T12, seed11, {len(generated['slice_indices'])} lát axial "
              f"{generated['slice_indices']}; ngoài slab là ảnh PRE được sao chép. Đây là diffusion thật từ Stage5r2, "
              "không phải K1/H12, không huấn luyện mới và không chứng minh nhãn cavity được sinh đúng. "
              "Giữ nguyên model, prompt, noise, crop và F; hai nhánh khác khởi tạo tại vị trí template."
              if valid_gen else f"Trạng thái sinh ảnh: {g_status}. Không gọi hình fill/initialization là diffusion output.")
    if valid_gen:
        peak=max(arm["peak_unet_allocated_gib"] for arm in generated["arms"].values())
        gen_text+=(f" Thời gian sampler tổng {generated['seconds']:.1f} giây; peak UNet {peak:.3f} GiB. "
                   "Đọc lại MRI đã lưu: hữu hạn; thay đổi ngoài F và trên các lát không sinh đều bằng 0.")
    lines=["# Pilot độ dời tâm và C_ref hình học — báo cáo cho 2026-12-06", "",
        "## Kết quả chính", "",
        ("Đã thử hai ca TRAIN T03/T12. Điểm tâm POST và sáu điểm kiểm mỗi ca do kỹ sư ước lượng từ MRI, chưa được bác sĩ xác nhận. "
        "Đây là thử nghiệm oracle về hình học, không phải mô hình dự đoán từ PRE hay đo chuyển động của cùng mô."), "",
        "| Ca | Độ dời tâm giả định | C_ref_geom chứa điểm kiểm (thô, dung sai 2 mm) | Tác động support PRE | Pilot ảnh |",
        "|---|---:|---|---|---|",
        "| T03 | 26,31 mm | 6/6 điểm | 61,15% template ngoài support PRE; chỉ còn 3/6 điểm trong vùng sampler cho phép | Không chạy do gate |",
        "| T12 | 13,16 mm | 6/6 điểm | Không mất template do support | Đủ điều kiện; xem kết quả bên dưới |", "",
        ("T12 ở margin5mm: PLUS bao6/6 điểm, ZERO chỉ1/6, REVERSE0/6. Tuy nhiên PLUS chỉ bao16,9% rET thật ở margin này. "
        "Cần margin12mm để giữ100% rET; khi đó ZERO cũng bao6/6 điểm và100% rET. Vì vậy chưa xác định lợi ích riêng của hướng dịch "
        "tại margin được dùng sinh ảnh (DIRECTION_BENEFIT_UNIDENTIFIED); không được trình bày coverage này như thắng lợi đã xác nhận."), "",
        "## Các hình và nhãn có nghĩa gì?", "",
        "- C_ref_geom: core PRE được tịnh tiến theo vector tâm; là hình học tổng hợp, không phải cavity expert GT.",
        "- R: vùng can thiệp giãn từ template. C_ref và R là hai đối tượng riêng; báo coverage điểm của C_ref riêng.",
        "- Tâm POST là thông tin tương lai được cấp cho phép thử này. Khi sinh ca PRE-only mới, vẫn cần một prior/kịch bản cho tâm; chưa có prior được học trong pilot.",
        "- Chưa mô phỏng sụp, lực, biến dạng mô xung quanh hay suy ra rotation từ một điểm.",
        "- C_ref yếu cũ dựa tín hiệu T1/T2 bị giới hạn theo PRE vẫn giữ nguyên; không dùng nó để tự xác nhận coverage mới.", "",
        "## Sinh ảnh thử", "",gen_text,"",
        ("Quan sát trực tiếp: PLUS đặt vùng khởi tạo lên vị trí mới, nhưng diffusion vẫn giữ nhiều diện mạo u PRE, "
        "gồm viền sáng tại vị trí cũ. Cavity hậu phẫu thuyết phục chưa hình thành. ZERO cũng không tạo được cavity rõ. "
        "Đây là kết quả âm về chất lượng hình trong checkpoint dự phòng này; không chạy thêm slab chỉ để có nhiều ảnh."), "",
        ("Prompt cố định yêu cầu KHÔNG rET, trong khi POST thật của T12 có ID3. POST chỉ là ảnh tham khảo; "
        "phép thử này không đánh giá tái tạo đúng kết quả mổ thật hay sinh rET. ID3 thật được dùng ở gate coverage "
        "hồi cứu để kiểm tra vùng sửa, không được đưa vào sampler. Class1 gốc của Stage5 là necrosis; "
        "mask đồng hành được lấy mẫu tự do rồi loại bỏ, không xuất như nhãn cavity sinh ra."), "",
        ("Trong record bất biến, model.inference=NOT_RUN_MODEL_PREPARATION_ONLY là marker còn lại từ lúc chuẩn bị model. "
        "Trạng thái hoàn tất nằm ở record.status, record.arms và các MRI có hash. Không sửa lại record sau chạy."), "",
        "## Điều có thể báo cáo", "",
        ("Tịnh tiến theo một điểm tâm quy ước có thể đặt template gần vị trí cavity quan sát hơn ở T12 với vùng can thiệp hẹp. "
        "T03 cho thấy ràng buộc chỉ sửa bên trong support PRE có thể chặn phần lớn hình học mới. Đây là bằng chứng engineering "
        "về tính khả thi và failure mode, chưa là độ đúng toàn cavity hoặc lợi ích lâm sàng."), "",
        "## Kiểm tra và giới hạn", "",
        ("41 kiểm thử synthetic/gate/input-isolation đã qua; SDPA joint attention so với phép tính gốc sai số tối đa7,45e-08 "
        "trên fixture float32, forward float16 đúng shape/finite. Kiểm tra độc lập 735 điều kiện trên dữ liệu đã lưu đều PASS, "
        "gồm rasterization, affine, clipping, hash, coverage và lựa chọn gate. Không dùng dev/test, không sửa MRI/mask nguồn hoặc split. "
        "Hai ca không đủ cho suy luận quần thể/CI. Điểm kiểm rời rạc không chứng minh toàn bộ bờ cavity đã được bao; "
        "margin được chọn trên chính ca TRAIN nên là hiệu chuẩn oracle trong ca."), "",
        ("Bước tiếp nhỏ nhất: mang hình học đã kiểm tra vào đúng checkpoint/pipeline cavity hiện tại trên Colab, "
        "vẫn đối chứng ZERO/PLUS, trước khi quyết định thay target hay huấn luyện. T03 cần một quyết định riêng về vùng sửa "
        "vượt support PRE; không nới gate âm thầm. Chưa mô phỏng chuyển động mô còn lại, chưa học prior PRE-only. "
        "Kết quả dự phòng âm không đủ để bác bỏ cơ chế centroid/scaffold. Không mở lại D3/D4 chỉ vì pilot này có hình."), "",
        "## Cách đọc và mở kết quả", "",
        "- T03_geometry.png / T12_geometry.png: ba mặt phẳng vật lý, hàng PRE, POST thật, template trước/sau dịch, và vùng can thiệp.",
        "- T12_diffusion_comparison.png: từ trên xuống PRE, POST tham khảo, ZERO khởi tạo, PLUS khởi tạo, ZERO diffusion, PLUS diffusion. Màu tím là điều kiện tổng hợp.",
        "- ZERO không dịch; PLUS dịch theo vector giả định; REVERSE dịch ngược để kiểm tra đối chứng. q=1 giữ thể tích template.",
        "- MRI NIfTI sinh nằm trong qc/centroid_generation_20261205_r1/T12_smoke; chỉ lát 82–84 được sinh. Mở cùng PRE theo affine; không xem cả volume là scan tổng hợp hoàn chỉnh.",
        "- C_ref_geom, R và common_F dạng NIfTI nằm trong qc/centroid_pilot_20261205_r2/cases/T03 hoặc T12. Giữ phân biệt template và vùng can thiệp giãn."]
    narrative="\n".join(lines)+"\n"
    (out/"REPORT_vi.md").write_text(narrative,encoding="utf-8")
    (out/"coverage.csv").write_bytes((source/"coverage.csv").read_bytes())
    (out/"gallery_standalone.html").write_text('<!doctype html><meta charset="utf-8"><title>Centroid pilot report</title>'
        '<body style="max-width:1450px;margin:auto;font:18px sans-serif"><h1>Centroid / synthetic C_ref engineering pilot</h1>'
        '<p>Oracle TRAIN-only demonstration. Read REPORT_vi.md. No clinical validation, full cavity truth or surrounding-tissue collapse.</p>'
        +'<details open><summary>Báo cáo tiếng Việt</summary><pre style="white-space:pre-wrap;font:16px/1.5 sans-serif">'
        +html.escape(narrative)+'</pre></details>'+"".join(sections),encoding="utf-8")
    (out/"independent_verification.json").write_bytes(verification_path.read_bytes())
    evidence={"geometry_run":source.name,"geometry_report_sha256":file_sha256(source/"report.json"),
        "planned_patients":2,"geometry_completed":2,"geometry_eligible":report["eligible_for_generation"],
        "direct_cref_point_coverage":direct,"generation_status":g_status,
        "generation_record_sha256":None if generated is None else file_sha256(Path(generation_dir)/"record.json"),
        "files":{p.name:file_sha256(p) for p in out.iterdir() if p.is_file()}}
    (out/"evidence.json").write_text(json.dumps(evidence,indent=2,sort_keys=True),encoding="utf-8")
    with zipfile.ZipFile(out/"report_images.zip","x",compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.iterdir()):
            if path.is_file() and path.name != "report_images.zip":archive.write(path,path.name)
    with zipfile.ZipFile(out/"report_images.zip") as archive:
        if archive.testzip() is not None:raise ValueError("Report ZIP failed CRC")
    print("Private report ready: "+str(out),flush=True)
    return evidence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-run",required=True);parser.add_argument("--output",required=True)
    parser.add_argument("--generation-dir")
    args=parser.parse_args();build_report(args.geometry_run,args.output,args.generation_dir)


if __name__=="__main__":main()
