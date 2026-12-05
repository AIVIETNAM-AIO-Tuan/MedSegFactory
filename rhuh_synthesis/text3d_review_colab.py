"""Display a completed TEXT3D run; no model loading, training or generation."""

import base64
import html
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .drive_api import DriveInventory, DriveRun


def _required_files(record):
    names = {Path(name) for name in ("identity.json", "config.json", "cache_report.json", "report.json")}
    for unit in record["generation"]:
        if unit["status"] != "COMPLETE":
            continue
        arm, alias, scenario = unit["arm"], unit["case"], unit["scenario"]
        if arm not in ("H11", "H12") or scenario not in ("zero", "requested") or not re.fullmatch(r"T\d{2}", alias):
            raise ValueError("Unexpected saved output identifier")
        parent = Path("generation") / arm / alias
        names.add(parent / "family.json")
        names.update(parent / scenario / name
                     for name in ("generation.json", "geometry.json", "composed.npz", "context.npz", "raw.npz"))
    return names


def _existing_run(run_dir, run_tag, api, inventory, say):
    run_dir = Path(run_dir)
    if (run_dir / "report.json").is_file():
        record = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        if all((run_dir / name).is_file() for name in _required_files(record)):
            say(f"Đọc kết quả local đã có: {run_dir}; không tải lại ảnh/trọng số")
            return run_dir
    if api is None:
        raise FileNotFoundError("Không còn output local. Chạy lại cell mount/auth Drive để có API, rồi chạy cell xem.")
    run = DriveRun.open(api, ("RHUH-GBM", "synthesis"), ("EXP-2026-014", "text3d_gpu", run_tag),
                        run_dir, expect_in_base=("EXP-2026-001",), inventory=inventory)
    for name in ("identity.json", "config.json", "cache_report.json", "report.json"):
        run.fetch(name)
    record = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    for name in sorted(_required_files(record) - {Path(n) for n in ("identity.json", "config.json", "cache_report.json", "report.json")}):
        run.fetch(name)
    say("Đã đọc các output cần cho đánh giá; không tải checkpoint hoặc soft-mask cache")
    return run_dir


def _cell(value):
    if value is None:
        return "NA"
    labels = {"PRE_copy": "PRE thật (copy)", "source_initialization": "Khởi tạo (fill)",
              "zero": "0 mm", "requested": "Lệnh đã cho"}
    if isinstance(value, str):
        value = labels.get(value, value)
    return html.escape(f"{value:.5f}" if isinstance(value, float) else str(value))


def _table(rows):
    columns = (("case", "Ca"), ("arm", "Ảnh"), ("scenario", "Kịch bản"),
               ("common_core_mae", "MAE ↓"), ("common_core_ssim", "SSIM ↑"),
               ("ret_dice", "Dice rET ↑"), ("ret_fp_ml", "FP rET (mL) ↓"))
    body = ["<table><thead><tr>" + "".join("<th>" + title + "</th>" for _, title in columns)
            + "<th>Lý do NA / ghi chú</th></tr></thead><tbody>"]
    for row in rows:
        reasons = [str(row[key]) for key in ("common_core_mae_na_reason", "common_core_ssim_na_reason",
                                             "ret_dice_na_reason", "reason") if row.get(key)]
        body.append("<tr>" + "".join("<td>" + _cell(row.get(key)) + "</td>" for key, _ in columns)
                    + "<td>" + html.escape("; ".join(dict.fromkeys(reasons))) + "</td></tr>")
    return "".join(body) + "</tbody></table>"


def _gallery(path, report, figures, errors):
    parts = ["<!doctype html><html lang='vi'><meta charset='utf-8'><title>Đọc kết quả TEXT3D r3</title>",
             ("<style>body{font:16px Arial,sans-serif;background:#f6f7fa;color:#182333;margin:20px}"
             "img{max-width:100%;height:auto}table{border-collapse:collapse;background:white;width:100%}"
             "td,th{padding:8px;border:1px solid #ccd3df;text-align:left}th{background:#e8eef8}"
             "details{margin:16px 0;background:white;padding:12px}summary{cursor:pointer;font-weight:bold}"
             ".scroll{overflow-x:auto}.note{background:#fff3ce;padding:14px}</style>"),
             "<h1>Ảnh thật và ảnh sinh — kết quả đã lưu của r3</h1>",
             "<p>Đây là phân tích sau chạy trên 2 ca TRAIN và 1 seed; không train, không sinh lại.</p>",
             ("<div class='note'><b>Cách đọc:</b> PRE/POST là MRI thật; nguồn khởi tạo là PRE đã fill vùng u. "
             "H11 không nhận SDF; H12 nhận SDF. <b>zero là dịch 0 mm</b>, không phải zero-noise; "
             "requested dùng lệnh đã lưu. Các hàng H11/H12 là ảnh sinh. Ảnh cuối được ghép với nền nguồn; "
             "ảnh raw nằm trong phần riêng bên dưới.</div>"),
             "<h2>Đối chiếu mô tả với POST thật: kịch bản zero</h2>",
             ("<p>MAE thấp và SSIM cao biểu thị gần POST hơn trên cùng ROI lõi u tiền phẫu có đủ hỗ trợ. "
             "SSIM dùng cửa sổ 2D trên lát axial, không phải SSIM toàn não. PRE-copy và nguồn khởi tạo là baseline. "
             "Dice chỉ có khi có nhãn rET thật phù hợp; ca âm báo FP. Không có cavity Dice vì thiếu cavity GT.</p>"),
             "<div class='scroll'>", _table([r for r in report["metric_rows"] if r.get("scenario") == "zero"]), "</div>",
             "<details><summary>Đối chiếu requested với POST thật — chỉ là tham khảo counterfactual</summary>",
             "<p>Lệnh giả định có thể khác outcome thật; các số này không phải tiêu chí buộc ảnh phải giống POST.</p>",
             "<div class='scroll'>", _table([r for r in report["metric_rows"] if r.get("scenario") == "requested"]),
             "</div></details>"]
    for alias, item in figures.items():
        parts.append("<h2>" + html.escape(alias) + " — cùng lát cắt cho mọi hàng</h2>")
        for key, title in (("clean", "MRI thật cạnh ảnh sinh cuối"),
                           ("overlay", "Xem thêm nhãn: cyan=cavity, xanh lá=biến đổi quanh u, vàng=rET"),
                           ("raw", "Ảnh sinh raw trước khi ghép nền")):
            name = item["files"].get(key)
            if not name:
                continue
            encoded = base64.b64encode(Path(name).read_bytes()).decode("ascii")
            parts += ["<details" + (" open" if key == "clean" else "") + "><summary>" + title + "</summary>",
                      "<img alt='" + html.escape(alias + " " + title) + "' src='data:image/png;base64,"
                      + encoded + "'></details>"]
    if errors:
        parts.append("<h2>Phần chưa đọc được</h2><pre>" + html.escape(json.dumps(errors, ensure_ascii=False, indent=2))
                     + "</pre>")
    parts.append("<p>Giá trị NA giữ nguyên lý do trong report.json và metrics.csv. "
                 "Các ảnh post-op thật đã được đăng ký về frame của PRE; metric không xác nhận tính đúng lâm sàng.</p></html>")
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(parts))


def show_completed_run(run_dir, dataset_root, *, repo_root=None, api=None, run_tag="gpu_main_r3", say=print):
    """One-cell reader: local outputs first; optional grouped Drive download/publication."""
    from IPython.display import HTML, display

    from .text3d_review import review_completed_run
    from .text3d_review_figures import render_case_comparison

    inventory = DriveInventory(api) if api is not None else None
    run_dir = _existing_run(run_dir, run_tag, api, inventory, say)
    now = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%dT%H%M%S_%f")
    output = run_dir.parent / (run_tag + "_review_" + now)
    figures, errors = {}, {}

    def render(case):
        alias = case["alias"]
        try:
            say(f"Vẽ so sánh {alias}: PRE/POST thật và ảnh sinh trên cùng mặt cắt")
            figures[alias] = render_case_comparison(case, output / "figures" / alias)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            errors[alias] = f"{type(error).__name__}: {error}"

    report = review_completed_run(run_dir, dataset_root, output, repo_root=repo_root, say=say, on_case=render)
    for alias, item in report["cases"].items():
        if item.get("status") != "LOADED":
            errors.setdefault(alias, item.get("reason", item.get("status")))
    gallery = output / "gallery_standalone.html"
    _gallery(gallery, report, figures, errors)
    with (output / "presentation.json").open("x", encoding="utf-8") as stream:
        json.dump({"figures": figures, "errors": errors, "source_run": str(run_dir)}, stream,
                  ensure_ascii=False, indent=2, allow_nan=False)
    confirmed = False
    if api is not None:
        try:
            delivery = DriveRun.open(api, ("RHUH-GBM", "synthesis"),
                                     ("EXP-2026-014", "text3d_review", output.name), output,
                                     expect_in_base=("EXP-2026-001",), create=True, inventory=inventory)
            synced = delivery.sync()
            confirmed = delivery.confirm(rounds=1) if not synced["failed"] else False
            say(f"Drive review: confirmed={confirmed}; pending={len(synced['failed'])}")
        except Exception as error:  # noqa: BLE001 - preserve/display the completed report on Drive failure
            # Display the completed local report even when Drive is rate-limited.
            say(f"Drive chưa xác nhận; report local vẫn còn: {type(error).__name__}: {error}")
    say(f"Report/CSV/ảnh: {output}")
    display(HTML(gallery.read_text(encoding="utf-8")))
    return {"output_dir": str(output), "gallery": str(gallery), "drive_confirmed": confirmed, "report": report}
