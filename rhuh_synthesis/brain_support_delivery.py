"""Portable, immutable presentation package from saved matched-plane PNGs.

Uses only the standard library. No MRI volumes, credentials or private source
identity are read or copied. A separate delivery folder preserves completed runs.
"""
import argparse
import base64
import hashlib
import html
import io
import json
import re
import zipfile
from pathlib import Path


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Existing delivery artifact differs: " + path.name)
    else:
        with path.open("xb") as stream:
            stream.write(payload)


def _source_files(source):
    report = _read(source / "report.json")
    if not isinstance(report.get("cases"), dict) or not report["cases"]:
        raise ValueError("Saved source report has no cases")
    payloads = {name: (source / name).read_bytes() for name in ("report.json", "summary.csv", "REPORT_vi.md")}
    notes, image_count = [], 0
    for alias, record in report["cases"].items():
        if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9]+", alias):
            raise ValueError("Unsafe source case alias")
        folder = (source / "cases" / alias).resolve()
        if not folder.is_relative_to(source):
            raise ValueError("Case alias resolves outside source run")
        case_record = folder / "record.json"
        if _read(case_record) != record or record.get("case") != alias:
            raise ValueError("Saved source report/case record differ: " + alias)
        payloads[f"cases/{alias}/record.json"] = case_record.read_bytes()
        images = []
        for name in ("matched_mri.png", "matched_labels.png"):
            expected = record.get("files", {}).get(name)
            if expected is None:
                if record.get("status") == "MATCHED_PLANES_REVIEW_REQUIRED":
                    raise ValueError("Completed source case lacks bound PNG: " + alias + "/" + name)
                continue
            path = (folder / name).resolve()
            if not path.is_relative_to(source):
                raise ValueError("PNG resolves outside source run")
            data = path.read_bytes()
            if _hash(data) != expected or not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Missing/changed source PNG: " + alias + "/" + name)
            payloads[f"cases/{alias}/{name}"] = data
            encoded = base64.b64encode(data).decode("ascii")
            images.append(f'<h3>{html.escape(name)}</h3><img alt="{alias} {name}" '
                          f'src="data:image/png;base64,{encoded}">')
            image_count += 1
        notes.append(f'<section><h2>{alias}: {html.escape(str(record.get("status", "UNKNOWN")))}</h2>'
                     f'<p>{html.escape(str(record.get("reason", "")))}</p>' + "".join(images) + "</section>")
    gallery = ('<!doctype html><html lang="vi"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>PRE–POST: hình cùng mặt phẳng vật lý</title>'
        '<style>body{max-width:1350px;margin:25px auto;padding:0 15px;font:17px sans-serif;'
        'background:#eee;color:#111}img{display:block;width:100%;height:auto;margin:12px 0 30px}'
        'section{border-top:2px solid #555;margin-top:35px}h3{font-size:16px}</style>'
        '<h1>PRE–POST: hình cùng mặt phẳng vật lý</h1>'
        '<p>Ảnh đã nhúng trong file này: tải file HTML và mở bằng trình duyệt, không cần folder ảnh bên cạnh. '
        'Có thể Drive preview không hỗ trợ xem HTML; hãy dùng Download.</p>'
        '<p>Cùng tọa độ chưa chứng minh mô đã khớp giải phẫu. Đường liền: ID nhãn gốc; '
        'nét đứt xanh: vùng loại trừ 10 mm. Vùng xám: thiếu FOV. Chưa lấy mốc hoặc đo brain shift.</p>'
        + "".join(notes) + "</html>")
    return payloads, gallery.encode("utf-8"), image_count


def export_review_package(source_run, output_dir):
    """Export embedded HTML and a verified ZIP into a new sibling delivery run.

    Exact resume checks all selected source bytes and all produced package bytes.
    Packaging never modifies the scientific run or copies NIfTI/private identity.
    """
    source, output = Path(source_run).resolve(), Path(output_dir).resolve()
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("Delivery output and completed source run must be separate directories")
    payloads, gallery, image_count = _source_files(source)
    binding = {"schema": 1, "purpose": "PRIVATE_REVIEW_PRESENTATION_ONLY",
               "source_report_sha256": _hash(payloads["report.json"]), "image_count": image_count,
               "source_files_sha256": {name: _hash(data) for name, data in sorted(payloads.items())},
               "exporter_sha256": _hash(Path(__file__).read_bytes())}
    output.mkdir(parents=True, exist_ok=True)
    record_path = output / "delivery_record.json"
    if record_path.exists():
        record = _read(record_path)
        if record.get("binding") != binding:
            raise ValueError("Saved delivery source/code binding differs; choose a new delivery tag")
        for name, digest in record["files"].items():
            path = (output / name).resolve()
            if not path.is_relative_to(output) or not path.is_file() or _hash(path.read_bytes()) != digest:
                raise ValueError("Saved delivery artifact differs: " + name)
        return record
    if any(path.name != "notebook_run.json" for path in output.iterdir()):
        raise FileExistsError("Nonempty delivery folder lacks its record; preserve it and choose a new tag")
    payloads["images_manifest.json"] = _json_bytes(binding)
    payloads["gallery_standalone.html"] = gallery
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zip_file:
        for name, data in sorted(payloads.items()):
            item = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o100644 << 16
            zip_file.writestr(item, data)
    with zipfile.ZipFile(io.BytesIO(archive.getvalue())) as saved_zip:
        if saved_zip.testzip() is not None:
            raise ValueError("Delivery ZIP failed CRC verification")
    generated = {"gallery_standalone.html": gallery, "images.zip": archive.getvalue(),
                 "images_manifest.json": payloads["images_manifest.json"]}
    for name, data in generated.items():
        _write(output / name, data)
    record = {"binding": binding, "files": {name: _hash(data) for name, data in generated.items()},
              "status": "PORTABLE_REVIEW_READY", "clinical_validation": "NOT_PERFORMED"}
    _write(record_path, _json_bytes(record))
    print(f"Portable gallery and ZIP: {image_count} verified PNGs; {output}", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    export_review_package(args.source_run, args.output)


if __name__ == "__main__":
    main()
