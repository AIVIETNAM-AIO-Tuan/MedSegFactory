"""Cells of the R1 (EXP-2026-043) and R2 (EXP-2026-044) Colab notebooks (imported by build_r12_notebooks.py).

Both notebooks carry the SAME bundle (base64, SHA-256 checked before anything is cloned or extracted) and differ only
in the experiment they run: ``rhuh_synthesis.<r043|r044>.plan``. Run all once: setup → code → Drive (mount to read,
Drive API to write) → state → run. No flag, no approval cell, no stop on a GPU name or an estimate.
The intro text is read from the plan module inside the bundle (``NOTEBOOK``), so notebook and code cannot drift.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import zipfile

PIN = "dedb42af23f4e9fef10b8b89a8be8fb58e465381"
FORK = "https://github.com/AIVIETNAM-AIO-Tuan/MedSegFactory.git"
BRANCH = "exp-2026-017-skeleton-fixes"
EXPERIMENTS = {
    "r043": {"label": "R1", "slug": "r1_043", "gpu": "G4",
             "sources": {"dữ liệu TRAIN24": ["RHUH-GBM", "synthesis", "EXP-2026-001"],
                         "codec EXP034": ["RHUH-GBM", "EXP-2026-034", "EXP-2026-034_r1"],
                         "K1 và R0 của EXP041": ["RHUH-GBM", "EXP-2026-041", "EXP-2026-041_K1r_HYBRID16_r1"]}},
    "r044": {"label": "R2", "slug": "r2_044", "gpu": "G4",
             "sources": {"dữ liệu TRAIN24": ["RHUH-GBM", "synthesis", "EXP-2026-001"],
                         "K1 của EXP041": ["RHUH-GBM", "EXP-2026-041", "EXP-2026-041_K1r_HYBRID16_r1"]}},
}


def lines(text):
    out = text.strip("\n").split("\n")
    return [s + "\n" for s in out[:-1]] + [out[-1]]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {"cellView": "form"}, "outputs": [],
            "source": lines(text)}


def b64_lines(blob, width=100):
    s = base64.b64encode(blob).decode()
    return "\n".join(f'    "{s[i:i + width]}"' for i in range(0, len(s), width))


def plan_notebook(blob, experiment):
    """``NOTEBOOK`` of rhuh_synthesis/<experiment>/plan.py read from the bundle (a literal dict, never imported)."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        src = z.read(f"rhuh_synthesis/{experiment}/plan.py").decode("utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "NOTEBOOK" for t in node.targets):
            value = ast.literal_eval(node.value)
            assert {"file", "title", "intro"} <= set(value), "NOTEBOOK needs file, title and intro"
            return value
    raise AssertionError(f"{experiment}/plan.py has no NOTEBOOK literal")


SETUP = '''
#@title 1 · Thiết lập (đường dẫn, GPU, ổ tạm) {{ display-mode: "form" }}
import os
import shutil
import subprocess
import sys
from pathlib import Path

EXPERIMENT, LABEL = "{experiment}", "{label}"
WORK = Path("/content/{slug}_repo")
LOCAL = Path("/content/{slug}_local")
HF = Path("/content/{slug}_hf")
MOUNT = Path("/content/drive/MyDrive")
HOME = MOUNT / "RHUH-GBM"
PIN = "{pin}"
FORK, BRANCH = "{fork}", "{branch}"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_HOME"] = str(HF)
print(f"{{LABEL}} · {{EXPERIMENT}} · mã nền {{PIN[:12]}} · Run all một lần, không có cờ nào phải đặt")
print("Đọc qua mount (chỉ đọc):", " · ".join("/".join(v) for v in {sources}.values()))
print("Ghi lên Drive: chỉ qua Drive API, vào thư mục run của thí nghiệm (không ghi qua mount)")
if shutil.which("nvidia-smi"):
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv"],
                       capture_output=True, text=True)
    print(q.stdout.strip())
else:
    print("KHÔNG THẤY GPU: notebook vẫn kiểm mã và Drive, nhưng các pha học/sinh cần runtime GPU.")
print("Ổ tạm /content còn", round(shutil.disk_usage("/content").free / 2**30, 1), "GiB")
'''

BUNDLE = '''
#@title 2a · Gói mã R1/R2 ({n_files} tệp, base64) {{ display-mode: "form" }}
BUNDLE_SHA256 = "{sha}"
BUNDLE_FILES = {n_files}
import base64
BUNDLE = base64.b64decode(
{b64}
)
'''

CODE = '''
#@title 2 · Mã nguồn: kiểm gói, commit nền, cài thư viện { display-mode: "form" }
import hashlib
import importlib.metadata as md
import io
import platform
import zipfile
from pathlib import PurePosixPath

if hashlib.sha256(BUNDLE).hexdigest() != BUNDLE_SHA256:
    raise RuntimeError("Gói mã không khớp SHA-256: dừng, không clone, không giải nén")
with zipfile.ZipFile(io.BytesIO(BUNDLE)) as z:
    names = z.namelist()
    if len(names) != BUNDLE_FILES or len(set(names)) != len(names) or z.testzip() is not None:
        raise RuntimeError("Gói mã thiếu tệp, trùng tên hoặc hỏng")
    for name in names:
        rel = PurePosixPath(name)
        if (rel.is_absolute() or ".." in rel.parts or "\\\\" in name
                or rel.parts[0] not in ("configs", "rhuh_synthesis", "scripts") or rel.suffix not in (".py", ".json")):
            raise ValueError(f"Tên tệp không hợp lệ trong gói: {name}")
    PAYLOAD = {n: z.read(n) for n in names}
print("Gói mã đúng SHA-256", BUNDLE_SHA256[:16], "·", BUNDLE_FILES, "tệp")

if not WORK.exists():
    print("Lấy mã nền", PIN[:12], "từ fork", flush=True)
    subprocess.run(["git", "clone", "--quiet", "--branch", BRANCH, FORK, str(WORK)], check=True)
    subprocess.run(["git", "-C", str(WORK), "checkout", "--quiet", "--detach", PIN], check=True)
head = subprocess.check_output(["git", "-C", str(WORK), "rev-parse", "HEAD"], text=True).strip()
if head != PIN:
    raise RuntimeError(f"{WORK} đang ở {head[:12]}, không phải {PIN[:12]}. Dùng runtime sạch (Disconnect and delete runtime).")
if subprocess.run(["git", "-C", str(WORK), "diff", "--quiet", "HEAD", "--"]).returncode:
    raise RuntimeError("Mã nền đã bị sửa trong runtime này. Dùng runtime sạch.")
for name, data in PAYLOAD.items():
    dest = WORK / name
    if not dest.resolve().is_relative_to(WORK.resolve()):
        raise ValueError(f"Đường dẫn vượt thư mục: {name}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    if dest.read_bytes() != data:
        raise RuntimeError(f"{name} đã có trong {WORK} nhưng khác gói. Dùng runtime sạch.")
for package in ("r12", "r043", "r044"):
    extra = sorted(p.name for p in (WORK / "rhuh_synthesis" / package).glob("*.py")
                   if f"rhuh_synthesis/{package}/{p.name}" not in PAYLOAD)
    if extra:
        raise RuntimeError(f"Tệp lạ trong rhuh_synthesis/{package}: {extra}. Dùng runtime sạch.")
os.chdir(WORK)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
os.environ["R12_BUNDLE_SHA256"] = BUNDLE_SHA256
from rhuh_synthesis import colab_packages
print("Cài thư viện theo danh sách của dự án", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *colab_packages.DATA, *colab_packages.MODEL], check=True)


def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "không có"


print(f"Python {platform.python_version()} · torch {version('torch')} · diffusers {version('diffusers')} · "
      f"transformers {version('transformers')} · numpy {version('numpy')} · nibabel {version('nibabel')}")
import importlib
PLAN = importlib.import_module(f"rhuh_synthesis.{EXPERIMENT}.plan")
CFG = PLAN.load_config(WORK)
print(f"Cấu hình {CFG['experiment']} · tag {CFG['tag']} · card {CFG['card']} · hợp đồng chạy {CFG['contract']}")
'''

DRIVE = '''
#@title 3 · Drive: mount để đọc, Drive API để ghi { display-mode: "form" }
from google.colab import auth, drive
drive.mount("/content/drive")
auth.authenticate_user()
from rhuh_synthesis.native24 import storage as S
from rhuh_synthesis.r12.store import google_transport
TRANSPORT = google_transport()
for label, names in SOURCES.items():
    on_mount = MOUNT.joinpath(*names)
    folder = S.resolve(TRANSPORT, list(names))
    print(f"{label}: mount {'có' if on_mount.is_dir() else 'KHÔNG THẤY'} · API {'có' if folder else 'KHÔNG THẤY'} · {'/'.join(names)}")
    if not on_mount.is_dir() or folder is None:
        raise FileNotFoundError(f"Không thấy {'/'.join(names)} qua mount hoặc API. Kiểm shortcut RHUH-GBM và tài khoản.")
    api_names = {i["name"] for i in TRANSPORT.list(folder)}
    mount_names = set(os.listdir(on_mount))
    if not api_names & mount_names:
        raise RuntimeError(f"{label}: mount và API thấy hai thư mục khác nhau hoàn toàn (khác tài khoản hoặc shortcut "
                           "trỏ sai). Mount Drive và đăng nhập API bằng cùng một tài khoản.")
    if api_names != mount_names:
        print(f"   CẢNH BÁO {label}: mount và API lệch {len(api_names ^ mount_names)} tên (mount có thể chưa đồng bộ)")
print("Mount và Drive API cùng thấy dữ liệu nguồn")
'''

STATE = '''
#@title 4 · Trạng thái đã lưu (chỉ đọc) { display-mode: "form" }
RUNNER = PLAN.make_runner(transport=TRANSPORT, repo=WORK, local=LOCAL, home=HOME, hf=HF)
INFO = PLAN.describe(RUNNER)
'''

RUN = '''
#@title 5 · Run all: kiểm → tiếp tục → học → sinh → chấm { display-mode: "form" }
print("Bấm dừng cell MỘT lần = tạm dừng an toàn (lưu mốc lên Drive rồi thoát); lần hai = buộc dừng worker.")
OUT = PLAN.run_all(RUNNER)
print()
print("KẾT QUẢ", LABEL, "·", OUT["status"], "·", OUT.get("decision") or "", "·", OUT.get("reason") or "")
if OUT["status"] == "PAUSED":
    print("Đã tạm dừng an toàn. Nhấn Run all lần sau để chạy tiếp từ mốc đã lưu.")
elif OUT["status"] not in ("DONE",):
    print("Chưa xong. Log từng worker:", RUNNER.root / "logs", "· Nhấn Run all lại sau khi xử lý nguyên nhân ở trên.")
print("Không công khai ảnh, nhãn, trọng số hay notebook có kết quả.")
'''


def notebook(experiment, blob, manifest):
    info = EXPERIMENTS[experiment]
    meta = plan_notebook(blob, experiment)
    sha = hashlib.sha256(blob).hexdigest()
    cells = [md(meta["intro"]),
             code(SETUP.format(experiment=experiment, label=info["label"], slug=info["slug"], pin=PIN, fork=FORK,
                               branch=BRANCH, sources=repr(info["sources"])) + f"SOURCES = {info['sources']!r}\n"),
             code(BUNDLE.format(n_files=len(manifest), sha=sha, b64=b64_lines(blob))),
             code(CODE), code(DRIVE), code(STATE), code(RUN)]
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU",
                       "colab": {"provenance": [], "machine_shape": "hm", "gpuType": info["gpu"],
                                 "name": meta["file"]},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"},
                       "r12": {"experiment": experiment, "label": info["label"], "title": meta["title"],
                               "bundle_sha256": sha, "bundle_files": len(manifest), "base_git": PIN}},
          "nbformat": 4, "nbformat_minor": 0}
    return meta["file"], nb


def notebooks(blob, manifest):
    out = {}
    for experiment in EXPERIMENTS:
        name, nb = notebook(experiment, blob, manifest)
        out[name] = nb
    return out
