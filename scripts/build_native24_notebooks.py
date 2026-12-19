"""Build the B6 and B7 Colab notebooks (EXP-2026-036 / EXP-2026-037 r1) with one shared, SHA-checked code bundle.

Usage: python build_native24_notebooks.py <main repo> <out dir> [--tree <new dir> --parent-tests <dir>]

--tree builds a test tree: a full checkout of the pinned commit (as the notebooks clone it) that shares the objects
of <main repo>, the bundle extracted on top exactly as the notebooks do (a file the pin already holds must
have the same bytes), the parent tests from --parent-tests (the fork worktree's tests/, written for the pinned code)
and the B6/B7/EXP035 tests from <main repo>/tests. Run the tests there with NATIVE24_NOTEBOOKS=<out dir> and
NATIVE24_PIN_REPO=<main repo>.

The bundle = the 36 files of the verified EXP035 bundle (bytes taken from notebooks/RHUH_GBM_Colab_msf3d_035_r1.ipynb,
checked against its EXPECTED_SHA) + native24 + the two arm configs + the two CLIs from the main repo. No tests.
The pinned fork commit dedb42a supplies everything else. The zip is deterministic (sorted names, fixed times).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

PIN = "dedb42af23f4e9fef10b8b89a8be8fb58e465381"
EXP035_SHA = "600b5ce073724f2457fd5abca406d9b1d8939dadf575cd4e709147164f1b05f0"
NEW_FILES = ("configs/experiments/EXP-2026-036.json", "configs/experiments/EXP-2026-037.json",
             "scripts/run_msf3d_036.py", "scripts/run_msf3d_037.py")

ARMS = {
    "B6": {"exp": "EXP-2026-036", "tag": "EXP-2026-036_B6_r1", "slug": "msf036_b6", "other": "B7",
           "other_nb": "RHUH_GBM_Colab_msf3d_037_B7_r1.ipynb",
           "title": "B6 · MRI toàn thể tích", "card": "EXP-2026-036.md",
           "policy": "global / all",
           "what": "MRI được sinh trên **toàn khung** (cả trong và ngoài F); loss ảnh là MSE ε trên toàn latent. "
                   "Không ghép PRE trong lúc học hay lúc lấy mẫu; EDIT chỉ là bản ghép sau cùng để đối chiếu.",
           "question": "Khi UNet thấy đủ 24 người và nhánh nhãn tập trung vào vùng phẫu thuật, MRI sinh toàn khung có "
                       "giữ được hình thái và tương phản của khoang không? B6 là đối chứng cho việc neo PRE ở B7."},
    "B7": {"exp": "EXP-2026-037", "tag": "EXP-2026-037_B7_r1", "slug": "msf037_b7", "other": "B6",
           "other_nb": "RHUH_GBM_Colab_msf3d_036_B6_r1.ipynb",
           "title": "B7 · MRI cục bộ có neo PRE", "card": "EXP-2026-037.md",
           "policy": "pre_anchor_F / roi_F",
           "what": "MRI chỉ được tự sinh **trong g** (ô latent chạm F). Ngoài g, cả lúc học và ở mỗi bước DDIM, hàng "
                   "ảnh nhận lại q(zPRE, t, nhiễu riêng của luồng ảnh); loss ảnh chỉ tính trong g.",
           "question": "Neo giải phẫu PRE ngoài F và học trực tiếp vùng cần sửa có cho MRI tốt hơn bên trong F mà vẫn "
                       "giữ được nhãn khoang, phù và rET so với B6 không?"},
}


def exp035_bundle(repo):
    nb = json.loads((repo / "notebooks/RHUH_GBM_Colab_msf3d_035_r1.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][2]["source"])
    assert re.search(r'EXPECTED_SHA = "([0-9a-f]{64})"', src).group(1) == EXP035_SHA
    body = src[src.index("base64.b64decode(") + len("base64.b64decode("):src.rindex(")")]
    blob = base64.b64decode("".join(re.findall(r'"([A-Za-z0-9+/=]*)"', body)))
    assert hashlib.sha256(blob).hexdigest() == EXP035_SHA, "EXP035 bundle differs from its own SHA"
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return {n: z.read(n) for n in z.namelist()}


def bundle(repo):
    files = exp035_bundle(repo)
    parent = sorted(files)
    native = sorted(p for p in (repo / "rhuh_synthesis/native24").glob("*.py"))
    for p in native:
        files[p.relative_to(repo).as_posix()] = p.read_bytes()
    for rel in NEW_FILES:
        files[rel] = (repo / rel).read_bytes()
    for name, data in files.items():
        assert b"\r\n" not in data, f"{name} has CRLF"
        assert not name.startswith("tests/") and Path(name).suffix in (".py", ".json"), name
        assert not re.search(rb"RHUH-\d+", data, re.IGNORECASE) or name.endswith(".py"), name
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 19, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, files[name])
    blob = buf.getvalue()
    manifest = {n: hashlib.sha256(files[n]).hexdigest() for n in sorted(files)}
    return blob, manifest, parent, [p.relative_to(repo).as_posix() for p in native] + list(NEW_FILES)


def lines(text):
    out = text.strip("\n").split("\n")
    return [s + "\n" for s in out[:-1]] + [out[-1]]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text)}


def code(text, title=None, form=True):
    meta = {"cellView": "form"} if form else {}
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [], "source": lines(text)}


def b64_lines(blob, width=100):
    s = base64.b64encode(blob).decode()
    return "\n".join(f'    "{s[i:i + width]}"' for i in range(0, len(s), width))


def notebook(arm, blob, manifest, parent, new):
    a = ARMS[arm]
    tag, slug, exp, other = a["tag"], a["slug"], a["exp"], a["other"]
    sha = hashlib.sha256(blob).hexdigest()
    n_files = len(manifest)
    cells = []
    cells.append(md(f"""
# {a['title']}

**{exp} · `{tag}` · notebook chạy · ngày dựng 19/12/2026**

{a['question']}

| Mục | Nội dung |
|---|---|
| Người học diffusion | 24 người TRAIN RHUH-GBM (7 có rET, 17 không). Mỗi người đúng 100 lượt trong 1.200 cập nhật |
| Mô hình | UNet Native 3D HYBRID16 (16 điểm JCA) học lại từ MSF `checkpoint-300`; VAE HR Balanced + Tversky của EXP034 và CLIP đóng băng |
| Chính sách ảnh của {arm} | `{a['policy']}`. {a['what']} |
| Nhãn (giống B6 và B7) | Chỉ khoang ID1, phù ID2, rET ID3 **trong F** lấy từ PRE. Ngoài F là *chưa gán nhãn* (`label_valid = 0`), không phải nền âm |
| Điều kiện | Học và `oracle24` dùng khung K và cờ h lấy từ ca thật (oracle). `pre24` chỉ dùng PRE + kịch bản, chạy riêng |
| Giới hạn | Đo trên chính 24 người đã học: không đánh giá tổng quát hóa, không có kết luận lâm sàng, không PROMOTE |

**Thời gian và dung lượng ước tính trước khi đo** (theo tốc độ B5 trên G4, *chưa đo lại cho {arm}*; ô 5 thay bằng số đo của chính GPU này):

| Việc | Khối lượng | Ước tính |
|---|---|---|
| Học | 1.200 cập nhật × 2 ca (2.400 microbatch) | ~12,9 giờ (38,75 s/bước của B5) |
| `oracle24` (mặc định trong `run`) | 72 cặp = 24 người × 3 seed | ~5,6 giờ |
| `pre24` (chỉ khi chọn riêng) | 48 cặp = 24 người × h 0/1 | ~3,7 giờ |
| Tổng học + 72 cặp | | **~19 giờ GPU**, chưa gồm dựng cache, D1 6 lần × 24 người, I/O và gián đoạn |
| Cache TRAIN24 chung | Dựng **một lần cho cả B6 và B7** (`RHUH-GBM/EXP-2026-036_037_cache/`), seal một lần, không sửa | ~2,5–3 GiB (tính từ kích thước tensor, chưa đo); thời gian dựng: ô 5 in ước tính thô |
| Drive của run | 3 mốc đầy đủ (300/600/900, ~22,7 GiB mỗi mốc) + final (~7,6 GiB) + cặp sinh + log | **~77–80 GiB mỗi nhánh** (không gồm cache chung); cổng ngân sách giữ thêm ~22,7 GiB cho một mốc PAUSE ngoài lịch |
| Ổ tạm của runtime | 2 mốc cục bộ + cache + HF | ≥ 47 GiB trống |
| VRAM | B5 trên G4 (95 GiB): đo thử đỉnh 89,8 GiB không staging (không đạt dự phòng), 85,0 GiB có staging (đạt); học thật đỉnh 80,1 GiB, chấm 37,4 GiB | **Nên chọn G4.** Chưa đo trên A100, không hứa A100 40/80 GiB vừa. Suy từ số B5 (chưa kiểm): bản đo thử có staging cần ~85 GiB, hơn phần dùng được của A100 80 GB (~79 GiB), nên A100 80 GB nhiều khả năng dừng ở `MEMORY_LIMIT` ngay sau `profile`, trước khi tạo run |

**Cách dùng** (mỗi lần chọn một `ACTION` ở ô 1 rồi *Run all*; mặc định `check` không cần GPU, không cần Drive):

1. `check` → kiểm gói mã, cấu hình và phép tính nhẹ trên CPU.
2. `inspect` → xem trạng thái trên Drive và máy (chỉ đọc).
3. `preflight` → khóa 24 người, đối chiếu số liệu (đọc dữ liệu qua mount, ghi vào thư mục thử `{tag}_trial`).
4. `profile` → đo VRAM, RAM, ổ đĩa, thời gian trên GPU này (bước thử không tính vào 1.200 bước).
5. `cache` (tùy chọn, GPU) → dựng cache TRAIN24 chung nếu chưa có, hoặc tải về và kiểm nếu đã seal. Không tạo run. `run` tự làm bước này nên có thể bỏ qua.
6. `run` + `APPROVE_BUDGET = True` sau khi đọc ước tính → tạo run, dùng cache chung, học, D1, sinh và chấm 72 cặp, xác minh, báo cáo.
7. Sau khi mất runtime: `inspect` để xem mốc → `run` với `RESUME = True`. Đã có final thì chỉ sinh/chấm tiếp.
8. `pre24` (48 cặp chỉ từ PRE), `score`, `verify`, `report` khi cần; `compare` (CPU) sau khi cả B6 và B7 có báo cáo.

**Cache chung.** Notebook nào tới trước thì dựng và seal cache; notebook kia chờ (mỗi 5 phút, tối đa 4 giờ, bấm Stop để thôi chờ), rồi tải về và kiểm từng tệp với preflight của chính nó trước khi học. Cache đã seal không bao giờ bị ghi lại. Mỗi run ghi con trỏ tới đúng manifest cache trong `claim.json`; khi resume và trước khi học, notebook kiểm lại con trỏ của cả hai nhánh.

**Ngân sách.** `MAX_GPU_HOURS` / `MAX_DRIVE_GIB` là **mốc hỏi duyệt cho mỗi nhánh, không phải ngân sách đã cấp**. Trước `run` và mỗi lần resume, notebook cộng: giờ GPU đã dùng (từ log trên Drive), việc còn lại, dựng cache nếu phiên này dựng, dữ liệu đã seal, mốc ngoài lịch đã có, dự phòng một mốc PAUSE, và tổng của cả hai nhánh. Vượt mốc thì dừng và hỏi duyệt; Drive không đủ chỗ trống thì dừng, không học.

**Dừng an toàn**: bấm Stop ở ô 6 **một lần** chỉ *yêu cầu* tạm dừng (worker dừng ở ranh giới cập nhật; khi sinh: sau cặp đang làm), hoặc tạo một tệp tên bắt đầu bằng `PAUSE` trong `RHUH-GBM/{exp}/{tag}/control/` trên Drive (được đọc mỗi 5 phút). **Giữ runtime kết nối cho tới khi thấy dòng `PAUSE complete … safe to disconnect`**: dòng này chỉ in sau khi mốc mới nhất đã seal và được kiểm SHA-256 trên Drive. Thấy `PAUSE NOT confirmed` thì đừng ngắt: chạy `inspect`. Bấm lần hai mới dừng worker ngay; bản seal trước đó trên Drive vẫn dùng được.

{other} ở notebook riêng [`{a['other_nb']}`]({a['other_nb']}), chạy song song trên runtime khác được. Nên chọn cùng loại GPU (G4) cho hai nhánh; khác GPU chỉ ghi `CROSS_DEVICE`, không chặn. Mỗi tag chỉ một phiên ghi. [Card](../experiments/registry/{a['card']}) · [Hợp đồng chung](../docs/msf3d/B6_B7_TRAIN24.md)
"""))
    cells.append(code(f'''
#@title 1 · Điều khiển {arm} (tag khóa cứng) {{ display-mode: "form" }}
ACTION = "check"  #@param ["check", "inspect", "preflight", "profile", "cache", "run", "score", "pre24", "verify", "report", "compare"]
RESUME = False  #@param {{type:"boolean"}}
APPROVE_BUDGET = False  #@param {{type:"boolean"}}
MAX_GPU_HOURS = 24.0  #@param {{type:"number"}}
MAX_DRIVE_GIB = 100.0  #@param {{type:"number"}}

import os
import shutil
import subprocess
import sys
from pathlib import Path

ARM, RUN_TAG, EXPERIMENT = "{arm}", "{tag}", "{exp}"
WORK = Path("/content/{slug}_repo")
LOCAL = Path("/content/{slug}_local")
HF = Path("/content/{slug}_hf")
MOUNT = Path("/content/drive/MyDrive")
PIN = "{PIN}"
FORK, BRANCH = "https://github.com/AIVIETNAM-AIO-Tuan/MedSegFactory.git", "exp-2026-017-skeleton-fixes"
ACTIONS = ("check", "inspect", "preflight", "profile", "cache", "run", "score", "pre24", "verify", "report", "compare")
if ACTION not in ACTIONS:
    raise ValueError(f"ACTION phải là một trong {{ACTIONS}}")
if RESUME and ACTION != "run":
    print("Lưu ý: RESUME chỉ có tác dụng với ACTION='run'.")
if not (0 < MAX_GPU_HOURS and 0 < MAX_DRIVE_GIB):
    raise ValueError("MAX_GPU_HOURS và MAX_DRIVE_GIB phải dương")
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_HOME"] = str(HF)
GPU_ACTIONS = ("profile", "cache", "run", "score", "pre24")
DRIVE_ACTIONS = tuple(a for a in ACTIONS if a != "check")
print(f"{{ARM}} · {{RUN_TAG}} · ACTION={{ACTION}} · RESUME={{RESUME}} · APPROVE_BUDGET={{APPROVE_BUDGET}} · "
      f"mốc hỏi duyệt mỗi nhánh {{MAX_GPU_HOURS}} giờ GPU / {{MAX_DRIVE_GIB}} GiB Drive")
print("Đọc qua mount : RHUH-GBM/synthesis/EXP-2026-001 (TRAIN24), RHUH-GBM/EXP-2026-034/EXP-2026-034_r1 (codec HR)")
print(f"Ghi qua Drive API: RHUH-GBM/{{EXPERIMENT}}/{{RUN_TAG}}/ (và {{RUN_TAG}}_trial/ trước khi nhận run); "
      "cache chung RHUH-GBM/EXP-2026-036_037_cache/ (seal một lần cho cả hai nhánh)")
print(f"Thư mục máy   : {{WORK}} (mã), {{LOCAL}} (run cục bộ), {{HF}} (MSF và CLIP)")
print("Khối lượng    : 1.200 cập nhật · 2.400 microbatch · 100 lượt/người · 72 cặp oracle24 · 48 cặp pre24 khi chọn")
if ACTION in GPU_ACTIONS:
    if shutil.which("nvidia-smi"):
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                            "--format=csv"], capture_output=True, text=True)
        print(q.stdout.strip())
    else:
        print("KHÔNG THẤY GPU: hãy chọn runtime GPU (nên chọn G4, xem dòng VRAM ở đầu notebook) trước khi chạy " + ACTION)
print("Ổ tạm /content còn", round(shutil.disk_usage("/content").free / 2**30, 1), "GiB")
'''))
    cells.append(code(f'''
#@title 2a · Gói mã B6/B7 ({n_files} tệp, base64) {{ display-mode: "form" }}
BUNDLE_SHA256 = "{sha}"
BUNDLE_FILES = {n_files}
import base64
BUNDLE = base64.b64decode(
{b64_lines(blob)}
)
'''))
    cells.append(code('''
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
        if (rel.is_absolute() or ".." in rel.parts or "\\\\" in name or rel.parts[0] not in ("configs", "rhuh_synthesis", "scripts")
                or rel.suffix not in (".py", ".json")):
            raise ValueError(f"Tên tệp không hợp lệ trong gói: {name}")
    PAYLOAD = {n: z.read(n) for n in names}
print("Gói mã đúng SHA-256", BUNDLE_SHA256[:16], "·", BUNDLE_FILES, "tệp (EXP035 đã chạy + native24 + 2 cấu hình + 2 CLI)")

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
extra = sorted(p.name for p in (WORK / "rhuh_synthesis" / "native24").glob("*.py")
               if f"rhuh_synthesis/native24/{p.name}" not in PAYLOAD)
if extra:
    raise RuntimeError(f"Tệp lạ trong native24: {extra}. Dùng runtime sạch.")
os.chdir(WORK)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
from rhuh_synthesis import colab_packages
print("Cài thư viện theo danh sách của dự án", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *colab_packages.DATA, *colab_packages.MODEL], check=True)

from rhuh_synthesis.native24 import cli, progress, selfcheck
from rhuh_synthesis.native24 import config as C
from rhuh_synthesis.native24 import locks as L


def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "không có"


CFG = C.load(WORK, ARM)
print(f"Python {platform.python_version()} · torch {version('torch')} · diffusers {version('diffusers')} · "
      f"transformers {version('transformers')} · numpy {version('numpy')}")
print(f"Cấu hình {ARM}: tag {CFG['tag']} · chính sách {CFG['policy']['image_policy']}/{CFG['policy']['image_loss']} · "
      f"khối khoa học {C.SCIENCE_SHA256[:12]} · science lock {L.science_lock(CFG)[:12]} · package {L.package_lock()[:12]}")
report = selfcheck.run(WORK, ARM, say=lambda line: None)
if not report["ok"]:
    raise RuntimeError("Tự kiểm gói thất bại: " + "; ".join(c["check"] for c in report["checks"] if not c["ok"]))
print("Tự kiểm gói:", len(report["checks"]), "mục đạt")


def make_supervisor(transport):
    """A fresh supervisor (new session id) from the current cell-1 values; the same path as the CLI."""
    argv = [ACTION, "--repo", str(WORK), "--local", str(LOCAL), "--hf", str(HF), "--mount", str(MOUNT),
            "--max-gpu-hours", str(MAX_GPU_HOURS), "--max-drive-gib", str(MAX_DRIVE_GIB), "--tag", RUN_TAG]
    argv += ["--resume"] if RESUME else []
    argv += ["--approve-budget"] if APPROVE_BUDGET else []
    args = cli.parser(ARM).parse_args(argv)
    C.check_tag(args.tag, ARM)
    return cli.supervisor(ARM, args, transport)


if ACTION == "check":
    OUT = make_supervisor(None).act("check")
    print("KẾT QUẢ check:", OUT["status"])
'''))
    cells.append(code('''
#@title 3 · Drive và trạng thái (chỉ đọc) { display-mode: "form" }
import json
TRANSPORT = None
if ACTION in DRIVE_ACTIONS:
    from google.colab import auth, drive
    drive.mount("/content/drive")
    auth.authenticate_user()
    TRANSPORT = cli.google_transport()
    from rhuh_synthesis.native24 import storage as S
    sci = CFG["science"]
    checks = {"dữ liệu TRAIN24": sci["data"]["synthesis_root"], "codec EXP034": sci["parent"]["exp034_run"]}
    for label, names in checks.items():
        on_mount = MOUNT.joinpath(*names)
        folder = S.resolve(TRANSPORT, list(names))
        print(f"{label}: mount {'có' if on_mount.is_dir() else 'KHÔNG THẤY'} · API {'có' if folder else 'KHÔNG THẤY'} · {'/'.join(names)}")
        if not on_mount.is_dir() or folder is None:
            raise FileNotFoundError(f"Không thấy {'/'.join(names)} qua mount hoặc API. Kiểm shortcut RHUH-GBM và tài khoản.")
        api_names = {i["name"] for i in TRANSPORT.list(folder)}
        mount_names = set(os.listdir(on_mount))
        if not api_names & mount_names:
            raise RuntimeError(f"{label}: mount và API thấy hai thư mục khác nhau hoàn toàn (khác tài khoản hoặc "
                               "shortcut trỏ sai). Mount Drive và đăng nhập API bằng cùng một tài khoản.")
        if api_names != mount_names:
            print(f"   CẢNH BÁO {label}: mount và API lệch {len(api_names ^ mount_names)} tên (mount có thể chưa đồng "
                  f"bộ). Chỉ qua mount: {sorted(mount_names - api_names)[:3]} · chỉ qua API: "
                  f"{sorted(api_names - mount_names)[:3]}")
    print("Mount và Drive API cùng thấy dữ liệu nguồn (shortcut được theo đúng đích)")
else:
    print("check không cần Drive: chỉ hiện trạng thái trên máy này")
SUP = make_supervisor(TRANSPORT)
if ACTION == "inspect":
    OUT = SUP.act("inspect")
else:
    STATE = progress.inspect(SUP)
'''))
    cells.append(code('''
#@title 4 · Dữ liệu TRAIN24 (preflight) { display-mode: "form" }
def show_preflight(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    c, t = doc["counts"], doc["totals"]
    print(f"TRAIN {len(doc['aliases'])}/24 · dương {c['positive']} · âm {c['negative']} · mảnh ID3 {c['pieces']} · "
          f"khung lớn {c['large']} · nhỏ {24 - c['large']}")
    print(f"F {t['F']:,} / A {t['A']:,} voxel ({100 * t['F'] / t['A']:.2f}% gộp) · W trong F {t['W_in_F']:,}/{t['W']:,} · "
          f"ID3 trong V {t['id3_in_V']:,}/{t['id3']:,} · mảnh nguyên trong F {t['pieces_intact_in_F']}/{c['pieces']}")
    print(f"Phù hợp lệ ngoài F {t['id2_valid_outside_F']:,} voxel ở {t['id2_outside_F_cases']} ca · lấp ngoài F "
          f"{t['missing_support_cases']} ca ({t['missing_support']:,} voxel) · chênh mốc: {doc['baseline_differences'] or 'không'}")
    try:
        import pandas as pd
        from IPython.display import display
        cols = ["alias", "history_alias", "positive", "large", "F", "omega", "W_in_F", "id3_in_V", "pieces",
                "pieces_complete_in_F", "id2_valid_outside_F", "missing_support"]
        display(pd.DataFrame(doc["table"])[cols])
    except ImportError:
        pass


if ACTION == "preflight":
    OUT = make_supervisor(TRANSPORT).act("preflight")
pre = LOCAL / RUN_TAG / "run" / "preflight.json"
if pre.exists():
    show_preflight(pre)
else:
    print("Chưa có preflight trên máy này (chọn ACTION='preflight', hoặc 'run' tự làm).")
'''))
    cells.append(code('''
#@title 5 · Bộ nhớ và thời gian (profile) { display-mode: "form" }
def show_profile(folder):
    for mode in ("direct", "staged"):
        path = folder / f"profile-{mode}.json"
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        dev = doc.get("device", {})
        print(f"[{mode}] {doc['status']} · {dev.get('gpu')} {dev.get('total_gib', 0):.1f} GiB · guard {doc['guard_gib']:.1f} GiB · "
              f"staging đỉnh {doc['staged_peak_gib']:.1f} GiB · RAM còn {doc['available_ram_gib']:.1f} GiB")
        for r in doc["updates"]:
            print(f"   cập nhật {r['name']:6s} {r['seconds']:7.1f} s · reserved {r['peak_reserved_gib']:6.2f} GiB · "
                  f"free {r['free_gib']:6.2f} GiB · {'đạt' if r['fits'] else 'KHÔNG ĐẠT guard'}")
        if doc.get("d1"):
            print(f"   D1 (2 ca) {doc['d1']['seconds_two_cases']:.1f} s · reserved {doc['d1']['peak_reserved_gib']:.2f} GiB")
        for size, s in (doc.get("sampling") or {}).items():
            print(f"   DDIM {size} {s['seconds_per_step']:.2f} s/bước · reserved {s['peak_reserved_gib']:.2f} GiB")
        est = doc.get("estimate")
        if est:
            print(f"   ƯỚC TÍNH: học {est['train_hours']:.1f} h · D1 {est['d1_hours']:.1f} h · oracle24 {est['oracle24_hours']:.1f} h · "
                  f"I/O mốc {est['checkpoint_io_hours']:.1f} h · tổng run {est['total_run_hours']:.1f} h · pre24 {est['pre24_hours']:.1f} h")
            print(f"   Drive ~{est['drive_gib']:.1f} GiB (+pre24 {est['drive_gib_with_pre24'] - est['drive_gib']:.1f}) · ổ tạm "
                  f"~{est['local_disk_gib']:.1f} GiB · giả định: {est['notes']}")


if ACTION == "profile":
    if ACTION in GPU_ACTIONS and not shutil.which("nvidia-smi"):
        raise RuntimeError("profile cần GPU: chọn runtime GPU (nên G4)")
    OUT = make_supervisor(TRANSPORT).act("profile")
folder = LOCAL / RUN_TAG / "profile"
if any(folder.glob("profile-*.json")):
    show_profile(folder)
else:
    print("Chưa có profile trên máy này. Đo lại trên mỗi runtime và mỗi khi đổi GPU (run tự đo).")
'''))
    cells.append(code('''
#@title 6 · Xác nhận và chạy { display-mode: "form" }
MAIN = ("cache", "run", "score", "pre24", "verify", "report", "compare")
if ACTION in MAIN:
    if ACTION in GPU_ACTIONS and not shutil.which("nvidia-smi"):
        raise RuntimeError(f"{ACTION} cần GPU: chọn runtime GPU (nên G4)")
    if ACTION == "run" and not APPROVE_BUDGET:
        print("APPROVE_BUDGET=False: run chỉ làm preflight + profile rồi in ước tính, không học. "
              "Đọc số, rồi bật APPROVE_BUDGET (và nâng mốc MAX_GPU_HOURS / MAX_DRIVE_GIB nếu bạn duyệt) ở ô 1.")
    print(f"{ARM}: chính sách ảnh {CFG['policy']['image_policy']}/{CFG['policy']['image_loss']} · nhãn roi_F · native · HYBRID16. "
          "Bấm Stop một lần = yêu cầu PAUSE: giữ runtime tới khi thấy 'PAUSE complete … safe to disconnect'; "
          "lần hai = dừng worker ngay.")
    OUT = make_supervisor(TRANSPORT).act(ACTION)
    print()
    print("KẾT QUẢ", ACTION, "·", OUT["status"], "·", OUT.get("phase") or "", "·", OUT.get("reason") or "")
    for key in ("favours", "last_local", "last_remote_verified", "pause_sealed", "flags", "pairs", "review", "tracks",
                "pointer", "estimate"):
        if OUT.get(key) not in (None, [], {}):
            value = OUT[key]
            if key == "estimate":
                value = {k: value.get(k) if not isinstance(value.get(k), float) else round(value[k], 2)
                         for k in ("gpu_hours_total", "gpu_hours_used", "drive_gib_total", "drive_gib_needed_now")}
            print(f"   {key}: {value}")
    for line in OUT.get("reasons") or []:
        print("   lý do:", line)
    if OUT["status"] not in ("DONE", "READY", "COMPARED", "ITERATE", "NO_ARM_PASSED", "INCONCLUSIVE"):
        print("Chưa xong. Log của từng worker:", SUP.logs.parent, "· Xem ô 3 (ACTION='inspect') để biết mốc còn dùng được.")
else:
    print("ACTION", ACTION, "không chạy ở ô này.")
'''))
    cells.append(code('''
#@title 7 · Tiến trình (chỉ đọc tệp đã có) { display-mode: "form" }
PROGRESS = progress.progress(SUP)  # reads local files only: no Drive call, no lease
print("Yêu cầu dừng khi ô 6 đang bận: tạo tệp PAUSE (ví dụ PAUSE.txt) trong Drive "
      f"RHUH-GBM/{EXPERIMENT}/{RUN_TAG}/control/. Worker đọc mỗi 5 phút, seal rồi dừng ở ranh giới cập nhật. "
      "Lần chạy sau tự bỏ qua các tệp PAUSE cũ.")
'''))
    cells.append(code('''
#@title 8 · Báo cáo và xác minh { display-mode: "form" }
DOWNLOAD_REVIEW = False  #@param {type:"boolean"}
REPORT = progress.report_view(SUP)  # local files only
local = REPORT["local"]
print(f"Học: mốc cục bộ {local['checkpoints'][-3:] or 'chưa có'} · final {'có' if local['final'] else 'chưa có'} · "
      f"oracle24 {local['oracle24_pairs']}/72 · pre24 {local['pre24_pairs']}/48 (0 = PRE_NOT_RUN)")
if not (local["final"] and local["oracle24_pairs"] >= 72):
    print("CHƯA HOÀN TẤT: thiếu final hoặc cặp oracle24 trên máy này; trạng thái trên Drive xem ở ô 3.")
if REPORT["review"]:
    review = Path(REPORT["review"])
    print("Review:", review, "· mở report.html trong thư mục này (không gọi dịch vụ ngoài)")
    if DOWNLOAD_REVIEW:
        archive = shutil.make_archive(str(LOCAL / f"{RUN_TAG}-review-{review.name}"), "zip", review)
        from google.colab import files
        files.download(archive)
if TRANSPORT is not None and SUP.run_folder() is not None:
    print("Thư mục run trên Drive: https://drive.google.com/drive/folders/" + SUP.run_folder())
print("Không công khai ảnh, nhãn, trọng số, review hay notebook có kết quả.")
'''))
    nb = {"cells": cells, "metadata": {"accelerator": "GPU",
                                       "colab": {"provenance": [], "machine_shape": "hm", "gpuType": "G4",
                                                 "name": f"RHUH_GBM_Colab_msf3d_{exp[-3:]}_{arm}_r1.ipynb"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"},
                                       "native24": {"arm": arm, "tag": tag, "bundle_sha256": sha,
                                                    "bundle_files": n_files, "base_git": PIN,
                                                    "exp035_bundle_sha256": EXP035_SHA}},
          "nbformat": 4, "nbformat_minor": 0}
    return nb


OWN_TESTS = ("native24_world.py", "test_native24_shared_*.py", "test_exp035_*.py", "test_exp036_b6_*.py",
             "test_exp037_b7_*.py")


def tree(repo, blob, target, parent_tests):
    """The test tree described in the module docstring; refuses an existing folder."""
    import shutil
    import subprocess

    target = Path(target)
    if target.exists():
        raise SystemExit(f"{target} exists: choose a new folder")
    git = ["git", "-c", "core.autocrlf=false", "-c", "advice.detachedHead=false"]
    subprocess.run(git + ["clone", "--quiet", "--shared", "--no-checkout", str(repo), str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "config", "core.autocrlf", "false"], check=True)
    subprocess.run(git + ["-C", str(target), "checkout", "--quiet", "--detach", PIN], check=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            data, path = z.read(name), target / name
            if path.exists() and path.read_bytes() != data:
                raise SystemExit(f"{name}: the pinned commit holds other bytes")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    tests = target / "tests"
    tests.mkdir()
    own = sorted({p for pattern in OWN_TESTS for p in (repo / "tests").glob(pattern)})
    for p in own:
        shutil.copy2(p, tests / p.name)
    names = {p.name for p in own}
    for p in sorted(Path(parent_tests).glob("*.py")):
        if p.name not in names:
            shutil.copy2(p, tests / p.name)
    print(f"tree {target}: pin {PIN[:12]} + bundle, {len(own)} own tests, "
          f"{len(list(tests.glob('*.py'))) - len(own)} parent tests")


def main():
    args = sys.argv[1:]
    target = parent_tests = None
    if "--tree" in args:
        i = args.index("--tree")
        target = args.pop(i + 1)
        args.pop(i)
        j = args.index("--parent-tests")
        parent_tests = args.pop(j + 1)
        args.pop(j)
    repo, out = Path(args[0]), Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    blob, manifest, parent, new = bundle(repo)
    (out / "bundle_manifest.json").write_text(json.dumps({"sha256": hashlib.sha256(blob).hexdigest(),
                                                          "bytes": len(blob), "files": manifest,
                                                          "from_exp035": parent, "new": new}, indent=1),
                                              encoding="utf-8", newline="\n")
    for arm, a in ARMS.items():
        name = f"RHUH_GBM_Colab_msf3d_{a['exp'][-3:]}_{arm}_r1.ipynb"
        text = json.dumps(notebook(arm, blob, manifest, parent, new), ensure_ascii=False, indent=1) + "\n"
        (out / name).write_text(text, encoding="utf-8", newline="\n")
        print(name, len(text), "bytes")
    print("bundle", hashlib.sha256(blob).hexdigest(), len(blob), "bytes,", len(manifest), "files")
    if target is not None:
        tree(repo, blob, target, parent_tests)


if __name__ == "__main__":
    main()
