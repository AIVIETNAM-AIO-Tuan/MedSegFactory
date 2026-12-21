"""R1 (EXP-2026-043) notebook plan: what Run all does, in order, from the sealed Drive state and the local disk.

cache (inputs checked, TRAIN24 counts, codec pilot; built once, sealed once) → training profile in disposable workers
(b = 2 on a GPU of >= 70 GiB, else 1; the next level only when the measurement leaves room; the fastest level that
completed is used) → training from the newest verified checkpoint → R0 reference pairs (read, else regenerate only the
missing ones into the separate reference folder) → sampler profile → 48 main pairs, then 28 auxiliary pairs (only the
missing ones) → diagnostic controls → scoring and the proposed decision, or the sealed score shown read-only.

The kernel never imports torch. Drive is written only through the Drive API (``r12.store``), never through the mount.
A GPU name, an estimate or a device change never stops the run (CROSS_DEVICE is recorded by the workers).
"""
from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path

from ..r12 import common as CM
from ..r12.runtime import Runner, gpu_query, task_reason
from . import config as RC

EXPERIMENT = "r043"
LABEL = "R1"
CONFIG = RC.CONFIG
PHASES = ("cache", "profile", "train", "r0", "sample", "controls", "score", "logs")
R0_RUN = "r0_reference"
CKPT = re.compile(r"ckpt/(\d{6})/(state\.pt|meta\.json)")
EXPORT_FILES = ("generated.npz", "generated_mri.nii.gz", "generated_mask.nii.gz", "generated_valid.nii.gz",
                "extras.json")

NOTEBOOK = {
    "file": "RHUH_GBM_Colab_R1_043.ipynb",
    "title": "R1 · EXP-2026-043 · Sinh đồng thời ảnh và nhãn sau mổ từ PRE trên nền K1",
    "intro": """# R1 · EXP-2026-043 · Sinh đồng thời MRI và nhãn sau mổ từ PRE (MSF 2D + 16 khối JCA)

**Notebook này làm gì.** Học một mô hình khuếch tán 2D (MedSegFactory, nạp nguyên trọng số, thêm 16 khối chú ý chéo \
ảnh–nhãn) để sinh **cùng lúc** ảnh T1ce sau mổ và nhãn (khoang yếu, phù, rET) trong vùng sửa F, trên nền K1 của EXP041, \
chỉ từ ảnh và mặt nạ PRE cùng một yêu cầu có/không rET. Mỗi lát nhìn thêm hai lát kề. Học 1.200 cập nhật trên 24 \
người TRAIN, rồi sinh 48 cặp chính (24 người × có/không rET) và 28 cặp phụ, chạy đối chứng chẩn đoán và chấm so với \
POST thật và với R0 (EXP041 bước 2.400).

**Cách chạy.** Chọn GPU, gắn Drive, rồi nhấn **Run all** một lần. Không có cờ nào phải đặt. Notebook tự kiểm dữ liệu \
vào, tự tìm mốc đã lưu để chạy tiếp, tự đo bộ nhớ GPU để chọn microbatch, học phần còn lại, sinh phần còn thiếu, chấm \
và hiện kết quả. Đổi loại GPU giữa chừng chỉ được ghi cờ CROSS_DEVICE, không làm dừng. Muốn dừng: bấm dừng cell **một \
lần**; notebook lưu mốc an toàn lên Drive rồi mới thoát. Lần sau nhấn Run all sẽ chạy tiếp. Mất runtime đột ngột có \
thể mất các bước sau mốc cuối đã lên Drive (in rõ khi chạy lại).

**Đầu vào (chỉ đọc qua Drive).** Ảnh PRE/POST T1ce và nhãn của 24 người TRAIN (RHUH-GBM đã đăng ký), codec HR của \
EXP034, 24 nền K1 và cặp R0 của EXP041, trọng số MedSegFactory và CLIP SD 1.5 tải từ nguồn đã khóa SHA-256.

**Đầu ra trên Drive** (`RHUH-GBM/EXP-2026-043/EXP-2026-043_R1_r1`, ghi qua Drive API): bộ đệm, checkpoint, trọng số \
cuối, 76 cặp ảnh–nhãn (NIfTI + NPZ), đối chứng, bảng điểm và đề xuất quyết định. Cặp R0 phải sinh bù (nếu có) nằm ở \
thư mục riêng `EXP-2026-043_R0_reference`.

**Cách đọc.** Khi học: mỗi 10 cập nhật in loss từng thành phần, LR, chuẩn gradient, tốc độ, bộ nhớ và thời gian còn \
lại. Probe (BIẾT ĐÍCH, không phải ảnh sinh) ở bước 0, 30, 60 rồi mỗi 60; preview SINH TỰ DO từ PRE (dải 9 lát) ở bước \
60, 120, 240, 480, 840, 1.200. Khi sinh: mỗi người một hình ba mặt cắt. Khi chấm: bảng theo người, tổng hợp với \
khoảng tin cậy bootstrap và đề xuất ITERATE, INCONCLUSIVE hoặc REJECT.

**Lưu ý.** Ảnh và nhãn sinh ra là **tổng hợp** theo yêu cầu giả định, không phải kết quả mổ thật hay ground truth. \
Điểm đo trên chính 24 người TRAIN (đã dùng để học) là mốc kỹ thuật, không phải đánh giá lâm sàng. Không mở DEV/TEST.
""",
}


def load_config(repo):
    return RC.load(repo)


def bundle_sha():
    return os.environ.get("R12_BUNDLE_SHA256", "unbundled")


def make_runner(*, transport, repo, local, home, hf, show=None, say=None, device=None, launcher=None, **options):
    """The kernel-side runner of R1 (``options`` pass through to ``r12.runtime.Runner``, e.g. session, wait)."""
    cfg = RC.load(repo)
    ref = cfg["drive"]["r0_reference"]
    return Runner(experiment=EXPERIMENT, label=LABEL, tag=cfg["tag"], names=cfg["drive"]["run"], phases=PHASES,
                  repo=repo, local=local, home=home, hf=hf, transport=transport, device=device, show=show, say=say,
                  launcher=launcher, runs={R0_RUN: (ref, ref[-1])}, **options)


# --------------------------------------------------------------------------------------------- state ----

def sealed_steps(entries):
    """Checkpoint updates whose state.pt AND meta.json are both sealed (a half pair is never used)."""
    seen = {}
    for rel in entries:
        hit = CKPT.fullmatch(rel)
        if hit:
            seen.setdefault(int(hit[1]), set()).add(hit[2])
    return sorted(s for s, kinds in seen.items() if kinds == {"state.pt", "meta.json"})


def unit_rels(alias, scenario, seed):
    return [f"{alias}/{scenario}_s{int(seed)}/{name}" for name in EXPORT_FILES]


def units(cfg, part):
    aliases = [f"TR{i:02d}" for i in range(1, 25)]
    main_seed = int(cfg["sampling"]["main_seed"])
    if part == "main":
        return [(a, n, main_seed) for a in aliases for n in ("H0", "H1")]
    out = []
    for a in cfg["sampling"]["aux_people"]:
        for s in cfg["sampling"]["aux_seeds"]:
            out += [(a, "H0", int(s)), (a, "H1", int(s))]
        out += [(a, n, main_seed) for n in ("D_Y", "D_X", "D_L")]
    return out


def sealed_units(entries, cfg, part):
    return [u for u in units(cfg, part) if all(rel in entries for rel in unit_rels(*u))]


def describe(runner):
    """Card, tag, device, paths, pin, sealed state per phase and the planned numbers."""
    cfg = RC.load(runner.repo)
    gpu = gpu_query()
    info = {"card": cfg["card"], "contract": cfg["contract"], "tag": cfg["tag"], "pin": cfg["pin"],
            "exp041_digest": cfg["exp041_digest"], "device": gpu[0] if gpu else "CPU (không thấy GPU)",
            "repo": str(runner.repo), "local": str(runner.local), "home": str(runner.home),
            "hf": str(runner.hf) if runner.hf else None, "drive": "/".join(cfg["drive"]["run"]),
            "r0_reference": "/".join(cfg["drive"]["r0_reference"]), "session": runner.session,
            "bundle": bundle_sha()}
    for key in ("card", "tag", "pin", "device", "repo", "local", "home", "drive", "r0_reference", "session", "bundle"):
        runner.say(f"{key}: {info[key]}")
    runner.say(f"kế hoạch: {cfg['train']['updates']} cập nhật × {cfg['train']['examples_per_update']} cặp lát, "
               f"{cfg['sampling']['pairs_main']} cặp chính + {cfg['sampling']['pairs_aux']} cặp phụ, "
               f"MSF + 16 JCA {cfg['model']['parameters']:,} tham số, DDIM {cfg['diffusion']['ddim_steps']} bước")
    try:
        state = drive_state(runner, cfg)
    except Exception as error:  # noqa: BLE001 - shown; run_all stops on the same error
        runner.say(f"Không đọc được trạng thái Drive: {type(error).__name__}: {CM.mask(error)[:300]}")
        info["drive_error"] = str(error)
        return info
    runner.show("table", [state])
    info["state"] = state
    return info


def drive_state(runner, cfg):
    cache = runner.sealed("cache", refresh=True)
    train = runner.sealed("train", refresh=True)
    sample = runner.sealed("sample", refresh=True)
    steps = sealed_steps(train)
    return {"bộ đệm": "manifest.json" in cache, "mốc Drive cao nhất": steps[-1] if steps else None,
            "học xong": "final/meta.json" in train,
            "R0 đã kiểm": "index.json" in runner.sealed("r0", refresh=True),
            "cặp chính": f"{len(sealed_units(sample, cfg, 'main'))}/{cfg['sampling']['pairs_main']}",
            "cặp phụ": f"{len(sealed_units(sample, cfg, 'aux'))}/{cfg['sampling']['pairs_aux']}",
            "đối chứng": "controls.json" in runner.sealed("controls", refresh=True),
            "chấm": "score.json" in runner.sealed("score", refresh=True)}


# ------------------------------------------------------------------------------------------ helpers ----

def kernel_publish(runner, phase, files, note, run=None):
    """Seal ``files`` in ``phase`` from the kernel (same outbox, retries and acknowledgement as a worker)."""
    seq = f"{time.time_ns():020d}-{uuid.uuid4().hex[:6]}"
    request = {"seq": seq, "phase": phase, "files": {k: str(Path(v).resolve()) for k, v in files.items()},
               "note": note, "session": runner.session, "tag": runner.tag, "run": run}
    CM.write_json(runner.root / "outbox" / f"{seq}.json", request)
    runner.drain()
    ack = CM.read_json(runner.root / "published" / f"{seq}.json")
    CM.require(ack.get("ok"), f"Drive seal of {phase} failed: {ack.get('error')}")
    return ack


def seal_logs(runner):
    """Seal the kernel logs and task status records under content-addressed names (never fails the run)."""
    files = {}
    for sub, pattern in (("", "logs/*.log"), ("status/", "status/*.json")):
        for p in sorted(runner.root.glob(pattern)):
            if p.is_file() and p.stat().st_size:
                files[f"{sub}{p.stem}-{CM.file_sha256(p)[:12]}{p.suffix}"] = p
    if not files or runner.drive is None:
        return None
    try:
        return kernel_publish(runner, "logs", files, "logs")
    except Exception as error:  # noqa: BLE001 - logs are a record, not a result
        runner.say(f"Không niêm phong được log ({type(error).__name__}: {CM.mask(error)[:200]}); log vẫn ở máy")
        return None


def common_extra():
    return {"bundle_sha256": bundle_sha()}


def hydrate_all(runner, phase, run=None, dest_root=None):
    entries = runner.sealed(phase, refresh=True, run=run)
    if entries:
        runner.hydrate(phase, sorted(entries), run=run, dest_root=dest_root)
    return entries


def _task(runner, steps, task, **kw):
    extra = {**common_extra(), **kw.pop("extra", {})}
    status = runner.run_task(task, extra=extra, **kw)
    steps.append({"task": task + (f" {extra.get('part')}" if extra.get("part") else "")
                  + (f" b={extra['b']}" if "b" in extra else ""), "status": status})
    return status


# ------------------------------------------------------------------------------------------- profile ----

def _train_profile(runner, b):
    path = runner.root / "profile" / f"train_b{b}_{runner.session}.json"
    return CM.read_json(path) if path.is_file() else None


def profile_training(runner, cfg, steps):
    """Runtime §3.2: start at b = 2 on a GPU of >= 70 GiB (else 1); an OOM goes one level down; after a success the
    next level is tried in its own worker when the measurements leave room (with two measured levels, a linear
    extrapolation of the reserved peak must stay below the device memory). Returns (status, b, records)."""
    levels = sorted(int(v) for v in cfg["train"]["microbatches"])
    gpu = gpu_query()
    total_gib = gpu[0]["total_mib"] / 1024 if gpu and gpu[0]["total_mib"] else 0.0
    b = int(cfg["train"]["start_microbatch_large_gpu"] if total_gib >= cfg["train"]["large_gpu_gib"]
            else cfg["train"]["start_microbatch_small_gpu"])
    done, tried = {}, set()
    direction = None
    while b in levels and b not in tried:
        tried.add(b)
        rec = _train_profile(runner, b)
        if rec is None:
            status = _task(runner, steps, "profile", extra={"b": b})
            if status != "DONE":
                return status, None, done
            rec = _train_profile(runner, b)
            CM.require(rec is not None, "The profile worker left no record")
        if rec["oom"]:
            runner.say(f"Profile b={b}: OOM ở trạng thái dùng một lần → thử mức nhỏ hơn")
            if direction == "up":
                break
            direction = "down"
            lower = [v for v in levels if v < b]
            if not lower:
                break
            b = lower[-1]
            continue
        done[b] = rec
        runner.say(f"Profile b={b}: {rec['seconds_per_update']:.2f} s/update · đỉnh cấp phát/đặt chỗ "
                   f"{_gib(rec['peak_allocated_gib'])}/{_gib(rec['peak_reserved_gib'])} GiB trên "
                   f"{_gib(rec['total_gib'])} GiB")
        if direction == "down":
            break
        higher = [v for v in levels if v > b]
        if not higher or not _room(done, higher[0], rec.get("total_gib")):
            break
        direction = "up"
        b = higher[0]
    if not done:
        return "MEMORY_LIMIT", None, done
    best = min(done, key=lambda v: done[v]["seconds_per_update"])
    runner.say(f"Chọn microbatch {best} (nhanh nhất trong các mức đã chạy trọn bài profile)")
    return "DONE", best, done


def _gib(v):
    return "—" if v is None else f"{v:.1f}"


def _room(done, nxt, total):
    """True when trying ``nxt`` is reasonable: one measured level → try; two → extrapolated reserved peak < total."""
    if total is None:
        return True
    pts = sorted((b, r["peak_reserved_gib"]) for b, r in done.items() if r.get("peak_reserved_gib") is not None)
    if len(pts) < 2:
        return not pts or pts[-1][1] < total
    (b1, p1), (b2, p2) = pts[-2], pts[-1]
    guess = p2 + (p2 - p1) * (nxt - b2) / (b2 - b1)
    return guess < total


def sampler_batches(runner):
    path = runner.root / "profile" / f"sample_{runner.session}.json"
    if not path.is_file():
        return None
    rec = CM.read_json(path)
    return {"small": int(rec.get("small_best", 1)), "large": int(rec.get("large_best", 1))}


# ------------------------------------------------------------------------------------------- run all ----

def run_all(runner):
    """Run all once (runtime contract §1): returns {"status", "steps", "decision", ...}."""
    cfg = RC.load(runner.repo)
    result = {"tag": cfg["tag"], "session": runner.session, "steps": [], "status": None, "decision": None}
    runner.clear_pause()
    try:
        result["status"] = _run(runner, cfg, result)
    except CM.Blocked as error:
        result["status"], result["reason"] = "BLOCKED", str(error)
        runner.say(f"BLOCKED: {CM.mask(error)}")
    except Exception as error:
        if type(error).__name__ in ("StoreError", "Pending"):
            result["status"], result["reason"] = "BLOCKED", f"{type(error).__name__}: {error}"
            runner.say(f"BLOCKED (Drive): {CM.mask(error)}")
        else:
            raise
    finally:
        seal_logs(runner)
    if result["status"] not in ("DONE", "PAUSED") and not result.get("reason"):
        result["reason"] = task_reason(runner, result["steps"])
    runner.show("table", result["steps"] or [{"task": "—", "status": result["status"]}])
    runner.say(f"Kết thúc lượt Run all: {result['status']}" + (f" · đề xuất {result['decision']}"
                                                                if result["decision"] else ""))
    return result


def _run(runner, cfg, result):
    steps = result["steps"]
    # 1. cache: hydrate a sealed cache (SHA-256 checked), else build it once; the worker verifies and seals.
    if "manifest.json" in runner.sealed("cache", refresh=True):
        hydrate_all(runner, "cache")
    status = _task(runner, steps, "cache")
    if status != "DONE":
        return status
    CM.require("manifest.json" in runner.sealed("cache", refresh=True), "The cache is not sealed on Drive")

    # 2. training (profile in disposable workers, then resume from the newest verified checkpoint).
    train = runner.sealed("train", refresh=True)
    if "final/meta.json" not in train:
        status, b, records = profile_training(runner, cfg, steps)
        result["profile_train"] = {str(k): {f: v.get(f) for f in ("seconds_per_update", "peak_allocated_gib",
                                                                   "peak_reserved_gib", "total_gib")}
                                   for k, v in (records or {}).items()}
        if status != "DONE":
            return status
        files = {p.name: p for p in sorted((runner.root / "profile").glob(f"train_b*_{runner.session}.json"))}
        if files:
            kernel_publish(runner, "profile", files, "training profile")
        for rel in ("plan.json", "started.json"):
            if rel in train:
                runner.hydrate("train", [rel])
        steps_sealed = sealed_steps(train)
        if steps_sealed:
            top = steps_sealed[-1]
            rels = sorted(r for r in train if r.startswith(f"ckpt/{top:06d}/"))
            runner.hydrate("train", rels)
            runner.say(f"Mốc Drive cao nhất {top} đã có ở máy (SHA-256 đã kiểm)")
        status = _task(runner, steps, "train", extra={"microbatch": b}, sealed={"train": train})
        if status != "DONE":
            return status
        train = runner.sealed("train", refresh=True)
        CM.require("final/meta.json" in train, "The final weights are not sealed on Drive after training")
    runner.hydrate("train", ["final/meta.json", "final/weights.pt"])

    # 3. R0 reference pairs (read; else regenerate only the missing ones into the separate reference folder).
    r0 = runner.sealed("r0", refresh=True)
    hydrate_all(runner, "r0", run=R0_RUN, dest_root=runner.root / "r0")
    if "index.json" in r0:
        runner.hydrate("r0", ["index.json"])
    else:
        status = _task(runner, steps, "r0")
        if status != "DONE":
            return status

    # 4. sampling: 48 main pairs, then 28 auxiliary pairs (only units not sealed yet).
    sample = hydrate_all(runner, "sample")
    missing = {part: len(units(cfg, part)) - len(sealed_units(sample, cfg, part)) for part in ("main", "aux")}
    if any(missing.values()):
        runner.say(f"Còn thiếu {missing['main']} cặp chính và {missing['aux']} cặp phụ")
        status = _task(runner, steps, "profile_sample")
        if status != "DONE":
            return status
        batch = sampler_batches(runner) or {"small": 1, "large": 1}
        files = {p.name: p for p in sorted((runner.root / "profile").glob(f"sample_{runner.session}.json"))}
        if files:
            kernel_publish(runner, "profile", files, "sampler profile")
        for part in ("main", "aux"):
            if not missing[part]:
                continue
            status = _task(runner, steps, "sample", extra={"part": part, "batch": batch})
            if status != "DONE":
                return status
        sample = runner.sealed("sample", refresh=True)
        left = {part: len(units(cfg, part)) - len(sealed_units(sample, cfg, part)) for part in ("main", "aux")}
        CM.require(not any(left.values()), f"Units still missing after sampling: {left}")

    # 5. diagnostic controls (oracle states; never used to choose anything).
    if "controls.json" in runner.sealed("controls", refresh=True):
        runner.hydrate("controls", ["controls.json"])
        show_saved_controls(runner)
    else:
        status = _task(runner, steps, "controls")
        if status != "DONE":
            return status

    # 6. scoring from the saved files, or the sealed score shown read-only.
    if "score.json" in runner.sealed("score", refresh=True):
        result["decision"] = show_saved_score(runner)
        return "DONE"
    status = _task(runner, steps, "score")
    if status != "DONE":
        return status
    saved = runner.root / "score" / "score.json"
    if saved.is_file():
        result["decision"] = CM.read_json(saved)["decision"]["decision"]
    return "DONE"


def show_saved_controls(runner):
    data = CM.read_json(runner.root / "controls" / "controls.json")
    runner.say("Đối chứng đã chạy trước đó: hiện bảng đã lưu (oracle, chẩn đoán)")
    runner.show("table", data["rows"])


def show_saved_score(runner):
    runner.hydrate("score", ["score.json"])
    data = CM.read_json(runner.root / "score" / "score.json")
    runner.say("Run đã chấm trước đó: hiện bảng đã lưu (score.json), không chấm lại")
    for title, rows in (("Bảng chấm đầy đủ", data["rows"]), ("Tổng hợp theo người", list(data["people"].values())),
                        ("Điều khiển phụ", data["aux"]), ("Ghép đúng so với tráo mask", data["pairing"])):
        runner.say(title)
        runner.show("table", rows or [{"—": "không có dòng"}])
    decision = data["decision"]
    runner.show("table", [{"kiểm": k, "đạt": v} for k, v in decision["checks"].items()])
    runner.say(f"ĐỀ XUẤT QUYẾT ĐỊNH R1: {decision['decision']} · {'; '.join(decision['reasons']) or '—'}")
    return decision["decision"]
