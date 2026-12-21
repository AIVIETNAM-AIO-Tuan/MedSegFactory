"""R2 (EXP-2026-044) notebook plan: what Run all does, in order, from the sealed Drive state and the local disk.

check inputs (``prepare``) → find the verified state of every model → profile in a disposable worker (b = 4, then 2,
1, 1 + activation checkpointing only after an OOM; the first level that completes is used; a GPU name, an estimate or a
device change never stops the run) → FULL, OOF-A, OOF-B, OOF-C in that order, each in its own process, resuming from
the highest verified checkpoint of THAT model → backgrounds (FULL 24, OOF 24; only missing ones are generated) → the
read-only OOF/FULL hand-off manifests → score in the separate evaluation root, or the sealed score shown read-only.

The kernel never imports torch. Drive is written only through the Drive API (``r12.store``), never through the mount.
"""
from __future__ import annotations

import re
import time
import uuid
from pathlib import Path

from ..r12 import common as CM
from ..r12.runtime import Runner, gpu_query, task_reason
from . import config as C
from . import output as O

EXPERIMENT = "r044"
LABEL = "R2"
CONFIG = C.CONFIG
PHASES = ("run", "FULL", "OOF-A", "OOF-B", "OOF-C", "backgrounds", "score", "logs")
LEVELS = ((4, False), (2, False), (1, False), (1, True))
PREFLIGHT = "preflight.json"
CKPT = re.compile(r"ckpt/(\d{6})/(state\.pt|meta\.json)")

NOTEBOOK = {
    "file": "RHUH_GBM_Colab_R2_044.ipynb",
    "title": "R2 · EXP-2026-044 · Nền MRI từ PRE bằng UNet 3D trực tiếp",
    "intro": """# R2 · EXP-2026-044 · Nền MRI tổng hợp từ PRE bằng UNet 3D

**Notebook này làm gì.** Học bốn UNet 3D nhỏ giống hệt nhau về kiến trúc để vẽ lại **nền MRI** trong vùng quanh khối \
u trước mổ (vùng U), chỉ từ ảnh PRE và mặt nạ trước mổ: một mô hình FULL học cả 24 người TRAIN và ba mô hình OOF-A, \
OOF-B, OOF-C, mỗi mô hình học 16 người và chỉ vẽ nền cho 8 người nó chưa thấy. Sau đó xuất 24 nền FULL và 24 nền \
ngoài fold (OOF), rồi chấm so với ảnh POST thật. Bên ngoài U nền giữ nguyên ảnh PRE.

**Cách chạy.** Chọn GPU, gắn Drive, rồi nhấn **Run all** một lần. Không có cờ nào phải đặt. Notebook tự kiểm dữ liệu \
vào, tự tìm mốc đã lưu để chạy tiếp, tự đo bộ nhớ GPU để chọn cỡ microbatch, học phần còn lại, xuất nền và chấm. Đổi \
loại GPU giữa chừng chỉ được ghi cờ CROSS_DEVICE, không làm dừng. Muốn dừng: bấm dừng cell **một lần**; notebook lưu \
mốc an toàn lên Drive rồi mới thoát. Lần sau nhấn Run all sẽ chạy tiếp từ mốc đó. Mất runtime đột ngột có thể mất \
các bước sau mốc cuối đã lên Drive.

**Đầu vào.** Ảnh PRE và POST T1ce của 24 người TRAIN (RHUH-GBM, đã đăng ký), mặt nạ trước mổ, và 24 nền K1 của \
EXP041 chỉ để so sánh. Thiếu K1 thì vẫn học, xuất và chấm; phép so với K1 được ghi là thiếu.

**Đầu ra trên Drive** (`RHUH-GBM/EXP-2026-044/EXP-2026-044_R2_r1`, ghi qua Drive API): checkpoint và trọng số cuối \
của 4 mô hình; 24 nền FULL và 24 nền OOF dạng NIfTI (MRI float32 và miền hợp lệ uint8) cùng NPZ hình học; bảng điểm, \
ảnh so sánh và đề xuất quyết định. Gói nền OOF không chứa ảnh POST hay nhãn.

**Cách đọc.** Khi học: mỗi 10 bước in loss, tốc độ, bộ nhớ và thời gian còn lại; ở bước 0, 60, 120 và mỗi 200 bước \
in ảnh PRE / fill / B / POST và số đo trên hai người đầu **trong tập học của chính mô hình đó**. Khi chấm: mỗi người \
một ảnh ba mặt cắt PRE / fill / K1 / OOF / FULL / POST / |OOF−P|, rồi bảng theo người, theo fold, tổng hợp với \
khoảng tin cậy bootstrap và đề xuất ITERATE, INCONCLUSIVE, REJECT hoặc BLOCKED. Điểm chính là MAE trên vùng U sạch \
của nền OOF trừ MAE của ảnh tô sẵn (fill); số âm nghĩa là nền OOF gần POST hơn fill.

**Lưu ý.** Nền là ảnh **tổng hợp**, không phải ảnh thật hay ground truth. Vùng quanh rET bị loại khỏi huấn luyện nên \
nền chỉ là ứng viên, không bảo đảm sạch rET. Điểm đo trên chính 24 người TRAIN là mốc kỹ thuật, không phải đánh giá \
lâm sàng hay kết quả phân đoạn. R2 không tạo nhãn.
""",
}


def load_config(repo):
    return C.load(repo)


def make_runner(*, transport, repo, local, home, hf, show=None, say=None, device=None, launcher=None, **options):
    """The kernel-side runner of R2 (``options`` pass through to ``r12.runtime.Runner``, e.g. session, wait)."""
    cfg = C.load(repo)
    return Runner(experiment=EXPERIMENT, label=LABEL, tag=cfg["tag"], names=cfg["drive"]["run"], phases=PHASES,
                  repo=repo, local=local, home=home, hf=hf, transport=transport, device=device, show=show, say=say,
                  launcher=launcher, **options)


# --------------------------------------------------------------------------------------------- state ----

def sealed_steps(entries):
    """Checkpoint steps whose state.pt AND meta.json are both sealed (a half pair is never used)."""
    seen = {}
    for rel in entries:
        hit = CKPT.fullmatch(rel)
        if hit:
            seen.setdefault(int(hit[1]), set()).add(hit[2])
    return sorted(s for s, kinds in seen.items() if kinds == {"state.pt", "meta.json"})


def local_steps(model_dir):
    """Local checkpoint steps whose state.pt matches the SHA-256 in its meta.json (mtime is never used)."""
    out = []
    root = Path(model_dir) / "ckpt"
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        meta, state = d / "meta.json", d / "state.pt"
        if d.is_dir() and d.name.isdigit() and meta.is_file() and state.is_file():
            try:
                if CM.file_sha256(state) == CM.read_json(meta).get("state_sha256"):
                    out.append(int(d.name))
            except (OSError, ValueError):
                continue
    return out


def final_sealed(entries):
    return "final/weights.pt" in entries and "final/final.json" in entries


def model_states(runner, cfg):
    rows = []
    for m in C.MODELS:
        entries = runner.sealed(m, refresh=True)
        steps, local = sealed_steps(entries), local_steps(runner.root / m)
        traces = sorted(rel for rel in entries if rel.startswith("started-"))
        rows.append({"model": m, "học": len(C.train_set(cfg, m)), "cập nhật": cfg["models"][m]["updates"],
                     "xong (Drive)": final_sealed(entries), "mốc Drive cao nhất": max(steps) if steps else None,
                     "mốc máy cao nhất": max(local) if local else None, "lượt đã bắt đầu": len(traces)})
    return rows


def describe(runner):
    """Card, tag, device, paths, pin, latest verified step per model, remaining phases and planned numbers."""
    cfg = C.load(runner.repo)
    gpu = gpu_query()
    info = {"card": cfg["card"], "contract": cfg["contract"], "tag": cfg["tag"], "pin": cfg["pin"],
            "exp041_digest": cfg["exp041_digest"], "device": gpu[0] if gpu else "CPU (không thấy GPU)",
            "repo": str(runner.repo), "local": str(runner.local), "home": str(runner.home),
            "hf": str(runner.hf) if runner.hf else None, "drive": "/".join(cfg["drive"]["run"]),
            "session": runner.session, "planned": {"updates": cfg["train"]["total_updates"],
                                                   "per_model": {m: cfg["models"][m]["updates"] for m in C.MODELS},
                                                   "backgrounds": {"FULL": 24, "OOF": 24},
                                                   "tiles_touching_U": cfg["inputs"]["tiles_touching_U"],
                                                   "parameters": cfg["unet"]["parameters"]}}
    for key in ("card", "tag", "pin", "device", "repo", "local", "home", "drive", "session"):
        runner.say(f"{key}: {info[key]}")
    runner.say(f"kế hoạch: {cfg['train']['total_updates']} cập nhật (FULL 1.200 + 3 × 800), 24 nền FULL + 24 nền OOF, "
               f"{cfg['inputs']['tiles_touching_U']} tile chạm U, UNet {cfg['unet']['parameters']:,} tham số")
    try:
        rows = model_states(runner, cfg)
        bg = runner.sealed("backgrounds", refresh=True)
        sc = runner.sealed("score", refresh=True)
        pre = PREFLIGHT in runner.sealed("run", refresh=True)
    except Exception as error:  # noqa: BLE001 - shown; run_all stops on the same error
        runner.say(f"Không đọc được trạng thái Drive: {type(error).__name__}: {CM.mask(error)[:300]}")
        info["drive_error"] = str(error)
        return info
    runner.show("table", rows)
    n_bg = {kind: sum(all(rel in bg for rel in O.rels(kind, a).values()) for a in C.ALIASES)
            for kind in ("FULL", "OOF")}
    remaining = ([] if pre else ["kiểm đầu vào"]) + [r["model"] for r in rows if not r["xong (Drive)"]]
    remaining += [f"nền {k} ({24 - n}/24 còn thiếu)" for k, n in n_bg.items() if n < 24]
    remaining += [] if any(rel.endswith("score.json") for rel in sc) else ["chấm"]
    runner.say("pha còn lại: " + (", ".join(remaining) if remaining else "không (chỉ hiện bảng đã lưu)"))
    info.update(models=rows, backgrounds=n_bg, remaining=remaining, preflight=pre)
    return info


# ------------------------------------------------------------------------------------------ helpers ----

def kernel_publish(runner, phase, files, note):
    """Seal ``files`` in ``phase`` from the kernel (same outbox, retries and acknowledgement as a worker)."""
    seq = f"{time.time_ns():020d}-{uuid.uuid4().hex[:6]}"
    request = {"seq": seq, "phase": phase, "files": {k: str(Path(v).resolve()) for k, v in files.items()},
               "note": note, "session": runner.session, "tag": runner.tag}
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


def _profile_records(runner):
    folder = runner.root / "run" / "profile"
    out = {}
    for p in sorted(folder.glob(f"{runner.session}-b*.json")) if folder.is_dir() else []:
        rec = CM.read_json(p)
        out[(int(rec["microbatch"]), bool(rec["checkpointing"]))] = rec
    return out


def profile(runner, sealed_run, steps):
    """The first memory level that completes the profile in its own worker (b = 4 first); None if none fits."""
    have = _profile_records(runner)
    for level in LEVELS:
        rec = have.get(level)
        if rec is None:
            status = runner.run_task("profile", extra={"microbatch": level[0], "checkpointing": level[1]},
                                     sealed={"run": sealed_run})
            steps.append({"task": f"profile b{level[0]}{'+ckpt' if level[1] else ''}", "status": status})
            if status != "DONE":
                return status, None
            rec = _profile_records(runner).get(level)
            CM.require(rec is not None, "The profile worker left no record")
        if rec["status"] == "COMPLETED":
            runner.say(f"chọn microbatch {level[0]}{' + checkpoint activation' if level[1] else ''}: "
                       f"{rec['train']['seconds_per_update']:.3f} s/cập nhật đo thật")
            return "DONE", (level, rec)
        runner.say(f"microbatch {level[0]}: OOM trong profile ({rec.get('error')}); thử mức nhỏ hơn")
    return "MEMORY_LIMIT", None


def hydrate_resume(runner, model, entries):
    steps = sealed_steps(entries)
    if not steps:
        return None
    top = steps[-1]
    local = local_steps(runner.root / model)
    if local and max(local) >= top:
        return max(local)
    runner.hydrate(model, [f"ckpt/{top:06d}/state.pt", f"ckpt/{top:06d}/meta.json"])
    runner.say(f"{model}: đã tải mốc Drive bước {top} về máy (SHA-256 đã kiểm)")
    return top


def handoff(runner, cfg):
    """Read-only OOF and FULL manifests in ``backgrounds`` (sealed entries + records; one OOF background per person,
    each from the model that did not learn that person)."""
    entries = runner.sealed("backgrounds", refresh=True)
    files = {}
    for kind in ("FULL", "OOF"):
        records = {}
        for alias in C.ALIASES:
            rel = O.rels(kind, alias)["record.json"]
            runner.hydrate("backgrounds", [rel])
            records[alias] = CM.read_json(runner.root / "backgrounds" / rel)
            prov = records[alias]["provenance"]
            if kind == "OOF":
                CM.require(prov["model"] == C.oof_model_of(cfg, alias) and alias not in prov["train"],
                           f"OOF/{alias}: background from {prov['model']}, which is not its out-of-fold model")
            else:
                CM.require(prov["model"] == "FULL", f"FULL/{alias}: background from {prov['model']}")
        manifest = O.manifest(kind, entries, records, cfg["tag"])
        path = runner.root / "backgrounds" / kind / "manifest.json"
        CM.write_json(path, manifest)
        files[f"{kind}/manifest.json"] = path
    kernel_publish(runner, "backgrounds", files, "hand-off manifests")
    runner.say("Bàn giao: OOF/manifest.json và FULL/manifest.json đã niêm phong (chỉ đọc, không có POST hay nhãn)")


def show_saved(runner, rel):
    from . import score as S

    runner.hydrate("score", [rel])
    result = CM.read_json(runner.root / "score" / rel)
    runner.say(f"Run đã chấm trước đó: hiện bảng đã lưu ({rel}), không chấm lại")
    for title, rows in S.report_tables(result):
        runner.say(title)
        runner.show("table", rows)
    for alias in C.ALIASES:
        png = f"{result['attempt']}/montages/{alias}.png"
        if png in runner.sealed("score"):
            runner.hydrate("score", [png])
            runner.show("image", str(runner.root / "score" / png))
    decision = result["summary"]["decision"]
    runner.say(f"ĐỀ XUẤT QUYẾT ĐỊNH R2: {decision}")
    return decision


# ------------------------------------------------------------------------------------------- run all ----

def run_all(runner, *, rescore=False):
    """Run all once (runtime contract §1): returns {"status", "steps", "decision", ...}."""
    cfg = C.load(runner.repo)
    result = {"tag": cfg["tag"], "session": runner.session, "steps": [], "status": None, "decision": None}
    runner.clear_pause()
    try:
        result["status"] = _run(runner, cfg, result, rescore)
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
    runner.say(f"Kết thúc lượt Run all: {result['status']}" + (f" · đề xuất {result['decision']}"
                                                                if result["decision"] else ""))
    return result


def _run(runner, cfg, result, rescore):
    steps = result["steps"]
    sealed_run = runner.sealed("run", refresh=True)
    if PREFLIGHT in sealed_run:
        runner.hydrate("run", [PREFLIGHT])
    status = runner.run_task("prepare", sealed={"run": sealed_run})
    steps.append({"task": "prepare", "status": status})
    if status != "DONE":
        return status
    sealed_run = runner.sealed("run", refresh=True)
    CM.require(PREFLIGHT in sealed_run, "The preflight is not sealed on Drive after prepare")
    runner.hydrate("run", [PREFLIGHT])
    todo = [m for m in C.MODELS if not final_sealed(runner.sealed(m, refresh=True))]
    level = (cfg["train"]["start_microbatch"], False)
    if todo:
        status, chosen = profile(runner, sealed_run, steps)
        if status != "DONE":
            return status
        level, rec = chosen
        result["profile"] = {"microbatch": level[0], "checkpointing": level[1],
                             "seconds_per_update": rec["train"]["seconds_per_update"]}
        for i, m in enumerate(todo):
            entries = runner.sealed(m, refresh=True)
            hydrate_resume(runner, m, entries)
            remaining = sum(int(cfg["models"][n]["updates"]) for n in todo[i + 1:])
            status = runner.run_task("train", extra={"model": m, "microbatch": level[0], "checkpointing": level[1],
                                                     "profile_seconds": rec["train"]["seconds_per_update"],
                                                     "remaining": remaining},
                                     sealed={"run": sealed_run, m: entries})
            steps.append({"task": f"train {m}", "status": status})
            seal_logs(runner)
            if status != "DONE":
                return status
    else:
        runner.say("Cả bốn mô hình đã có trọng số cuối niêm phong; không học lại")
    for m in C.MODELS:
        kind = C.kind_of(m)
        bg = runner.sealed("backgrounds", refresh=True)
        outs = C.output_set(cfg, m)
        have = [a for a in outs if all(rel in bg for rel in O.rels(kind, a).values())]
        if len(have) == len(outs):
            continue
        entries = runner.sealed(m, refresh=True)
        CM.require(final_sealed(entries), f"{m}: no sealed final weights")
        runner.hydrate(m, ["final/weights.pt", "final/final.json"])
        runner.hydrate("backgrounds", [O.rels(kind, a)["record.json"] for a in have])
        status = runner.run_task("export", extra={"model": m, "microbatch": level[0]},
                                 sealed={"run": sealed_run, m: entries, "backgrounds": bg})
        steps.append({"task": f"export {m}", "status": status})
        if status != "DONE":
            return status
    bg = runner.sealed("backgrounds", refresh=True)
    if not all(rel in bg for rel in ("OOF/manifest.json", "FULL/manifest.json")):
        handoff(runner, cfg)
        bg = runner.sealed("backgrounds", refresh=True)
    sc = runner.sealed("score", refresh=True)
    if "main/score.json" in sc and not rescore:
        result["decision"] = show_saved(runner, "main/score.json")
        return "DONE"
    attempt = "main" if "main/score.json" not in sc else f"rescore-{runner.session}"
    finals = {}
    for m in C.MODELS:
        finals[m] = runner.sealed(m, refresh=True)
        runner.hydrate(m, ["final/final.json"])
    rels = [rel for kind in ("FULL", "OOF") for a in C.ALIASES for rel in O.rels(kind, a).values()]
    runner.hydrate("backgrounds", rels)
    status = runner.run_task("score", extra={"attempt": attempt},
                             sealed={"run": sealed_run, "backgrounds": bg, **finals})
    steps.append({"task": f"score {attempt}", "status": status})
    if status != "DONE":
        return status
    record = CM.read_json(runner.root / "score" / attempt / "score.json")
    result["decision"] = record["summary"]["decision"]
    result["attempt"] = attempt
    return "DONE"
