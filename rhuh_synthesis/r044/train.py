"""R2 training of one model, its checkpoints and the memory profile (card EXP044 §3.5, §3.6; runtime contract §3, §5,
§6).

Schedule: ``rounds`` rounds (200). In each round the persons of the model's training set are permuted with a numpy
``default_rng(seed 2026)`` owned by this model, and each person gives one tile, taken from its own shuffled list of
kept tiles without repeat until the list is exhausted (then reshuffled from the same generator). Consecutive groups of
4 entries form one update (4 persons per update, each tile weighted 1/4); 24 and 16 are multiples of 4, so an update
never spans two rounds and never holds a person twice. The schedule is computed before the first update and its hash
is part of the checkpoint identity, so a resume reads exactly the same tiles.

Loss (the only loss): per tile, mean |B_raw − POST| over the tile's loss voxels (U ∩ support ∩ beta > 0 minus ID3 and
its 2 mm band), B_raw = P + beta r. A tile without loss voxels contributes ``r.sum() * 0`` (graph connected) and is
logged NA. Update loss = (1/4) Σ tile means, always divided by the true 4.

AdamW(lr 3e-4, betas (0.9, 0.999), eps 1e-8, weight decay 0.01 on every parameter, foreach=False) at a constant
learning rate (the card names no schedule), gradient-norm clip 1, BF16 autocast with FP32 master weights on CUDA
devices with native BF16 (compute capability >= 8); other devices run FP32 and the record says so (flag only). The
microbatch b in {4, 2, 1} accumulates gradients; an OOM discards the partial gradient and replays the whole update with
the next smaller b (after b = 1: activation checkpointing). An OOM inside ``optimizer.step`` reloads the last verified
local checkpoint and replays from there. All four models start from the same seeded initialisation (card: "cùng seed")
with their own optimizer, schedule generator and RNG; nothing passes between models.
"""
from __future__ import annotations

import contextlib
import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..r12 import common as CM
from . import config as C
from . import inputs as I
from . import merge as MG
from . import model as M
from . import score as S

LEVELS = ((4, False), (2, False), (1, False), (1, True))
CHECK_COLUMNS = ("PRE", "fill", "B", "POST", "|B−P|")


class StateLost(RuntimeError):
    """An OOM inside optimizer.step: the parameters may be half updated; reload the last verified checkpoint."""

    def __init__(self, update, reason):
        super().__init__(f"OOM inside optimizer.step at update {update}: {reason}")
        self.update, self.reason = int(update), str(reason)


# ------------------------------------------------------------------------------------------ schedule ----

def build_schedule(aliases, tile_counts, rounds, per_update, seed):
    """int64 [updates, per_update, 2]: (index into ``aliases``, index into that person's kept tiles)."""
    n = len(aliases)
    CM.require(n > 0 and n % per_update == 0, f"{n} persons do not split into updates of {per_update}")
    rng = np.random.default_rng(int(seed))
    queues = [[] for _ in aliases]
    rows = []
    for _ in range(int(rounds)):
        for i in rng.permutation(n):
            i = int(i)
            if not queues[i]:
                k = int(tile_counts[aliases[i]])
                CM.require(k > 0, f"{aliases[i]} has no kept tile")
                queues[i] = [int(v) for v in rng.permutation(k)]
            rows.append((i, queues[i].pop(0)))
    return np.asarray(rows, np.int64).reshape(int(rounds) * n // per_update, per_update, 2)


def identity_of(cfg, name, aliases, preflight, schedule):
    """What a checkpoint of ``name`` must match to be resumed (model, fold, data, config, code, schedule)."""
    return {"experiment": cfg["experiment"], "tag": cfg["tag"], "model": name, "train": list(aliases),
            "exclude": list(cfg["models"][name]["exclude"]),
            "data_sha256": CM.sha256_of({a: [preflight["inputs"][a]["digest"], preflight["targets"][a]["digest"]]
                                         for a in aliases}),
            "config_sha256": C.config_sha256(cfg), "code_sha256": C.code_sha256(),
            "schedule_sha256": CM.array_sha256(schedule), "updates": len(schedule),
            "seed": int(cfg["train"]["seed"])}


# ------------------------------------------------------------------------------------------ batches ----

@dataclass
class Person:
    """Training arrays of one person cut to the bounding box of its kept tiles (tile origins relative to it)."""

    alias: str
    stack: np.ndarray
    post: np.ndarray
    mask: np.ndarray
    tiles: np.ndarray
    start: tuple
    loss_voxels: int


def person_of(x, t):
    CM.require(x.alias == t.alias, f"{x.alias} inputs with {t.alias} targets")
    tiles = np.asarray(x.tiles, np.int64)
    lo = tiles.min(0)
    hi = tiles.max(0) + np.asarray(I.TILE)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    CM.require(not (t.loss_mask & ~_inside(t.loss_mask.shape, box)).any(), f"{x.alias}: loss voxels outside tiles")
    return Person(alias=x.alias, stack=x.stack(box), post=np.ascontiguousarray(t.post[box], np.float32),
                  mask=np.ascontiguousarray(t.loss_mask[box]), tiles=tiles - lo, start=tuple(int(v) for v in lo),
                  loss_voxels=int(t.loss_mask.sum()))


def _inside(shape, box):
    m = np.zeros(shape, bool)
    m[box] = True
    return m


def batch_of(people, entries):
    """(x [n, 4, 16, 48, 48], post [n, 1, ...], mask [n, 1, ...]) of schedule entries (person, tile)."""
    xs, ys, ms = [], [], []
    for pi, ti in entries:
        p = people[int(pi)]
        sl = I.tile_slices(p.tiles[int(ti)])
        xs.append(p.stack[(slice(None),) + sl])
        ys.append(p.post[sl])
        ms.append(p.mask[sl])
    return np.stack(xs), np.stack(ys)[:, None], np.stack(ms)[:, None]


def tile_losses(r, x, post, mask):
    """(Σ tile means, [tile mean tensor or None]); B_raw = P + beta r in FP32; empty tiles add r.sum() * 0."""
    r = r.float()
    b_raw = x[:, 0:1] + x[:, 3:4] * r
    err = torch.where(mask, (b_raw - post).abs(), torch.zeros_like(b_raw))
    counts = mask.flatten(1).sum(1)
    sums = err.flatten(1).sum(1)
    total = r.sum() * 0.0
    means = []
    for i in range(r.shape[0]):
        c = int(counts[i])
        if c:
            m = sums[i] / c
            total = total + m
            means.append(m)
        else:
            means.append(None)
    return total, means


def precision(device):
    dev = torch.device(device)
    if dev.type == "cuda":
        if torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16, "bf16_autocast_fp32_master"
        return None, "fp32 (PRECISION_FALLBACK: no native BF16 on this GPU)"
    return None, "fp32_cpu"


def autocast(device, dtype):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=dtype)


def state_sha(net):
    return CM.sha256_of({k: CM.tensor_sha256(v) for k, v in net.state_dict().items()})


# ---------------------------------------------------------------------------------------------- fit ----

class Fit:
    """One model's optimisation state and update loop (no file or Drive I/O)."""

    def __init__(self, cfg, people, schedule, device, *, microbatch=4, checkpointing=False, say=None, fallback=True):
        t = cfg["train"]
        self.cfg, self.people = cfg, people
        self.schedule = np.asarray(schedule, np.int64)
        self.device = torch.device(device)
        self.per = int(t["persons_per_update"])
        CM.require(abs(float(t["tile_weight"]) * self.per - 1.0) < 1e-12, "Each tile must weigh 1/4 of an update")
        CM.require(self.schedule.ndim == 3 and self.schedule.shape[1:] == (self.per, 2), "Schedule shape")
        CM.require((int(microbatch), bool(checkpointing)) in LEVELS, f"Unknown microbatch level {microbatch}")
        torch.manual_seed(int(t["seed"]))
        self.net = M.build(cfg["unet"])
        self.init_sha256 = state_sha(self.net)
        self.net.to(self.device)
        self.net.train()
        o = t["optimizer"]
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=float(o["lr"]), betas=tuple(float(b) for b in o["betas"]),
                                     eps=float(o["eps"]), weight_decay=float(o["weight_decay"]),
                                     foreach=bool(o["foreach"]))
        self.clip = float(t["clip_norm"])
        self.step = 0
        self.level = LEVELS.index((int(microbatch), bool(checkpointing)))
        self.net.checkpointing = bool(checkpointing)
        self.dtype, self.precision = precision(self.device)
        self.history = []
        self.say = say or (lambda message: None)
        self.stepping = False
        self.fallback = bool(fallback)

    @property
    def microbatch(self):
        return LEVELS[self.level][0]

    def lower(self, update, reason):
        """Next memory level after an OOM (MemoryLimit after b = 1 with activation checkpointing)."""
        b, ck = LEVELS[self.level]
        CM.require(self.level + 1 < len(LEVELS), f"OOM at update {update} with microbatch 1 and activation "
                                                 f"checkpointing: {reason}", CM.MemoryLimit)
        self.level += 1
        nb, nck = LEVELS[self.level]
        self.net.checkpointing = nck
        self.history.append({"update": int(update), "from": [b, ck], "to": [nb, nck], "reason": str(reason)[:300]})
        self.say(f"OOM ở cập nhật {update} (microbatch {b}): bỏ gradient dở, phát lại toàn bộ cập nhật với microbatch "
                 f"{nb}" + (" + checkpoint activation" if nck else ""))

    def release(self):
        self.opt.zero_grad(set_to_none=True)
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def update(self, fault=None):
        """One optimizer update (the next schedule row); replays it with a smaller microbatch after an OOM."""
        k = self.step
        CM.require(k < len(self.schedule), "No update left in the schedule")
        while True:
            reason = None
            try:
                return self._update(k, self.schedule[k], fault)
            except Exception as error:
                if not CM.is_oom(error) or not self.fallback:
                    raise
                if self.stepping:
                    self.stepping = False
                    raise StateLost(k + 1, f"{type(error).__name__}: {error}") from None
                reason = f"{type(error).__name__}: {error}"
            self.release()
            self.lower(k + 1, reason)

    def _update(self, k, entries, fault):
        b, ck = LEVELS[self.level]
        self.opt.zero_grad(set_to_none=True)
        x, post, mask = batch_of(self.people, entries)
        loss, means, voxels = 0.0, [], 0
        for j, start in enumerate(range(0, len(entries), b)):
            if fault is not None:
                fault("forward", k, j)
            xb = torch.from_numpy(x[start:start + b]).to(self.device)
            yb = torch.from_numpy(post[start:start + b]).to(self.device)
            mb = torch.from_numpy(mask[start:start + b]).to(self.device)
            with autocast(self.device, self.dtype):
                r = self.net(xb)
            part, tile_means = tile_losses(r, xb, yb, mb)
            (part / self.per).backward()
            loss += float(part.detach()) / self.per
            means.extend(None if m is None else float(m.detach()) for m in tile_means)
            voxels += int(mb.sum())
            del xb, yb, mb, r, part, tile_means
        norm = float(torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.clip))
        CM.require(math.isfinite(loss) and math.isfinite(norm), f"Non-finite loss {loss} or gradient norm {norm} at "
                                                                f"update {k + 1}", RuntimeError)
        self.stepping = True
        if fault is not None:
            fault("step", k, 0)
        self.opt.step()
        self.stepping = False
        self.step = k + 1
        return {"update": k + 1, "loss": loss, "tiles": means, "empty": sum(m is None for m in means),
                "voxels": voxels, "grad_norm": norm, "lr": float(self.opt.param_groups[0]["lr"]), "microbatch": b,
                "checkpointing": ck}

    def state(self):
        return {"model": {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()},
                "optimizer": self.opt.state_dict(), "step": int(self.step), "level": int(self.level),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

    def load(self, state):
        self.net.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        self.step = int(state["step"])
        torch.set_rng_state(state["rng_cpu"])
        cuda = state.get("rng_cuda") or []
        if cuda and torch.cuda.is_available() and len(cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda)

    @torch.no_grad()
    def probe(self):
        """r on the first kept tile of the first training person (parity check across devices and resumes)."""
        p = self.people[0]
        sl = I.tile_slices(p.tiles[0])
        x = torch.from_numpy(np.ascontiguousarray(p.stack[(slice(None),) + sl])[None]).to(self.device)
        was = self.net.training
        self.net.eval()
        try:
            with autocast(self.device, self.dtype):
                r = self.net(x)
        finally:
            self.net.train(was)
        return r.float()[0, 0].cpu()


# ------------------------------------------------------------------------------------------ checkpoints ----

def ckpt_dir(model_dir, step):
    return Path(model_dir) / "ckpt" / f"{int(step):06d}"


def ckpt_rels(step):
    return {"state": f"ckpt/{int(step):06d}/state.pt", "meta": f"ckpt/{int(step):06d}/meta.json"}


def save_ckpt(model_dir, fit, identity, meta_extra):
    """state.pt, then meta.json (the ready marker). An existing verified checkpoint of the same step is kept."""
    d = ckpt_dir(model_dir, fit.step)
    meta_path, state_path = d / "meta.json", d / "state.pt"
    if meta_path.is_file() and state_path.is_file():
        meta = CM.read_json(meta_path)
        if meta.get("identity") == identity and CM.file_sha256(state_path) == meta.get("state_sha256"):
            return d, meta
    state = fit.state()
    state["identity_sha256"] = CM.sha256_of(identity)
    state["probe_r"] = fit.probe()
    sha = CM.save_pt(state_path, state)
    meta = {"identity": identity, "identity_sha256": CM.sha256_of(identity), "step": int(fit.step),
            "state_sha256": sha, "state_bytes": state_path.stat().st_size, **meta_extra}
    CM.write_json(meta_path, meta)
    return d, meta


def find_local(model_dir, identity):
    """(best (step, dir, meta) or None, notes). Incomplete or damaged attempts are skipped with a note; a verified
    checkpoint of another model, fold, data, config, code or schedule stops the task (never mixed in)."""
    ident = CM.sha256_of(identity)
    best, notes = None, []
    root = Path(model_dir) / "ckpt"
    if not root.is_dir():
        return None, notes
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (len(d.name) == 6 and d.name.isdigit()):
            notes.append(f"bỏ qua thư mục lạ ckpt/{d.name}")
            continue
        meta_path, state_path = d / "meta.json", d / "state.pt"
        if not meta_path.is_file() or not state_path.is_file():
            notes.append(f"bỏ qua ckpt/{d.name}: chưa ready (thiếu meta hoặc state)")
            continue
        try:
            meta = CM.read_json(meta_path)
        except (OSError, ValueError):
            notes.append(f"bỏ qua ckpt/{d.name}: meta hỏng")
            continue
        if CM.file_sha256(state_path) != meta.get("state_sha256"):
            notes.append(f"bỏ qua ckpt/{d.name}: state.pt khác SHA trong meta (tệp dở hoặc hỏng)")
            continue
        if meta.get("identity_sha256") != ident or meta.get("identity") != identity:
            other = meta.get("identity") or {}
            keys = sorted(k for k in set(other) | set(identity) if other.get(k) != identity.get(k))
            raise CM.Blocked(f"Checkpoint {identity['model']}/ckpt/{d.name} belongs to another model, fold or run "
                             f"(differs in {keys}); it is never resumed into {identity['model']}")
        CM.require(int(meta["step"]) == int(d.name), f"ckpt/{d.name}: step {meta['step']} differs from its folder")
        if best is None or int(meta["step"]) > best[0]:
            best = (int(meta["step"]), d, meta)
    return best, notes


def final_paths(model_dir):
    d = Path(model_dir) / "final"
    return d / "weights.pt", d / "final.json"


def final_ok(model_dir, identity):
    weights, final = final_paths(model_dir)
    if not (weights.is_file() and final.is_file()):
        return None
    record = CM.read_json(final)
    CM.require(record.get("identity") == identity, f"final/final.json of {identity['model']} belongs to another run, "
                                                   "model or fold")
    CM.require(CM.file_sha256(weights) == record.get("weights_sha256"), "final/weights.pt differs from final.json")
    return record


# ------------------------------------------------------------------------------------------------ checks ----

def check(fit, step, name, checks, cfg, ctx, model_dir, window):
    """Reconstruction check on the first two training aliases (no_grad, eval, then train mode and RNG restored)."""
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    was = fit.net.training
    rows, blocks = [], []
    try:
        for alias, (x, t) in checks.items():
            _, b, rec = MG.predict(fit.net, x, fit.device, batch=fit.microbatch, autocast_dtype=fit.dtype,
                                   w=window)
            sc = S.PersonScorer(x, t, cfg["score"], light=True)
            ss = sc.ssim({"B": b, "fill": x.P})
            rb, rf = sc.score("B", b), sc.score("fill", x.P)
            rows.append({"model": name, "bước": step, "alias": alias,
                         "MAE U sạch B": rb["mae_clean_U"], "MAE U sạch fill": rf["mae_clean_U"],
                         "bias_W B": rb["bias_W"], "bias_W fill": rf["bias_W"], "MAE_W B": rb["MAE_W"],
                         "MAE_W fill": rf["MAE_W"], "E_W B": rb["E_W"],
                         "SSIM U sạch B": ss["B"]["ssim_clean_U"], "SSIM U sạch fill": ss["fill"]["ssim_clean_U"],
                         "SSIM F B": ss["B"]["ssim_F"], "SSIM F fill": ss["fill"]["ssim_F"],
                         "sai số r_z B": rb["r_z_error"], "sai số g_z B": rb["g_z_error"],
                         "g_xy/POST B": rb["g_xy_ratio"], "voxel đổi ngoài U": rb["outside_U_changed"],
                         "tỷ lệ clip": rec["clip_rate"], "n U sạch": rb["n_clean_U"]})
            blocks.append((alias, x, {"PRE": x.pre, "fill": x.P, "B": b, "POST": t.post, "|B−P|": np.abs(b - x.P)}))
            CM.require(rb["outside_U_changed"] == 0, f"{alias}: B changed outside U during a check")
    finally:
        fit.net.train(was)
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)
    d = Path(model_dir) / "checks"
    path = S.figure(d / f"{step:06d}.png", blocks, CHECK_COLUMNS,
                    f"{name} · bước {step} · nền tổng hợp từ PRE (không phải ground truth) · hai người đầu của tập học")
    ctx.table(rows, title=f"{name} · kiểm tái tạo nền ở bước {step} (người trong tập học của model này)")
    ctx.image(path, caption=f"{name} bước {step}: PRE / fill / B / POST / |B−P| (cửa sổ [0,1], hiệu [0,0.5])")
    CM.write_json(d / f"{step:06d}.json", {"model": name, "step": step, "rows": rows})
    return rows


# ------------------------------------------------------------------------------------------------ run ----

def load_people(cache, aliases, preflight, keep):
    """Training crops of ``aliases`` (targets of exactly these persons) and full arrays of the ``keep`` aliases."""
    people, checks = [], {}
    for alias in aliases:
        x = cache.inputs(alias, preflight)
        t = cache.targets(alias, preflight)
        people.append(person_of(x, t))
        if alias in keep:
            checks[alias] = (x, t)
        del x, t
    return people, checks


def check_steps(cfg_schedule, total):
    every = int(cfg_schedule["check_every"])
    steps = {int(s) for s in cfg_schedule["check_steps"] if int(s) <= total}
    steps |= set(range(every, total + 1, every))
    steps.add(int(total))
    return steps


def drive_due(cfg_schedule, step, total):
    return step == int(cfg_schedule["drive_first"]) or step % int(cfg_schedule["drive_every"]) == 0 or step == total


def _memory(device):
    if torch.device(device).type != "cuda":
        return None, None
    return torch.cuda.memory_allocated(device) / CM.GIB, torch.cuda.memory_reserved(device) / CM.GIB


def run(ctx, cfg, name, cache, preflight, *, microbatch=4, checkpointing=False, profile_seconds=None,
        remaining_after=0, fault=None):
    """Train ``name`` to its fixed final update (resuming from the highest verified checkpoint of THIS model)."""
    started = time.monotonic()
    sch = cfg["schedule"]
    aliases = C.train_set(cfg, name)
    model_dir = ctx.phase_dir(name)
    counts = {a: int(preflight["inputs"][a]["tiles"]) for a in aliases}
    schedule = build_schedule(aliases, counts, cfg["train"]["rounds"], cfg["train"]["persons_per_update"],
                              cfg["train"]["seed"])
    total = len(schedule)
    CM.require(total == int(cfg["models"][name]["updates"]), f"{name}: schedule has {total} updates")
    identity = identity_of(cfg, name, aliases, preflight, schedule)
    ident = CM.sha256_of(identity)
    sealed = ctx.sealed.get(name, {})
    done = final_ok(model_dir, identity)
    if done is not None:
        seq = ctx.publish(name, _final_files(model_dir, done), note=f"{name} final", wait=True)
        ctx.say(f"{name}: đã xong trước đó (bước {done['step']}, weights {done['weights_sha256'][:12]}); không học lại")
        return {"status": "DONE", "model": name, "step": done["step"], "seq": seq}
    keep = aliases[:int(sch["check_people"])]
    ctx.say(f"{name}: nạp {len(aliases)} người của tập học (chỉ đích của chính các người này) · kiểm trên "
            f"{', '.join(keep)}")
    people, checks = load_people(cache, aliases, preflight, keep)
    empty = [p.alias for p in people if p.loss_voxels == 0]
    if empty:
        ctx.say(f"CẢNH BÁO dữ liệu không đủ: {', '.join(empty)} không có voxel giám sát nào (tile đóng góp 0, ghi NA; "
                "không loại âm thầm)")
    best, notes = find_local(model_dir, identity)
    for note in notes:
        ctx.say(f"{name}: {note}")
    traces = sorted({p.name for p in model_dir.glob("started-*.json")} |
                    {rel for rel in sealed if rel.startswith("started-")})
    fit = Fit(cfg, people, schedule, ctx.device, microbatch=microbatch, checkpointing=checkpointing, say=ctx.say)
    window = MG.window(tuple(cfg["inputs"]["tile"]), float(cfg["inputs"]["hann_floor"]))
    device = CM.device_record()
    flags = []
    if best is not None:
        step, d, meta = best
        state = CM.load_pt(d / "state.pt", meta["state_sha256"], mmap=False)
        fit.load(state)
        diff = (fit.probe() - state["probe_r"]).abs()
        del state
        parity = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean())}
        old = (meta.get("device") or {}).get("gpu", "cpu")
        new = device.get("gpu", "cpu")
        if old != new:
            flags.append("CROSS_DEVICE")
            ctx.say(f"CROSS_DEVICE: mốc bước {step} tạo trên {old}, chạy tiếp trên {new}. Kiểm đối chiếu r trên một tile "
                    f"cố định: lệch tối đa {parity['max_abs']:.3g}, trung bình {parity['mean_abs']:.3g} (chỉ ghi cờ)")
        else:
            ctx.say(f"{name}: chạy tiếp từ mốc đã xác minh bước {step}/{total} ({d.name}); lệch r kiểm đối chiếu "
                    f"{parity['max_abs']:.3g}")
    else:
        parity = None
        if traces:
            flags.append("RESTART_FROM_ZERO")
            ctx.say(f"CẢNH BÁO {name}: đã có dấu vết lượt học trước ({len(traces)}: {', '.join(traces[:4])}) nhưng "
                    "không có checkpoint xác minh được ở máy lẫn Drive. Số cập nhật bị mất chưa xác định. Học lại từ "
                    "bước 0 với cùng seed và lịch.")
        else:
            ctx.say(f"{name}: bắt đầu mới từ bước 0 ({total} cập nhật, microbatch {fit.microbatch}, {fit.precision})")
    trace = model_dir / f"started-{ctx.session}-{fit.step:06d}.json"
    CM.write_json(trace, {"session": ctx.session, "model": name, "identity_sha256": ident, "start_step": fit.step,
                          "device": device, "microbatch": fit.microbatch, "precision": fit.precision, "flags": flags,
                          "earlier_traces": traces})
    pending = [ctx.publish(name, {trace.name: trace}, note=f"{name} started")]
    log_dir = model_dir / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{ctx.session}.jsonl"
    first = fit.step
    steps_check = check_steps(sch, total)
    recent, times = [], []
    peak = 0.0

    def meta_extra():
        return {"device": device, "precision": fit.precision, "microbatch_history": fit.history,
                "microbatch": fit.microbatch, "session": ctx.session, "init_sha256": fit.init_sha256,
                "flags": flags, "parity": parity}

    def publish_ckpt(wait=False):
        d, meta = save_ckpt(model_dir, fit, identity, meta_extra())
        files = {ckpt_rels(fit.step)["state"]: d / "state.pt", ckpt_rels(fit.step)["meta"]: d / "meta.json"}
        for p in sorted((model_dir / "checks").glob("*.json")) if (model_dir / "checks").is_dir() else []:
            files[f"checks/{p.name}"] = p
        snap = log_dir / f"{ctx.session}-{first:06d}-{fit.step:06d}.jsonl"
        if log_path.is_file():
            CM.atomic_bytes(snap, log_path.read_bytes())
            files[f"log/{snap.name}"] = snap
        seq = ctx.publish(name, files, note=f"{name} step {fit.step}")
        pending.append(seq)
        if wait:
            for s in pending:
                ctx.wait_ack(s)
        ctx.say(f"{name}: mốc bước {fit.step} đã lưu máy và gửi Drive ({meta['state_bytes'] / CM.MIB:.1f} MiB)")
        return d, meta

    if fit.step == 0 and 0 in steps_check:
        check(fit, 0, name, checks, cfg, ctx, model_dir, window)
    with open(log_path, "a", encoding="utf-8") as log:
        while fit.step < total:
            tick = time.monotonic()
            try:
                rec = fit.update(fault)
            except StateLost as error:
                ctx.say(f"{name}: {error}; khôi phục mốc đã xác minh gần nhất rồi phát lại")
                fit = restore(fit, error, cfg, people, schedule, ctx, model_dir, identity)
                ctx.say(f"{name}: tiếp tục từ bước {fit.step} với microbatch {fit.microbatch}")
                continue
            if fit.device.type == "cuda":
                torch.cuda.synchronize(fit.device)
            seconds = time.monotonic() - tick
            times.append(seconds)
            recent.append(rec["loss"])
            alloc, reserved = _memory(fit.device)
            if fit.device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated(fit.device) / CM.GIB)
            line = {"step": rec["update"], "loss": rec["loss"], "tiles": rec["tiles"], "empty": rec["empty"],
                    "voxels": rec["voxels"], "grad_norm": rec["grad_norm"], "lr": rec["lr"],
                    "microbatch": rec["microbatch"], "seconds": seconds, "allocated_gib": alloc,
                    "reserved_gib": reserved}
            log.write(CM.canonical(line).decode() + "\n")
            log.flush()
            s = fit.step
            if s % int(sch["log_every"]) == 0 or s == total:
                window10 = recent[-int(sch["log_every"]):]
                done_here = len(times)
                speed = float(np.mean(times[1:] if len(times) > 1 else times))
                if done_here < 30 and profile_seconds:
                    speed_eta, basis = float(profile_seconds), "profile"
                else:
                    speed_eta, basis = speed, "đo"
                eta = (total - s) * speed_eta / 60
                eta_all = (total - s + int(remaining_after)) * speed_eta / 60
                mem = f" · GPU {alloc:.2f}/{reserved:.2f} GiB (đỉnh {peak:.2f})" if alloc is not None else ""
                ctx.say(f"{name} · bước {s}/{total} · loss {rec['loss']:.5f} · TB{len(window10)} "
                        f"{float(np.mean(window10)):.5f} · LR {rec['lr']:.1e} · grad {rec['grad_norm']:.3f} · "
                        f"{speed:.3f} s/bước · tile rỗng {rec['empty']}/4 · mb {rec['microbatch']}{mem} · ETA học "
                        f"{eta:.1f} phút model này, {eta_all:.1f} phút mọi model còn lại ({basis})")
            if s in steps_check:
                check(fit, s, name, checks, cfg, ctx, model_dir, window)
            if s < total and drive_due(sch, s, total):
                publish_ckpt()
            elif s < total and s % int(sch["local_every"]) == 0:
                save_ckpt(model_dir, fit, identity, meta_extra())
            if s < total and ctx.pause_requested():
                publish_ckpt(wait=True)
                raise CM.Paused(f"{name} dừng an toàn sau bước {s}; mốc đã lưu máy và Drive")
    d, meta = publish_ckpt()
    weights, final = final_paths(model_dir)
    wsha = CM.save_pt(weights, {k: v.detach().cpu().clone() for k, v in fit.net.state_dict().items()})
    record = {"identity": identity, "identity_sha256": ident, "step": int(fit.step), "weights_sha256": wsha,
              "checkpoint": ckpt_rels(fit.step), "init_sha256": fit.init_sha256, "device": device,
              "precision": fit.precision, "microbatch_history": fit.history, "microbatch": fit.microbatch,
              "flags": flags, "sessions_seconds": time.monotonic() - started, "updates_this_session": len(times),
              "seconds_per_update": float(np.mean(times)) if times else None, "peak_allocated_gib": peak or None,
              "last_loss_mean10": float(np.mean(recent[-10:])) if recent else None,
              "final_step_rule": "fixed last update (no selection)"}
    CM.write_json(final, record)
    seq = ctx.publish(name, _final_files(model_dir, record), note=f"{name} final")
    pending.append(seq)
    for s in pending:
        ctx.wait_ack(s)
    ctx.say(f"{name}: xong {total} cập nhật · weights {wsha[:12]} · đã niêm phong trên Drive")
    fit.release()
    fit = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        ctx.say(f"{name}: đã giải phóng model và optimizer · GPU còn giữ "
                f"{torch.cuda.memory_reserved() / CM.GIB:.2f} GiB trong tiến trình này")
    return {"status": "DONE", "model": name, "step": total, "weights_sha256": wsha, "flags": flags}


def restore(fit, error, cfg, people, schedule, ctx, model_dir, identity):
    """After StateLost: a fresh Fit at the next memory level, loaded from the newest verified local checkpoint (the
    seeded initial state when none exists yet); the microbatch history carries over."""
    level, history = fit.level, list(fit.history)
    fit.release()
    del fit
    gc.collect()
    b, ck = LEVELS[level]
    new = Fit(cfg, people, schedule, ctx.device, microbatch=b, checkpointing=ck, say=ctx.say)
    new.history = history
    new.lower(error.update, error.reason)
    again, _ = find_local(model_dir, identity)
    if again is not None:
        new.load(CM.load_pt(again[1] / "state.pt", again[2]["state_sha256"], mmap=False))
    return new


def _final_files(model_dir, record):
    weights, final = final_paths(model_dir)
    files = {"final/weights.pt": weights, "final/final.json": final}
    step = int(record["step"])
    d = ckpt_dir(model_dir, step)
    if (d / "state.pt").is_file() and (d / "meta.json").is_file():
        files[ckpt_rels(step)["state"]] = d / "state.pt"
        files[ckpt_rels(step)["meta"]] = d / "meta.json"
    return files


# ------------------------------------------------------------------------------------------------ profile ----

def profile_people(preflight, aliases):
    """Four distinct TRAIN persons: most tiles, fewest tiles, a positive with the most excluded U voxels, a negative."""
    inp, tgt = preflight["inputs"], preflight["targets"]
    order = sorted(aliases, key=lambda a: (-inp[a]["tiles"], a))
    chosen = [order[0], order[-1]]
    pos = sorted((a for a in aliases if tgt[a]["h"] and a not in chosen),
                 key=lambda a: (-tgt[a]["record"]["excluded_in_U"], a))
    neg = sorted((a for a in aliases if not tgt[a]["h"] and a not in chosen), key=lambda a: (-inp[a]["tiles"], a))
    for pool in (pos, neg, [a for a in aliases if a not in chosen]):
        for a in pool:
            if a not in chosen:
                chosen.append(a)
                break
    while len(chosen) < 4:
        chosen.append(next(a for a in aliases if a not in chosen))
    return chosen[:4]


def run_profile(ctx, cfg, cache, preflight, *, microbatch, checkpointing):
    """Disposable worker: real shapes, loss, clip and AdamW; 1 warm-up + >= 3 measured updates; inference on the
    multi-tile case. Never touches the optimizer, seed or RNG of a real model (separate process, nothing saved)."""
    sch = cfg["schedule"]
    aliases = C.train_set(cfg, "FULL")
    chosen = profile_people(preflight, aliases)
    people, checks = [], {}
    for alias in chosen:
        x = cache.inputs(alias, preflight)
        t = cache.targets(alias, preflight)
        p = person_of(x, t)
        excl = t.excl[tuple(slice(s, s + n) for s, n in zip(p.start, p.stack.shape[1:]))]
        scores = [int(excl[I.tile_slices(o)].sum()) * 10 ** 7 + int(p.mask[I.tile_slices(o)].sum()) for o in p.tiles]
        best = int(np.argmax(scores))
        p.tiles = p.tiles[[best]]
        people.append(p)
        if alias == chosen[0]:
            checks[alias] = x
    warm, measured = int(sch["profile_warmup"]), int(sch["profile_updates"])
    rows = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    schedule = np.asarray([[[i, 0] for i in rows[u % len(rows)]] for u in range(warm + measured)], np.int64)
    record = {"session": ctx.session, "microbatch": microbatch, "checkpointing": checkpointing, "persons": chosen,
              "device": CM.device_record(), "warmup": warm, "measured": measured}
    ctx.say(f"profile microbatch {microbatch}{' + checkpoint' if checkpointing else ''} trên {', '.join(chosen)} "
            "(lớn, nhỏ, dương có ID3, âm)")
    fit = None
    try:
        fit = Fit(cfg, people, schedule, ctx.device, microbatch=microbatch, checkpointing=checkpointing,
                  fallback=False)
        dev = fit.device
        free0 = torch.cuda.mem_get_info(dev) if dev.type == "cuda" else None
        for _ in range(warm):
            fit.update()
        if dev.type == "cuda":
            CM.reset_peak(dev)
        times = []
        for _ in range(measured):
            tick = time.monotonic()
            rec = fit.update()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            times.append(time.monotonic() - tick)
            CM.require(math.isfinite(rec["loss"]), "Non-finite profile loss", RuntimeError)
        record["train"] = {"seconds_per_update": float(np.mean(times)), "seconds": times,
                           "memory": CM.cuda_memory(dev) if dev.type == "cuda" else {"cuda": False},
                           "free_before_gib": free0[0] / CM.GIB if free0 else None}
        x = checks[chosen[0]]
        if dev.type == "cuda":
            CM.reset_peak(dev)
        tick = time.monotonic()
        window = MG.window(tuple(cfg["inputs"]["tile"]), float(cfg["inputs"]["hann_floor"]))
        _, _, rec = MG.predict(fit.net, x, dev, batch=microbatch, autocast_dtype=fit.dtype, w=window)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        record["inference"] = {"alias": chosen[0], "tiles": rec["tiles"], "seconds": time.monotonic() - tick,
                               "memory": CM.cuda_memory(dev) if dev.type == "cuda" else {"cuda": False}}
        record["status"] = "COMPLETED"
        record["precision"] = fit.precision
        record["ram_gib"] = CM.ram_gib()
    except Exception as error:
        if not CM.is_oom(error):
            raise
        record["status"] = "OOM"
        record["error"] = f"{type(error).__name__}: {str(error)[:300]}"
    finally:
        if fit is not None:
            fit.release()
        del fit
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return record
