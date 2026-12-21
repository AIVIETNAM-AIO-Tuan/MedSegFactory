"""R1 training (card EXP043 §3.2, §4; runtime §3, §5, §6).

One update = the two people of the schedule entry, 4 centre slices each = 8 pair-examples, accumulated in
microbatches of b ∈ {1, 2, 4} examples of ONE person (one latent shape per call), each microbatch backward of
sum(L_i) / 8, then clip norm 1 and AdamW. A CUDA OOM anywhere before ``optimizer.step`` drops the partial gradients,
lowers b and replays the WHOLE update (same schedule entry, so the same t, noise and slices); b = 1 failing stops
safely (MEMORY_LIMIT) with the last verified checkpoint. The microbatch size is the only thing that may change.

Checkpoints: the full state (model FP32, AdamW moments, completed updates, schedule SHA, identity, RNG, b, device)
locally every 60 updates (the newest two kept, never one still waiting for Drive), on Drive after 60, every 240, at
1,200 and on a pause; the final weights separately. Resume takes the newest verified checkpoint (local, else the
kernel hydrates the newest sealed Drive one); a run that started but has no verified checkpoint anywhere says so and
restarts from 0 with the same schedule (the number of lost updates is unknown and printed as such).
"""
from __future__ import annotations

import gc
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from ..r12 import common as CM
from . import cache as C
from . import condition as RCN
from . import loss as L
from . import schedule as S

STATE = "state.pt"
META = "meta.json"


# ---------------------------------------------------------------------------------------------- data ----

class Data:
    """Training-side caches: PRE persons, targets and the training CLIP contexts."""

    def __init__(self, layout, manifest, cfg, aliases=None):
        aliases = sorted(manifest["cases"]) if aliases is None else list(aliases)
        self.cfg = cfg
        self.persons = {a: C.Person(layout, a, manifest) for a in aliases}
        self.targets = {}
        for a in aliases:
            t, arr, rec = C.load_targets(layout, a, manifest)
            CM.require(list(arr["slices"]) == self.persons[a].f_slices, f"{a}: target and PRE slices differ")
            self.targets[a] = (t, arr, rec)
        self.contexts = C.load_contexts(layout, manifest, "train")
        self.positives = sorted(a for a in aliases if self.targets[a][2]["h"])

    def request(self, alias, detail):
        """(request, context group, prior [band, h, w]) of one pass."""
        t, _, rec = self.targets[alias]
        p = self.persons[alias]
        if not rec["h"]:
            return RCN.request_of_detail(None, 0, 0), "H0", p.zero_prior()
        if detail:
            return RCN.request_of_detail(rec["detail"], 1, 1), f"detail_{alias}", t["prior_detail"]
        return RCN.request_of_detail(None, 1, 0), "H1", p.zero_prior()

    def pieces(self):
        return {a: self.targets[a][2]["pieces"] for a in self.positives}

    def id3_slices(self):
        return {a: self.targets[a][2]["id3_slices"] for a in self.positives}


@dataclass
class Example:
    alias: str
    z: int
    t: int
    rows: torch.Tensor      # [2, 34, h, w]
    eps: torch.Tensor       # [2, 4, h, w]
    x_t: torch.Tensor       # [2, 4, h, w]
    anchor: torch.Tensor    # [2, 4, h, w]
    g2d: torch.Tensor       # [h, w]
    ret2d: torch.Tensor     # [h, w]
    arr: dict               # model-grid slice arrays
    contexts: tuple         # (image, label) [77, 768]
    hw: tuple


def make_example(data, sched, alias, z, t, noise_seed, detail):
    p = data.persons[alias]
    tt, arr, _ = data.targets[alias]
    req, group, prior = data.request(alias, detail)
    a = sched.alphas_cumprod[int(t)]
    zs = [min(max(v, 0), p.depth - 1) for v in (z, z - 1, z + 1)]
    ks = [p.index(v) for v in zs]
    x, eps = {}, {}
    for stream, key in (("image", "z_image"), ("label", "z_label")):
        e = S.noise_slices(noise_seed, alias, stream, zs, p.latent_hw)
        eps[stream] = e
        x[stream] = a.sqrt() * tt[key][:, ks] + (1 - a).sqrt() * e
    k = ks[0]
    const = RCN.constants(req)[:, None, None].expand(7, *p.latent_hw)
    static = torch.cat([p.z_b[:, k], p.z_pre[:, k], p.maps[:, k], prior[k][None], const])
    rows = torch.stack([torch.cat([x[s][:, 0], x[s][:, 1], x[s][:, 2], static]) for s in ("image", "label")])
    row = p.row_of[int(z)]
    sl = {"B": p.arrays["B"][row], "alpha": p.arrays["alpha"][row], "post": arr["post"][row],
          "omega": arr["omega"][row], "W": arr["W"][row], "id3": arr["id3"][row]}
    ctx = C.context_pair(data.contexts, group)
    return Example(alias, int(z), int(t), rows.float(), torch.stack([eps["image"][:, 0], eps["label"][:, 0]]),
                   torch.stack([x["image"][:, 0], x["label"][:, 0]]).float(),
                   torch.stack([p.z_b[:, k], p.z_bg[:, k]]).float(), p.g[k], L.cells(sl["id3"]), sl, ctx, p.hw)


# --------------------------------------------------------------------------------------- accounting ----

class Acc:
    """Sums of the loss terms and their valid denominators (logged separately, card §4)."""

    def __init__(self):
        self.sums = {k: 0.0 for k in L.TERMS}
        self.counts = {k: 0 for k in L.TERMS}
        self.loss = 0.0
        self.examples = 0
        self.extra = {"image_mse": [], "label_mse": [], "ret_mse": [], "out_of_range": [], "w_mean_I": []}

    def add(self, total, terms, stats):
        self.loss += float(total)
        self.examples += 1
        for k, v in terms.items():
            if v is not None:
                self.sums[k] += v
                self.counts[k] += 1
        for k in self.extra:
            if stats.get(k) is not None:
                self.extra[k].append(float(stats[k]))

    def row(self):
        out = {"loss": self.loss / max(self.examples, 1), "examples": self.examples}
        for k in L.TERMS:
            out[k] = self.sums[k] / self.counts[k] if self.counts[k] else None
            out[f"n_{k}"] = self.counts[k]
        for k, v in self.extra.items():
            out[k] = sum(v) / len(v) if v else None
        return out


# ------------------------------------------------------------------------------------------ trainer ----

class Trainer:
    def __init__(self, ctx, cfg, net, codec, data, plan, identity, *, aux=True, probe=None):
        self.ctx, self.cfg, self.net, self.codec, self.data, self.plan = ctx, cfg, net, codec, data, plan
        self.identity = dict(identity)
        self.device = ctx.device
        self.aux = aux
        self.probe = probe
        from ..msf3d.schedule import Schedule

        self.sched = Schedule()
        tr = cfg["train"]
        o = tr["optimizer"]
        self.opt = torch.optim.AdamW(net.parameters(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"],
                                     weight_decay=o["weight_decay"], foreach=o["foreach"])
        self.done = 0
        self.b = None
        self.root = ctx.phase_dir("train")
        self.events = []
        self.pending = {}   # update -> publication seq of its Drive checkpoint
        self.log_path = self.root / "log.jsonl"

    # ---------------------------------------------------------------------------------- checkpoints ----
    def ckpt_dir(self, update):
        return self.root / "ckpt" / f"{int(update):06d}"

    def save(self, update):
        d = self.ckpt_dir(update)
        d.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        state = {"model": self.net.unet.state_dict(), "optimizer": self.opt.state_dict(), "update": int(update),
                 "plan_sha256": self.plan["sha256"], "identity": self.identity, "microbatch": self.b,
                 "rng": {"cpu": torch.get_rng_state(),
                         "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
                 "device": CM.device_record(), "events": self.events}
        digest = CM.save_pt(d / STATE, state)
        del state
        size = (d / STATE).stat().st_size
        logs = self.snapshot(d)
        meta = {"update": int(update), "sha256": digest, "bytes": size, "plan_sha256": self.plan["sha256"],
                "identity": self.identity, "seconds": time.monotonic() - started,
                "logs": {name: CM.file_sha256(d / name) for name in logs}}
        CM.write_json(d / META, meta)
        self.ctx.say(f"Mốc {update} lưu local · {size / CM.GIB:.2f} GiB · {meta['seconds']:.0f} s · {digest[:12]}")
        return d

    def logs(self):
        """(local growing file, snapshot name) of the training log, the probe log and the preview history."""
        out = [(self.log_path, "log.jsonl")]
        if self.probe is not None:
            out += [(self.probe.out / "probes.jsonl", "probes.jsonl"),
                    (self.probe.history_path, "preview_history.json")]
        return out

    def snapshot(self, d):
        """Copies of the growing logs at this checkpoint (an immutable name per checkpoint on Drive)."""
        names = []
        for src, name in self.logs():
            if Path(src).is_file():
                shutil.copyfile(src, d / name)
                names.append(name)
        return names

    def figures(self, update):
        """Probe/preview figures of steps <= update (one immutable name per step)."""
        if self.probe is None:
            return {}
        out = {}
        for path in sorted(self.probe.out.glob("*.png")):
            step = path.stem.rsplit("_", 1)[-1]
            if step.isdecimal() and int(step) <= int(update):
                out[f"probe/{path.name}"] = path
        return out

    def publish(self, update, wait=False):
        d = self.ckpt_dir(update)
        rel = f"ckpt/{int(update):06d}"
        meta = CM.read_json(d / META)
        files = {f"{rel}/{STATE}": d / STATE, f"{rel}/{META}": d / META,
                 **{f"{rel}/{name}": d / name for name in meta.get("logs", {})}, **self.figures(update)}
        seq = self.ctx.publish("train", files, note=f"checkpoint {update}")
        self.pending[int(update)] = seq
        if wait:
            self.wait_all()
            self.ctx.say(f"Mốc {update} đã niêm phong trên Drive")
        return seq

    def _acked_ok(self, seq):
        return bool((self.ctx.acked(seq) or {}).get("ok"))

    def sealed_updates(self):
        """Checkpoints known to be sealed on Drive: sealed at launch (job) or acknowledged in this process."""
        out = set()
        for rel in self.ctx.sealed.get("train", {}):
            parts = rel.split("/")
            if len(parts) == 3 and parts[0] == "ckpt" and parts[2] == STATE and parts[1].isdecimal():
                out.add(int(parts[1]))
        out |= {u for u, seq in self.pending.items() if self._acked_ok(seq)}
        return out

    def prune(self):
        """Keep the newest two local checkpoints and the newest one sealed on Drive (so a restart on this machine
        needs no download); never delete one whose Drive seal is still pending or was refused (that local copy is the
        only one)."""
        steps = sorted(int(p.name) for p in (self.root / "ckpt").glob("*") if p.name.isdecimal())
        sealed = self.sealed_updates()
        keep = set(steps[-2:]) | ({max(sealed)} if sealed else set())
        for u in steps:
            if u in keep:
                continue
            seq = self.pending.get(u)
            if seq is not None and not self._acked_ok(seq):
                continue
            shutil.rmtree(self.ckpt_dir(u), ignore_errors=True)

    def verified_local(self):
        """(update, dir) of the newest local checkpoint whose bytes match its meta and identity; else (0, None)."""
        steps = sorted((int(p.name) for p in (self.root / "ckpt").glob("*") if p.name.isdecimal()), reverse=True)
        for u in steps:
            d = self.ckpt_dir(u)
            try:
                meta = CM.read_json(d / META)
            except (OSError, ValueError):
                self.ctx.say(f"Bỏ mốc local {u}: thiếu hoặc hỏng meta")
                continue
            if meta.get("identity") != self.identity or meta.get("plan_sha256") != self.plan["sha256"]:
                self.ctx.say(f"Bỏ mốc local {u}: khác danh tính run hoặc lịch")
                continue
            if not (d / STATE).is_file() or CM.file_sha256(d / STATE) != meta["sha256"]:
                self.ctx.say(f"Bỏ mốc local {u}: SHA-256 không khớp (tệp dở)")
                continue
            return u, d
        return 0, None

    def restore(self, d):
        state = CM.load_pt(d / STATE, mmap=True)
        CM.require(state["identity"] == self.identity and state["plan_sha256"] == self.plan["sha256"],
                   "Checkpoint identity differs from this run")
        self.net.unet.load_state_dict(state["model"], strict=True)
        self.opt.load_state_dict(state["optimizer"])
        self.done = int(state["update"])
        meta = CM.read_json(d / META)
        for src, name in self.logs():
            snap = d / name
            if name in meta.get("logs", {}):
                CM.require(snap.is_file() and CM.file_sha256(snap) == meta["logs"][name],
                           f"Checkpoint {self.done}: the {name} snapshot differs from its meta")
                Path(src).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(snap, src)
            elif Path(src).is_file():
                Path(src).unlink()
        if self.probe is not None:
            self.probe.reload()
        self.events = list(state.get("events", []))
        torch.set_rng_state(state["rng"]["cpu"])
        if torch.cuda.is_available() and state["rng"]["cuda"]:
            try:
                torch.cuda.set_rng_state_all(state["rng"]["cuda"])
            except RuntimeError:
                pass
        old = state["device"].get("gpu")
        now = CM.device_record().get("gpu")
        if old != now:
            self.flag("CROSS_DEVICE", f"mốc {self.done} tạo trên {old}, tiếp tục trên {now}")
        del state
        gc.collect()

    def flag(self, kind, message):
        self.events.append({"kind": kind, "update": self.done, "message": message, "time": time.time()})
        self.ctx.say(f"{kind} · {message}")

    # ------------------------------------------------------------------------------------------- update ----
    def examples(self, person):
        return [make_example(self.data, self.sched, person["alias"], z, person["t"], person["noise_seed"],
                             person["detail"]) for z in person["slices"]]

    def run_update(self, entry, b):
        """One full update with microbatch b; returns (Acc, grad norm). Raises on OOM before the step."""
        self.opt.zero_grad(set_to_none=True)
        acc = Acc()
        per = int(self.cfg["train"]["examples_per_update"])
        for person in entry["people"]:
            exs = self.examples(person)
            for start in range(0, len(exs), b):
                part = exs[start:start + b]
                n = len(part)
                rows = torch.cat([e.rows[0:1] for e in part] + [e.rows[1:2] for e in part])
                ctx = torch.stack([e.contexts[0] for e in part] + [e.contexts[1] for e in part])
                t = torch.tensor([e.t for e in part], dtype=torch.long)
                pred = self.net(rows, t, ctx, self.device)
                total = 0
                for j, e in enumerate(part):
                    loss, terms, stats = L.example_loss(
                        pred=torch.stack([pred[j], pred[n + j]]), eps=e.eps.to(self.device),
                        x_t=e.x_t.to(self.device), anchor=e.anchor.to(self.device), t=e.t, g2d=e.g2d, ret2d=e.ret2d,
                        schedule=self.sched, codec=self.codec, scaling=float(self.cfg["diffusion"]["scaling"]),
                        hw=e.hw, arr=e.arr, cfg=self.cfg, device=self.device, aux_enabled=self.aux)
                    total = total + loss
                    acc.add(loss.detach(), terms, stats)
                (total / per).backward()
                del pred, total
        CM.require(acc.examples == per, f"An update must hold exactly {per} examples")
        norm = torch.nn.utils.clip_grad_norm_(list(self.net.parameters()), float(self.cfg["train"]["clip_norm"]))
        norm = float(norm)
        CM.require(math.isfinite(norm), f"Nonfinite gradient norm at update {entry['update'] + 1}",
                   kind=FloatingPointError)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return acc, norm

    def step(self, entry):
        """run_update with OOM replay at a smaller b (the whole update again, never a half-accumulated one)."""
        levels = sorted(int(v) for v in self.cfg["train"]["microbatches"])
        while True:
            try:
                return self.run_update(entry, self.b)
            except Exception as error:  # only OOM is handled; everything else re-raises
                if not CM.is_oom(error):
                    raise
                self.opt.zero_grad(set_to_none=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                lower = [v for v in levels if v < self.b]
                if not lower:
                    raise CM.MemoryLimit(f"OOM at b=1 on update {entry['update'] + 1} ({error}); last verified "
                                         f"checkpoint {self.done}") from error
                self.flag("MICROBATCH", f"OOM ở b={self.b} tại update {entry['update'] + 1}; phát lại cả update "
                                        f"với b={lower[-1]}")
                self.b = lower[-1]

    # --------------------------------------------------------------------------------------------- loop ----
    def run(self, start_b):
        cfg = self.cfg
        sc = cfg["schedule"]
        total = int(cfg["train"]["updates"])
        self.b = int(start_b)
        started_marker = self.root / "started.json"
        if started_marker.is_file():
            old = CM.read_json(started_marker)
            diff = sorted(k for k in self.identity if old.get("identity", {}).get(k) != self.identity[k])
            CM.require(not diff and old.get("plan_sha256") == self.plan["sha256"],
                       f"This run was started with another identity (differs in {diff or ['schedule']}); sealed "
                       "records are never overwritten: use a new run tag for changed code, config, cache or schedule")
        _, d = self.verified_local()
        if d is not None:
            self.restore(d)
            self.ctx.say(f"Tiếp tục từ mốc đã xác minh {self.done}/{total} · {d}")
        elif started_marker.is_file() or self.ctx.sealed.get("train", {}).get("started.json"):
            self.flag("RESTART", "run đã bắt đầu nhưng không có mốc học xác minh được ở local lẫn Drive; số update "
                                 "bị mất chưa xác định; học lại từ 0 theo cùng lịch")
        if self.done == 0:
            CM.write_json(started_marker, {"identity": self.identity, "plan_sha256": self.plan["sha256"]})
            for src, _ in self.logs():
                if Path(src).is_file():
                    Path(src).unlink()
            if self.probe is not None:
                self.probe.reload()
            self.ctx.publish("train", {"started.json": started_marker, "plan.json": self.root / "plan.json"},
                             note="training started", wait=True)
            if self.probe and 0 in sc["probe_steps"]:
                self.probe.probes(self, 0)
        self.net.train()
        recent, t0 = [], time.monotonic()
        last_print = time.monotonic()
        for i in range(self.done, total):
            entry = self.plan["updates"][i]
            began = time.monotonic()
            CM.reset_peak()
            acc, norm = self.step(entry)
            self.done = i + 1
            row = {"update": self.done, **acc.row(), "grad_norm": norm, "lr": self.opt.param_groups[0]["lr"],
                   "b": self.b, "seconds": time.monotonic() - began,
                   "people": [p["alias"] for p in entry["people"]], "t": [p["t"] for p in entry["people"]],
                   **{k: v for k, v in CM.cuda_memory().items() if k.endswith("gib")}}
            recent.append(row)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, allow_nan=False, default=float) + "\n")
            if self.done % int(sc["log_every"]) == 0 or self.done == 1 or time.monotonic() - last_print > 300:
                self.print_progress(recent[-int(sc["log_every"]):], t0, i - (len(recent) - 1))
                last_print = time.monotonic()
            # Probes and previews first, so a checkpoint carries the figures and logs of its own step.
            if self.probe and (self.done in sc["probe_steps"] or self.done % int(sc["probe_every"]) == 0):
                self.probe.probes(self, self.done)
            if self.probe and self.done in sc["preview_steps"]:
                self.probe.preview(self, self.done)
            if self.done % int(sc["local_every"]) == 0 or self.done == total:
                self.save(self.done)
                drive = self.done == int(sc["drive_first"]) or self.done % int(sc["drive_every"]) == 0 \
                    or self.done == total
                if drive:
                    self.publish(self.done)
                self.prune()
            if self.ctx.pause_requested() and self.done < total:
                if self.done % int(sc["local_every"]):
                    self.save(self.done)
                self.publish(self.done, wait=True)
                self.wait_all()
                raise CM.Paused(f"paused after update {self.done}; checkpoint sealed on Drive")
        self.wait_all()
        return self.final()

    def wait_all(self):
        """Wait for every checkpoint seal of this process. A refused seal stops the task (BLOCKED) only after all were
        awaited, naming the newest checkpoint sealed on Drive and the local folders that are not synchronised."""
        refused = []
        for u, seq in sorted(self.pending.items()):
            if self.ctx.acked(seq) is None:
                self.ctx.say(f"Chờ Drive niêm phong mốc {u}")
            try:
                self.ctx.wait_ack(seq)
            except CM.Blocked as error:
                refused.append((u, error))
        if refused:
            sealed = self.sealed_updates()
            newest = max(sealed) if sealed else None
            message = (f"Drive không niêm phong được mốc {[u for u, _ in refused]} "
                       f"({CM.mask(str(refused[0][1]))[:200]}). Mốc gần nhất đã lên Drive: "
                       f"{newest if newest is not None else 'chưa có'}. Bản chưa đồng bộ vẫn ở máy: "
                       + ", ".join(str(self.ckpt_dir(u)) for u, _ in refused))
            self.ctx.say(message)
            raise CM.Blocked(message)

    def final(self):
        d = self.root / "final"
        d.mkdir(parents=True, exist_ok=True)
        weights = {k: v.detach().float().cpu() for k, v in self.net.unet.state_dict().items()}
        digest = CM.save_pt(d / "weights.pt", weights)
        shutil.copyfile(self.log_path, d / "log.jsonl")
        meta = {"update": self.done, "weights_sha256": digest, "identity": self.identity,
                "plan_sha256": self.plan["sha256"], "events": self.events,
                "bytes": (d / "weights.pt").stat().st_size, "log_sha256": CM.file_sha256(d / "log.jsonl")}
        CM.write_json(d / META, meta)
        self.ctx.publish("train", {"final/weights.pt": d / "weights.pt", "final/meta.json": d / META,
                                   "final/log.jsonl": d / "log.jsonl"}, note="final weights", wait=True)
        self.ctx.say(f"Trọng số cuối {digest[:12]} · {meta['bytes'] / CM.GIB:.2f} GiB · đã niêm phong")
        return {"status": "DONE", "update": self.done, "weights_sha256": digest}

    def print_progress(self, rows, t0, first):
        n = len(rows)
        mean = {}
        for k in ("loss", *L.TERMS, "grad_norm", "seconds"):
            vals = [r[k] for r in rows if r.get(k) is not None]
            mean[k] = sum(vals) / len(vals) if vals else None
        counts = {k: sum(r[f"n_{k}"] for r in rows) for k in L.TERMS}
        sec = mean["seconds"] or 0.0
        total = int(self.cfg["train"]["updates"])
        mem = CM.cuda_memory()
        mem_s = (f" · cấp phát/đặt chỗ đỉnh {mem['peak_allocated_gib']:.1f}/{mem['peak_reserved_gib']:.1f} GiB"
                 if mem.get("cuda") else "")

        def f(v):
            return "—" if v is None else f"{v:.4f}"

        self.ctx.say(f"{self.done}/{total} · TB {n} update · loss {f(mean['loss'])} · ε {f(mean['eps'])} · "
                     f"T {f(mean['tversky'])} ({counts['tversky']}) · M {f(mean['mass'])} · "
                     f"C {f(mean['contrast'])} ({counts['contrast']}) · W {f(mean['w'])} ({counts['w']}) · "
                     f"LR {rows[-1]['lr']:.1e} · ‖g‖ {f(mean['grad_norm'])} · b {self.b} · {sec:.2f} s/update · "
                     f"còn ~{(total - self.done) * sec / 60:.0f} phút học{mem_s}")


def start_microbatch(cfg, device):
    if not str(device).startswith("cuda"):
        return 1
    total = torch.cuda.get_device_properties(0).total_memory / CM.GIB
    tr = cfg["train"]
    return int(tr["start_microbatch_large_gpu"] if total >= tr["large_gpu_gib"] else tr["start_microbatch_small_gpu"])


def plan_for(data, cfg):
    aliases = sorted(data.persons)
    plan = S.build(aliases, data.positives, {a: data.persons[a].f_slices for a in aliases}, data.pieces(), cfg)
    check = S.check(plan, aliases, data.positives, cfg)
    return plan, check


def save_plan(root, plan):
    path = Path(root) / "plan.json"
    if path.is_file():
        CM.require(CM.read_json(path)["sha256"] == plan["sha256"], "A different schedule is already on disk")
    else:
        CM.write_json(path, plan)
    return path
