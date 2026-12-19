"""B6/B7 worker: exactly one task per process (contract §6.2-§6.4; cards B6.6 and B7.6).

The worker writes local files only (``LOCAL/<tag>/...``). Drive publication goes through ``outbox/<seq>.json``;
the supervisor in the notebook kernel owns the Drive API (one thread), seals the phase and answers in
``published/<seq>.json``. A failed publication pauses the worker; files named by a pending publication are never
deleted. Exit codes: 0 done, 75 paused at an update boundary, 76 MEMORY_LIMIT, 77 BLOCKED, 1 failure.

Tasks: check, preflight, profile, cache, train, oracle24, pre24, scoreboard, verify, report.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import sys
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import torch

from . import cache as CA
from . import config as C
from . import fit as FT
from . import locks as L
from . import metrics as MT
from . import policies, probe, roster, sample, schedule24, scope
from . import state as ST

EXIT = {"DONE": 0, "FINAL": 0, "READY": 0, "CHECKED": 0, "PAUSED": 75, "MEMORY_LIMIT": 76, "BLOCKED": 77,
        "MEMORY_GUARD": 76, "INCOMPLETE": 0}
SCIENCE_FILES = L.SCIENCE_FILES
GIB = 1 << 30
ACK_POLL_SEC = 2.0  # how often a waiting worker looks for the Drive acknowledgement


class Blocked(RuntimeError):
    """Stop before the uncommitted step with a reason the user must resolve (data, Drive, budget, lock)."""


class Paused(RuntimeError):
    pass


def require(test, message):
    if not test:
        raise Blocked(message)


normalized_hash = L.normalized_hash


def ram_gib():
    """Peak resident memory of this process (Linux ru_maxrss is KiB); None where unavailable."""
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)


# -------------------------------------------------------------------------------------------- context ----

class Ctx:
    def __init__(self, job, publisher=None):
        self.job = dict(job)
        self.arm = job["arm"]
        self.repo = Path(job["repo"]).resolve()
        self.cfg = C.load(self.repo, self.arm)
        self.sci = self.cfg["science"]
        self.policy = policies.from_config(self.cfg)
        self.tag = self.cfg["tag"]
        self.root = Path(job["local"]).resolve() / self.tag
        self.device = job.get("device", "cuda")
        if torch.device(self.device).type == "cuda":
            # FP32 work stays FP32 in every task of both arms (no TF32 for matmul or cuDNN); BF16 autocast of the
            # UNet forward is unchanged. Bitwise equality across runtimes is still not promised: compare measures it.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.session = job.get("session") or uuid.uuid4().hex[:12]
        self.started = time.monotonic()
        self.dirs = {k: self.root / k for k in ("cache", "train", "oracle24", "pre24", "score", "profile", "review",
                                                "outbox", "published", "control", "status", "run", "codec")}
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        self.layout = CA.Layout(self.dirs["cache"])
        self.publisher = publisher or self._outbox
        self.science_code = L.science_files()
        self.science_lock = L.science_lock(self.cfg)
        self.code_lock = L.code_lock(self.cfg)
        self.metric_lock = L.metric_lock()
        self.shared_lock = L.shared_lock(self.cfg)
        self.package_lock = L.package_lock()

    # -- output ------------------------------------------------------------------------------------------
    def say(self, message):
        print(f"[{self.arm}] {message}", flush=True)

    def put(self, path, obj):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = C.canonical(obj)
        if re.search(r"RHUH-\d+", text.decode(), re.IGNORECASE):
            raise Blocked(f"{path.name}: a source patient ID would be written")
        tmp = path.with_name(f".{path.name}.tmp")
        with open(tmp, "wb") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return path

    def get(self, path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def status(self, task, result):
        self.put(self.dirs["status"] / f"{task}-{self.session}.json", {"task": task, "session": self.session,
                                                                      "arm": self.arm, "tag": self.tag, **result})

    # -- publication through the supervisor ---------------------------------------------------------------
    def _outbox(self, phase, files, note, wait):
        seq = f"{time.time_ns():020d}-{uuid.uuid4().hex[:6]}"
        request = {"seq": seq, "phase": phase, "files": {k: str(Path(v).resolve()) for k, v in files.items()},
                   "note": note, "session": self.session, "tag": self.tag}
        self.put(self.dirs["outbox"] / f"{seq}.json", request)
        if self.job.get("drive") is False:
            self.put(self.dirs["published"] / f"{seq}.json", {"seq": seq, "ok": True, "local_only": True})
        if not wait:
            return {"seq": seq, "pending": True}
        return self.wait_ack(seq)

    def wait_ack(self, seq, timeout=None):
        path = self.dirs["published"] / f"{seq}.json"
        start, beat = time.monotonic(), time.monotonic()
        while not path.exists():
            if timeout is not None and time.monotonic() - start > timeout:
                raise Blocked(f"No Drive acknowledgement for {seq} after {timeout} s")
            if time.monotonic() - beat > 45:
                self.say(f"waiting for the Drive seal of {seq} ({time.monotonic() - start:.0f} s)")
                beat = time.monotonic()
            time.sleep(ACK_POLL_SEC)
        ack = self.get(path)
        if not ack.get("ok"):
            raise Blocked(f"Drive publication {seq} failed: {ack.get('error')}; local files kept, worker paused")
        return ack

    def acked(self, seq):
        path = self.dirs["published"] / f"{seq}.json"
        if not path.exists():
            return None
        ack = self.get(path)
        if not ack.get("ok"):
            raise Blocked(f"Drive publication {seq} failed: {ack.get('error')}")
        return ack

    def pause_requested(self):
        return (self.dirs["control"] / "PAUSE").exists()

    # -- shared pieces -------------------------------------------------------------------------------------
    def arch(self):
        m = self.sci["model"]
        return {"query_chunk": m["query_chunk"], "window": m["window"], "window_packed": m["window_packed"],
                "window_chunk": m["window_chunk"], "memory": dict(self.sci["memory"])}

    def plan(self):
        t = self.sci["train"]
        return {"optimizer": {"betas": t["optimizer"]["betas"], "eps": t["optimizer"]["eps"],
                              "weight_decay": t["optimizer"]["weight_decay"]}}

    def dtype(self):
        from ..hybrid034.train import dtype

        return dtype(self.device)

    def manifest(self):
        return self.get(self.layout.manifest)

    def history(self, alias):
        return roster.history(alias, self.sci)

    def train_identity(self, schedule_sha):
        return {"tag": self.tag, "arm": self.arm, "policy": self.cfg["policy"], "science": C.SCIENCE_SHA256,
                "science_lock": self.science_lock, "schedule_sha256": schedule_sha,
                "parent_code_lock": self.sci["parent"]["exp034_code_lock"]}

    def exp034(self):
        from ..hybrid034.worker import Run as Source

        remote = Path(self.job["drive_root"]).joinpath(*self.sci["parent"]["exp034_run"][1:])
        return Source(self.repo, self.root / "source034", remote, self.root / "unused034")

    def codec_dir(self):
        """The frozen HR slot of EXP034 read through the mount (EXP035 ``codec_dir`` with this arm's folder)."""
        from ..hybrid034 import codec as K
        from ..hybrid035.worker import selected
        from ..msf3d import run as R
        from ..msf3d import vae031_run as V

        source = self.exp034()
        require(source.lock == self.sci["parent"]["exp034_code_lock"], "EXP034 code lock differs from the pin")
        dest = self.dirs["codec"]
        parent = source.store("codec")
        arm = K.ARM
        head = selected(parent, dest, ["run.json", "decision.json", f"{arm}/identity.json", f"{arm}/history.json",
                                       f"{arm}/checkpoint.json"], self.sci["parent"]["exp034_codec_head"])
        pointer = R.load_config(dest / arm / "checkpoint.json")
        require(pointer["slot"] in (0, 1) and pointer["final"]
                and pointer["updates"] == self.sci["parent"]["codec_updates"], "Expected the complete EXP034 HR")
        selected(parent, dest, [f"{arm}/checkpoint-{pointer['slot']}.pt"], head)
        require(V.get(dest / "decision.json")["decision"]["decision"] == "CODEC_PASS", "EXP034 codec gate failed")
        return dest, source

    def load_codec(self):
        """``hybrid034.codec.load_codec`` with this notebook's own HF folder (the parent hard-codes /content)."""
        from ..hybrid034 import codec as K
        from ..msf3d import vae031_run as V
        from ..msf3d import vae_fit as VF
        from ..vae032 import run as parent

        root, source = self.codec_dir()
        _, _, base, _, digest = K._design(self.repo, source.cfg)
        meta, result = V.get(root / "run.json"), V.get(root / "decision.json")
        identity = {**meta, "arm": K.ARM}
        folder = root / K.ARM
        require(meta["design"] == digest and meta["experiment"] == source.cfg["experiment"]
                and meta["source"] == base["vae_source"]["files"] and result["identity"] == identity
                and result["decision"]["decision"] == "CODEC_PASS"
                and V.get(folder / "identity.json") == {**identity, "state_sha256": result["state_sha256"]},
                "EXP034 requires CODEC_PASS on the matching frozen HR weights")
        model = parent.source(base, self.device, None, Path(self.job["hf"]))("HR")
        records, final = V.restore_checkpoint(folder, identity=identity, model=model, optimizer=None)
        plan = base["fit"]
        K._check_history(records, VF.update_schedule(meta["roles"]["FIT22"], plan["epochs"], seed=plan["seed"]),
                         plan, final)
        require(final and V.get(folder / "history.json") == records
                and V.weights.state_sha256(model.state_dict()) == result["state_sha256"],
                "EXP034 codec and HR weights differ")
        return model.eval().requires_grad_(False), {"state_sha256": result["state_sha256"], "meta": meta,
                                                    "roles": meta["roles"], "cohort": meta["cohort"]}

    def backend(self, device):
        from ..hybrid034 import codec as K

        return K.make_backend(self.repo, Path(self.job["data_root"]), device)


# ------------------------------------------------------------------------------------------------ check ----

def task_check(ctx):
    """CPU only: config, policy, science lock, schedule arithmetic, package files and small-tensor checks of this
    arm's policy (50 random states on two grid sizes). No Drive, no data, no GPU."""
    aliases = [f"TR{i:02d}" for i in range(1, 25)]
    record = schedule24.build(aliases, ctx.sci["train"], ctx.sci["data"]["large"], ctx.sci["data"]["positive"])
    missing = [n for n in SCIENCE_FILES if not (Path(__file__).parent / n).is_file()]
    require(not missing, f"Missing modules {missing}")
    require(record["sha256"] == ctx.sci["train"]["schedule_sha256"], "Schedule differs from the lock")
    tensors = _light_checks(ctx)
    ctx.say(f"tag {ctx.tag} | policy {ctx.cfg['policy']['image_policy']}/{ctx.cfg['policy']['image_loss']} | "
            f"science {C.SCIENCE_SHA256[:12]} | lock {ctx.science_lock[:12]} | schedule {record['sha256'][:12]} "
            f"| pairs SS/LS/SL/LL {record['pairs_by_size']} | tensor checks {tensors['checks']} passed")
    return {"status": "CHECKED", "schedule_sha256": record["sha256"], "numpy": np.__version__,
            "torch": torch.__version__, "tensor_checks": tensors}


def _light_checks(ctx):
    """Policy contract on small CPU tensors: B6 leaves the image row untouched, B7 anchors exactly outside g, the
    label row is anchored outside g for both arms, errors outside g never reach L_M (nor B7's L_I)."""
    from ..msf3d.schedule import Schedule

    schedule, policy, n = Schedule(), ctx.policy, 0
    gen = torch.Generator().manual_seed(20261219)
    for shape in ((4, 6, 5), (3, 5, 7)):
        g = torch.zeros(shape, dtype=torch.bool)
        g[1:3, 2:4, 1:4] = True
        z0i, z0m, zpre, zbg, ei, em = (torch.randn((1, 4, *shape), generator=gen) for _ in range(6))
        for t in (981, 501, 1):
            image, label = policy.train_inputs(schedule, z0_image=z0i, z0_label=z0m, z_pre=zpre, z_bg=zbg,
                                               eps_image=ei, eps_label=em, t_image=t, t_label=t, g=g)
            full = policies.q(schedule, z0i, t, ei)
            if policy.anchored:
                require(torch.equal(image[..., g], full[..., g]) and torch.equal(
                    image[..., ~g], policies.q(schedule, zpre, t, ei)[..., ~g]), "B7 training anchor differs")
            else:
                require(torch.equal(image, full), "B6 image row differs from q(z0I)")
            require(torch.equal(label[..., ~g], policies.q(schedule, zbg, t, em)[..., ~g]), "Label anchor differs")
            n += 1
        for k in range(50):
            z = torch.randn((1, 4, *shape), generator=gen)
            t = (981, 501, 21, None)[k % 4]
            a = policy.anchor_image(schedule, z, t=t, z_pre=zpre, eps0=ei, g=g)
            if policy.anchored:
                outside = zpre if t is None else policies.q(schedule, zpre, t, ei)
                require(torch.equal(a[..., g], z[..., g]) and torch.equal(a[..., ~g], outside[..., ~g]),
                        "B7 sampling anchor differs")
            else:
                require(torch.equal(a, z), "B6 sampling changed the image state")
            m = policy.anchor_label(schedule, z, t=t, z_bg=zbg, eps0=em, g=g)
            outside = zbg if t is None else policies.q(schedule, zbg, t, em)
            require(torch.equal(m[..., g], z[..., g]) and torch.equal(m[..., ~g], outside[..., ~g]),
                    "Label sampling anchor differs")
            n += 1
        err_i, err_m = torch.rand((1, 4, *shape), generator=gen), torch.rand((1, 4, *shape), generator=gen)
        li, lm = policy.losses(err_i, err_m, g)
        bumped_i, bumped_m = err_i.clone(), err_m.clone()
        bumped_i[..., ~g] += 1.0
        bumped_m[..., ~g] += 1.0
        li2, lm2 = policy.losses(bumped_i, bumped_m, g)
        require(torch.equal(lm, lm2), "An error outside g changed L_M")
        require(torch.equal(li, li2) if policy.anchored else not torch.equal(li, li2),
                "L_I does not follow this arm's image loss domain")
        require(abs(float(lm) - float(err_m[0][:, g].mean())) < 1e-6, "L_M differs from the hand value")
        n += 1
        try:
            policy.losses(err_i, err_m, torch.zeros(shape, dtype=torch.bool))
            raise Blocked("An empty g was accepted by training")
        except scope.ScopeError:
            n += 1
    return {"checks": n, "shapes": [[4, 6, 5], [3, 5, 7]], "states": 50}


# -------------------------------------------------------------------------------------------- preflight ----

def task_preflight(ctx):
    """Lock TRAIN24 (PRE before POST), roles, facts, geometry/coverage table, schedule and the codec source."""
    from ..msf3d import vae031_run as V

    backend = ctx.backend("cpu")
    data = ctx.sci["data"]
    original = backend.parent
    for key in ("split_sha256_lf", "policy_sha256"):
        require(original["data"][key] == data[key], f"{key} of the base config differs from the B6/B7 lock")
    require(original["data"]["soft_cavity_bundle"]["sha256"] == data["bundle_sha256"], "Bundle SHA-256 differs")
    require(original["data"].get("missing_support_policy", data["missing_support_policy"])
            == data["missing_support_policy"], "Missing-support policy differs")
    _check_rule(ctx, original)
    lock, roles = V.cohort(backend, backend.cfg, backend.parent)
    aliases = roster.ordered(lock["aliases"])
    roster.check_roles(aliases, roles, ctx.sci)
    facts, table = {}, []
    for k, alias in enumerate(aliases, 1):
        ref = backend.reference(alias)
        f, a, valid = (np.asarray(ref[x], bool) for x in ("F", "A", "valid"))
        label = np.asarray(ref["label"])
        unknown = np.asarray(ref["unknown"], bool)
        w = None if ref["W"] is None else np.asarray(ref["W"], bool)
        pieces = CA.piece_table(label, valid, f)
        frame = backend.frame(alias)
        row = {"alias": alias, "history_alias": ctx.history(alias), "positive": bool(ref["positive"]),
               "shape_zyx": list(frame.shape_zyx), "large": len(set(frame.shape_zyx)) > 1,
               "F": int(f.sum()), "A": int(a.sum()), "omega": int((f & valid).sum()),
               "W": None if w is None else int(w.sum()), "W_in_F": None if w is None else int((w & f).sum()),
               "id3": int((label == 3).sum()), "id3_in_V": int(((label == 3) & valid).sum()),
               "id2": int((label == 2).sum()), "id2_outside_V": int(((label == 2) & ~valid & a).sum()),
               "id2_in_F": int(((label == 2) & f).sum()), "id2_valid_outside_F": int(((label == 2) & valid & ~f).sum()),
               "missing_support": int(unknown.sum()), "missing_meets_F": bool((unknown & f).any()),
               "pieces": len(pieces), "pieces_complete_in_F": sum(p["complete_in_F"] for p in pieces),
               "status": ref["status"]}
        require(row["omega"] > 0, f"{alias}: Omega = F ∩ V is empty")
        require(not row["missing_meets_F"], f"{alias}: the filled set M meets F")
        facts[alias] = {"positive": row["positive"], "large": row["large"], "pieces": row["pieces"]}
        table.append(row)
        ctx.say(f"preflight {k}/24 {alias} | pos {int(row['positive'])} | frame {row['shape_zyx']} | "
                f"F {row['F']} | omega {row['omega']} | ID2 outside F {row['id2_valid_outside_F']}")
    counts = roster.check_facts(facts, ctx.sci)
    totals = {k: sum(r[k] or 0 for r in table) for k in ("F", "A", "W", "W_in_F", "id3", "id3_in_V", "id2",
                                                         "id2_outside_V", "id2_in_F", "id2_valid_outside_F",
                                                         "missing_support")}
    totals["id2_outside_F_cases"] = sum(r["id2_valid_outside_F"] > 0 for r in table)
    totals["missing_support_cases"] = sum(r["missing_support"] > 0 for r in table)
    totals["pieces_intact_in_F"] = sum(r["pieces_complete_in_F"] for r in table)
    base = data["baseline"]
    mapping = {"F_voxels": "F", "A_voxels": "A", "W_voxels": "W", "W_in_F": "W_in_F", "id3_voxels": "id3",
               "id3_in_V": "id3_in_V", "id3_pieces_intact_in_F": "pieces_intact_in_F", "id2_voxels": "id2",
               "id2_outside_V": "id2_outside_V", "id2_in_F": "id2_in_F", "id2_valid_outside_F": "id2_valid_outside_F",
               "id2_outside_F_cases": "id2_outside_F_cases", "missing_support_cases": "missing_support_cases",
               "missing_support_voxels": "missing_support"}
    differences = {k: {"locked": base[k], "measured": totals[v]} for k, v in mapping.items() if base[k] != totals[v]}
    record = schedule24.build(list(aliases), ctx.sci["train"], data["large"], data["positive"])
    codec_root, _ = ctx.codec_dir()
    doc = {"tag": ctx.tag, "session": ctx.session, "cohort_lock": lock["lock_sha256"], "aliases": list(aliases),
           "exports": lock.get("post_exports"), "split_sha256_lf": lock.get("split_sha256_lf"),
           "policy_sha256": lock.get("policy_sha256"),
           "roles": {"FIT22": sorted(roles["FIT22"]), "CHECK2": sorted(roles["CHECK2"]), "pilot": roles["pilot"]},
           "counts": counts, "table": table, "totals": totals, "baseline_differences": differences,
           "schedule": {k: v for k, v in record.items() if k != "pairs"}, "science_lock": ctx.science_lock,
           "shared_lock": ctx.shared_lock, "package_lock": ctx.package_lock,
           "codec_head": ctx.sci["parent"]["exp034_codec_head"], "codec_files": sorted(
               p.relative_to(codec_root).as_posix() for p in codec_root.rglob("*") if p.is_file())}
    ctx.put(ctx.dirs["run"] / "preflight.json", doc)
    ctx.put(ctx.dirs["run"] / "schedule.json", record)
    ctx.publisher("run", {f"preflight-{ctx.session}.json": ctx.dirs["run"] / "preflight.json",
                          "schedule.json": ctx.dirs["run"] / "schedule.json"}, "preflight", True)
    if differences:
        ctx.say(f"BASELINE_DIFFERS: {differences}")
        return {"status": "BLOCKED", "reason": "Counts differ from the locked baseline; review before training",
                "differences": differences}
    ctx.say(f"preflight READY | 24/24 | positive {counts['positive']} negative {counts['negative']} | "
            f"pieces {counts['pieces']} | large {counts['large']}")
    return {"status": "READY", "counts": counts}


# ---------------------------------------------------------------------------------------------- profile ----

def _synthetic_case(alias, shape, gen):
    cond = torch.rand((10, *shape), generator=gen)
    zeros = torch.zeros((4, *shape))
    return {"alias": alias, "condition": cond, "image_mean": zeros, "image_logvar": zeros, "label_mean": zeros,
            "label_logvar": zeros, "z_bg": zeros, "h": 1}


def task_profile(ctx):
    """Real AdamW updates on the two real latent sizes (warm-up, LL, SL, LS, SS), D1 with the optimizer resident,
    one 4-row CFG step per size, a full checkpoint save/load and a codec decode of both sizes. Random weights and
    synthetic latents only; nothing here counts as a training step."""
    from ..hybrid034 import model as M
    from ..hybrid035 import model as A
    from ..hybrid035.offload import available_ram, staging
    from ..msf3d.schedule import Schedule

    require(torch.device(ctx.device).type == "cuda" and torch.cuda.is_available(), "profile needs a CUDA device")
    staged = bool(ctx.job.get("staging", False))
    sci, mem = ctx.sci, ctx.sci["memory"]
    guard_cfg = {"memory": mem}
    torch.cuda.reset_peak_memory_stats()
    before = M.memory()
    gen = torch.Generator().manual_seed(2026)
    small, large = (tuple(sci["data"]["latent"][k]) for k in ("small", "large"))
    cases = {"S1": _synthetic_case("S1", small, gen), "S2": _synthetic_case("S2", small, gen),
             "L1": _synthetic_case("L1", large, gen), "L2": _synthetic_case("L2", large, gen)}
    contexts = {"empty": torch.randn(77, 768, generator=gen)}
    for h in (0, 1):
        contexts["image", h], contexts["label", h] = torch.randn(77, 768, generator=gen), torch.randn(77, 768,
                                                                                                     generator=gen)
    model = A.build(sci["model"]["spec"], ctx.arch(), ctx.device, random=True)
    opt = A.optimizer(model, sci["model"]["spec"], ctx.plan())
    holder = {"opt": opt}  # _profile_rest drops the optimizer before sampling; no second reference may keep it
    schedule = Schedule()
    rows, ok, where, stage = [], True, "start", None
    order = (("warmup", ("S1", "S2")), ("LL", ("L1", "L2")), ("SL", ("S1", "L1")), ("LS", ("L1", "S1")),
             ("SS", ("S2", "S1")))
    oom = None
    try:  # a CUDA OOM is a failed guard (§6.3: direct, then staging, then MEMORY_LIMIT), never a FAILED run
        with staging(mem, staged) as stage:
            for k, (name, pair) in enumerate(order, 1):
                where = f"update {name}"
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                FT.update(model, opt, ctx.policy, k, pair, lambda a: cases[a], contexts, schedule,
                          sci["model"]["scaling"], ctx.device, ctx.dtype(), sci["train"]["seed"],
                          synchronize=torch.cuda.synchronize)
                peak = M.memory()
                fits = M.fits(guard_cfg, before, peak)
                ok &= fits
                rows.append({"name": name, "pair": list(pair), "seconds": time.monotonic() - start,
                             "peak_reserved_gib": peak["peak_reserved_bytes"] / GIB,
                             "peak_allocated_gib": peak["peak_allocated_bytes"] / GIB,
                             "free_gib": peak["free_bytes"] / GIB, "fits": fits, "ram_gib": ram_gib()})
                ctx.say(f"profile {name} {pair} | {rows[-1]['seconds']:.1f} s | reserved "
                        f"{rows[-1]['peak_reserved_gib']:.2f} GiB | free {rows[-1]['free_gib']:.2f} GiB | "
                        f"{'fits' if fits else 'GUARD FAILS'}")
                if not fits:
                    break
    except torch.cuda.OutOfMemoryError as error:
        ok, oom = False, {"where": where, "message": str(error)[:500]}
        ctx.say(f"profile {where}: CUDA out of memory ({'staged' if staged else 'direct'}); counted as a failed "
                f"guard, nothing else measured in this mode")
    del opt
    staged_gib = 0.0 if stage is None else stage.peak / GIB
    result = {"staging": staged, "updates": rows, "before": {k: v for k, v in before.items()},
              "guard_gib": M.guard(guard_cfg, before["total_bytes"]) / GIB, "staged_peak_gib": staged_gib,
              "available_ram_gib": available_ram() / GIB, "oom": oom}
    try:
        if ok:
            where = "D1"
            _profile_rest(ctx, result, model, holder, cases, contexts, schedule, gen, guard_cfg, before)
            ok = result["rest_ok"]
    except torch.cuda.OutOfMemoryError as error:
        ok, result["oom"] = False, {"where": result.get("where", where), "message": str(error)[:500]}
        ctx.say(f"profile {result['oom']['where']}: CUDA out of memory; counted as a failed guard")
    finally:
        result.pop("rest_ok", None)
        result.pop("where", None)
    result["status"] = "READY" if ok else "MEMORY_GUARD"
    result["estimate"] = estimate(ctx, result) if ok else None
    result["device"] = device_record(ctx)
    result["disk"] = disk_record(ctx)
    result.update(session=ctx.session, science_lock=ctx.science_lock, code_lock=ctx.code_lock,
                  allocator=os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    path = ctx.put(ctx.dirs["profile"] / f"profile-{'staged' if staged else 'direct'}.json", result)
    ctx.publisher("run", {f"profile-{'staged' if staged else 'direct'}-{ctx.session}.json": path}, "profile", True)
    return result


def _profile_rest(ctx, result, model, holder, cases, contexts, schedule, gen, guard_cfg, before):
    """D1 with the optimizer resident, a full checkpoint save/restore, one CFG step per size and the decode of both
    sizes; fills ``result`` and sets ``result["rest_ok"]``; ``result["where"]`` names the phase being measured.
    ``holder["opt"]`` is the only reference to the optimizer: it is dropped before sampling, as in a real scoring
    worker (its moments are not resident there)."""
    from ..hybrid034 import model as M

    sci, ok = ctx.sci, True
    result["where"] = "D1"
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    probe.run(model, ctx.policy, ["S1", "L1"], lambda a: cases[a], contexts, schedule, sci["model"]["scaling"],
              {"seed": sci["probe"]["seed"], "t": sci["probe"]["t"]}, ctx.device, ctx.dtype(), lambda a: a,
              say=ctx.say, step="profile")
    peak = M.memory()
    result["d1"] = {"seconds_two_cases": time.monotonic() - start,
                    "peak_reserved_gib": peak["peak_reserved_bytes"] / GIB, "fits": M.fits(guard_cfg, before, peak)}
    ok &= result["d1"]["fits"]
    result["where"] = "checkpoint"
    result["checkpoint"] = _profile_checkpoint(ctx, model, holder["opt"])
    holder.clear()
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    sampling = {}
    for size, alias in (("small", "S1"), ("large", "L1")):
        result["where"] = f"sampling {size}"
        torch.cuda.reset_peak_memory_stats()
        shape = cases[alias]["condition"].shape[1:]
        init = (torch.randn((1, 4, *shape), generator=gen), torch.randn((1, 4, *shape), generator=gen))
        start = time.monotonic()
        sample.generate(model=model, policy=ctx.policy, schedule=schedule, condition=cases[alias]["condition"],
                        contexts=contexts, h=1, init=init, z_bg=cases[alias]["z_bg"], device=ctx.device,
                        dtype=ctx.dtype(), cfg_scale=sci["sampling"]["cfg"], steps=2, record_steps=())
        peak = M.memory()
        sampling[size] = {"seconds_per_step": (time.monotonic() - start) / 2,
                          "peak_reserved_gib": peak["peak_reserved_bytes"] / GIB,
                          "fits": M.fits(guard_cfg, before, peak)}
        ok &= sampling[size]["fits"]
    result["sampling"] = sampling
    result["where"] = "decode"
    result["decode"] = _profile_decode(ctx, gen, guard_cfg, before)
    ok &= all(v["fits"] for v in result["decode"]["sizes"].values())
    result["rest_ok"] = ok


FRAMES = {"small": (192, 192, 192), "large": (192, 256, 192)}  # model grids of the two TRAIN24 frame sizes


def _profile_checkpoint(ctx, model, optimizer):
    """Write and restore one full training checkpoint (model, AdamW moments, RNG, records) with the real code path
    on local disk, then delete it: size, seconds and peak RAM of save and restore (contract §6.3)."""
    folder = ctx.dirs["profile"] / f"ckpt-{ctx.session}"
    chain = ST.LocalChain(folder, {"profile": ctx.session, "tag": ctx.tag})
    rss0, avail0 = ram_gib(), _available_ram_gib()
    start = time.monotonic()
    receipt = chain.save(model=model, optimizer=optimizer, update=1, records=[{"profile": True}], kind="full",
                         session=ctx.session, parent=None, schedule_sha256="profile")
    write = time.monotonic() - start
    rss1, avail1 = ram_gib(), _available_ram_gib()
    start = time.monotonic()
    ST.load(folder / receipt["file"], model=model, optimizer=optimizer, identity_sha256=chain.identity_sha256,
            expected_sha256=receipt["sha256"], device=ctx.device)
    read = time.monotonic() - start
    rss2 = ram_gib()
    for path in (folder / receipt["file"], chain.receipt_path(1)):
        path.unlink()
    folder.rmdir()
    return {"full_gib": receipt["size"] / GIB, "write_seconds": write, "read_seconds": read,
            "ram_peak_before_gib": rss0, "ram_peak_after_write_gib": rss1, "ram_peak_after_read_gib": rss2,
            "available_ram_before_gib": avail0, "available_ram_after_write_gib": avail1,
            "note": "write includes fsync and the SHA-256 readback; read includes the SHA-256 check and the AdamW load"}


def _available_ram_gib():
    from ..hybrid035.offload import available_ram

    return available_ram() / GIB


def _profile_decode(ctx, gen, guard_cfg, before):
    """The frozen HR decode of both rows on random latents of both frame sizes (time and peak with the UNet still
    resident, as in sampling) and the compressed size of one pair's arrays on the model grid (a proxy: the source
    grid of a case differs)."""
    from ..hybrid034 import model as M

    codec, _ = ctx.load_codec()
    scaling, chunk = float(ctx.sci["model"]["scaling"]), int(ctx.sci["model"]["codec_chunk"])
    sizes, folder = {}, ctx.dirs["profile"]
    for size, frame in FRAMES.items():
        latent = (frame[0], (frame[1] + 2) // 3, (frame[2] + 2) // 3)
        require(list(latent) == ctx.sci["data"]["latent"][size], f"{size} latent differs from the lock")
        z_i, z_m = torch.randn((1, 4, *latent), generator=gen), torch.randn((1, 4, *latent), generator=gen)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        out = sample.decode_grid(codec, z_i, z_m, scaling, frame, ctx.device, chunk, audit=True)
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        peak = M.memory()
        main_npz, audit_npz = folder / f"proxy-{size}.npz", folder / f"proxy-{size}.audit.npz"
        ids_roi = out["ids"].copy()
        CA.save_npz(main_npz, {"raw_image": out["image"], "raw_ids": out["ids"], "ids_roi": ids_roi,
                               "label_valid": np.ones_like(ids_roi), "affine": np.eye(4)})
        CA.save_npz(audit_npz, {"label_channels": out["channels"]})
        sizes[size] = {"seconds": seconds, "peak_reserved_gib": peak["peak_reserved_bytes"] / GIB,
                       "fits": M.fits(guard_cfg, before, peak), "npz_mib": main_npz.stat().st_size / 2**20,
                       "audit_mib": audit_npz.stat().st_size / 2**20, "frame": list(frame)}
        main_npz.unlink()
        audit_npz.unlink()
        ctx.say(f"profile decode {size} {list(frame)} | {seconds:.1f} s | reserved {sizes[size]['peak_reserved_gib']:.2f}"
                f" GiB | pair files {sizes[size]['npz_mib'] + sizes[size]['audit_mib']:.0f} MiB (model-grid proxy)")
    del codec
    torch.cuda.empty_cache()
    return {"sizes": sizes, "note": "random latents; file sizes on the model grid are a proxy for the source grid"}


def disk_record(ctx):
    import shutil

    usage = shutil.disk_usage(ctx.root)
    return {"local_free_gib": usage.free / GIB, "local_total_gib": usage.total / GIB}


def estimate(ctx, profile):
    """Hours from the profile: each size pair count x its measured seconds, D1 on 24 cases at 6 probes, 50 CFG steps
    per pair from the measured step of each size plus the measured decode, and checkpoint I/O (12 local saves of
    the measured full size, 3 Drive uploads at an assumed throughput). Drive GiB of one arm = 3 full + final +
    pairs + logs; the shared cache (both arms, once) and its build are reported apart, as rough planning numbers."""
    budget, train = ctx.sci["budget"], ctx.sci["train"]
    t = {r["name"]: r["seconds"] for r in profile["updates"]}
    counts = train["pairs_by_size"]
    train_s = sum(counts[k] * t[k] for k in ("SS", "LS", "SL", "LL"))
    d1_s = profile["d1"]["seconds_two_cases"] / 2 * 24 * (train["updates"] // ctx.sci["probe"]["every"])
    large = len(ctx.sci["data"]["large"])
    dec = profile["decode"]["sizes"]
    per_pair = {k: v["seconds_per_step"] * ctx.sci["sampling"]["steps"] + dec[k]["seconds"]
                for k, v in profile["sampling"].items()}
    by_size = large * per_pair["large"] + (24 - large) * per_pair["small"]
    oracle_s, pre24_s = 3 * by_size, 2 * by_size
    ck = profile["checkpoint"]
    saves = train["updates"] // train["local_every"]
    drive_mib_s = 50.0  # assumed upload throughput (not measured)
    io_s = saves * (ck["write_seconds"] + 2 * ck["read_seconds"] / 3) + 3 * ck["full_gib"] * 1024 / drive_mib_s
    pair_gib = {k: (v["npz_mib"] + v["audit_mib"]) / 1024 for k, v in dec.items()}
    pairs_gib = 3 * (large * pair_gib["large"] + (24 - large) * pair_gib["small"])
    drive_gib = 3 * ck["full_gib"] + ck["full_gib"] / 3 + pairs_gib + 1.0
    # shared cache build, rough: about three decode-equivalents per person (encodes and one round trip) and the two
    # pilot round trips; data loading on the CPU is not included (not measured)
    cache_s = 3 * (large * dec["large"]["seconds"] + (24 - large) * dec["small"]["seconds"]) + sum(
        v["seconds"] for v in dec.values())
    hours = (train_s + d1_s + oracle_s + io_s) / 3600
    return {"train_hours": train_s / 3600, "d1_hours": d1_s / 3600, "oracle24_hours": oracle_s / 3600,
            "pre24_hours": pre24_s / 3600, "checkpoint_io_hours": io_s / 3600, "total_run_hours": hours,
            "seconds_per_update": {k: t[k] for k in ("SS", "LS", "SL", "LL")},
            "seconds_per_pair": per_pair, "drive_gib": drive_gib, "drive_gib_with_pre24": drive_gib + pairs_gib * 2 / 3,
            "cache_gib": 3.0, "cache_build_hours": cache_s / 3600,
            "local_disk_gib": 2 * ck["full_gib"] + 15, "pair_gib_proxy": pair_gib,
            "b5_reference": {k: budget[k] for k in ("b5_step_s", "b5_sample_large_s", "b5_sample_small_s")},
            "notes": "measured: update, D1, CFG step and decode seconds, full checkpoint size and local I/O; assumed: "
                     "Drive upload 50 MiB/s, final = full/3, logs/review 1 GiB; shared cache (once for both arms) "
                     "3 GiB and its build about 3 decode-equivalents per person (rough, not measured); "
                     "interruptions not included"}


def device_record(ctx):
    rec = {"torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
           "python": sys.version.split()[0], "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
           "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        rec.update(gpu=p.name, total_gib=p.total_memory / GIB, capability=f"{p.major}.{p.minor}",
                   bf16=torch.cuda.is_bf16_supported(), cudnn=torch.backends.cudnn.version())
    return rec


# ------------------------------------------------------------------------------------------------ cache ----

def cache_identity(ctx, cohort_lock, codec_state_sha256):
    """The identity of the one TRAIN24 cache of both arms: no tag, arm or policy (contract §3.1.5)."""
    sci = ctx.sci
    return {"science": C.SCIENCE_SHA256, "codec_state_sha256": codec_state_sha256,
            "codec_head": sci["parent"]["exp034_codec_head"], "cohort_lock": cohort_lock,
            "scaling": float(sci["model"]["scaling"]), "codec_chunk": int(sci["model"]["codec_chunk"]),
            "dtype": "float32", "cache_version": CA.VERSION}


def _verify_shared(ctx):
    """A sealed shared cache fetched into this runtime: every file against the manifest, the identity against this
    session's own preflight (cohort lock, science block, codec head, scale, version), the roster facts, the PRE-only
    manifest and the codec round-trip stops. Never publishes: the shared cache has one writer."""
    require(ctx.layout.manifest.exists(), "The shared cache was not fetched into this runtime")
    manifest = ctx.manifest()
    CA.verify(ctx.layout, manifest)
    pre = ctx.get(ctx.dirs["run"] / "preflight.json")
    ident = manifest.get("identity") or {}
    expected = cache_identity(ctx, pre["cohort_lock"], ident.get("codec_state_sha256"))
    differs = sorted(k for k, v in expected.items() if ident.get(k) != v)
    require(manifest.get("version") == CA.VERSION and not differs and "tag" not in ident,
            f"The shared cache was built for another cohort, codec, scale or version ({differs or 'version'})")
    require(sorted(manifest["cases"]) == sorted(pre["aliases"]), "The shared cache holds other people")
    facts = {a: {"positive": bool(e["h"]), "large": e["latent"] == ctx.sci["data"]["latent"]["large"],
                 "pieces": e["summary"]["pieces"]} for a, e in manifest["cases"].items()}
    roster.check_facts(facts, ctx.sci)
    require(ctx.get(ctx.layout.pre_manifest) == CA.pre_manifest_of(manifest), "pre_manifest.json differs from the "
                                                                             "manifest of the shared cache")
    stops = [s for p in manifest["pilot_roundtrip"].values() for s in p["stop"]]
    if stops:
        return {"status": "BLOCKED", "reason": "; ".join(stops)}
    built = (manifest.get("device") or {}).get("gpu")
    ctx.say(f"shared cache verified | {len(manifest['cases'])} people | built on {built} | manifest "
            f"{CA.file_sha256(ctx.layout.manifest)[:12]}")
    return {"status": "READY", "manifest": CA.file_sha256(ctx.layout.manifest), "built_on": built, "mode": "verify"}


def task_cache(ctx):
    """``mode`` "verify" (default): check the fetched shared cache. ``mode`` "build" (only the session that holds the
    shared-cache lease): every package of the 24 people, z_bg of both shapes, CLIP contexts and the codec round
    trips, sealed once on Drive outside both runs."""
    from ..hybrid034 import bridge
    from ..msf3d import vae031_run as V

    if ctx.job.get("mode", "verify") != "build":
        return _verify_shared(ctx)
    if ctx.layout.manifest.exists():
        manifest = ctx.manifest()
        CA.verify(ctx.layout, manifest)
        stops = [s for p in manifest["pilot_roundtrip"].values() for s in p["stop"]]
        if stops:
            return {"status": "BLOCKED", "reason": "; ".join(stops)}
        ctx.say("cache already complete locally; verified; sealing the shared cache on Drive if not sealed yet")
        ctx.publisher("cache", {rel: ctx.layout.root / rel for rel in ctx.layout.files()}, "cache", True)
        return {"status": "READY", "manifest": CA.file_sha256(ctx.layout.manifest), "mode": "build"}
    backend = ctx.backend(ctx.device)
    lock, roles = V.cohort(backend, backend.cfg, backend.parent)
    aliases = roster.ordered(lock["aliases"])
    roster.check_roles(aliases, roles, ctx.sci)
    codec, codec_rec = ctx.load_codec()
    require(codec_rec["cohort"] == lock["lock_sha256"] and codec_rec["roles"] == roles,
            "Cache cohort or CHECK2 differs from the frozen codec")
    scaling = float(ctx.sci["model"]["scaling"])
    require(backend.scaling == scaling, "VAE scale differs from the lock")
    chunk = int(ctx.sci["model"]["codec_chunk"])
    bg, bg_records = {}, {}
    shapes = {}
    for alias in aliases:
        shapes.setdefault(tuple(backend.frame(alias).shape_zyx), alias)
    for shape in sorted(shapes):
        z, rec = CA.background(codec, shape, scaling, ctx.device, chunk)
        latent = tuple(z.shape[1:])
        bg_records[CA.shape_key(latent)] = rec
        bg[CA.shape_key(latent)] = CA.save_pt(ctx.layout.bg(latent), {"z_bg": z, "shape_zyx": list(shape)})
        ctx.say(f"z_bg {list(shape)} -> {list(latent)} | false IDs {rec['false_ids']}")
    CA.check_background(bg_records)
    _check_rule(ctx, backend.parent)
    cases, rule = {}, _rule(ctx)
    for k, alias in enumerate(aliases, 1):
        packages, summary = CA.build_case(backend, codec, alias, scaling=scaling, device=ctx.device, chunk=chunk,
                                          history=ctx.history(alias), say=ctx.say)
        files = CA.write_case(ctx.layout, alias, packages)
        frame = backend.frame(alias)
        rt = CA.roundtrip_targets(codec, packages, frame, ctx.device, chunk)
        cases[alias] = {"files": files, "latent": summary["latent"], "h": summary["h"], "summary": summary,
                        "roundtrip_F": rt}
        ctx.say(f"cache {k}/24 {alias} | latent {summary['latent']} | g cells {summary['g_cells']} | "
                f"round trip Dice ID1/2/3 {rt['dice_omega']} | lost pieces {rt['lost_pieces']}")
        del packages
    pilots = {}
    for alias, name in ctx.sci["data"]["history_alias"].items():
        pilots[name] = CA.roundtrip_pilot(backend, codec, alias, name, device=ctx.device, chunk=chunk, rule=rule,
                                          reference=ctx.sci["parent"]["codec_reference"])
        ctx.say(f"codec round trip {name} ({alias}) | ID3 Dice {pilots[name]['dice_id3_valid']} | "
                f"false ID3 {pilots[name]['false_id3']} | stop {pilots[name]['stop']} | flags {pilots[name]['flags']}")
    stops = [s for p in pilots.values() for s in p["stop"]]
    contexts, clip = bridge._contexts(backend.pipeline)
    packed = CA.pack_contexts(contexts)
    context_sha = CA.save_pt(ctx.layout.contexts, packed)
    identity = cache_identity(ctx, lock["lock_sha256"], codec_rec["state_sha256"])
    manifest = {"version": CA.VERSION, "identity": identity, "cases": cases, "bg": bg, "bg_records": bg_records,
                "contexts": context_sha, "context_sha256": CA.context_sha(packed), "clip": clip,
                "pilot_roundtrip": pilots, "device": device_record(ctx)}
    ctx.put(ctx.layout.manifest, manifest)
    ctx.put(ctx.layout.pre_manifest, CA.pre_manifest_of(manifest))
    if stops:
        return {"status": "BLOCKED", "reason": "; ".join(stops)}
    files = {rel: ctx.layout.root / rel for rel in ctx.layout.files()}
    ctx.publisher("cache", files, "cache", True)
    return {"status": "READY", "manifest": CA.file_sha256(ctx.layout.manifest), "mode": "build"}


# ------------------------------------------------------------------------------------------------ train ----

def _schedule(ctx, manifest):
    aliases = roster.ordered(manifest["cases"])
    path = ctx.dirs["run"] / "schedule.json"
    data = ctx.sci["data"]
    if path.exists():
        return schedule24.check_resume(ctx.get(path), ctx.sci["train"], aliases, data["large"], data["positive"])
    record = schedule24.build(list(aliases), ctx.sci["train"], data["large"], data["positive"])
    ctx.put(path, record)
    return record


def _summary(rec, epoch, gpu):
    cases = {a: {k: v for k, v in r.items()} for a, r in rec["cases"].items()}
    return {"update": rec["update"], "epoch": epoch, "pair": rec["pair"], "loss": rec["loss"], "cases": cases,
            "seconds": rec["seconds"], "gpu": gpu, **{k: rec[k] for k in rec if k.startswith("peak")}}


def task_train(ctx):
    from ..hybrid034 import model as M
    from ..hybrid035 import model as A
    from ..hybrid035.offload import staging
    from ..msf3d.schedule import Schedule

    sci, train = ctx.sci, ctx.sci["train"]
    steps = train["drive_steps"]
    require(steps and steps[-1] == train["updates"] and all(s % train["local_every"] == 0 for s in steps)
            and sci["probe"]["every"] > 0, "Every Drive step must be a local checkpoint step and the last one the "
                                           "final update (config error)")
    manifest = ctx.manifest()
    CA.verify(ctx.layout, manifest)
    facts = {a: {"positive": bool(e["h"]), "large": e["latent"] == sci["data"]["latent"]["large"],
                 "pieces": e["summary"]["pieces"]} for a, e in manifest["cases"].items()}
    roster.check_facts(facts, sci)
    record = _schedule(ctx, manifest)
    pairs = record["pairs"]
    identity = ctx.train_identity(record["sha256"])
    chain = ST.LocalChain(ctx.dirs["train"], identity)
    cuda = torch.device(ctx.device).type == "cuda"
    final = ctx.dirs["train"] / "final.json"
    if final.exists():
        receipt = ctx.get(final)
        require(receipt["identity_sha256"] == chain.identity_sha256 and receipt["kind"] == "final"
                and ST.file_sha256(ctx.dirs["train"] / "final.pt") == receipt["sha256"],
                "final.json/final.pt of this folder do not belong to this run or are damaged")
        ctx.say("final weights already present locally; training skipped; sealing on Drive if not sealed yet")
        files = {n: ctx.dirs["train"] / n for n in ("final.pt", "final.json", "records.json", "init.json")}
        files["schedule.json"] = ctx.dirs["run"] / "schedule.json"
        files.update({p.name: p for p in ctx.dirs["train"].glob("d1-*.json")})
        ctx.publisher("final", {k: v for k, v in files.items() if Path(v).exists()}, "final", True)
        return {"status": "FINAL", "receipt": receipt}
    # start: "fresh" (train phase empty: training never began), "init" (sealed init, no checkpoint: redo from the
    # verified initial weights), "checkpoint" (a local checkpoint that the supervisor matched to the Drive head)
    mode = ctx.job.get("start") or ("checkpoint" if ctx.job.get("resume") else "fresh")
    latest = chain.latest()
    model = A.build(sci["model"]["spec"], ctx.arch(), ctx.device)
    optimizer = A.optimizer(model, sci["model"]["spec"], ctx.plan())
    if latest is not None and mode == "fresh":
        raise Blocked("A checkpoint of this run exists locally: choose RESUME=True (never overwrite a run)")
    if latest is None:
        require(mode in ("fresh", "init"), "RESUME=True but no sealed or local checkpoint of this run; run inspect")
        A.initialize(model, sci["model"]["spec"], Path(ctx.job["hf"]), sci["parent"]["msf_sha256"])
        init = {"weights_sha256": ST.weights_sha256(model), "params": sum(p.numel() for p in model.parameters()),
                "msf_sha256": sci["parent"]["msf_sha256"], "identity_sha256": chain.identity_sha256}
        require(init["params"] == sci["parent"]["unet_parameters"], f"UNet has {init['params']} parameters")
        if mode == "init":
            require(init["weights_sha256"] == ctx.job.get("init_sha256"),
                    "MSF initialisation differs from the sealed init.json; not starting new weights")
            ctx.say(f"resume from the sealed initial state (update 0) | weights {init['weights_sha256'][:12]} | "
                    f"redo from update 1")
        else:
            path = ctx.put(ctx.dirs["train"] / "init.json", init)
            ctx.publisher("train", {"init.json": path}, "init (update 0)", True)
            ctx.say(f"fresh MSF initialisation | weights {init['weights_sha256'][:12]} | {init['params']} "
                    f"parameters | init sealed on Drive")
        records, start, parent, lineage = [], 1, None, []
    else:
        meta, records, rng = ST.load(ctx.dirs["train"] / latest["file"], model=model, optimizer=optimizer,
                                     identity_sha256=chain.identity_sha256, expected_sha256=latest["sha256"],
                                     device=ctx.device)
        ST.set_rng_state(rng, ctx.device)
        start, parent = meta["update"] + 1, latest["sha256"]
        lineage = [*latest.get("lineage", []), [latest["update"], latest["sha256"]]]
        last = records[-1]
        for alias in last["pair"]:
            shape = manifest["cases"][alias]["latent"]
            again = FT.tr.draws_record(FT.draws(train["seed"], last["update"], alias, shape))
            require(again == last["cases"][alias]["draws"], f"Draw prefix differs at update {last['update']}")
        ctx.say(f"resume from update {meta['update']} | next {start} | records {ST.records_digest(records)[:12]}")
    contexts = CA.unpack_contexts(CA.load_pt(ctx.layout.contexts))
    loader = CA.CaseLoader(ctx.layout, manifest)
    seq = [a for p in pairs for a in p]
    schedule = Schedule()
    pending = {}  # seq -> receipt files waiting for a Drive acknowledgement
    remote = {"update": None}
    times = []
    total = train["updates"]
    gpu = torch.cuda.get_device_name() if cuda else "cpu"
    try:
        for update in range(start, total + 1):
            position = {"k": 2 * (update - 1)}

            def load_case(alias, position=position):
                k = position["k"]
                require(seq[k] == alias, f"Schedule position {k} is {seq[k]}, not {alias}")
                case = loader(alias)
                if k + 1 < len(seq):
                    loader.prefetch(seq[k + 1])
                position["k"] += 1
                return case

            if cuda:
                torch.cuda.reset_peak_memory_stats()
            with staging(sci["memory"], bool(ctx.job.get("staging"))) as stage:
                rec = FT.update(model, optimizer, ctx.policy, update, pairs[update - 1], load_case, contexts, schedule,
                                sci["model"]["scaling"], ctx.device, ctx.dtype(), train["seed"],
                                synchronize=torch.cuda.synchronize if cuda else None)
            if cuda:
                mem = M.memory()
                rec.update(peak_reserved_gib=mem["peak_reserved_bytes"] / GIB, free_gib=mem["free_bytes"] / GIB,
                           peak_allocated_gib=mem["peak_allocated_bytes"] / GIB, staged_gib=stage.peak / GIB)
            epoch = (update - 1) // (len(manifest["cases"]) // 2) + 1
            records.append(_summary(rec, epoch, gpu))
            times.append(rec["seconds"])
            if update == start or update % train["log_every"] == 0:
                _log_step(ctx, rec, update, total, epoch, times, remote)
            if update % sci["probe"]["every"] == 0:
                d1 = probe.run(model, ctx.policy, roster.ordered(manifest["cases"]), loader, contexts, schedule,
                               sci["model"]["scaling"], sci["probe"], ctx.device, ctx.dtype(), ctx.history,
                               say=ctx.say, step=update)
                path = ctx.put(ctx.dirs["train"] / f"d1-{update:04d}.json", {"update": update, "d1": d1})
                records[-1]["d1_sha256"] = CA.file_sha256(path)
            for s in list(pending):
                ack = ctx.acked(s)
                if ack is not None:
                    remote["update"] = pending.pop(s)["update"]
            paused = ctx.pause_requested()
            if update == total:
                receipt = chain.save(model=model, optimizer=optimizer, update=update, records=records, kind="final",
                                     session=ctx.session, parent=parent, schedule_sha256=record["sha256"],
                                     lineage=lineage)
                ctx.put(ctx.dirs["train"] / "records.json", records)
                files = {"final.pt": ctx.dirs["train"] / "final.pt", "final.json": ctx.dirs["train"] / "final.json",
                         "records.json": ctx.dirs["train"] / "records.json",
                         "schedule.json": ctx.dirs["run"] / "schedule.json", "init.json": ctx.dirs["train"] / "init.json"}
                files.update({p.name: p for p in ctx.dirs["train"].glob("d1-*.json")})
                ctx.say("final weights saved locally; publishing to Drive")
                ctx.publisher("final", {k: v for k, v in files.items() if Path(v).exists()}, "final", True)
                ctx.say(f"{total}/{total} | final sealed on Drive")
                return {"status": "FINAL", "receipt": receipt}
            if update % train["local_every"] == 0 or paused:
                ctx.say(f"checkpoint {update} | saving locally")
                receipt = chain.save(model=model, optimizer=optimizer, update=update, records=records, kind="full",
                                     session=ctx.session, parent=parent, schedule_sha256=record["sha256"],
                                     lineage=lineage)
                parent = receipt["sha256"]
                lineage = [*lineage, [update, receipt["sha256"]]]
                ctx.say(f"checkpoint {update} | local verified {receipt['size'] / GIB:.2f} GiB")
                if update in train["drive_steps"] or paused:
                    files = {receipt["file"]: ctx.dirs["train"] / receipt["file"],
                             f"receipt-{update:04d}.json": chain.receipt_path(update)}
                    files.update({p.name: p for p in ctx.dirs["train"].glob("d1-*.json")})
                    if (ctx.dirs["train"] / "init.json").exists():
                        files["init.json"] = ctx.dirs["train"] / "init.json"
                    sent = ctx.publisher("train", files, f"update {update}", paused)
                    if paused:
                        remote["update"] = update
                        ctx.say(f"PAUSE honoured at update {update}; sealed on Drive")
                        return {"status": "PAUSED", "update": update}
                    pending[sent["seq"]] = receipt
                keep = [receipt, *pending.values()]
                removed = chain.prune(keep)
                if removed:
                    ctx.say(f"local checkpoints removed after verification: {removed}")
    except torch.cuda.OutOfMemoryError as error:
        last = chain.latest()
        ctx.say(f"MEMORY_LIMIT at update {len(records) + 1}: {str(error)[:300]}")
        return {"status": "MEMORY_LIMIT", "last_local": None if last is None else last["update"],
                "last_remote_verified": remote["update"]}
    finally:
        loader.close()
    raise AssertionError("unreachable")


def _log_step(ctx, rec, update, total, epoch, times, remote):
    from ..hybrid035.offload import available_ram

    cases = list(rec["cases"].values())
    def mean(k):
        return sum((c[k] or 0.0) for c in cases) / len(cases)

    line = (f"{update}/{total} | epoch {epoch}/100 | cases [{','.join(rec['pair'])}] | I {mean('I'):.4f} "
            f"M {mean('M'):.4f} F_I {mean('I_g'):.4f} F_M {mean('M_g'):.4f}")
    ctx.say(line)
    speed = float(np.median(times[-20:]))
    eta = speed * (total - update) / 60
    cuda = torch.cuda.is_available() and torch.device(ctx.device).type == "cuda"
    vram = (f"{torch.cuda.memory_allocated() / GIB:.1f}/{torch.cuda.memory_reserved() / GIB:.1f}/"
            f"{torch.cuda.mem_get_info()[0] / GIB:.1f}" if cuda else "cpu")
    nxt = min(u for u in [*ctx.sci["train"]["drive_steps"], total] if u > update) if update < total else total
    last_local = max((int(p.stem.split("-")[1]) for p in ctx.dirs["train"].glob("receipt-*.json")), default=None)
    ctx.say(f"VRAM alloc/reserved/free {vram} GiB | RAM avail {available_ram() / GIB:.1f} GiB | {speed:.1f} s/step | "
            f"ETA {eta:.0f} min | last_local {last_local} | last_remote_verified {remote['update']} | next_update "
            f"{update + 1} | next Drive seal {nxt} | redo at most {update - (remote['update'] or 0)} updates "
            f"({(update - (remote['update'] or 0)) * speed / 3600:.1f} h) if the runtime is lost")
    path = ctx.dirs["train"] / "progress.json"
    history = ctx.get(path).get("history", []) if path.exists() else []
    history = [*history[-199:], {"update": update, "I": mean("I"), "M": mean("M"), "I_g": mean("I_g"),
                                 "M_g": mean("M_g"), "seconds": rec["seconds"],
                                 "peak_reserved_gib": rec.get("peak_reserved_gib")}]
    ctx.put(path, {"update": update, "line": line, "seconds_per_update": speed, "eta_min": eta,
                   "peak_reserved_gib": rec.get("peak_reserved_gib"), "last_local": last_local,
                   "last_remote_verified": remote["update"], "next_drive": nxt, "history": history})


# --------------------------------------------------------------------------------------------- sampling ----

def _final_model(ctx):
    from ..hybrid035 import model as A

    receipt = ctx.get(ctx.dirs["train"] / "final.json")
    manifest = ctx.manifest()
    record = _schedule(ctx, manifest)
    identity = ST.LocalChain(ctx.dirs["train"], ctx.train_identity(record["sha256"])).identity_sha256
    require(receipt["kind"] == "final" and receipt["identity_sha256"] == identity, "Final weights of another run")
    model = A.build(ctx.sci["model"]["spec"], ctx.arch(), ctx.device)
    ST.load(ctx.dirs["train"] / "final.pt", model=model, identity_sha256=identity, expected_sha256=receipt["sha256"])
    return model.eval().requires_grad_(False), receipt["sha256"]


def _pair_stem(alias, scenario, seeds):
    return f"{alias}_{scenario}_s{seeds[0]}_{seeds[1]}"


def _arrays_sha(arrays):
    return {k: CA.array_sha256(v) for k, v in arrays.items()}


def _sample_pair(ctx, *, model, codec, case, seeds, scenario, track, model_sha, folder):
    alias = case["alias"]
    stem = _pair_stem(alias, scenario, seeds)
    key = {"run": ctx.tag, "arm": ctx.arm, "model_sha256": model_sha, "track": track, "alias": alias,
           "scenario": scenario, "seed_I": int(seeds[0]), "seed_M": int(seeds[1])}
    npz, audit, receipt = folder / f"{stem}.npz", folder / f"{stem}.audit.npz", folder / f"{stem}.json"
    if receipt.exists():
        doc = ctx.get(receipt)
        if doc["key"] == key and CA.file_sha256(npz) == doc["npz_sha256"]:
            return doc, False
        raise Blocked(f"{stem}: a receipt with another key or damaged arrays; generate into a new session")
    history = ctx.history(alias)
    shape = tuple(case["condition"].shape[1:])
    z_i0, z_m0, noise = sample.noise(history, seeds, shape)
    ref035 = ctx.sci["sampling"]["exp035_noise"].get(f"{history}-{seeds[0]}")
    started = time.monotonic()
    z_i, z_m, trace = sample.generate(model=model, policy=ctx.policy, schedule=_schedule_obj(),
                                      condition=case["condition"], contexts=ctx._contexts, h=case["h"],
                                      init=(z_i0, z_m0), z_bg=case["z_bg"], device=ctx.device, dtype=ctx.dtype(),
                                      cfg_scale=ctx.sci["sampling"]["cfg"], steps=ctx.sci["sampling"]["steps"],
                                      record_steps=tuple(ctx.sci["sampling"]["record_steps"]),
                                      label=f"[{ctx.arm}] {track} {alias} {scenario} {seeds}", say=print)
    src = case["source"]
    dec = sample.decode_once(codec, z_i, z_m, ctx.sci["model"]["scaling"], case["meta"]["frame"], src["pre"],
                             src["affine"], ctx.device, int(ctx.sci["model"]["codec_chunk"]),
                             audit=bool(ctx.sci["sampling"]["audit_label_channels"]))
    raw, ids = dec["image"], dec["ids"]
    edit = sample.edit_of(raw, src["pre"], src["F"], src["alpha"])
    ids_roi, label_valid = scope.ids_roi(ids, src["F"])
    arrays = {"raw_image": raw, "raw_ids": ids, "ids_roi": ids_roi, "label_valid": label_valid,
              "affine": np.asarray(src["affine"], np.float64)}
    CA.save_npz(npz, arrays)
    if "label_channels" in dec:
        CA.save_npz(audit, {"label_channels": dec["label_channels"]})
    doc = {"key": key, "condition": "oracle (observed K_obs, h_obs)" if track == "oracle24" else
           f"PRE-only scenario K0, declared h={case['h']}", "history_alias": history, "h": case["h"],
           "npz_sha256": CA.file_sha256(npz), "audit_sha256": CA.file_sha256(audit) if audit.exists() else None,
           "arrays": _arrays_sha(arrays), "edit_sha256": CA.array_sha256(edit),
           "edit_formula": "where(F, alpha RAW + (1 - alpha) PRE, PRE) on the source grid",
           "noise_sha256": noise, "noise_matches_exp035": None if ref035 is None else noise == ref035,
           "decoder": {k: dec[k] for k in ("out_of_range_fraction", "decoder_min", "decoder_max")},
           "trace": trace, "seconds": time.monotonic() - started, "device": device_record(ctx),
           "frame": case["meta"]["frame"], "seeds": list(map(int, seeds))}
    ctx.put(receipt, doc)
    return doc, True


def _schedule_obj():
    from ..msf3d.schedule import Schedule

    return Schedule()


def task_sample(ctx, track):
    folder = ctx.dirs[track]
    if track == "pre24":
        manifest = ctx.get(ctx.layout.pre_manifest)
        CA.verify_pre(ctx.layout, manifest)
    else:
        manifest = ctx.manifest()
        CA.verify(ctx.layout, manifest)
    aliases = roster.ordered(manifest["cases"])
    model, model_sha = _final_model(ctx) if track == "oracle24" else _final_model_pre(ctx)
    codec, _ = ctx.load_codec()
    ctx._contexts = CA.unpack_contexts(CA.load_pt(ctx.layout.contexts))
    plan = ([(s, "obs") for s in ctx.sci["sampling"]["oracle_seeds"]] if track == "oracle24" else
            [(ctx.sci["sampling"]["pre24"]["seeds"], f"K0h{h}") for h in ctx.sci["sampling"]["pre24"]["h"]])
    total, done, fresh_total = len(aliases) * len(plan), 0, 0
    try:
        for alias in aliases:
            batch = {}
            for seeds, scenario in plan:
                case = (CA.load_oracle(ctx.layout, alias) if track == "oracle24" else
                        CA.load_pre(ctx.layout, alias, int(scenario[-1])))
                doc, fresh = _sample_pair(ctx, model=model, codec=codec, case=case, seeds=seeds, scenario=scenario,
                                          track=track, model_sha=model_sha, folder=folder)
                done += 1
                fresh_total += fresh
                stem = _pair_stem(alias, scenario, seeds)
                for ext in (".npz", ".json", ".audit.npz"):
                    if (folder / f"{stem}{ext}").exists():
                        batch[f"{stem}{ext}"] = folder / f"{stem}{ext}"
                ctx.say(f"{track} {done}/{total} verified | {alias} {scenario} {seeds} | "
                        f"{'new' if fresh else 'reused'} | {doc['seconds']:.0f} s")
                if ctx.pause_requested():
                    ctx.publisher(track, batch, f"{alias} pause", True)
                    return {"status": "PAUSED", "pairs": done}
            if batch:
                ctx.publisher(track, batch, alias, False)
    except torch.cuda.OutOfMemoryError as error:
        ctx.say(f"MEMORY_LIMIT while sampling: {str(error)[:300]}; final weights are untouched")
        return {"status": "MEMORY_LIMIT", "pairs": done}
    index = {p.name: CA.file_sha256(p) for p in CA.pair_receipts(folder)}
    path = ctx.put(ctx.dirs["score"] / f"{track}_index.json", {"track": track, "pairs": total, "receipts": index})
    ctx.publisher(track, {f"{track}_index.json": path}, "index", True)
    return {"status": "DONE", "pairs": done, "new": fresh_total}


def _final_model_pre(ctx):
    """pre24 reads the final weights and its receipt only: no cache manifest, schedule or record that carries
    h_obs, positive flags or POST-derived numbers of a case."""
    from ..hybrid035 import model as A

    receipt = ctx.get(ctx.dirs["train"] / "final.json")
    identity = C.sha256_of(ctx.train_identity(receipt["schedule_sha256"]))
    require(receipt["kind"] == "final" and receipt["identity_sha256"] == identity, "Final weights of another run")
    model = A.build(ctx.sci["model"]["spec"], ctx.arch(), ctx.device)
    ST.load(ctx.dirs["train"] / "final.pt", model=model, identity_sha256=identity, expected_sha256=receipt["sha256"])
    return model.eval().requires_grad_(False), receipt["sha256"]


# ---------------------------------------------------------------------------------------------- scoring ----

def _rule(ctx):
    """The locked capacity rule (EXP029 ``capacity`` values; landmark_piece_min 0.5 is checked against the parent
    config in preflight and cache)."""
    return dict(ctx.sci["score"]["capacity"])


def _check_rule(ctx, parent):
    require(parent["capacity"]["landmark_piece_min"] == ctx.sci["score"]["capacity"]["landmark_piece_min"],
            "landmark_piece_min differs from the EXP029 capacity rule")


def _pair_facts(receipt, doc):
    """What ties a scored row to its sealed pair (compare matches the two arms by these, never by file order)."""
    key = doc["key"]
    return {"receipt": receipt.name, "receipt_sha256": CA.file_sha256(receipt), "npz_sha256": doc["npz_sha256"],
            "model_sha256": key["model_sha256"], "noise_sha256": doc["noise_sha256"], "condition": doc["condition"],
            "scenario": key["scenario"], "track": key["track"], "gpu": (doc.get("device") or {}).get("gpu")}


def score_rows(ctx, track="oracle24"):
    """Recompute every row from the saved arrays (also the verify path)."""
    folder = ctx.dirs[track]
    rule = _rule(ctx)
    rows, refs = [], {}
    for receipt in CA.pair_receipts(folder):
        doc = ctx.get(receipt)
        key = doc["key"]
        npz = folder / receipt.name.replace(".json", ".npz")
        require(CA.file_sha256(npz) == doc["npz_sha256"], f"{npz.name} differs from its receipt")
        arrays = CA.load_npz(npz)
        alias = key["alias"]
        if track == "pre24":
            source = CA.load_npz(ctx.layout.pre(alias, "npz"))
            meta = CA.load_json(ctx.layout.pre(alias, "json"))
            reading = MT.scenario_rows(arrays["raw_image"], arrays["raw_ids"], CA.pre_reference(source, meta),
                                       source["K0"], rule)
            rows.append({"alias": alias, "scenario": key["scenario"], "seeds": [key["seed_I"], key["seed_M"]],
                         "h": doc["h"], **reading, "out_of_range_fraction": doc["decoder"]["out_of_range_fraction"],
                         "pair": _pair_facts(receipt, doc)})
            continue
        if alias not in refs:
            ref = CA.load_reference(ctx.layout, alias)
            refs[alias] = (ref, MT.boundary_pairs(ref["F"], ref["valid"]))
        ref, pairs = refs[alias]
        edit = sample.edit_of(arrays["raw_image"], ref["pre"], ref["F"], ref["alpha"])
        require(CA.array_sha256(edit) == doc["edit_sha256"], f"{receipt.name}: EDIT does not reproduce")
        row = MT.score_pair(raw=arrays["raw_image"], ids_raw=arrays["raw_ids"], edit=edit, ref=ref, rule=rule,
                            out_of_range_fraction=doc["decoder"]["out_of_range_fraction"], pieces=ref["pieces"],
                            history_alias=ref["history_alias"] if ref["history_alias"] != alias else None, pairs=pairs)
        row.update(alias=alias, seeds=[key["seed_I"], key["seed_M"]], history_alias=ref["history_alias"],
                   positive=bool(ref["positive"]), noise_matches_exp035=doc["noise_matches_exp035"],
                   pair=_pair_facts(receipt, doc))
        if ref["history_alias"] != alias:
            row["appendix_p1n1"] = MT.appendix_p1n1(arm=ctx.arm, history_alias=ref["history_alias"],
                                                    seeds=row["seeds"], raw=arrays["raw_image"],
                                                    ids_raw=arrays["raw_ids"], ref=ref, rule=rule,
                                                    out_of_range_fraction=doc["decoder"]["out_of_range_fraction"])
        rows.append(row)
    return rows, refs


def _pre24_pairs(ctx, rows):
    """h = 0 against h = 1 with the same noise and K0 (MX.scenario_pair on F): ID changes and image MAE."""
    from ..msf3d import metrics as MX

    folder, out = ctx.dirs["pre24"], {}
    for alias in sorted({r["alias"] for r in rows}):
        seeds = ctx.sci["sampling"]["pre24"]["seeds"]
        paths = [folder / f"{_pair_stem(alias, f'K0h{h}', seeds)}.npz" for h in (0, 1)]
        if not all(p.exists() for p in paths):
            out[alias] = {"status": "INCOMPLETE"}
            continue
        a, b = (CA.load_npz(p) for p in paths)
        f_mask = CA.load_npz(ctx.layout.pre(alias, "npz"))["F"]
        out[alias] = MX.scenario_pair(a["raw_image"], a["ids_roi"], b["raw_image"], b["ids_roi"], f_mask)
    return out


def task_scoreboard(ctx, track="oracle24"):
    rows, refs = score_rows(ctx, track)
    planned = 72 if track == "oracle24" else 48
    out = {"track": track, "arm": ctx.arm, "tag": ctx.tag, "session": ctx.session, "metric_lock": ctx.metric_lock,
           "science_lock": ctx.science_lock, "shared_lock": ctx.shared_lock, "package_lock": ctx.package_lock,
           "rows": rows,
           "rates": MT.rates(rows, planned) if track == "oracle24" else {"planned": planned, "attempted": len(rows),
                                                                         "status": "COMPLETE" if len(rows) == planned
                                                                         else "INCOMPLETE"}}
    if track == "pre24":
        out["h_pairs"] = _pre24_pairs(ctx, rows)
        out["scope"] = "PRE-only scenario response on K0; never scored against the real POST"
    if track == "oracle24":
        rule = _rule(ctx)
        controls = {a: MT.control_pre(r, rule, r["pieces"], pairs) for a, (r, pairs) in refs.items()}
        strata = {a: int(r["positive"]) for a, (r, _) in refs.items()}
        out["controls"] = controls
        out["versus_pre"] = (MT.versus_pre(rows, controls, strata, ctx.sci["score"])
                             if len(rows) == planned else {"status": "INCOMPLETE"})
        out["per_person_mae_omega"] = MT.per_person(rows)
        out["per_person_mae_omega_edit"] = MT.per_person(rows, ("mri", "mae_post_edit", "omega"))
    path = ctx.put(ctx.dirs["score"] / f"{track}_scores.json", out)
    csv_path = ctx.dirs["score"] / f"{track}_rows.csv"
    _write_csv(csv_path, rows, track)
    ctx.publisher("score", {f"{ctx.session}/{path.name}": path, f"{ctx.session}/{csv_path.name}": csv_path}, track,
                  True)
    status = out["rates"].get("status", "COMPLETE" if len(rows) == planned else "INCOMPLETE")
    ctx.say(f"{track} scored | {len(rows)}/{planned} pairs | {status}")
    return {"status": "DONE" if status == "COMPLETE" else "INCOMPLETE", "rows": len(rows)}


def _write_csv(path, rows, track):
    fields = (["alias", "seeds", "technical", "fit", "safe", "fit_safe", "mae_omega", "mae_omega_edit",
               "mae_pre_A_minus_F", "cavity_pass", "id3_pass", "id3_dice", "fp_ml", "out_of_range_fraction"]
              if track == "oracle24" else ["alias", "scenario", "h", "id1_ml", "id3_present", "id3_ml", "L_in_K",
                                           "mae_outside_F", "out_of_range_fraction"])
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(fields)
    for r in rows:
        if track == "oracle24":
            mri = r.get("mri", {})
            writer.writerow([r["alias"], "-".join(map(str, r["seeds"])), r.get("technical"), r.get("fit"),
                             r.get("safe"), r.get("fit_safe"), mri.get("mae_post", {}).get("omega"),
                             mri.get("mae_post_edit", {}).get("omega"), mri.get("mae_pre", {}).get("A_minus_F"),
                             r.get("cavity", {}).get("pass"), r.get("ret", {}).get("pass"),
                             r.get("ret", {}).get("dice"), r.get("ret", {}).get("fp_ml"), r.get("out_of_range_fraction")])
        else:
            writer.writerow([r.get(k) for k in fields])
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(buffer.getvalue())


def _leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, f"{prefix}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{prefix}[{i}]")
        if not obj:
            yield prefix, "[]"
    else:
        yield prefix, obj


def task_verify(ctx, track="oracle24"):
    """Recompute every row from the NPZ files and compare with the stored scores (|diff| <= 1e-10)."""
    stored = ctx.get(ctx.dirs["score"] / f"{track}_scores.json")
    rows, _ = score_rows(ctx, track)
    again = json.loads(C.canonical(rows))
    worst = 0.0
    old = dict(_leaves(stored["rows"]))
    new = dict(_leaves(again))
    require(set(old) == set(new), "Recomputed rows have other fields or a different count")
    for k, v in new.items():
        o = old[k]
        if isinstance(v, float) and isinstance(o, float) and math.isfinite(v) and math.isfinite(o):
            worst = max(worst, abs(v - o))
        else:
            require(type(v) is type(o) and (v == o or (isinstance(v, float) and repr(v) == repr(o))),
                    f"Recomputed field {k} differs: {o!r} -> {v!r}")
    require(worst <= 1e-10, f"Recomputed scores differ by {worst}")
    planned = 72 if track == "oracle24" else 48
    status = "DONE" if len(rows) == planned else "INCOMPLETE"
    doc = {"track": track, "session": ctx.session, "scores_session": stored["session"], "rows": len(rows),
           "planned": planned, "max_abs_diff": worst, "tolerance": 1e-10, "status": status,
           "scores_sha256": CA.file_sha256(ctx.dirs["score"] / f"{track}_scores.json")}
    path = ctx.put(ctx.dirs["score"] / f"{track}_verify.json", doc)
    ctx.publisher("score", {f"{ctx.session}/{path.name}": path}, f"verify {track}", True)
    ctx.say(f"verify {track} | {len(rows)}/{planned} pairs recomputed | max diff {worst:.2e} | {status}")
    return {"status": status, "max_abs_diff": worst, "rows": len(rows)}


def task_report(ctx):
    from . import review

    return review.build(ctx)


TASKS = {"check": task_check, "preflight": task_preflight, "profile": task_profile, "cache": task_cache,
         "train": task_train, "oracle24": lambda c: task_sample(c, "oracle24"),
         "pre24": lambda c: task_sample(c, "pre24"), "scoreboard": task_scoreboard,
         "scoreboard_pre24": lambda c: task_scoreboard(c, "pre24"), "verify": task_verify,
         "verify_pre24": lambda c: task_verify(c, "pre24"), "report": task_report}


def run(job, publisher=None):
    ctx = Ctx(job, publisher)
    task = job["task"]
    require(task in TASKS, f"Unknown task {task}")
    ctx.say(f"start {task} | tag {ctx.tag} | session {ctx.session} | base {ctx.sci['base_git'][:12]} | "
            f"science lock {ctx.science_lock[:12]} | code {ctx.code_lock[:12]} | device {ctx.device} | "
            f"resume {bool(job.get('resume'))} | staging {bool(job.get('staging'))}")
    try:
        result = TASKS[task](ctx)
    except Blocked as error:
        result = {"status": "BLOCKED", "reason": str(error)}
        ctx.say(f"BLOCKED: {error}")
    except Exception as error:  # noqa: BLE001 - keep the traceback in the log and in the status file
        result = {"status": "FAILED", "reason": f"{type(error).__name__}: {error}",
                  "traceback": traceback.format_exc()}
        traceback.print_exc()
    result.setdefault("seconds", time.monotonic() - ctx.started)
    result.update(science_lock=ctx.science_lock, code_lock=ctx.code_lock, metric_lock=ctx.metric_lock,
                  shared_lock=ctx.shared_lock, package_lock=ctx.package_lock)
    ctx.status(task, result)
    return result


def _bind_to_parent():
    """Linux: SIGTERM to this worker when the notebook kernel that started it dies, so no orphan keeps the GPU."""
    parent = os.environ.get("NATIVE24_PARENT")
    if not parent or not sys.platform.startswith("linux"):
        return
    import ctypes
    import signal

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGTERM))  # PR_SET_PDEATHSIG
    if os.getppid() != int(parent):
        os._exit(1)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    _bind_to_parent()
    job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    result = run(job)
    code = EXIT.get(result.get("status"), 1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sys.exit(code)


if __name__ == "__main__":
    main()
