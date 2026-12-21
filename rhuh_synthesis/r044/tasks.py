"""R2 worker tasks, one Python process each (runtime contract §6): ``prepare``, ``profile``, ``train``, ``export`` and
``score``. The kernel (``plan``) decides the order, hydrates sealed Drive files before a task and passes the sealed
listings in ``ctx.sealed``; a worker only writes local files and asks the kernel to seal them.

Who reads POST (card EXP043 §2.4, EXP044 §2): ``prepare`` (the target builder, once per person, after that person's
PRE lock; it also recomputes the locked §2.4 counts), ``train`` (the targets of exactly the model's training persons)
and ``score`` (the separate scorer). ``profile`` reads targets of four TRAIN persons. ``export`` reads PRE-derived
inputs and the final weights only; it never opens a target file.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..r12 import common as CM
from ..r12 import data as D
from ..r12.store import local_matches
from . import config as C
from . import inputs as I

PREFLIGHT = "preflight.json"


# ------------------------------------------------------------------------- sources (tests replace these) ----

def open_sources(ctx, cfg):
    """(cohort, target builder) on the real TRAIN data under ``ctx.home`` (MyDrive/RHUH-GBM, read through the mount)."""
    cohort = D.Cohort(ctx.home, cfg["data"])
    return cohort, D.TargetBuilder(cohort)


def open_k1(ctx, cfg):
    """The sealed EXP041 K1 backgrounds (comparison only)."""
    return D.K1Backgrounds(ctx.home, ctx.root / "k1_041_local", ctx.repo)


def check_baseline(rows):
    """(totals, differences from the locked EXP043 §2.4 counts); R2 has no model frame, so ``large`` is not compared."""
    tot = D.totals(rows)
    return tot, D.baseline_differences(tot, large=None)


# --------------------------------------------------------------------------------------------- cache ----

def _digest_inputs(x):
    return CM.sha256_of(x.hashes())


def _digest_targets(t):
    return CM.sha256_of({k: CM.array_sha256(v) for k, v in t.arrays().items()})


class Cache:
    """Local per-person cache: ``cache/inputs/TRxx.npz`` (PRE only) and ``cache/targets/TRxx.npz`` (POST-derived),
    indexed by a local manifest of file SHA-256 and array digests; every read is checked against the preflight."""

    def __init__(self, root):
        self.root = Path(root) / "cache"
        self.path = self.root / "manifest.json"

    def manifest(self):
        return CM.read_json(self.path) if self.path.is_file() else {"inputs": {}, "targets": {}}

    def _put(self, kind, alias, arrays, digest):
        path = self.root / kind / f"{alias}.npz"
        sha = CM.save_npz(path, arrays)
        m = self.manifest()
        m[kind][alias] = {"sha256": sha, "digest": digest}
        CM.write_json(self.path, m)
        return m[kind][alias]

    def put_inputs(self, x):
        return self._put("inputs", x.alias, x.arrays(), _digest_inputs(x))

    def put_targets(self, t):
        return self._put("targets", t.alias, t.arrays(), _digest_targets(t))

    def _get(self, kind, alias, preflight):
        entry = self.manifest()[kind].get(alias)
        CM.require(entry is not None, f"{alias}: no cached {kind} (run prepare)")
        CM.require(entry["digest"] == preflight[kind][alias]["digest"], f"{alias}: cached {kind} differ from the "
                                                                         "sealed preflight (another source)")
        return CM.load_npz(self.root / kind / f"{alias}.npz", expected=entry["sha256"])

    def inputs(self, alias, preflight):
        return I.from_arrays(self._get("inputs", alias, preflight))

    def targets(self, alias, preflight):
        return I.targets_from_arrays(self._get("targets", alias, preflight))

    def complete(self, preflight):
        m = self.manifest()
        for kind in ("inputs", "targets"):
            for alias in C.ALIASES:
                entry = m[kind].get(alias)
                path = self.root / kind / f"{alias}.npz"
                if entry is None or entry["digest"] != preflight[kind][alias]["digest"] or not path.is_file() \
                        or CM.file_sha256(path) != entry["sha256"]:
                    return False
        return True


def preflight_of(ctx):
    path = ctx.root / "run" / PREFLIGHT
    entry = ctx.sealed.get("run", {}).get(PREFLIGHT)
    CM.require(entry is not None, "The preflight is not sealed on Drive: run prepare first")
    CM.require(local_matches(path, entry), "The local preflight differs from the sealed one")
    return CM.read_json(path)


# -------------------------------------------------------------------------------------------- prepare ----

def _compare(sealed, fresh):
    diffs = []
    for key in ("experiment", "tag", "config_sha256", "code_sha256", "roster", "totals"):
        if sealed.get(key) != fresh.get(key):
            diffs.append(key)
    for kind in ("inputs", "targets"):
        for alias in C.ALIASES:
            if sealed[kind].get(alias, {}).get("digest") != fresh[kind][alias]["digest"]:
                diffs.append(f"{kind}/{alias}")
    return diffs


def prepare(ctx):
    cfg = C.load(ctx.repo)
    run_dir = ctx.phase_dir("run")
    path = run_dir / PREFLIGHT
    entry = ctx.sealed.get("run", {}).get(PREFLIGHT)
    sealed = None
    if entry is not None:
        CM.require(local_matches(path, entry), "The sealed preflight was not hydrated to this machine")
        sealed = CM.read_json(path)
    cache = Cache(ctx.root)
    if sealed is not None and cache.complete(sealed):
        ctx.say("Cache máy khớp preflight đã niêm phong (24 người, đầu vào và đích); không dựng lại")
        _show_preflight(ctx, sealed)
        return {"status": "DONE", "cache": "verified"}
    cohort, builder = open_sources(ctx, cfg)
    CM.require(tuple(cohort.aliases) == C.ALIASES, "The TRAIN roster is not TR01..TR24")
    inputs, targets, rows = {}, {}, []
    for alias in C.ALIASES:
        item = cohort.pre(alias)
        x = I.build_inputs(item, cfg["inputs"])
        e = cache.put_inputs(x)
        inputs[alias] = {"digest": e["digest"], "hashes": x.hashes(), "lock": item.lock,
                         "case_sha256": item.case.sha256, "npz_sha256": item.npz_sha256, "tiles": len(x.tiles),
                         "tiles_all": int(x.tiles_all), "mu": float(x.mu), "U": int(x.U.sum()),
                         "K0": int(x.K0.sum()), "F": int(x.F.sum()), "shape_zyx": list(x.U.shape)}
        target = builder.build(item)
        t = I.build_targets(x, target, cfg["loss"])
        e = cache.put_targets(t)
        targets[alias] = {"digest": e["digest"], "h": int(t.h), "record": t.record(x)}
        row = D.target_row(item, target)
        CM.require(row["tiles_touching_U"] == len(x.tiles), f"{alias}: kept tiles differ from the EXP022 count")
        rows.append(row)
        rec = targets[alias]["record"]
        ctx.say(f"{alias} · PRE khóa {item.lock[:10]} · {len(x.tiles)}/{x.tiles_all} tile chạm U · U {rec['U']} · "
                f"voxel giám sát {rec['loss_voxels']} ({rec['supervised_share_of_U']:.1%} của U) · "
                f"{'dương' if t.h else 'âm'}")
        del item, target, x, t
    tot, diff = check_baseline(rows)
    described = D.describe_differences(diff, rows, cfg["data"]["positive"])
    if described:
        ctx.table(described, "Lệch so với mốc TRAIN24 đã khóa (EXP043 §2.4): mục, khóa, đo, alias liên quan")
    CM.require(not diff, "TRAIN24 counts differ from the locked EXP043 §2.4 values (another source or code path; stop "
                         "before any learning): " + "; ".join(f"{r['mục']}: khóa {r['khóa']}, đo {r['đo']} "
                                                              f"({r['alias liên quan']})" for r in described))
    insufficient = [a for a in C.ALIASES if targets[a]["record"]["loss_voxels"] == 0]
    fresh = plain({"experiment": cfg["experiment"], "tag": cfg["tag"], "config_sha256": C.config_sha256(cfg),
             "code_sha256": C.code_sha256(), "roster": cohort.roster_record(), "inputs": inputs, "targets": targets,
             "totals": tot, "baseline": "MATCH", "insufficient_supervision": insufficient,
             "reads_post": list(getattr(builder, "reads", []))})
    if insufficient:
        ctx.say(f"CẢNH BÁO dữ liệu không đủ: {', '.join(insufficient)} không có voxel giám sát (vẫn học, tile ghi NA)")
    if sealed is not None:
        diffs = _compare(sealed, fresh)
        CM.require(not diffs, f"The sources differ from the sealed preflight of this tag: {diffs[:8]}")
        ctx.say("Đầu vào dựng lại khớp preflight đã niêm phong")
    else:
        CM.write_json(path, fresh)
        ctx.publish("run", {PREFLIGHT: path}, note="preflight", wait=True)
        ctx.say("Preflight hoàn tất và đã niêm phong (chưa học)")
    _show_preflight(ctx, fresh if sealed is None else sealed)
    return {"status": "DONE", "cache": "built"}


def _show_preflight(ctx, pre):
    rows = []
    for alias in C.ALIASES:
        i, t = pre["inputs"][alias], pre["targets"][alias]
        r = t["record"]
        rows.append({"alias": alias, "dương": bool(t["h"]), "tile chạm U": i["tiles"], "tile tổng": i["tiles_all"],
                     "U": i["U"], "K0": i["K0"], "F": i["F"], "voxel giám sát": r["loss_voxels"],
                     "tỷ lệ giám sát/U": r["supervised_share_of_U"], "loại quanh ID3 trong U": r["excluded_in_U"],
                     "tile có đích": r["tiles_with_target"]})
    ctx.table(rows, title="Preflight R2 · 24 người TRAIN (đầu vào chỉ từ PRE; đích chỉ dùng cho học và chấm)")
    ctx.table([{k: v for k, v in pre["totals"].items()}], title="Tổng TRAIN24 (khớp mốc khóa EXP043 §2.4)")


# -------------------------------------------------------------------------------------------- profile ----

def profile(ctx):
    from . import train as T

    cfg = C.load(ctx.repo)
    pre = preflight_of(ctx)
    b = int(ctx.extra.get("microbatch", cfg["train"]["start_microbatch"]))
    ck = bool(ctx.extra.get("checkpointing", False))
    rec = T.run_profile(ctx, cfg, Cache(ctx.root), pre, microbatch=b, checkpointing=ck)
    folder = ctx.phase_dir("run") / "profile"
    name = f"{ctx.session}-b{b}{'-ckpt' if ck else ''}"
    n = 1
    while (folder / f"{name}-{n}.json").exists():
        n += 1
    path = folder / f"{name}-{n}.json"
    CM.write_json(path, rec)
    ctx.publish("run", {f"profile/{path.name}": path}, note="profile")
    tr, inf = rec.get("train", {}), rec.get("inference", {})
    mem = tr.get("memory", {})
    ctx.table([{"microbatch": b, "checkpoint activation": ck, "trạng thái": rec["status"],
                "s/cập nhật": tr.get("seconds_per_update"), "đỉnh allocated GiB": mem.get("peak_allocated_gib"),
                "đỉnh reserved GiB": mem.get("peak_reserved_gib"), "trống GiB": mem.get("free_gib"),
                "tổng GiB": mem.get("total_gib"), "suy luận s": inf.get("seconds"), "tile suy luận": inf.get("tiles"),
                "lỗi": rec.get("error")}], title="Profile R2 (đo thật, tiến trình dùng một lần)")
    return {"status": "DONE", "profile": rec["status"], "record": str(path)}


# ---------------------------------------------------------------------------------------------- train ----

def train(ctx):
    from . import train as T

    cfg = C.load(ctx.repo)
    pre = preflight_of(ctx)
    name = ctx.extra["model"]
    CM.require(name in C.MODELS, f"Unknown model {name}")
    return T.run(ctx, cfg, name, Cache(ctx.root), pre, microbatch=int(ctx.extra.get("microbatch", 4)),
                 checkpointing=bool(ctx.extra.get("checkpointing", False)),
                 profile_seconds=ctx.extra.get("profile_seconds"), remaining_after=int(ctx.extra.get("remaining", 0)))


# --------------------------------------------------------------------------------------------- export ----

def final_record(ctx, cfg, pre, name):
    """The sealed final weights record of ``name`` (identity recomputed and compared)."""
    from . import train as T

    model_dir = ctx.root / name
    weights, final = T.final_paths(model_dir)
    sealed = ctx.sealed.get(name, {})
    for rel, path in (("final/weights.pt", weights), ("final/final.json", final)):
        CM.require(rel in sealed, f"{name}: {rel} is not sealed on Drive (train first)")
        CM.require(local_matches(path, sealed[rel]), f"{name}: local {rel} differs from the sealed file")
    aliases = C.train_set(cfg, name)
    counts = {a: int(pre["inputs"][a]["tiles"]) for a in aliases}
    schedule = T.build_schedule(aliases, counts, cfg["train"]["rounds"], cfg["train"]["persons_per_update"],
                                cfg["train"]["seed"])
    identity = T.identity_of(cfg, name, aliases, pre, schedule)
    record = T.final_ok(model_dir, identity)
    CM.require(record is not None, f"{name}: final weights missing locally")
    return record, weights


def provenance(cfg, pre, name, alias, x, record, precision, device, flags):
    kind = C.kind_of(name)
    train = list(C.train_set(cfg, name))
    i = pre["inputs"][alias]
    return {"experiment": cfg["experiment"], "tag": cfg["tag"], "run": "R2", "alias": alias, "kind": kind,
            "model": name, "fold": list(cfg["models"][name]["exclude"]), "train": train,
            "train_sha256": CM.sha256_of(train), "weights_sha256": record["weights_sha256"],
            "final_step": int(record["step"]), "identity_sha256": record["identity_sha256"],
            "seed": int(cfg["train"]["seed"]), "inputs_digest": i["digest"], "pre_lock": i["lock"],
            "case_sha256": i["case_sha256"], "input_hashes": i["hashes"], "shape_zyx": list(x.U.shape),
            "axis_order": "ZYX", "origin_zyx": [0, 0, 0], "spacing_mm": [1.0, 1.0, 1.0],
            "affine_xyz_to_ras_mm": np.asarray(x.affine, float).tolist(), "U_voxels": int(x.U.sum()),
            "F_voxels": int(x.F.sum()), "tiles": len(x.tiles), "coverage_ok": True,
            "precision": precision, "device": device, "flags": flags, "code_sha256": C.code_sha256(),
            "config_sha256": C.config_sha256(cfg), "synthetic": True,
            "note": "synthetic MRI background from PRE-only inputs (P, K0, A, beta); not ground truth, not clean of rET"}


def export(ctx):
    import torch

    from . import merge as MG
    from . import model as M
    from . import output as O
    from . import train as T

    cfg = C.load(ctx.repo)
    pre = preflight_of(ctx)
    name = ctx.extra["model"]
    kind = C.kind_of(name)
    record, weights = final_record(ctx, cfg, pre, name)
    net = M.build(cfg["unet"])
    net.load_state_dict(CM.load_pt(weights, record["weights_sha256"], mmap=False))
    device = torch.device(ctx.device)
    net.to(device).eval()
    dtype, prec = T.precision(device)
    dev = CM.device_record()
    flags = ["CROSS_DEVICE"] if (record.get("device") or {}).get("gpu", "cpu") != dev.get("gpu", "cpu") else []
    if flags:
        ctx.say(f"CROSS_DEVICE: {name} học trên {(record.get('device') or {}).get('gpu', 'cpu')}, xuất trên "
                f"{dev.get('gpu', 'cpu')} (chỉ ghi cờ)")
    window = MG.window(tuple(cfg["inputs"]["tile"]), float(cfg["inputs"]["hann_floor"]))
    batch = int(ctx.extra.get("microbatch", 4))
    cache = Cache(ctx.root)
    sealed = ctx.sealed.get("backgrounds", {})
    out = ctx.phase_dir("backgrounds")
    pending, rows = [], []
    for alias in C.output_set(cfg, name):
        r = O.rels(kind, alias)
        folder = out / kind / alias
        if all(rel in sealed for rel in r.values()):
            path = folder / "record.json"
            CM.require(local_matches(path, sealed[r["record.json"]]), f"{kind}/{alias}: sealed record not hydrated")
            prov = CM.read_json(path)["provenance"]
            CM.require(prov["model"] == name and prov["weights_sha256"] == record["weights_sha256"],
                       f"{kind}/{alias}: a sealed background of other weights or another model exists")
            rows.append({"alias": alias, "model": name, "trạng thái": "đã niêm phong"})
            continue
        x = cache.inputs(alias, pre)
        expect = {"alias": alias, "kind": kind, "model": name, "weights_sha256": record["weights_sha256"],
                  "inputs_digest": pre["inputs"][alias]["digest"], "tag": cfg["tag"]}
        reuse = False
        if (folder / "record.json").is_file():
            _, _, _, reasons = O.read(folder, x, expect)
            reuse = not reasons
        if not reuse:
            b_raw, b, clip = MG.predict(net, x, device, batch=batch, autocast_dtype=dtype, w=window)
            O.write(folder, x, b_raw, b, clip, provenance(cfg, pre, name, alias, x, record, prec, dev, flags))
            _, _, _, reasons = O.read(folder, x, expect)
            CM.require(not reasons, f"{kind}/{alias}: written background fails its read-back: {reasons}")
        rec = CM.read_json(folder / "record.json")
        pending.append(ctx.publish("backgrounds", {rel: folder / n for n, rel in r.items()}, note=f"{kind} {alias}"))
        rows.append({"alias": alias, "model": name, "trạng thái": "dùng lại bản máy" if reuse else "đã sinh",
                     "tỷ lệ clip": rec["clip"]["clip_rate"], "B_raw min U": rec["clip"]["raw_min_U"],
                     "B_raw max U": rec["clip"]["raw_max_U"], "voxel đổi ngoài U": rec["checks"]["outside_U_changed"],
                     "tile": rec["clip"].get("tiles")})
        ctx.say(f"{kind} {alias} ({name}) · nền đã ghi và đọc lại · clip {rec['clip']['clip_rate']:.4%}")
        del x
    for seq in pending:
        ctx.wait_ack(seq)
    ctx.table(rows, title=f"Nền {kind} của {name} (MRI tổng hợp, chỉ từ PRE; NIfTI + NPZ đã đọc lại)")
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"status": "DONE", "model": name, "written": sum(r["trạng thái"] != "đã niêm phong" for r in rows)}


# ---------------------------------------------------------------------------------------------- score ----

IMAGES = ("PRE", "fill", "K1", "OOF", "FULL")
MONTAGE = ("PRE", "fill", "K1", "OOF", "FULL", "POST", "|OOF−P|")


def _unit(ctx, cfg, pre, finals, kind, alias, x, sealed):
    from . import output as O

    name = C.oof_model_of(cfg, alias) if kind == "OOF" else "FULL"
    rels = O.rels(kind, alias)
    folder = ctx.root / "backgrounds" / kind / alias
    missing = [rel for rel in rels.values() if rel not in sealed or not local_matches(folder / Path(rel).name,
                                                                                       sealed[rel])]
    if missing:
        return None, None, None, [f"missing or unverified sealed files: {missing}"]
    expect = {"alias": alias, "kind": kind, "model": name, "weights_sha256": finals[name]["weights_sha256"],
              "inputs_digest": pre["inputs"][alias]["digest"], "tag": cfg["tag"]}
    return O.read(folder, x, expect)


def score(ctx):
    from . import score as S

    cfg = C.load(ctx.repo)
    pre = preflight_of(ctx)
    attempt = str(ctx.extra.get("attempt", "main"))
    out = ctx.phase_dir("score") / attempt
    sealed = ctx.sealed.get("backgrounds", {})
    finals = {}
    for m in C.MODELS:
        path = ctx.root / m / "final" / "final.json"
        entry = ctx.sealed.get(m, {}).get("final/final.json")
        CM.require(entry is not None and local_matches(path, entry), f"{m}: sealed final record not hydrated")
        finals[m] = CM.read_json(path)
    k1, k1_status = None, "available"
    try:
        k1 = open_k1(ctx, cfg)
    except Exception as error:  # noqa: BLE001 - K1 is comparison only: record the gap and continue
        k1_status = f"missing: {type(error).__name__}: {CM.mask(error)[:200]}"
        ctx.say(f"K1 EXP041 không đọc được ({k1_status}); vẫn chấm FULL/OOF, phép so với K1 ghi thiếu")
    cache = Cache(ctx.root)
    persons, k1_rows, files = {}, [], {}
    rng = np.random.default_rng(int(cfg["score"]["seed"]))
    blind_key = {}
    missing_units = []
    for alias in C.ALIASES:
        x = cache.inputs(alias, pre)
        t = cache.targets(alias, pre)
        units = {kind: _unit(ctx, cfg, pre, finals, kind, alias, x, sealed) for kind in ("OOF", "FULL")}
        for kind, u in units.items():
            if u[0] is None and u[3] and u[3][0].startswith("missing"):
                missing_units.append(f"{kind}/{alias}")
        base, k1_rec = None, None
        if k1 is not None:
            item = SimpleNamespace(alias=alias, case=SimpleNamespace(sha256=pre["inputs"][alias]["case_sha256"]),
                                   lock=pre["inputs"][alias]["lock"], F=x.F, pre=x.pre)
            try:
                base, _, k1_rec = k1.get(item)
            except Exception as error:  # noqa: BLE001 - a missing K1 background is a comparison gap
                k1_rec = {"error": f"{type(error).__name__}: {CM.mask(error)[:200]}"}
        images = {"PRE": x.pre, "fill": x.P, "K1": base, "OOF": units["OOF"][0], "FULL": units["FULL"][0]}
        sc = S.PersonScorer(x, t, cfg["score"])
        ss = sc.ssim({k: v for k, v in images.items() if v is not None})
        rows = {}
        for k, v in images.items():
            if v is not None:
                rows[k] = {**sc.score(k, v), **ss.get(k, {})}
        for kind in ("OOF", "FULL"):
            _, b_raw, rec, _ = units[kind]
            if b_raw is not None:
                rows[f"{kind}_raw"] = sc.score(f"{kind}_raw", b_raw)
                rows[kind]["clip_rate"] = rec["clip"]["clip_rate"]
        invalid = {kind: units[kind][3] for kind in ("OOF", "FULL") if units[kind][3]}
        persons[alias] = {"positive": alias in cfg["data"]["positive"], "fold": C.oof_model_of(cfg, alias),
                          "valid": not units["OOF"][3], "valid_full": not units["FULL"][3], "invalid": invalid,
                          "rows": rows}
        k1_rows.append({"alias": alias, "K1": "có" if base is not None else "thiếu",
                        "K1−PRE đổi ngoài U (voxel)": rows["K1"]["outside_U_changed"] if base is not None else None,
                        "K1−PRE lệch tối đa ngoài U": rows["K1"]["outside_U_max_abs"] if base is not None else None,
                        "K1 ngoài [0,1]": (k1_rec or {}).get("out_of_range"), "lỗi": (k1_rec or {}).get("error")})
        vols = {"PRE": x.pre, "fill": x.P, "K1": base, "OOF": images["OOF"], "FULL": images["FULL"], "POST": t.post,
                "|OOF−P|": None if images["OOF"] is None else np.abs(images["OOF"] - x.P)}
        title = (f"{alias} · {'dương' if persons[alias]['positive'] else 'âm'} · OOF từ {persons[alias]['fold']} · "
                 "nền TỔNG HỢP chỉ từ PRE, POST là tham chiếu yếu · lát chọn theo U trước mổ")
        path = S.figure(out / "montages" / f"{alias}.png", [(alias, x, vols)], MONTAGE, title, overlay=True)
        files[f"{attempt}/montages/{alias}.png"] = path
        ctx.image(path, caption=f"{alias}: PRE / fill / K1 / OOF / FULL / POST / |OOF−P|; hàng dưới có viền U vàng, "
                                f"K0 xanh (chỉ từ PRE)")
        candidates = [k for k in ("fill", "K1", "OOF", "FULL") if vols[k] is not None]
        order = [candidates[i] for i in rng.permutation(len(candidates))]
        labels = [f"ứng viên {chr(65 + i)}" for i in range(len(order))]
        blind_key[alias] = dict(zip(labels, order))
        bvols = {"PRE": x.pre, "POST": t.post, **{lab: vols[k] for lab, k in zip(labels, order)}}
        path = S.figure(out / "blind" / f"{alias}.png", [(alias, x, bvols)], ["PRE", *labels, "POST"],
                        f"{alias} · bản mù (thứ tự ngẫu nhiên, khóa riêng) · nền tổng hợp", overlay=False)
        files[f"{attempt}/blind/{alias}.png"] = path
        ctx.say(f"{alias} chấm xong · Δ MAE U sạch (OOF − fill) "
                f"{_fmt(S._sub(rows.get('OOF', {}).get('mae_clean_U'), rows['fill']['mae_clean_U']))}"
                + ("" if persons[alias]["valid"] else f" · ĐƠN VỊ OOF KHÔNG HỢP LỆ: {invalid.get('OOF')}"))
        del x, t, sc, images, vols, bvols, base
    folds = {m: list(cfg["models"][m]["exclude"]) for m in C.MODELS[1:]}
    blocked = f"missing backgrounds: {missing_units}" if missing_units else None
    summary = S.summarize(persons, cfg, folds, blocked=blocked)
    result = {"experiment": cfg["experiment"], "tag": cfg["tag"], "attempt": attempt, "k1_status": k1_status,
              "k1": k1_rows, "finals": {m: {"weights_sha256": finals[m]["weights_sha256"], "step": finals[m]["step"]}
                                        for m in C.MODELS},
              "persons": persons, "summary": summary, "interpretations": INTERPRETATIONS,
              "note": "TRAIN scores of synthetic backgrounds; a technical milestone, not a clinical or segmentation "
                      "result; never PROMOTE"}
    result = plain(result)
    score_path = out / "score.json"
    CM.write_json(score_path, result)
    key_path = out / "blind" / "key.json"
    CM.write_json(key_path, blind_key)
    files[f"{attempt}/score.json"] = score_path
    files[f"{attempt}/blind/key.json"] = key_path
    ctx.publish("score", files, note=f"score {attempt}", wait=True)
    for title, rows in S.report_tables(result):
        ctx.table(rows, title=title)
    ctx.say(f"ĐỀ XUẤT QUYẾT ĐỊNH R2: {summary['decision']} (mốc kỹ thuật trên TRAIN, không phải kết quả lâm sàng)")
    if summary["reasons"]:
        ctx.say("Lý do: " + " · ".join(summary["reasons"]))
    return {"status": "DONE", "decision": summary["decision"], "attempt": attempt}


def _fmt(v):
    return "NA" if v is None else f"{v:+.4f}"


INTERPRETATIONS = [
    "fill baseline = P (pinned C1 scaffold, P = PRE outside U)",
    "decision SSIM on clean U (full 7^3 windows); SSIM on F reported",
    "r_z error 'not increased' judged against K1; OOF - fill r_z error in the secondary paired table",
    "g_xy condition: ratio of person means OOF/POST >= 0.80",
    ("constant background = SD(B) <= 1e-4 on K0 ∩ clean U, concluded only when n_valid_OOF = n_SD = n_flat = 24; "
     "per-person SD reported beside the POST SD"),
    ("every condition and REJECT rule needs its paired denominator 24; fewer gives INCONCLUSIVE with the missing "
     "aliases; K1 conditions require K1 for all 24 persons; NA never passes"),
    "ROIs other than clean U are not cut by the ID3 exclusion; all lie inside the POST support",
]


def plain(obj):
    """JSON-ready copy: numpy scalars to Python numbers, non-finite floats to None, tuples to lists."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    return obj


TASKS = {"prepare": prepare, "profile": profile, "train": train, "export": export, "score": score}
