"""R1 worker tasks (one process each; runtime §6). The notebook kernel (``plan.run_all``) decides the order, hydrates
sealed Drive files and seals what the tasks publish."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..r12 import common as CM
from ..r12 import data as D
from . import cache as C
from . import config as RC
from . import schedule as S

UNITS_MAIN = (("H0", 11), ("H1", 11))


def _cfg(ctx):
    cfg = RC.load(ctx.repo)
    ctx.say(f"{cfg['tag']} · pin {cfg['pin'][:12]} · EXP041 {cfg['exp041_digest'][:12]} · thiết bị {ctx.device}"
            + (f" · {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    return cfg


def _layout(ctx, *, targets=True):
    layout = C.Layout(ctx.phase_dir("cache"))
    CM.require(layout.manifest.is_file(), "The R1 cache is missing locally (the kernel hydrates it from Drive)")
    manifest = CM.read_json(layout.manifest)
    C.verify(layout, manifest, targets=targets)
    return layout, manifest


def _codec(ctx, cfg):
    from . import codec as K

    codec, rec = K.load_codec(ctx.repo, ctx.home, ctx.root, ctx.device, ctx.hf, cfg["parent"])
    return codec, rec


def identity(ctx, cfg, layout, manifest, plan_sha):
    return {"config": CM.sha256_of(cfg), "cache_manifest": CM.file_sha256(layout.manifest),
            "msf": cfg["parent"]["msf_sha256"], "codec": manifest["codec"]["state_sha256"],
            "code": ctx.extra.get("bundle_sha256", "unbundled"), "plan": plan_sha}


def _release(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------- cache ----

def task_cache(ctx):
    cfg = _cfg(ctx)
    layout = C.Layout(ctx.phase_dir("cache"))
    if layout.manifest.is_file():
        try:
            C.verify(layout, CM.read_json(layout.manifest))
            ctx.say("Bộ đệm local đã xác minh SHA-256 · dùng lại")
            manifest = CM.read_json(layout.manifest)
        except CM.Blocked as error:
            raise CM.Blocked(f"The local cache does not verify ({error}); it is not rebuilt over an existing run. "
                             "Remove the local cache folder deliberately to rebuild.") from error
    else:
        layout, manifest = C.build(ctx, cfg)
    files = {rel: layout.root / rel for rel in C.sealed_files(manifest)}
    ctx.publish("cache", files, note="R1 cache", wait=True)
    return {"status": "DONE", "files": len(files)}


# ------------------------------------------------------------------------------------------- profile ----

def _profile_entries(data, cfg):
    """Fixed throwaway updates: small and large, positive with ID3, negative, t <= 500 and high t, small→large and
    large→small joins (runtime §3.1). Never the real schedule, optimizer or RNG."""
    large = [a for a in sorted(data.persons) if data.persons[a].large]
    small = [a for a in sorted(data.persons) if not data.persons[a].large]
    pos_large = next((a for a in large if a in data.positives), large[0])
    pos_small = next((a for a in small if a in data.positives), small[0])
    neg_small = next(a for a in small if a not in data.positives)
    neg_large = next((a for a in large if a not in data.positives), large[-1])

    def person(alias, t, pick):
        p = data.persons[alias]
        slices = list(p.f_slices[:4])
        if pick and alias in data.positives:
            id3 = data.targets[alias][2]["id3_slices"]
            if id3 and id3[0] not in slices:
                slices[-1] = id3[0]
        return {"alias": alias, "t": t, "noise_seed": 7, "detail": alias in data.positives, "slices": slices}

    entries = [[person(pos_large, 300, True), person(neg_small, 900, False)],
               [person(neg_small, 300, False), person(pos_large, 300, True)],
               [person(neg_large, 900, False), person(pos_small, 300, True)],
               [person(pos_small, 300, True), person(neg_large, 300, False)]]
    return [{"update": i, "people": e} for i, e in enumerate(entries)]


def task_profile(ctx):
    """Training memory and speed at one microbatch b (a fresh process per level), throwaway optimizer."""
    from . import model as RM
    from . import msf as M
    from . import train as T

    cfg = _cfg(ctx)
    b = int(ctx.extra["b"])
    layout, manifest = _layout(ctx)
    data = T.Data(layout, manifest, cfg)
    codec, _ = _codec(ctx, cfg)
    net, rec = RM.build(ctx.hf, ctx.device, cfg, say=ctx.say)
    M.enable_checkpointing(net.unet)
    plan = {"sha256": "profile", "updates": _profile_entries(data, cfg)}
    tr = T.Trainer(ctx, cfg, net, codec, data, plan, {"profile": True})
    tr.b = b
    net.train()
    rows = []
    path = ctx.phase_dir("profile") / f"train_b{b}_{ctx.session}.json"
    for i, entry in enumerate(plan["updates"]):
        CM.reset_peak()
        free0 = CM.cuda_memory().get("free_gib")
        t0 = time.monotonic()
        try:
            _, norm = tr.run_update(entry, b)
        except Exception as error:  # only OOM is recorded; everything else re-raises
            if CM.is_oom(error):
                ctx.say(f"Profile b={b}: OOM ở update thử {i} ({CM.mask(str(error))[:200]})")
                CM.write_json(path, {"b": b, "oom": True, "rows": rows, "error": CM.mask(str(error))[:500],
                                     "device": CM.device_record()})
                return {"status": "DONE", "b": b, "oom": True}
            raise
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        mem = CM.cuda_memory()
        rows.append({"update": i, "warmup": i == 0, "seconds": time.monotonic() - t0, "free_start_gib": free0,
                     "people": [p["alias"] for p in entry["people"]], "t": [p["t"] for p in entry["people"]],
                     "grad_norm": norm, **{k: v for k, v in mem.items() if k.endswith("gib")}})
    timed = [r for r in rows if not r["warmup"]]
    out = {"b": b, "oom": False, "rows": rows, "seconds_per_update": float(np.mean([r["seconds"] for r in timed])),
           "peak_allocated_gib": max(r["peak_allocated_gib"] for r in rows) if rows and "peak_allocated_gib" in rows[0]
           else None, "peak_reserved_gib": max(r["peak_reserved_gib"] for r in rows) if rows and "peak_reserved_gib"
           in rows[0] else None, "total_gib": CM.cuda_memory().get("total_gib"), "device": CM.device_record(),
           "ram_peak_gib": CM.ram_gib(), "model": {k: rec[k] for k in ("parameters", "tensors")}}
    ctx.table(rows, f"Profile học b={b} · trạng thái dùng một lần")
    CM.write_json(path, out)
    return {"status": "DONE", **{k: out[k] for k in ("b", "oom", "seconds_per_update", "peak_allocated_gib",
                                                     "peak_reserved_gib", "total_gib")}}


def task_profile_sample(ctx):
    """Sampler speed per pair-unit, no gradient, both sizes, batches 1/2/4/8/16 while they fit and get faster."""
    from . import model as RM
    from . import sample as SP

    cfg = _cfg(ctx)
    layout, manifest = _layout(ctx, targets=False)
    weights = _final_weights(ctx, cfg)
    net, _ = RM.build(ctx.hf, ctx.device, cfg, say=ctx.say)
    net.unet.load_state_dict(weights, strict=True)
    del weights
    net.eval()
    contexts = C.load_contexts(layout, manifest, "pre")
    out = {}
    for size in ("small", "large"):
        alias = next(a for a in sorted(manifest["cases"]) if manifest["cases"][a]["large"] == (size == "large"))
        p = C.Person(layout, alias, manifest)
        best = None
        out[size] = []
        for b in cfg["sampling"]["profile_pairs"]:
            sampler = SP.Sampler(net, cfg, ctx.device, batch=int(b))
            sampler.steps = sampler.steps[:3]
            chains = [SP.Chain(p, n, RC.scenario_request(n, cfg), C.context_pair(contexts, n), p.zero_prior(), 11,
                               p.f_slices[:16]) for n in ("H0", "H1")]
            CM.reset_peak()
            t0 = time.monotonic()
            try:
                sampler.run(chains)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception as error:  # only OOM ends the sweep; everything else re-raises
                if CM.is_oom(error):
                    ctx.say(f"Profile sinh {size} b={b}: OOM")
                    _release()
                    break
                raise
            units = 2 * len(chains[0].active) * 3
            per = (time.monotonic() - t0) / units
            mem = CM.cuda_memory()
            out[size].append({"b": int(b), "ms_per_unit": 1000 * per, **{k: v for k, v in mem.items()
                                                                         if k.startswith("peak")}})
            if best is not None and per >= best[1]:
                break
            best = (int(b), per) if best is None or per < best[1] else best
        out[f"{size}_best"] = best[0] if best else 1
    ctx.table(out["small"] + out["large"], "Profile sinh · ms mỗi đơn vị cặp ảnh–nhãn × lát × bước")
    CM.write_json(ctx.phase_dir("profile") / f"sample_{ctx.session}.json", out)
    return {"status": "DONE", "small": out["small_best"], "large": out["large_best"]}


# --------------------------------------------------------------------------------------------- train ----

def _final_weights(ctx, cfg):
    root = ctx.phase_dir("train") / "final"
    meta = CM.read_json(root / "meta.json")
    weights = CM.load_pt(root / "weights.pt", meta["weights_sha256"], mmap=True)
    CM.require(meta["update"] == int(cfg["train"]["updates"]), f"Final weights at update {meta['update']}")
    return weights


def task_train(ctx):
    from . import model as RM
    from . import msf as M
    from . import probe as PR
    from . import train as T

    cfg = _cfg(ctx)
    layout, manifest = _layout(ctx)
    data = T.Data(layout, manifest, cfg)
    plan, check = T.plan_for(data, cfg)
    T.save_plan(ctx.phase_dir("train"), plan)
    exposure = S.exposure(plan, data.id3_slices(), data.pieces())
    ctx.say(f"Lịch {plan['sha256'][:12]} · {check['updates']} update · {check['examples']} ví dụ cặp · 400 lát mỗi "
            "người · 25 lượt mỗi tổ hợp chi tiết × bốc ở người dương")
    ctx.table(exposure, "Số lần thấy từng mảnh ID3 và tỷ lệ lát ID3 tự nhiên / đã bốc")
    codec, _ = _codec(ctx, cfg)
    net, _ = RM.build(ctx.hf, ctx.device, cfg, say=ctx.say)
    M.enable_checkpointing(net.unet)
    ident = identity(ctx, cfg, layout, manifest, plan["sha256"])
    probe = PR.Probe(ctx, cfg, codec, data, layout, manifest)
    trainer = T.Trainer(ctx, cfg, net, codec, data, plan, ident, probe=probe)
    start_b = int(ctx.extra.get("microbatch") or T.start_microbatch(cfg, ctx.device))
    ctx.say(f"Bắt đầu với microbatch {start_b} ví dụ · tích lũy đến 8 · AdamW 2e−5 · BF16 autocast, FP32 master")
    return trainer.run(start_b)


# ------------------------------------------------------------------------------------------------ R0 ----

def task_r0(ctx):
    from . import r0 as R0

    cfg = _cfg(ctx)
    _, manifest = _layout(ctx, targets=False)
    cfg041 = R0.exp041_cfg(ctx.repo)
    cohort = D.Cohort(ctx.home, cfg["data"])
    k1 = D.K1Backgrounds(ctx.home, ctx.root / "k1_cache", ctx.repo)
    source = manifest["r0_source"]
    weights = cfg["parent"]["r0_weights_sha256"]
    out_root = ctx.phase_dir("r0")
    index, missing = {}, []
    for alias in cohort.aliases:
        item = cohort.pre(alias)
        base, coverage, _ = k1.get(item)
        CM.require(D.r0_entry(item, base, coverage) == manifest["r0_sources"][alias], f"{alias}: R0 source differs")
        ident = R0.identity(source, weights, alias)
        pair, where = R0.find_exp041(ctx.home, ctx.root / "r0_041", item, coverage, ident, cfg041)
        if pair is None and R0.find_local(out_root / alias, item, coverage, ident, cfg041) is not None:
            where = {"where": "R0_reference"}
        if where is None:
            missing.append(alias)
        index[alias] = {"identity": ident, **(where or {"where": None})}
        ctx.say(f"{alias} · R0 {'có sẵn ở ' + where['where'] if where else 'THIẾU'}")
    if missing:
        path = R0.checkpoint_2400(ctx.home, cfg, ctx.root / "r0_041")
        if path is None:
            ctx.say(f"Thiếu R0 cho {missing} và không có checkpoint 2.400 khớp SHA: so sánh ghép của các ca này là NA")
        else:
            model = R0.load_model(path, cfg041, ctx.device)
            for alias in missing:
                item = cohort.pre(alias)
                base, coverage, _ = k1.get(item)
                ident = index[alias]["identity"]
                R0.regenerate(model, item, base, coverage, cfg041, ctx.device, out_root / alias, ident)
                files = {f"{alias}/h{h}/{n}": out_root / alias / f"h{h}" / n for h in (0, 1)
                         for n in ("generated.npz", "generated_mri.nii.gz", "generated_mask.nii.gz",
                                   "generated_valid.nii.gz")}
                ctx.publish("r0", files, note=f"R0 regenerated {alias}", run="r0_reference", wait=True)
                index[alias]["where"] = "R0_reference"
                ctx.say(f"{alias} · R0 sinh bù bằng checkpoint 2.400 · đã niêm phong ở thư mục tham chiếu riêng")
            _release(model)
    CM.write_json(out_root / "index.json", index)
    ctx.publish("r0", {"index.json": out_root / "index.json"}, note="R0 index", wait=True)
    return {"status": "DONE", "missing": [a for a, v in index.items() if v["where"] is None]}


# -------------------------------------------------------------------------------------------- sample ----

def units(cfg, part):
    if part == "main":
        return [(a, n, s) for a in [f"TR{i:02d}" for i in range(1, 25)] for n, s in UNITS_MAIN]
    out = []
    for a in cfg["sampling"]["aux_people"]:
        for s in cfg["sampling"]["aux_seeds"]:
            out += [(a, "H0", int(s)), (a, "H1", int(s))]
        out += [(a, n, int(cfg["sampling"]["main_seed"])) for n in ("D_Y", "D_X", "D_L")]
    return out


def unit_dir(root, alias, scenario, seed):
    return Path(root) / alias / f"{scenario}_s{int(seed)}"


EXPORT_FILES = ("generated.npz", "generated_mri.nii.gz", "generated_mask.nii.gz", "generated_valid.nii.gz",
                "extras.json")


def unit_identity(weights_sha, manifest_sha, alias, scenario, seed):
    return CM.digest041([weights_sha, manifest_sha, alias, scenario, int(seed)])


def read_unit(folder, item, coverage, ident, cfg, scenario, seed):
    """A saved R1 output after every check (fields, affine, F, coverage, NIfTI round trip, extras)."""
    from ..k1r041_output import load_export

    data = load_export(folder, verify_nifti=True)
    req = RC.scenario_request(scenario, cfg)
    expected = {"alias": item.alias, "step": int(cfg["train"]["updates"]), "presence": int(req["h"]),
                "seed": int(seed), "tag": cfg["tag"], "source_hash": ident}
    bad = [k for k, v in expected.items() if data[k].item() != v]
    CM.require(not bad, f"{item.alias} {scenario} s{seed}: fields {bad} differ")
    CM.require(np.array_equal(data["affine"], item.affine) and np.array_equal(data["edit_mask"], item.F)
               and np.array_equal(data["coverage"], coverage), f"{item.alias} {scenario}: affine/F/coverage differ")
    extras = CM.read_json(Path(folder) / "extras.json")
    CM.require(extras["identity"] == ident and extras["scenario"] == scenario, f"{item.alias}: extras differ")
    return data, extras


def task_sample(ctx):
    """48 main pairs, then 28 auxiliary pairs (``extra.part``); only missing units are generated. POST-free."""
    from ..k1r041_output import export
    from . import figures as FG
    from . import model as RM
    from . import sample as SP

    _forbid_post()
    cfg = _cfg(ctx)
    part = ctx.extra.get("part", "main")
    layout, manifest = _layout(ctx, targets=False)
    meta = CM.read_json(ctx.phase_dir("train") / "final" / "meta.json")
    weights_sha = meta["weights_sha256"]
    manifest_sha = CM.file_sha256(layout.manifest)
    sch = SP.scheduler(cfg)
    check = SP.ddim_check(sch)
    CM.require(check["max_abs"] <= float(cfg["diffusion"]["ddim_check_atol"]),
               f"DDIM true-eps check {check['max_abs']:.3g} > {cfg['diffusion']['ddim_check_atol']}")
    ctx.say(f"Kiểm DDIM với ε thật · 50 bước kể cả alpha cuối {check['final_alpha']:.5f} · max |Δ| "
            f"{check['max_abs']:.2e} (FP32)")
    todo = units(cfg, part)
    root = ctx.phase_dir("sample")
    cohort = D.Cohort(ctx.home, cfg["data"])
    k1 = D.K1Backgrounds(ctx.home, ctx.root / "k1_cache", ctx.repo)
    groups = {}
    for alias, scen, seed in todo:
        groups.setdefault((alias, seed, scen.startswith("D_")), []).append(scen)
    net = codec = None
    contexts = C.load_contexts(layout, manifest, "pre")
    done = skipped = 0
    started = time.monotonic()
    batch = ctx.extra.get("batch", {})
    for (alias, seed, is_d), scens in groups.items():
        item = cohort.pre(alias, model_frame=True)
        base, coverage, _ = k1.get(item)
        idents = {s: unit_identity(weights_sha, manifest_sha, alias, s, seed) for s in scens}
        ready = []
        for s in scens:
            folder = unit_dir(root, alias, s, seed)
            if not (folder / "generated.npz").exists():
                continue
            try:
                read_unit(folder, item, coverage, idents[s], cfg, s, seed)
                ready.append(s)
            except Exception as error:  # noqa: BLE001 - any damage (zip, gzip, NIfTI, fields): regenerate; a bug re-raises below
                ctx.say(f"{alias} {s} s{seed}: bản lưu local không qua kiểm ({type(error).__name__}: "
                        f"{CM.mask(str(error))[:100]}) → sinh lại")
        todo_s = [s for s in scens if s not in ready]
        skipped += len(ready)
        if not todo_s:
            _publish_units(ctx, root, alias, seed, scens)
            continue
        if net is None:
            weights = _final_weights(ctx, cfg)
            net, _ = RM.build(ctx.hf, ctx.device, cfg, say=ctx.say)
            net.unet.load_state_dict(weights, strict=True)
            del weights
            net.eval()
            codec, _ = _codec(ctx, cfg)
        p = C.Person(layout, alias, manifest)
        b = int(batch.get("large" if p.large else "small", 1))
        sampler = SP.Sampler(net, cfg, ctx.device, batch=b)
        chains = []
        for s in todo_s:
            req = RC.scenario_request(s, cfg)
            prior = p.priors[s] if s.startswith("D_") else p.zero_prior()
            chains.append(SP.Chain(p, s, req, C.context_pair(contexts, s), prior, int(seed), p.f_slices))
        t0 = time.monotonic()

        def progress(i, n, alias=alias, seed=seed, t0=t0):
            if i % 10 == 0 or i == n:
                ctx.say(f"{alias} s{seed} · DDIM {i}/{n} · {(time.monotonic() - t0) / 60:.1f} phút")

        states = sampler.run(chains, progress=progress)
        sample_sec = time.monotonic() - t0
        outputs = {}
        for c, st in zip(chains, states):
            dec = SP.decode(codec, c, st, cfg, ctx.device)
            image, labels, raw = SP.compose(item, base, dec)
            folder = unit_dir(root, alias, c.name, seed)
            if folder.exists():
                import shutil

                shutil.rmtree(folder)
            export(folder, image, labels, item.affine, item.F, coverage, alias=alias, seed=int(seed),
                   presence=int(c.request["h"]), tag=cfg["tag"], step=int(cfg["train"]["updates"]),
                   source_hash=idents[c.name])
            extras = {"identity": idents[c.name], "scenario": c.name, "request": c.request,
                      "prompts": [contexts["texts"][i] for i in contexts["groups"][c.name]],
                      "weights_sha256": weights_sha, "cache_manifest_sha256": manifest_sha, "seed": int(seed),
                      "pre_clip": dec["excess"], "raw_vs_K1_in_F": SP.raw_vs_base(raw, base, item.F),
                      "same_as_base_when_raw_equals_base": True, "sample_seconds_group": sample_sec,
                      "batch": b, "device": CM.device_record(), "labels_outside_F": "ID0, validity false",
                      "code": ctx.extra.get("bundle_sha256", "unbundled"),
                      "status": "synthetic, PRE-only inference, TRAIN"}
            CM.write_json(folder / "extras.json", extras)
            read_unit(folder, item, coverage, idents[c.name], cfg, c.name, int(seed))
            outputs[c.name] = (image, labels)
            done += 1
        _publish_units(ctx, root, alias, seed, scens)
        _case_montage(ctx, FG, item, base, outputs, alias, seed, part)
        units_done = done + skipped
        rate = (time.monotonic() - started) / max(done, 1)
        ctx.say(f"{alias} s{seed} · {', '.join(todo_s)} xong · {units_done}/{len(todo)} cặp · "
                f"{sample_sec / 60:.1f} phút nhóm này · còn ~{(len(todo) - units_done) * rate / 60:.0f} phút")
        del outputs, states, chains, p
        gc.collect()
    return {"status": "DONE", "part": part, "generated": done, "reused": skipped, "ddim_check": check}


def _publish_units(ctx, root, alias, seed, scens):
    files = {}
    for s in scens:
        folder = unit_dir(root, alias, s, seed)
        for name in EXPORT_FILES:
            files[f"{alias}/{s}_s{int(seed)}/{name}"] = folder / name
    seq = ctx.publish("sample", files, note=f"{alias} s{seed}")
    ctx.wait_ack(seq)


def _case_montage(ctx, FG, item, base, outputs, alias, seed, part):
    k0 = item.K0
    zc = int(np.argmax(k0.sum(axis=(1, 2))))
    yx = np.argwhere(k0[zc]).mean(0).astype(int)
    point = (zc, int(yx[0]), int(yx[1]))
    cols = [("PRE", item.pre, None), ("K1 nền B", base, None)]
    diff = []
    for name, (image, labels) in outputs.items():
        cols.append((f"R1 {name}", image, labels))
        diff.append((f"{name} − B", image - base))
    path = ctx.phase_dir("sample") / "figures" / f"{alias}_s{seed}_{part}.png"
    FG.montage(path, cols, point, f"R1 · {alias} · seed {seed}", diff=diff,
               note="synthetic · suy luận chỉ từ PRE · vị trí lát chọn theo K0 PRE · không có POST trong hình")
    ctx.image(path)


def _forbid_post():
    """The sampling process must never open POST: the target builder and the target cache raise if called."""
    def refuse(*_a, **_k):
        raise CM.Blocked("POST access attempted in the R1 sampling process (leakage guard)")

    D.TargetBuilder.build = refuse
    C.load_targets = refuse


# ------------------------------------------------------------------------------------------ controls ----

def task_controls(ctx):
    from ..msf3d.schedule import Schedule
    from . import controls as CT
    from . import model as RM

    cfg = _cfg(ctx)
    layout, manifest = _layout(ctx)
    CT.check_people(cfg, manifest)
    weights = _final_weights(ctx, cfg)
    net, _ = RM.build(ctx.hf, ctx.device, cfg, say=ctx.say)
    net.unet.load_state_dict(weights, strict=True)
    del weights
    net.eval()
    codec, _ = _codec(ctx, cfg)
    people = {a: C.Person(layout, a, manifest) for a in cfg["controls"]["people"]}
    targets = {a: C.load_targets(layout, a, manifest) for a in cfg["controls"]["people"]}
    contexts = C.load_contexts(layout, manifest, "pre")
    rows, summary = CT.run(net, codec, Schedule(), people, targets, contexts, cfg, ctx.device, ctx.say)
    ctx.table(rows, "Đối chứng chẩn đoán (oracle: cùng q(đích TRAIN, t)) · RMS thay đổi trong g / trên F")
    ctx.say(f"Bypass 16 JCA · ảnh hưởng chéo lớn nhất {summary['bypass_cross_max']} (kỳ vọng ~ sai số máy)")
    path = ctx.phase_dir("controls") / "controls.json"
    CM.write_json(path, {"rows": rows, "summary": summary})
    ctx.publish("controls", {"controls.json": path}, note="R1 controls", wait=True)
    return {"status": "DONE", **summary}


# --------------------------------------------------------------------------------------------- score ----

def task_score(ctx):
    from . import r0 as R0
    from . import score as SC

    cfg = _cfg(ctx)
    layout, _ = _layout(ctx)
    cohort = D.Cohort(ctx.home, cfg["data"])
    k1 = D.K1Backgrounds(ctx.home, ctx.root / "k1_cache", ctx.repo)
    builder = D.TargetBuilder(cohort)
    meta = CM.read_json(ctx.phase_dir("train") / "final" / "meta.json")
    weights_sha = meta["weights_sha256"]
    manifest_sha = CM.file_sha256(layout.manifest)
    cfg041 = R0.exp041_cfg(ctx.repo)
    r0_index = CM.read_json(ctx.phase_dir("r0") / "index.json")
    root = ctx.phase_dir("sample")
    people, rows, invalid, aux_rows, pairing_rows = {}, [], [], [], []
    directions = {"+Y": [0, 1, 0], "-X": [0, 0, -1]}
    for alias in cohort.aliases:
        item = cohort.pre(alias)
        base, coverage, _ = k1.get(item)
        target = builder.build(item)
        ref = {"base": base, "pre": item.pre, "post": target.post, "expert": target.expert, "soft": target.soft,
               "F": item.F, "support": target.support, "W": target.W, "K0": item.K0, "U": item.U,
               "alpha": item.alpha}
        r1 = {}
        for scen, seed in UNITS_MAIN:
            ident = unit_identity(weights_sha, manifest_sha, alias, scen, seed)
            try:
                data, extras = read_unit(unit_dir(root, alias, scen, seed), item, coverage, ident, cfg, scen, seed)
                r1[scen] = (data["generated_mri"], data["generated_mask"], extras)
            except Exception as error:  # noqa: BLE001 - every damaged or missing unit is counted, never skipped
                invalid.append(f"{alias} {scen}: {type(error).__name__}: {CM.mask(str(error))[:120]}")
        r0 = None
        entry = r0_index.get(alias, {})
        if entry.get("where") == "EXP041":
            r0, _ = R0.find_exp041(ctx.home, ctx.root / "r0_041", item, coverage, entry["identity"], cfg041)
        elif entry.get("where") == "R0_reference":
            r0 = R0.find_local(ctx.phase_dir("r0") / alias, item, coverage, entry["identity"], cfg041)
        h = int(target.h)
        row = {"alias": alias, "h_obs": h}
        k1r = SC.k1_readings(ref)
        row.update(E_W_K1=k1r["E_W"], MAE_W_K1=k1r["MAE_W"], ssim_K1=k1r.get("ssim"), mae_K1=k1r["mae"])
        scored = {}
        for name, pair in (("R1", r1), ("R0", r0)):
            if not pair:
                continue
            for hh, key in ((0, "H0"), (1, "H1")):
                if name == "R1" and key not in pair:
                    continue
                image, labels = (pair[key][0], pair[key][1]) if name == "R1" else pair[hh]
                try:
                    m = SC.score_output(image, labels, ref)
                    mc = SC.score_output(image, labels, ref, clip=True)
                except (ValueError, FloatingPointError) as error:
                    # EXP041's metrics refuse a change outside F, a nonfinite value or a wrong grid: §5.3 makes
                    # that unit invalid (counted, never scored), the other units are still scored.
                    invalid.append(f"{alias} {name} {key}: {type(error).__name__}: {CM.mask(str(error))[:120]}")
                    continue
                if not m["finite"] or m["outside_F_max"] != 0:
                    invalid.append(f"{alias} {name} {key}: nonfinite or changed outside F")
                    continue
                scored[(name, key)] = (m, mc, image, labels)
                rows.append({"TRAIN": alias, "mô hình": name, "h": key, "h quan sát": h,
                             **{k: m.get(k) for k in ("E_W", "signed_W", "MAE_W", "P95_W", "sd_W", "grad_xy_W",
                                                      "ssim", "mae", "mae_K0", "mae_U", "mae_band", "dice1_weak",
                                                      "dice2", "coverage2", "dice3", "precision3", "recall3",
                                                      "fp3_ml", "fp3_components", "pred3_ml", "contrast3",
                                                      "contrast3_base")},
                             "recall mảnh": m["pieces"]["recall"]})
        obs = "H1" if h else "H0"
        # Which h of each model was read AND scored: §5.3 pairs R0 only when both h of R0 are there for all 24.
        row["R1_scored"] = [k for k in ("H0", "H1") if ("R1", k) in scored]
        row["R0_scored"] = [k for k in ("H0", "H1") if ("R0", k) in scored]

        def get(name, key, field, clip=False, scored=scored):
            return scored[(name, key)][1 if clip else 0].get(field) if (name, key) in scored else None

        row.update(E_W_R1_H0=get("R1", "H0", "E_W"), E_W_R0_H0=get("R0", "H0", "E_W"),
                   MAE_W_R1_H0=get("R1", "H0", "MAE_W"), ssim_R1_obs=get("R1", obs, "ssim"),
                   mae_R1_obs=get("R1", obs, "mae"), dice3_R1_obs=get("R1", obs, "dice3") if h else None,
                   dice3_R0_obs=get("R0", obs, "dice3") if h else None,
                   fp3_ml_R1_H0=get("R1", "H0", "fp3_ml"), fp3_ml_R0_H0=get("R0", "H0", "fp3_ml"))
        if ("R1", obs) in scored:
            row["piece_recall_R1"] = scored[("R1", obs)][0]["pieces"]["recall"] if h else None
        if ("R0", obs) in scored:
            row["piece_recall_R0"] = scored[("R0", obs)][0]["pieces"]["recall"] if h else None
        if row["E_W_R1_H0"] is not None and row["E_W_R0_H0"] is not None:
            row["delta"] = row["E_W_R1_H0"] - row["E_W_R0_H0"]
            row["delta_clip"] = get("R1", "H0", "E_W", True) - get("R0", "H0", "E_W", True)
        if ("R1", "H0") in scored and ("R1", "H1") in scored:
            v0 = int((scored[("R1", "H0")][3] == 3).sum())
            v1 = int((scored[("R1", "H1")][3] == 3).sum())
            row["h_separates"] = v1 > v0
            resp = SC.response(scored[("R1", "H0")][2], scored[("R1", "H0")][3], scored[("R1", "H1")][2],
                               scored[("R1", "H1")][3], ref)
            row.update(response_determined=resp["determined"], response_new_above_W=resp["new_above_W"],
                       dMRI_new=resp["dMRI_new"], dMRI_W_rest=resp["dMRI_W_rest"])
        people[alias] = row
        if alias in cfg["sampling"]["aux_people"]:
            aux_rows += _score_aux(ctx, cfg, root, alias, item, coverage, ref, weights_sha, manifest_sha,
                                   directions, scored, pairing_rows)
        ctx.say(f"{alias} · chấm xong · h quan sát {h} · Δ {row.get('delta')}")
        del target, ref, scored
        gc.collect()
    main_complete = sum(len(r["R1_scored"]) for r in people.values()) == 2 * len(SC.ROSTER) and set(people) == set(
        SC.ROSTER)
    result = SC.decide(people, cfg, main_complete=main_complete, r0_complete=SC.r0_complete(people),
                       invalid_units=invalid)
    ctx.table(rows, "Bảng chấm đầy đủ · R1 và R0 · cùng mã chấm EXP041 · TRAIN (tham chiếu yếu)")
    ctx.table(list(people.values()), "Tổng hợp theo người · Δ = E_W(R1,H0) − E_W(R0,H0)")
    ctx.table(aux_rows, "Điều khiển phụ D_Y/D_X/D_L và seed 22/33 (yêu cầu giả định, không Dice với POST)")
    ctx.table(pairing_rows, "Ghép đúng so với tráo mask giữa seed cùng người/kịch bản")
    ctx.table([{"kiểm": k, "đạt": v} for k, v in result["checks"].items()], f"Quyết định đề xuất: {result['decision']}")
    if result["summary"]["missing"]:
        ctx.table([{"số đo": k, "thiếu ở": ", ".join(v), "n thiếu": len(v)}
                   for k, v in result["summary"]["missing"].items()],
                  "Số đo bắt buộc còn thiếu (quyết định chờ đủ mẫu số)")
    worst = max((r for r in people.values() if r.get("delta") is not None), key=lambda r: r["delta"], default=None)
    if worst:
        ctx.say(f"Ca loang tệ nhất theo Δ: {worst['alias']} (Δ {worst['delta']:.4f})")
    ctx.say(f"Δ chính {result['summary']['delta']} · lý do: {'; '.join(result['reasons']) or '—'}")
    path = ctx.phase_dir("score") / "score.json"
    CM.write_json(path, {"rows": rows, "people": people, "aux": aux_rows, "pairing": pairing_rows,
                         "decision": result, "invalid": invalid})
    ctx.publish("score", {"score.json": path}, note="R1 score", wait=True)
    return {"status": "DONE", "decision": result["decision"]}


def _score_aux(ctx, cfg, root, alias, item, coverage, ref, weights_sha, manifest_sha, directions, scored, pairing):
    from . import score as SC

    out = []
    images, labels = {}, {}
    if ("R1", "H1") in scored:
        images[11], labels[11] = scored[("R1", "H1")][2], scored[("R1", "H1")][3]
    h0_11 = scored.get(("R1", "H0"))
    for seed in cfg["sampling"]["aux_seeds"]:
        for scen in ("H0", "H1"):
            ident = unit_identity(weights_sha, manifest_sha, alias, scen, seed)
            try:
                data, _ = read_unit(unit_dir(root, alias, scen, seed), item, coverage, ident, cfg, scen, seed)
            except Exception as error:  # noqa: BLE001 - missing or damaged: listed with its reason
                out.append({"TRAIN": alias, "kịch bản": scen, "seed": seed,
                            "trạng thái": f"thiếu/hỏng ({type(error).__name__})"})
                continue
            m, why = _aux_valid(SC, data, ref)
            if why:
                out.append({"TRAIN": alias, "kịch bản": scen, "seed": int(seed), "trạng thái": f"vô hiệu ({why})"})
                continue
            out.append({"TRAIN": alias, "kịch bản": scen, "seed": int(seed), "E_W": m["E_W"], "ID3 mL": m["pred3_ml"],
                        "dice3": m["dice3"], "contrast3": m["contrast3"]})
            if scen == "H1":
                images[int(seed)], labels[int(seed)] = data["generated_mri"], data["generated_mask"]
    if len(images) >= 2:
        for r in SC.pairing_check(images, labels, ref):
            pairing.append({"TRAIN": alias, "kịch bản": "H1", **r})
    projections = {}
    for scen in ("D_Y", "D_X", "D_L"):
        ident = unit_identity(weights_sha, manifest_sha, alias, scen, 11)
        try:
            data, _ = read_unit(unit_dir(root, alias, scen, 11), item, coverage, ident, cfg, scen, 11)
        except Exception as error:  # noqa: BLE001 - missing or damaged: listed with its reason
            out.append({"TRAIN": alias, "kịch bản": scen, "seed": 11,
                        "trạng thái": f"thiếu/hỏng ({type(error).__name__})"})
            continue
        _, why = _aux_valid(SC, data, ref)
        if why:
            out.append({"TRAIN": alias, "kịch bản": scen, "seed": 11, "trạng thái": f"vô hiệu ({why})"})
            continue
        r = SC.scenario_reading(data["generated_mask"], data["generated_mri"],
                                h0_11[2] if h0_11 else ref["base"], ref, (1, 1, 1), directions)
        if r.get("projections_mm"):
            projections[scen] = r["projections_mm"]["+Y"] - r["projections_mm"]["-X"]
        out.append({"TRAIN": alias, "kịch bản": scen, "seed": 11, **{k: v for k, v in r.items()
                                                                       if k != "projections_mm"},
                    "chiếu +Y mm": (r["projections_mm"] or {}).get("+Y"),
                    "chiếu −X mm": (r["projections_mm"] or {}).get("-X")})
    if "D_Y" in projections and "D_X" in projections:
        out.append({"TRAIN": alias, "kịch bản": "D_Y − D_X", "seed": 11,
                    "chênh (Y − (−X)) khi đổi yêu cầu mm": projections["D_Y"] - projections["D_X"]})
    return out


def _aux_valid(SC, data, ref):
    """Readings of one auxiliary unit (seeds 22/33, D scenarios) and the reason it is invalid, if any: the same
    rules as a main unit (EXP041 refuses a wrong grid; nonfinite or changed outside F is invalid). An invalid
    auxiliary unit is listed in the auxiliary table only; it never enters the main decision."""
    try:
        m = SC.score_output(data["generated_mri"], data["generated_mask"], ref)
    except (ValueError, FloatingPointError) as error:
        return None, f"{type(error).__name__}: {CM.mask(str(error))[:80]}"
    if not m["finite"] or m["outside_F_max"] != 0:
        return None, "không hữu hạn hoặc đổi ngoài F"
    return m, None


TASKS = {"cache": task_cache, "profile": task_profile, "profile_sample": task_profile_sample, "train": task_train,
         "r0": task_r0, "sample": task_sample, "controls": task_controls, "score": task_score}


def dump(obj):
    return json.dumps(obj, default=float)
