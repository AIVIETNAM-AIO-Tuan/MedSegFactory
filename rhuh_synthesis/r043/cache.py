"""R1 per-case cache (card EXP043 §3.1, §3.4.1): latents and training targets, built once on the GPU, sealed once.

Physically separate packages, so the sampling path can be shown to be POST-free (sampling never opens target/):

  pre/<TR>.pt     band [lo, hi) of model-grid slices (F slices ± 1, clipped to the frame); on the band: z_B = s·mu(B),
                  z_PRE = s·mu(PRE), the six HR-cell maps (PRE ID1/ID2/ID3, K0, F, mean alpha), g; the B8 wall priors
                  of the PRE scenarios D_Y/D_X/D_L for the four control people
  pre/<TR>.npz    model-grid B, alpha, F, K0 on the F slices (decode composition and the training losses)
  pre/<TR>.json   frame, PRE lock (EXP022 and EXP029), K1 receipt, hashes
  bg/<h>x<w>.pt   z_bg = s·mu(E_mask(ID0 frame)) over the whole frame (one per latent shape)
  target/<TR>.pt  z*_image = z(X*) in g, z_B outside; z*_label = z(Y_local) in g, z_bg outside; the oracle detail prior
  target/<TR>.npz model-grid POST, Omega, W and ID3 on the F slices (losses and probes)
  target/<TR>.json h, oracle detail, the 26-connected ID3 pieces of the whole label with their slices inside F
  contexts_pre.pt / contexts_train.pt   frozen CLIP [77, 768] of the PRE-request prompts / the oracle detail prompts
  manifest.json   file SHA-256s, codec and CLIP identity, round trips, pilot reading, counts and the detail table

X* = POST in F and B outside; Y_local = Y_ref (0, 1 = W, 2, 3) in F and ID0 outside. Slices outside the band are never
read: every training centre and every sampled slice is an F slice, and its neighbours lie in the band (Z edges repeat).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from ..r12 import common as CM
from ..r12 import data as D
from . import codec as K
from . import condition as RCN
from . import config as RC

VERSION = "r043-cache-v1"


class Layout:
    def __init__(self, root):
        self.root = Path(root)

    def pre(self, alias, ext):
        return self.root / "pre" / f"{alias}.{ext}"

    def target(self, alias, ext):
        return self.root / "target" / f"{alias}.{ext}"

    def bg(self, latent_hw):
        return self.root / "bg" / f"{shape_key(latent_hw)}.pt"

    @property
    def contexts_pre(self):
        return self.root / "contexts_pre.pt"

    @property
    def contexts_train(self):
        return self.root / "contexts_train.pt"

    @property
    def manifest(self):
        return self.root / "manifest.json"

    def rel(self, path):
        return Path(path).relative_to(self.root).as_posix()

    def files(self):
        return sorted(self.rel(p) for p in self.root.rglob("*") if p.is_file() and not p.name.startswith("."))


def shape_key(latent_hw):
    return f"{int(latent_hw[0])}x{int(latent_hw[1])}"


# ------------------------------------------------------------------------------------------- texts ----

def pre_texts(cfg):
    return {name: RCN.prompts(RC.scenario_request(name, cfg), cfg) for name in RC.SCENARIOS}


def train_texts(details, cfg):
    """Oracle detail prompts of the positive TRAIN people (target builder output only)."""
    return {a: RCN.prompts(RCN.request_of_detail(d, 1, 1), cfg) for a, d in sorted(details.items()) if d}


def pack_contexts(embedded, groups):
    """{"texts": [...], "embeddings": [n, 77, 768], "groups": {name: [image index, label index]}}."""
    texts = list(dict.fromkeys(t for pair in groups.values() for t in pair))
    stack = torch.stack([embedded[t] for t in texts]).float().contiguous()
    return {"texts": texts, "embeddings": stack,
            "groups": {k: [texts.index(v[0]), texts.index(v[1])] for k, v in groups.items()}}


def context_pair(packed, name):
    i, j = packed["groups"][name]
    return packed["embeddings"][i], packed["embeddings"][j]


# ---------------------------------------------------------------------------------------- per case ----

def band_of(f_model):
    zs = np.flatnonzero(np.asarray(f_model, bool).any(axis=(1, 2)))
    CM.require(len(zs) > 0, "F is empty on the model grid")
    return max(int(zs[0]) - 1, 0), min(int(zs[-1]) + 2, f_model.shape[0]), [int(z) for z in zs]


def pre_package(codec, item, base, k1_rec, *, scaling, device, chunk, cfg, controls):
    """Latents, maps, g and the PRE scenario priors of one case (no POST byte is read here)."""
    from ..hybrid034 import bridge
    from ..k1_pre_scenario import Scenario
    from ..msf3d import conditions as cond

    frame = item.frame
    pre_in = cond.pre_scenario_inputs(item.case, item.geo3d, frame, Scenario("K0", 0))
    CM.require(np.array_equal(pre_in["F"], frame.to_model(item.F, False))
               and np.array_equal(pre_in["K"], frame.to_model(item.K0, False)), f"{item.alias}: PRE inputs differ")
    CM.require(not (pre_in["F"] & ~frame.inside_source()).any(), f"{item.alias}: F reaches the geometric padding")
    b_model = frame.to_model(np.asarray(base, np.float32), np.float32(0))
    lo, hi, f_slices = band_of(pre_in["F"])
    z_pre, lv_pre = K.encode(codec, pre_in["pre_image"], False, device, chunk, scaling)
    z_b, lv_b = K.encode(codec, b_model, False, device, chunk, scaling)
    maps = bridge._hr_maps(pre_in).float()
    g = RCN.g_of(maps)
    latent = [int(s) for s in z_pre.shape[1:]]
    allowed = [list(cfg["model"]["latent"]["small"]), list(cfg["model"]["latent"]["large"])]
    CM.require(latent in allowed, f"{item.alias}: latent grid {latent} is not one of {allowed}")
    CM.require([int(z) for z in np.flatnonzero(g.any(dim=(1, 2)).numpy())] == f_slices,
               f"{item.alias}: the slices of g and of F differ")
    tensors = {"band": torch.tensor([lo, hi]), "z_pre": z_pre[:, lo:hi].contiguous(),
               "z_b": z_b[:, lo:hi].contiguous(), "maps": maps[:, lo:hi].contiguous(), "g": g[lo:hi].contiguous()}
    priors = {}
    if item.alias in controls:
        for name in ("D_Y", "D_X", "D_L"):
            req = RC.scenario_request(name, cfg)
            field = RCN.prior(item.K0, item.F, frame.record(), latent, req, cfg)
            CM.require(not bool((field[~g] != 0).any()), f"{item.alias}: the {name} prior leaves g")
            tensors[f"prior_{name}"] = field[lo:hi].contiguous()
            priors[name] = {"sum": float(field.sum()), "max": float(field.max()), "cells": int((field > 0).sum())}
    arrays = {"slices": np.asarray(f_slices, np.int32), "B": b_model[f_slices], "alpha": pre_in["alpha"][f_slices],
              "F": pre_in["F"][f_slices], "K0": pre_in["K"][f_slices]}
    record = {"version": VERSION, "alias": item.alias, "frame": frame.record(), "latent": latent,
              "large": len(set(frame.shape_zyx)) > 1, "band": [lo, hi], "f_slices": f_slices,
              "lock": item.lock, "lock3d": item.geo3d.lock_sha256, "pre_record": item.record(), "k1": k1_rec,
              "g_cells": int(g.sum()), "k0_slice": int(np.argmax(pre_in["K"].sum(axis=(1, 2)))),
              "priors": priors, "logvar_mean": {"pre": lv_pre, "b": lv_b},
              "hashes": {**{k: CM.tensor_sha256(v) for k, v in tensors.items()},
                         **{f"npz_{k}": CM.array_sha256(v) for k, v in arrays.items()},
                         "maps_full": CM.tensor_sha256(maps), "pre_inputs": pre_in["hashes"]}}
    full = {"z_b": z_b, "z_pre": z_pre, "g": g, "b_model": b_model, "pre_in": pre_in}
    return tensors, arrays, record, full


def piece_slices(target, frame, f_model):
    """The 26-connected ID3 pieces of the whole label (§2: 14 pieces) with their model-grid slices inside F."""
    labels, count, sizes = D.components(target.expert == 3)
    labels_m = frame.to_model(labels.astype(np.int32), 0)
    rows = []
    for k in range(1, count + 1):
        m = (labels_m == k) & f_model
        zs = [int(z) for z in np.flatnonzero(m.any(axis=(1, 2)))]
        rows.append({"piece": k, "voxels": int(sizes[k - 1]), "in_F": int(m.sum()), "slices": zs,
                     "slice_voxels": [int(m[z].sum()) for z in zs]})
    return rows


def target_package(codec, item, target, full, z_bg, *, scaling, device, chunk, cfg):
    """X*, Y_local latents, the oracle detail prior and the model-grid loss targets (TARGET BUILDER ONLY)."""
    frame = item.frame
    f = item.F
    pre_in, g = full["pre_in"], full["g"]
    lo, hi, f_slices = band_of(pre_in["F"])
    x_star = np.where(f, target.post, np.asarray(full["base"], np.float32)).astype(np.float32)
    y_local = np.where(f, target.y_ref, 0).astype(np.uint8)
    z_x, lv_x = K.encode(codec, frame.to_model(x_star, np.float32(0)), False, device, chunk, scaling)
    z_y, lv_y = K.encode(codec, frame.to_model(y_local, 0), True, device, chunk, scaling)
    gb = g[None].expand_as(z_x)
    tensors = {"z_image": torch.where(gb, z_x, full["z_b"])[:, lo:hi].contiguous(),
               "z_label": torch.where(gb, z_y, z_bg)[:, lo:hi].contiguous()}
    if target.detail:
        req = RCN.request_of_detail(target.detail, 1, 1)
        field = RCN.prior(item.K0, item.F, frame.record(), list(z_x.shape[1:]), req, cfg)
        tensors["prior_detail"] = field[lo:hi].contiguous()
    omega_m = frame.to_model(target.omega, False)
    id3_m = frame.to_model((target.expert == 3) & target.omega, False)
    arrays = {"slices": np.asarray(f_slices, np.int32),
              "post": frame.to_model(target.post, np.float32(0))[f_slices], "omega": omega_m[f_slices],
              "W": frame.to_model(target.W, False)[f_slices], "id3": id3_m[f_slices]}
    pieces = piece_slices(target, frame, pre_in["F"])
    record = {"version": VERSION, "alias": item.alias, "h": int(target.h), "detail": target.detail,
              "pieces": pieces, "id3_slices": [int(z) for z in np.flatnonzero(id3_m.any(axis=(1, 2)))],
              "W_voxels": int(target.W.sum()), "omega_voxels": int(target.omega.sum()),
              "logvar_mean": {"x_star": lv_x, "y_local": lv_y},
              "latent_stats": {"image_g": _stats(z_x, g), "label_g": _stats(z_y, g)},
              "hashes": {**{k: CM.tensor_sha256(v) for k, v in tensors.items()},
                         **{f"npz_{k}": CM.array_sha256(v) for k, v in arrays.items()}},
              "source_sha256": target.source_sha256}
    return tensors, arrays, record, {"z_x": z_x, "z_y": z_y, "y_local": y_local}


def _stats(z, g):
    v = z[:, g]
    return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max())}


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = int(a.sum()) + int(b.sum())
    return None if s == 0 else 2.0 * int((a & b).sum()) / s


@torch.no_grad()
def roundtrips(codec, item, target, full, made, *, scaling, device, chunk):
    """Descriptive round trips on the F slices: B (compression of the background), X* and Y_local (§3.1)."""
    frame = item.frame
    hw = tuple(frame.shape_zyx[1:])
    zs = band_of(full["pre_in"]["F"])[2]
    f_s = full["pre_in"]["F"][zs]
    omega_s = frame.to_model(target.omega, False)[zs]
    img_b, ex_b = K.decode_slices(codec, full["z_b"][:, zs], hw, scaling, device, chunk, False)
    img_x, ex_x = K.decode_slices(codec, made["z_x"][:, zs], hw, scaling, device, chunk, False)
    ids_y, _ = K.decode_slices(codec, made["z_y"][:, zs], hw, scaling, device, chunk, True)
    b_s = full["b_model"][zs]
    post_s = frame.to_model(target.post, np.float32(0))[zs]
    y_s = frame.to_model(made["y_local"], 0)[zs]
    out = {"alias": item.alias,
           "B_mae_F": float(np.abs(img_b - b_s)[f_s].mean()), "B_out_of_range": ex_b["fraction"],
           "X_mae_omega": float(np.abs(img_x - post_s)[omega_s].mean()), "X_out_of_range": ex_x["fraction"]}
    for k in (1, 2, 3):
        out[f"Y_dice{k}_F"] = dice((ids_y == k) & f_s, (y_s == k) & f_s)
    labels, count = ndimage.label(y_s == 3, D.STRUCTURE26)
    lost = [int((labels == k).sum()) for k in range(1, count + 1) if not ((ids_y == 3) & (labels == k)).any()]
    edge = np.zeros_like(f_s)
    for i in range(len(zs)):
        edge[i] = f_s[i] & ~ndimage.binary_erosion(f_s[i], iterations=3)
    out.update(Y_lost_piece_voxels=lost, Y_edge_mismatch=int(((ids_y != y_s) & edge).sum()),
               Y_edge_voxels=int(edge.sum()), Y_ids_outside_F=int(((ids_y > 0) & ~f_s).sum()))
    return out


# --------------------------------------------------------------------------------------------- build ----

def build(ctx, cfg):
    """The cache task: PRE checks, K1 backgrounds, codec and cohort locks, latents, targets, round trips, the P1/N1
    pilot reading, CLIP contexts and the counts of §2.4 (a difference from the locked counts stops: another source)."""
    from ..native24 import cache as NC

    device = ctx.device
    scaling = float(cfg["diffusion"]["scaling"])
    chunk = int(cfg["model"]["codec_chunk"])
    layout = Layout(ctx.phase_dir("cache"))
    started = time.monotonic()
    ctx.say(f"Bộ đệm R1 · {layout.root} · thiết bị {device}")
    cohort = D.Cohort(ctx.home, cfg["data"])
    back = K.backend(ctx.repo, ctx.home, device)
    lock, roles = K.cohort_lock(back)
    codec, codec_rec = K.load_codec(ctx.repo, ctx.home, ctx.root, device, ctx.hf, cfg["parent"])
    K.check_codec_cohort(codec_rec, lock, roles, cohort.aliases)
    ctx.say(f"Codec HR_A1_TVERSKY 176 đã xác minh · state {codec_rec['state_sha256'][:12]} · FIT22 ∪ CHECK2 = TRAIN24")
    k1 = D.K1Backgrounds(ctx.home, ctx.root / "k1_cache", ctx.repo)
    builder = D.TargetBuilder(cohort)
    controls = set(cfg["sampling"]["aux_people"])
    manifest = {"version": VERSION, "tag": cfg["tag"], "code": ctx.extra.get("bundle_sha256", "unbundled"),
                "codec": {k: codec_rec[k] for k in ("state_sha256", "cohort")},
                "cohort_lock": lock["lock_sha256"], "roster": cohort.roster_record(), "cases": {}, "bg": {},
                "bg_records": {}, "scaling": scaling}
    rows, trips, details, sources, large = [], [], {}, {}, []
    z_bg_full = {}
    for i, alias in enumerate(cohort.aliases, 1):
        item = cohort.pre(alias, model_frame=True)
        frame_rec, lock3d = K.pre_frame(back, alias)
        CM.require(frame_rec == item.frame.record() and lock3d == item.geo3d.lock_sha256,
                   f"{alias}: the EXP029 model frame or 3-D PRE lock differs")
        base, coverage, k1_rec = k1.get(item, ctx.say)
        sources[alias] = D.r0_entry(item, base, coverage)
        shape = item.frame.shape_zyx
        key = shape_key(((shape[1] + 2) // 3, (shape[2] + 2) // 3))
        if key not in z_bg_full:
            z, rec = K.background(codec, shape, scaling, device, chunk)
            z_bg_full[key] = z
            manifest["bg"][key] = CM.save_pt(layout.root / "bg" / f"{key}.pt", {"z_bg": z})
            manifest["bg_records"][key] = rec
        tensors, arrays, pre_rec, full = pre_package(codec, item, base, k1_rec, scaling=scaling, device=device,
                                                     chunk=chunk, cfg=cfg, controls=controls)
        CM.require(shape_key(pre_rec["latent"][1:]) == key, f"{alias}: latent grid and z_bg key differ")
        full["base"] = base
        if pre_rec["large"]:
            large.append(alias)
        files = {"pre_pt": CM.save_pt(layout.pre(alias, "pt"), tensors),
                 "pre_npz": CM.save_npz(layout.pre(alias, "npz"), arrays),
                 "pre_json": CM.file_sha256(CM.write_json(layout.pre(alias, "json"), pre_rec))}
        # POST is opened only from here on, by the target builder.
        target = builder.build(item)
        t_tensors, t_arrays, t_rec, made = target_package(codec, item, target, full, z_bg_full[key], scaling=scaling,
                                                          device=device, chunk=chunk, cfg=cfg)
        files.update(target_pt=CM.save_pt(layout.target(alias, "pt"), t_tensors),
                     target_npz=CM.save_npz(layout.target(alias, "npz"), t_arrays),
                     target_json=CM.file_sha256(CM.write_json(layout.target(alias, "json"), t_rec)))
        trips.append(roundtrips(codec, item, target, full, made, scaling=scaling, device=device, chunk=chunk))
        details[alias] = target.detail
        row = D.target_row(item, target)
        rows.append(row)
        manifest["cases"][alias] = {"files": files, "h": int(target.h), "large": pre_rec["large"],
                                    "latent": pre_rec["latent"], "band": pre_rec["band"],
                                    "f_slices": len(pre_rec["f_slices"]), "k1_attempt": k1_rec["attempt"],
                                    "k1_gpu": k1_rec["gpu"]}
        ctx.say(f"{i}/24 {alias} · {'lớn' if pre_rec['large'] else 'nhỏ'} {pre_rec['latent']} · F {row['F']} voxel · "
                f"{len(pre_rec['f_slices'])} lát F · h {target.h} · W {row['W']} · ID3 trong F {row['id3_in_F']} · "
                f"{(time.monotonic() - started) / 60:.1f} phút")
        del item, target, full, made, tensors, t_tensors, base, coverage
    tot = D.totals(rows)
    diff = D.baseline_differences(tot, large)
    ctx.table(rows, "Kiểm dữ liệu TRAIN24 (§2.4) · từng người")
    described = D.describe_differences(diff, rows, cfg["data"]["positive"])
    ctx.table(described or [{"mục": "mọi mốc", "khóa": "khớp", "đo": "khớp", "alias liên quan": "—"}],
              "So với mốc đã khóa (§2.4)")
    CM.require(not diff, "TRAIN24 counts differ from the locked §2.4 counts (another source or code path; stop before "
                         "any learning): " + "; ".join(f"{r['mục']}: khóa {r['khóa']}, đo {r['đo']} ({r['alias liên quan']})"
                                                       for r in described))
    positive = sorted(a for a in details if details[a])
    CM.require(positive == sorted(cfg["data"]["positive"]),
               f"The positive people differ from the lock: missing {sorted(set(cfg['data']['positive']) - set(positive))}"
               f", extra {sorted(set(positive) - set(cfg['data']['positive']))}")
    ctx.table(trips, "Round-trip codec trên lát F (mô tả, không chọn codec theo điểm)")
    pilot = []
    for alias, history in sorted(cfg["data"]["history_alias"].items()):
        pilot.append(NC.roundtrip_pilot(back, codec, alias, history, device=device, chunk=chunk,
                                        rule=cfg["parent"]["capacity"], reference=cfg["parent"]["codec_reference"]))
    ctx.table([{k: v for k, v in r.items() if k != "landmarks"} for r in pilot], "P1/N1 nhãn gốc qua codec")
    # Card §3.1: the codec, its head and the grid are already verified by SHA-256 (``load_codec``, PRE lock), so a
    # deviation of the round-trip numbers is a diagnostic warning, not an integrity stop.
    warnings = [w for r in pilot for w in (*r["stop"], *r["flags"])]
    for w in warnings:
        ctx.say(f"CẢNH BÁO chẩn đoán round-trip (codec và nguồn đã xác minh SHA-256, không dừng): {w}")
    table = detail_table(details)
    ctx.table(table, "Bảng tần suất tổ hợp chi tiết TRAIN (khóa trước học, oracle)")
    texts_pre = pre_texts(cfg)
    texts_train = train_texts(details, cfg)
    all_texts = [t for pair in (*texts_pre.values(), *texts_train.values()) for t in pair]
    embedded, clip_rec = K.clip_contexts(back, all_texts)
    rows_tok = clip_rec["tokens"]["rows"]
    CM.require(all(a != b for a, b in texts_pre.values()), "Image and label prompts must differ")
    CM.require(rows_tok[texts_pre["H0"][0]]["ids"] != rows_tok[texts_pre["H1"][0]]["ids"]
               and rows_tok[texts_pre["H0"][1]]["ids"] != rows_tok[texts_pre["H1"][1]]["ids"],
               "CLIP token IDs do not distinguish h")
    packed_pre = pack_contexts(embedded, texts_pre)
    packed_train = pack_contexts(embedded, {"H0": texts_pre["H0"], "H1": texts_pre["H1"],
                                            **{f"detail_{a}": v for a, v in texts_train.items()}})
    manifest["contexts_pre"] = CM.save_pt(layout.contexts_pre, packed_pre)
    manifest["contexts_train"] = CM.save_pt(layout.contexts_train, packed_train)
    manifest["clip"] = {k: clip_rec[k] for k in ("repo", "revision", "licence", "files")}
    manifest["tokens"] = clip_rec["tokens"]
    manifest.update(totals=tot, large=sorted(large), roundtrips=trips, pilot=pilot, pilot_warnings=warnings,
                    detail_table=table,
                    r0_source=D.r0_source(cohort.roster_record(), sources), r0_sources=sources,
                    minutes=(time.monotonic() - started) / 60)
    CM.write_json(layout.manifest, manifest)
    ctx.say(f"Bộ đệm xong sau {(time.monotonic() - started) / 60:.1f} phút · {len(layout.files())} tệp")
    return layout, manifest


def detail_table(details):
    """Counts of (count bin, size bin, direction) among the TRAIN positives (§3.3), oracle and descriptive."""
    combos = {}
    for alias, d in sorted(details.items()):
        if not d:
            continue
        key = (d["count_code"], d["size_rep_mm"], RC.direction_code(d["direction_zyx"]))
        combos.setdefault(key, []).append({"alias": alias, "diameter_mm": round(d["largest_diameter_mm"], 2)})
    return [{"count_code": k[0], "size_rep_mm": k[1], "direction": k[2], "people": len(v),
             "diameters_mm": [x["diameter_mm"] for x in v], "aliases": [x["alias"] for x in v]}
            for k, v in sorted(combos.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))]


# ------------------------------------------------------------------------------------------- loaders ----

class Person:
    """One person's PRE-side cache in memory (CPU tensors on the band; absolute model-grid z everywhere)."""

    def __init__(self, layout, alias, manifest):
        entry = manifest["cases"][alias]["files"]
        t = CM.load_pt(layout.pre(alias, "pt"), entry["pre_pt"], mmap=False)
        self.record = CM.read_json(layout.pre(alias, "json"))
        CM.require(self.record["alias"] == alias and CM.file_sha256(layout.pre(alias, "json")) == entry["pre_json"],
                   f"PRE package of {alias} differs from the manifest")
        self.arrays = CM.load_npz(layout.pre(alias, "npz"), entry["pre_npz"])
        self.alias = alias
        self.lo, self.hi = (int(v) for v in t["band"])
        self.depth = int(self.record["frame"]["shape_zyx"][0])
        self.hw = tuple(int(v) for v in self.record["frame"]["shape_zyx"][1:])
        self.latent_hw = tuple(int(v) for v in self.record["latent"][1:])
        self.f_slices = [int(z) for z in self.record["f_slices"]]
        self.z_pre, self.z_b, self.maps, self.g = t["z_pre"], t["z_b"], t["maps"], t["g"].bool()
        self.priors = {k[len("prior_"):]: v for k, v in t.items() if k.startswith("prior_")}
        bg = CM.load_pt(layout.bg(self.latent_hw), manifest["bg"][shape_key(self.latent_hw)], mmap=False)["z_bg"]
        CM.require(tuple(bg.shape[1:]) == (self.depth, *self.latent_hw), f"{alias}: z_bg grid differs")
        self.z_bg = bg[:, self.lo:self.hi].contiguous()
        self.row_of = {int(z): i for i, z in enumerate(self.arrays["slices"])}
        CM.require(list(self.row_of) == self.f_slices, f"{alias}: F-slice arrays and the record differ")

    @property
    def large(self):
        return bool(self.record["large"])

    def index(self, z):
        """Band index of absolute slice z with the Z edge repeated."""
        z = min(max(int(z), 0), self.depth - 1)
        CM.require(self.lo <= z < self.hi, f"{self.alias}: slice {z} is outside the cached band")
        return z - self.lo

    def zero_prior(self):
        return torch.zeros(self.g.shape, dtype=torch.float32)


def load_targets(layout, alias, manifest):
    """The training target of one person (training and probes only; never called by sampling)."""
    entry = manifest["cases"][alias]["files"]
    t = CM.load_pt(layout.target(alias, "pt"), entry["target_pt"], mmap=False)
    arrays = CM.load_npz(layout.target(alias, "npz"), entry["target_npz"])
    rec = CM.read_json(layout.target(alias, "json"))
    CM.require(rec["alias"] == alias and CM.file_sha256(layout.target(alias, "json")) == entry["target_json"],
               f"TARGET package of {alias} differs from the manifest")
    return t, arrays, rec


def load_contexts(layout, manifest, which):
    path = layout.contexts_pre if which == "pre" else layout.contexts_train
    return CM.load_pt(path, manifest[f"contexts_{which}"], mmap=False)


def verify(layout, manifest, *, targets=True):
    """Every file named by the manifest exists with its SHA-256 (no mtime trust)."""
    for alias, case in manifest["cases"].items():
        for key, digest in case["files"].items():
            kind, ext = key.split("_")
            if kind == "target" and not targets:
                continue
            path = layout.pre(alias, ext) if kind == "pre" else layout.target(alias, ext)
            CM.require(path.is_file() and CM.file_sha256(path) == digest, f"Cache file {layout.rel(path)} differs")
    for key, digest in manifest["bg"].items():
        CM.require(CM.file_sha256(layout.root / "bg" / f"{key}.pt") == digest, f"z_bg {key} differs")
    CM.require(CM.file_sha256(layout.contexts_pre) == manifest["contexts_pre"], "CLIP contexts (PRE) differ")
    if targets:
        CM.require(CM.file_sha256(layout.contexts_train) == manifest["contexts_train"], "CLIP contexts (train) differ")
    return True


def sealed_files(manifest, *, targets=True):
    """Relative names of the cache files (the manifest last) for hydration and publication."""
    out = []
    for alias, case in manifest["cases"].items():
        for key in case["files"]:
            kind, ext = key.split("_")
            if kind == "target" and not targets:
                continue
            out.append(f"{kind}/{alias}.{ext}")
    out += [f"bg/{k}.pt" for k in manifest["bg"]] + ["contexts_pre.pt"] + (["contexts_train.pt"] if targets else [])
    return out + ["manifest.json"]
