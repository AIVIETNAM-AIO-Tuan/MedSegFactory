"""Per-case cache packages of B6/B7 (contract §2.3, §3.1.3-§3.1.5, §3.3; cards B6.6a.2 and B7.6a.2).

Four physically separate packages per TRAIN alias, never one pickle:

  pre/<TR>.pt + .npz + .json   PRE only: zPRE = s mu(PRE), the six K0 maps, source-grid PRE, A, F, alpha, K0, PRE label,
                                affine, frame and level. ``pre24`` reads nothing else (``load_pre``).
  observed/<TR>.pt              the oracle condition: the pooled K_obs channel and h_obs (observed_train, oracle24)
  target/<TR>.pt                unscaled mu/logvar of the filled POST image and of Y_local (training and D1 only)
  reference/<TR>.npz + .json    the scorer's source-grid arrays (POST, Y_ref, V, M, W, K_obs) and per-piece table

plus ``bg/<D>x<H>x<W>.pt`` (z_bg = s mu(E_mask(ID0 frame)) per shape), ``contexts.pt`` (frozen CLIP) and two manifests:
``manifest.json`` (all packages) and ``pre_manifest.json`` (PRE, bg and contexts only). Tensors are written with
``torch.save`` and read with ``weights_only=True`` and ``mmap=True``; arrays with ``allow_pickle=False``.

C_obs = cat(zPRE, ID1, ID2, ID3, K_obs, F, alpha) equals ``condition_stack(s mu, _hr_maps(observed_inputs))``; the
builder checks this exactly. Y_local = Y_ref inside F, ID0 outside; Y_ref is never rewritten.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from .. import k1_joint_refine_metrics as KM
from ..hybrid034 import bridge
from ..k1_pre_scenario import Scenario
from ..msf3d import conditions as cond
from ..msf3d import metrics as MX
from ..msf3d import vae031_grid as grid
from ..msf3d.vae031_model import _read_rgb
from . import config as C
from . import scope

VERSION = "native24-cache-v2"  # v2: logvar digests per case; one shared cache for both arms (no tag)
PRE_TENSORS = ("z_pre", "maps_pre")
PRE_ARRAYS = ("pre", "A", "F", "alpha", "K0", "pre_label", "affine")
OBS_TENSORS = ("k_obs",)
TARGET_TENSORS = ("image_mean", "image_logvar", "label_mean", "label_logvar")
REF_ARRAYS = ("post", "label", "valid", "unknown", "K_obs")
CONTEXT_KEYS = ("empty", "image_0", "label_0", "image_1", "label_1")
K_CHANNEL = 3  # index of K inside the six maps (ID1, ID2, ID3, K, F, alpha)


class CacheError(RuntimeError):
    """A cache package that is missing, damaged, built from another source or read by the wrong path."""


def require(test, message):
    if not test:
        raise CacheError(message)


# --------------------------------------------------------------------------------------------- files ----

def file_sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            h.update(block)
    return h.hexdigest()


def array_sha256(array):
    """Dtype, shape, byte order and bytes of one array (contract §2: no hash of a whole cohort file only)."""
    a = np.ascontiguousarray(np.asarray(array))
    h = hashlib.sha256(f"{a.dtype.str}|{list(a.shape)}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def tensor_sha256(t):
    return array_sha256(t.detach().cpu().contiguous().numpy())


def _atomic(path, write):
    """Local disk only: write a temp file, flush and fsync, check size and SHA-256, rename. Never on the Drive mount."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    size = tmp.stat().st_size
    digest = file_sha256(tmp)
    require(size > 0, f"Empty cache file {path.name}")
    os.replace(tmp, path)
    require(path.stat().st_size == size and file_sha256(path) == digest, f"Cache readback differs for {path.name}")
    return digest


def save_pt(path, obj):
    return _atomic(path, lambda f: torch.save(obj, f))


def save_npz(path, arrays):
    return _atomic(path, lambda f: np.savez_compressed(f, **arrays))


def save_json(path, obj):
    text = C.canonical(obj)
    _no_patient_id(text.decode(), Path(path).name)
    return _atomic(path, lambda f: f.write(text))


def _no_patient_id(text, where):
    if re.search(r"RHUH-\d+", text, re.IGNORECASE):
        raise CacheError(f"{where}: a source patient ID would be written; packages carry TR aliases only")


def load_pt(path, expected=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Missing cache file {path.name}")
    if expected is not None:
        require(file_sha256(path) == expected, f"Cache file {path.name} differs from its manifest")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def load_npz(path, expected=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Missing cache file {path.name}")
    if expected is not None:
        require(file_sha256(path) == expected, f"Cache file {path.name} differs from its manifest")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def load_json(path, expected=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Missing cache file {path.name}")
    data = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(data).hexdigest() == expected, f"Cache file {path.name} differs from its manifest")
    return json.loads(data)


class Layout:
    """File names of a local copy of the shared TRAIN24 cache (``LOCAL/<tag>/cache``; one sealed copy on Drive)."""

    def __init__(self, root):
        self.root = Path(root)

    def pre(self, alias, ext):
        return self.root / "pre" / f"{C.safe_name(alias)}.{ext}"

    def observed(self, alias):
        return self.root / "observed" / f"{C.safe_name(alias)}.pt"

    def target(self, alias):
        return self.root / "target" / f"{C.safe_name(alias)}.pt"

    def reference(self, alias, ext):
        return self.root / "reference" / f"{C.safe_name(alias)}.{ext}"

    def bg(self, shape):
        return self.root / "bg" / f"{'x'.join(str(int(s)) for s in shape)}.pt"

    @property
    def contexts(self):
        return self.root / "contexts.pt"

    @property
    def manifest(self):
        return self.root / "manifest.json"

    @property
    def pre_manifest(self):
        return self.root / "pre_manifest.json"

    def files(self):
        """Every regular file under the cache, relative POSIX names (for publishing)."""
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()
                      and not p.name.startswith("."))


# ------------------------------------------------------------------------------------------ contexts ----

def pack_contexts(contexts):
    out = {"empty": contexts["empty"]}
    for h in (0, 1):
        out[f"image_{h}"], out[f"label_{h}"] = contexts["image", h], contexts["label", h]
    for k, v in out.items():
        require(v.ndim == 2 and v.shape[0] == cond.TOKENS and torch.isfinite(v).all(), f"Invalid CLIP context {k}")
    return {k: v.detach().float().cpu().contiguous() for k, v in out.items()}


def unpack_contexts(packed):
    require(set(packed) == set(CONTEXT_KEYS), "CLIP context file has other keys")
    out = {"empty": packed["empty"]}
    for h in (0, 1):
        out["image", h], out["label", h] = packed[f"image_{h}"], packed[f"label_{h}"]
    return out


# ---------------------------------------------------------------------------------------- codec I/O ----

def _decode_rows(codec, mean, frame, device, chunk, is_mask):
    """Decode an unscaled [4, D, h, w] posterior mode slice by slice; source-grid IDs or image (float32)."""
    depth, height, width = frame.shape_zyx
    out = np.empty(frame.shape_zyx, np.uint8 if is_mask else np.float32)
    for start in range(0, depth, chunk):
        stop = min(start + chunk, depth)
        z = mean[:, start:stop].transpose(0, 1).contiguous().to(device, torch.float32)
        raw = codec.decode(z)
        require(raw.shape[:2] == (stop - start, 3) and torch.isfinite(raw).all(),
                f"Invalid HR decode at slices [{start}, {stop})")
        back = grid.ids_back if is_mask else grid.image_back
        out[start:stop] = back(_read_rgb(raw, is_mask), (height, width)).cpu().numpy()
    return frame.to_source(out, 0)


def background(codec, shape_zyx, scaling, device, chunk):
    """z_bg for one model-frame shape and its round trip: the empty frame must decode to ID0 everywhere."""
    empty = np.zeros(tuple(int(s) for s in shape_zyx), np.uint8)
    mean, logvar = bridge._moments(codec, empty, True, chunk, device)
    depth, height, width = empty.shape
    ids = np.empty(empty.shape, np.uint8)
    for start in range(0, depth, chunk):
        stop = min(start + chunk, depth)
        raw = codec.decode(mean[:, start:stop].transpose(0, 1).contiguous().to(device, torch.float32))
        ids[start:stop] = grid.ids_back(_read_rgb(raw, True), (height, width)).cpu().numpy()
    false = {str(k): int((ids == k).sum()) for k in (1, 2, 3)}
    record = {"shape_zyx": list(empty.shape), "latent": list(mean.shape), "false_ids": false,
              "z_bg_sha256": tensor_sha256(scaling * mean), "logvar_mean": float(logvar.mean())}
    return (scaling * mean).float().contiguous(), record


def check_background(records):
    bad = {k: r["false_ids"] for k, r in records.items() if any(r["false_ids"].values())}
    if bad:
        raise CacheError(f"BACKGROUND_CODE_INVALID: the empty frame decodes to non-zero IDs {bad}; stop")


# ------------------------------------------------------------------------------------------- pieces ----

def piece_table(label, valid, f_mask):
    """The original 26-connected ID 3 pieces before cutting to V, with their voxels in V, in F and in Omega."""
    masks, sizes = MX.piece_masks(label)
    omega = np.asarray(f_mask, bool) & np.asarray(valid, bool)
    rows = []
    for k, (m, n) in enumerate(zip(masks, sizes), 1):
        rows.append({"piece": k, "voxels": int(n), "in_V": int((m & valid).sum()), "in_F": int((m & f_mask).sum()),
                     "in_omega": int((m & omega).sum()), "complete_in_F": bool(not (m & ~f_mask).any()),
                     "bbox": [[int(s.start), int(s.stop)] for s in ndimage.find_objects(m.astype(np.uint8))[0]]})
    return rows


# --------------------------------------------------------------------------------------------- build ----

def _f_limited(ids, f_mask):
    ids = np.asarray(ids, np.uint8)
    return np.where(np.asarray(f_mask, bool), ids, 0).astype(np.uint8)


@torch.no_grad()
def build_case(backend, codec, alias, *, scaling, device, chunk, history, say=print):
    """Every package of one TRAIN alias from the locked pipeline case; returns the payloads and a summary."""
    locked, targets = backend.pipeline._case(alias)
    obs = cond.observed_inputs(cond.CaseRefs(locked.pre_case, locked.geometry, targets))
    require(obs["path"] == "observed_train" and obs["oracle"], f"{alias}: expected an observed TRAIN case")
    frame = locked.geometry.frame
    pre_in = cond.pre_scenario_inputs(locked.pre_case, locked.geometry, frame, Scenario("K0", 0))
    for key in ("pre_image", "pre_label", "F", "alpha"):
        require(obs["hashes"][key] == pre_in["hashes"][key], f"{alias}: PRE {key} differs between the two paths")
    say(f"cache {alias} | PRE {tuple(pre_in['pre_image'].shape)}")
    mean, _ = bridge._moments(codec, pre_in["pre_image"], False, chunk, device)
    z_pre = (scaling * mean).float().contiguous()
    maps_pre = bridge._hr_maps(pre_in).float().contiguous()
    maps_obs = bridge._hr_maps(obs).float().contiguous()
    keep = [0, 1, 2, 4, 5]
    require(torch.equal(maps_obs[keep], maps_pre[keep]), f"{alias}: PRE maps differ between the two paths")
    k_obs = maps_obs[K_CHANNEL:K_CHANNEL + 1].contiguous()
    condition = torch.cat([z_pre, maps_pre[:K_CHANNEL], k_obs, maps_pre[K_CHANNEL + 1:]])
    require(torch.equal(condition, cond.condition_stack(scaling * mean, maps_obs).float()),
            f"{alias}: C_obs differs from condition_stack(s mu, maps)")
    require(bool(scope.g_of(condition).any()), f"{alias}: F/g is empty on the latent grid")
    say(f"cache {alias} | POST target and Y_local")
    image_mean, image_logvar = bridge._moments(codec, obs["target_image"], False, chunk, device)
    y_local = _f_limited(obs["target_ids"], obs["F"])
    label_mean, label_logvar = bridge._moments(codec, y_local, True, chunk, device)
    ref = backend.reference(alias)
    require(ref["tr_alias"] == alias, f"{alias}: the reference belongs to {ref['tr_alias']}")
    label, valid, f_src = np.asarray(ref["label"], np.uint8), np.asarray(ref["valid"], bool), np.asarray(ref["F"], bool)
    pieces = piece_table(label, valid, f_src)
    roi = None
    if history != alias:
        pilot = backend.reference(history)
        require(pilot["tr_alias"] == alias, f"{history} is not {alias}")
        roi = pilot["roi"]
    level = {k: float(v) for k, v in ref["level"].items()}
    pre_npz = {"pre": np.asarray(ref["pre"], np.float32), "A": np.asarray(ref["A"], bool), "F": f_src,
               "alpha": np.asarray(ref["alpha"], np.float32), "K0": np.asarray(ref["K0"], bool),
               "pre_label": np.asarray(locked.pre_case.pre_label, np.uint8),
               "affine": np.asarray(ref["affine"], np.float64)}
    require(pre_npz["pre_label"].shape == f_src.shape, f"{alias}: PRE label grid differs")
    pre_json = {"version": VERSION, "alias": alias, "history_alias": history, "frame": frame.record(),
                "lock": locked.geometry.lock_sha256, "level": level, "spacing": [float(s) for s in ref["spacing"]],
                "latent_shape": list(z_pre.shape[1:]), "maps_sha256": tensor_sha256(maps_pre),
                "z_pre_sha256": tensor_sha256(z_pre), "arrays": {k: array_sha256(v) for k, v in pre_npz.items()},
                "condition_kind": "pre_scenario K0 maps; h comes from the declared scenario"}
    ref_npz = {k: np.asarray(ref[k], np.uint8 if k == "label" else np.float32 if k == "post" else bool)
               for k in REF_ARRAYS}
    if ref["W"] is not None:
        ref_npz["W"] = np.asarray(ref["W"], bool)
    h = int(obs["h"])
    require(h == int(bool(ref["positive"])) == int((label == 3).any()), f"{alias}: h_obs and the POST label disagree")
    ref_json = {"version": VERSION, "alias": alias, "history_alias": history, "positive": bool(ref["positive"]),
                "status": ref["status"], "roi": roi, "W": ref["W"] is not None, "pieces": pieces,
                "arrays": {k: array_sha256(v) for k, v in ref_npz.items()},
                "omega_voxels": int((f_src & valid).sum()), "F_voxels": int(f_src.sum()),
                "A_voxels": int(np.asarray(ref["A"], bool).sum()), "unknown_voxels": int(ref_npz["unknown"].sum()),
                "W_voxels": int(ref_npz["W"].sum()) if "W" in ref_npz else 0,
                "W_in_F": int((ref_npz["W"] & f_src).sum()) if "W" in ref_npz else 0,
                "id2_valid_outside_F": int(((label == 2) & valid & ~f_src).sum()),
                "id3_voxels": int((label == 3).sum()), "id3_in_V": int(((label == 3) & valid).sum()),
                "unknown_meets_F": bool((ref_npz["unknown"] & f_src).any())}
    require(not ref_json["unknown_meets_F"], f"{alias}: the filled set M meets F; stop the data check")
    packages = {
        "pre_pt": {"alias": alias, "z_pre": z_pre, "maps_pre": maps_pre},
        "pre_npz": pre_npz, "pre_json": pre_json,
        "observed": {"alias": alias, "k_obs": k_obs, "h": torch.tensor(h, dtype=torch.int64)},
        "target": {"alias": alias, "image_mean": image_mean.float().contiguous(),
                   "image_logvar": image_logvar.float().contiguous(), "label_mean": label_mean.float().contiguous(),
                   "label_logvar": label_logvar.float().contiguous()},
        "reference_npz": ref_npz, "reference_json": ref_json,
    }
    source = C.sha256_of({"pre_arrays": pre_json["arrays"], "ref_arrays": ref_json["arrays"], "pieces": pieces,
                          "lock": locked.geometry.lock_sha256, "level": level, "spacing": pre_json["spacing"],
                          "frame": pre_json["frame"], "y_local": array_sha256(y_local)})
    summary = {"alias": alias, "h": h, "large": len(set(frame.shape_zyx)) > 1, "source_sha256": source,
               "shape_zyx": list(frame.shape_zyx), "latent": list(z_pre.shape[1:]), "pieces": len(pieces),
               "g_cells": int(scope.g_of(condition).sum()), "condition_sha256": tensor_sha256(condition),
               "y_local_sha256": array_sha256(y_local), "image_mean_sha256": tensor_sha256(image_mean),
               "image_logvar_sha256": tensor_sha256(image_logvar), "label_mean_sha256": tensor_sha256(label_mean),
               "label_logvar_sha256": tensor_sha256(label_logvar), **{k: ref_json[k] for k in (
                   "omega_voxels", "F_voxels", "A_voxels", "unknown_voxels", "W_voxels", "W_in_F",
                   "id2_valid_outside_F", "id3_voxels", "id3_in_V")}}
    return packages, summary


def write_case(layout, alias, packages):
    """Write the packages of one alias; returns their file digests (manifest entry)."""
    return {"pre": {"pt": save_pt(layout.pre(alias, "pt"), packages["pre_pt"]),
                    "npz": save_npz(layout.pre(alias, "npz"), packages["pre_npz"]),
                    "json": save_json(layout.pre(alias, "json"), packages["pre_json"])},
            "observed": save_pt(layout.observed(alias), packages["observed"]),
            "target": save_pt(layout.target(alias), packages["target"]),
            "reference": {"npz": save_npz(layout.reference(alias, "npz"), packages["reference_npz"]),
                          "json": save_json(layout.reference(alias, "json"), packages["reference_json"])}}


# --------------------------------------------------------------------------------------- round trips ----

@torch.no_grad()
def roundtrip_targets(codec, packages, frame, device, chunk):
    """F-limited round trip of one case (descriptive): decode mu of Y_local and compare with Y_ref inside Omega."""
    ids = _decode_rows(codec, packages["target"]["label_mean"], frame, device, chunk, True)
    ref = packages["reference_npz"]
    f_src, valid, label = packages["pre_npz"]["F"], ref["valid"], ref["label"]
    omega = f_src & valid
    scored = np.where(f_src, ids, 0)
    dice = {str(k): KM.dice((scored == k) & omega, (label == k) & omega) for k in (1, 2, 3)}
    masks, _ = MX.piece_masks(label)
    rows, _, count = KM.match_components([m & omega for m in masks], (scored == 3) & omega)
    lost = [k + 1 for k, r in enumerate(rows) if (masks[k] & omega).any() and r["recall"] == 0]
    band = (packages["pre_npz"]["alpha"] > 0) & (packages["pre_npz"]["alpha"] < 1) & valid
    return {"dice_omega": dice, "lost_pieces": lost, "generated_components": int(count),
            "ids_outside_F": {str(k): int(((ids == k) & ~f_src).sum()) for k in (1, 2, 3)},
            "band_mismatch_voxels": int(((scored != np.where(f_src, label, 0)) & band).sum()),
            "band_voxels": int(band.sum())}


@torch.no_grad()
def roundtrip_pilot(backend, codec, alias, history, *, device, chunk, rule, reference):
    """EXP034's check on the original (uncut) labels: P1 ID3 Dice and the 3/41 pieces, N1 without false ID3."""
    locked, targets = backend.pipeline._case(alias)
    obs = cond.observed_inputs(cond.CaseRefs(locked.pre_case, locked.geometry, targets))
    frame = locked.geometry.frame
    ref = backend.reference(history)
    label_mean, _ = bridge._moments(codec, obs["target_ids"], True, chunk, device)
    image_mean, _ = bridge._moments(codec, obs["target_image"], False, chunk, device)
    ids = _decode_rows(codec, label_mean, frame, device, chunk, True)
    image = _decode_rows(codec, image_mean, frame, device, chunk, False)
    label, valid = np.asarray(ref["label"]), np.asarray(ref["valid"], bool)
    unknown = np.asarray(ref["unknown"], bool)
    out = {"alias": alias, "history_alias": history, "dice_id3_valid": KM.dice((ids == 3) & valid, (label == 3) & valid),
           "id3_voxels": int((ids == 3).sum()), "false_id3": int(((ids == 3) & (label != 3) & ~unknown).sum())}
    stop, flags = [], []
    if history == "P1":
        landmarks = MX.landmark_pieces(label, ref["roi"])
        reading = MX.landmark_reading(landmarks, label, ids, image, np.asarray(ref["post"], np.float32), valid,
                                      ref["spacing"], rule, unknown=unknown)
        out["landmarks"] = reading
        for size in reference["P1_landmarks"]:
            piece = reading.get("pieces", {}).get(str(size))
            if reading["status"] != "IDENTIFIED" or piece is None or not piece["label_pass"]:
                stop.append(f"P1 loses the {size}-voxel piece in the codec round trip")
        d = out["dice_id3_valid"]
        if d is None or abs(d - reference["P1_id3_dice"]) > reference["dice_tolerance"]:
            flags.append(f"P1 ID3 Dice {d} differs from EXP034 {reference['P1_id3_dice']} by more than "
                         f"{reference['dice_tolerance']} (recorded, not a stop)")
    elif history == "N1" and out["false_id3"] > reference["N1_false_id3"]:
        stop.append(f"N1 gains {out['false_id3']} false ID3 voxels in the codec round trip")
    out.update(stop=stop, flags=flags)
    return out


# ------------------------------------------------------------------------------------------- loaders ----

def _check_case_alias(payload, alias, kind):
    require(payload.get("alias") == alias, f"{kind} package of {alias} holds {payload.get('alias')}")


def load_training(layout, alias, manifest):
    """The training/D1 view of one alias: C_obs, the target posteriors, z_bg and h_obs (CPU, mmap)."""
    entry = manifest["cases"][alias]
    pre = load_pt(layout.pre(alias, "pt"))
    obs = load_pt(layout.observed(alias))
    target = load_pt(layout.target(alias))
    for payload, kind in ((pre, "pre"), (obs, "observed"), (target, "target")):
        _check_case_alias(payload, alias, kind)
    maps = pre["maps_pre"]
    condition = torch.cat([pre["z_pre"], maps[:K_CHANNEL], obs["k_obs"], maps[K_CHANNEL + 1:]])
    shape = tuple(condition.shape[1:])
    z_bg = load_pt(layout.bg(shape))["z_bg"]
    require(tuple(z_bg.shape) == (4, *shape), f"{alias}: z_bg shape differs")
    require(list(shape) == entry["latent"], f"{alias}: latent grid differs from the manifest")
    return {"alias": alias, "condition": condition, "h": int(obs["h"]), "z_bg": z_bg, **{
        k: target[k] for k in TARGET_TENSORS}}


def load_oracle(layout, alias):
    """oracle24 sampling view: C_obs, h_obs, z_bg and the PRE source arrays needed by decode/EDIT (no target)."""
    pre = load_pt(layout.pre(alias, "pt"))
    obs = load_pt(layout.observed(alias))
    _check_case_alias(pre, alias, "pre")
    _check_case_alias(obs, alias, "observed")
    maps = pre["maps_pre"]
    condition = torch.cat([pre["z_pre"], maps[:K_CHANNEL], obs["k_obs"], maps[K_CHANNEL + 1:]])
    shape = tuple(condition.shape[1:])
    return {"alias": alias, "condition": condition, "h": int(obs["h"]), "z_bg": load_pt(layout.bg(shape))["z_bg"],
            "source": load_npz(layout.pre(alias, "npz")), "meta": load_json(layout.pre(alias, "json")),
            "track": "oracle24"}


def load_pre(layout, alias, h):
    """pre24 view: only the PRE package, the shape's z_bg and nothing that carries POST, W, K_obs or h_obs."""
    require(h in (0, 1), "pre24 needs a declared h of 0 or 1")
    pre = load_pt(layout.pre(alias, "pt"))
    _check_case_alias(pre, alias, "pre")
    condition = torch.cat([pre["z_pre"], pre["maps_pre"]])
    shape = tuple(condition.shape[1:])
    return {"alias": alias, "condition": condition, "h": int(h), "z_bg": load_pt(layout.bg(shape))["z_bg"],
            "source": load_npz(layout.pre(alias, "npz")), "meta": load_json(layout.pre(alias, "json")),
            "track": "pre24"}


def load_reference(layout, alias):
    """The scorer's view on the source grid (same keys as ``Pipeline.reference`` plus the piece table)."""
    arrays = load_npz(layout.reference(alias, "npz"))
    meta = load_json(layout.reference(alias, "json"))
    pre = load_npz(layout.pre(alias, "npz"))
    pre_meta = load_json(layout.pre(alias, "json"))
    require(meta["alias"] == alias == pre_meta["alias"], f"Reference of {alias} holds {meta['alias']}")
    for k, v in arrays.items():
        require(array_sha256(v) == meta["arrays"][k], f"{alias}: reference array {k} differs from its record")
    for k, v in pre.items():
        require(array_sha256(v) == pre_meta["arrays"][k], f"{alias}: PRE array {k} differs from its record")
    return {"pre": pre["pre"], "post": arrays["post"], "label": arrays["label"], "valid": arrays["valid"],
            "A": pre["A"], "unknown": arrays["unknown"], "affine": pre["affine"], "F": pre["F"],
            "alpha": pre["alpha"], "W": arrays.get("W"), "K0": pre["K0"], "K_obs": arrays["K_obs"],
            "level": pre_meta["level"], "spacing": tuple(pre_meta["spacing"]), "roi": meta["roi"],
            "positive": meta["positive"], "status": meta["status"], "tr_alias": alias,
            "history_alias": meta["history_alias"], "pieces": meta["pieces"], "frame": pre_meta["frame"]}


def pre_reference(source, meta):
    """The PRE-only reference ``metrics.scenario_reading`` reads (A, F, PRE, level, spacing)."""
    return {"A": source["A"], "F": source["F"], "pre": source["pre"], "level": meta["level"],
            "spacing": tuple(meta["spacing"])}


class CaseLoader:
    """At most one active case and one being read ahead (contract §3.1.4); every read is a fresh CPU copy."""

    def __init__(self, layout, manifest):
        self.layout, self.manifest = layout, manifest
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native24-prefetch")
        self._lock = threading.Lock()
        self._ahead = None  # (alias, future)

    def _read(self, alias):
        case = load_training(self.layout, alias, self.manifest)
        return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in case.items()}

    def prefetch(self, alias):
        with self._lock:
            if self._ahead is None or self._ahead[0] != alias:
                self._ahead = (alias, self._pool.submit(self._read, alias))

    def __call__(self, alias):
        with self._lock:
            ahead, self._ahead = self._ahead, None
        if ahead is not None and ahead[0] == alias:
            return ahead[1].result()
        if ahead is not None:
            ahead[1].cancel()
        return self._read(alias)

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)


# ------------------------------------------------------------------------------------------ manifests ----

def verify(layout, manifest, aliases=None):
    """Full file check of every package against the manifest (run once per worker start)."""
    for alias in aliases or sorted(manifest["cases"]):
        e = manifest["cases"][alias]["files"]
        checks = [(layout.pre(alias, "pt"), e["pre"]["pt"]), (layout.pre(alias, "npz"), e["pre"]["npz"]),
                  (layout.pre(alias, "json"), e["pre"]["json"]), (layout.observed(alias), e["observed"]),
                  (layout.target(alias), e["target"]), (layout.reference(alias, "npz"), e["reference"]["npz"]),
                  (layout.reference(alias, "json"), e["reference"]["json"])]
        for path, digest in checks:
            require(path.is_file() and file_sha256(path) == digest, f"{alias}: {path.name} differs from the manifest")
    for key, digest in manifest["bg"].items():
        require(file_sha256(layout.root / "bg" / f"{key}.pt") == digest, f"z_bg {key} differs from the manifest")
    require(file_sha256(layout.contexts) == manifest["contexts"], "CLIP contexts differ from the manifest")
    return True


def verify_pre(layout, pre_manifest, aliases=None):
    """The pre24 check: PRE packages, z_bg and contexts only, against ``pre_manifest.json``."""
    for alias in aliases or sorted(pre_manifest["cases"]):
        e = pre_manifest["cases"][alias]
        for ext in ("pt", "npz", "json"):
            require(file_sha256(layout.pre(alias, ext)) == e[ext], f"{alias}: PRE {ext} differs from the manifest")
    for key, digest in pre_manifest["bg"].items():
        require(file_sha256(layout.root / "bg" / f"{key}.pt") == digest, f"z_bg {key} differs")
    require(file_sha256(layout.contexts) == pre_manifest["contexts"], "CLIP contexts differ")
    return True


def pre_manifest_of(manifest):
    """The PRE-only subset: no h_obs, K_obs, positive flag, target or reference digest."""
    return {"version": manifest["version"], "identity": manifest["identity"], "bg": manifest["bg"],
            "contexts": manifest["contexts"], "clip": manifest["clip"],
            "cases": {a: dict(e["files"]["pre"]) for a, e in manifest["cases"].items()}}


def context_sha(contexts):
    return {k: tensor_sha256(v) for k, v in contexts.items()}


PAIR_RECEIPT = re.compile(r"TR\d{2}_(obs|K0h[01])_s\d+_\d+\.json")


def pair_receipts(folder):
    """The pair receipts of an oracle24/pre24 folder in name order (never the track index or another JSON)."""
    return sorted(p for p in Path(folder).glob("*.json") if PAIR_RECEIPT.fullmatch(p.name))


def shape_key(shape):
    return "x".join(str(int(s)) for s in shape)
