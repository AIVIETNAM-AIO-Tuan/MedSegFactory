"""Frozen HR codec, EXP029 cohort backend and frozen CLIP for R1 (card EXP043 §3.1).

The HR_A1_TVERSKY step-176 weights of EXP034 are read and verified exactly as B6/B7 do (``native24.worker.Ctx
.codec_dir/load_codec``: EXP034 code lock, codec head, CODEC_PASS decision, history, state SHA-256) through a small
shim, so R1 never re-implements the receipt checks. The EXP029 backend supplies the cohort lock the codec was fitted
on (FIT22 ∪ CHECK2 must be exactly TRAIN24) and the P1/N1 pilot crops of the reference round trip.

Latents: MRI in [0, 1], labels as class_separated_rgb, posterior mean × 0.18215, one [4, h, w] slice per model-frame
slice (h = 64 or 86, w = 64). Decoding clips like the HR codec; pre-clip out-of-range values are measured here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..r12 import common as CM


class _Shim:
    """The attributes ``native24.worker.Ctx.codec_dir/load_codec/exp034`` read, without a B6/B7 config."""

    def __init__(self, repo, home, local, device, hf, parent):
        from ..native24 import worker as NW

        self.repo, self.device = Path(repo), device
        self.sci = {"parent": dict(parent)}
        self.job = {"drive_root": str(home), "hf": str(hf)}
        self.root = Path(local)
        self.dirs = {"codec": self.root / "codec"}
        self.dirs["codec"].mkdir(parents=True, exist_ok=True)
        self._nw = NW

    def exp034(self):
        return self._nw.Ctx.exp034(self)

    def codec_dir(self):
        return self._nw.Ctx.codec_dir(self)

    def load_codec(self):
        return self._nw.Ctx.load_codec(self)


def load_codec(repo, home, local, device, hf, parent):
    """(frozen HR SliceVAE in eval mode, record) — B6/B7's verified path."""
    codec, rec = _Shim(repo, home, local, device, hf, parent).load_codec()
    CM.require(getattr(codec, "kind", None) == "HR" and not codec.training
               and not any(p.requires_grad for p in codec.parameters()), "Expected the frozen HR codec in eval mode")
    return codec, rec


def backend(repo, home, device):
    """The EXP029/030 backend (cohort lock, pilot crops, CLIP fetch) without model weights."""
    from ..hybrid034 import codec as K

    return K.make_backend(Path(repo), Path(home) / "synthesis" / "EXP-2026-001", device)


def cohort_lock(back):
    """(lock record, roles) of the EXP029 cohort the codec was fitted on (reads POST: cache task only)."""
    from ..msf3d import vae031_run as V

    return V.cohort(back, back.cfg, back.parent)


def pre_frame(back, alias):
    """(frame record, 3-D PRE lock) of one TRAIN alias from the EXP029 PRE pass only.

    ``back.frame(alias)`` re-derives the frame through ``pipeline._case``, which also opens POST; the frame itself is a
    PRE quantity (``cohort.pre_case`` → ``build_geometry``), so it is re-derived here without the POST step and checked
    against the locked PRE lock of the cohort (the lock must have been taken, ``cohort_lock`` does that)."""
    from ..msf3d import cohort as CO

    p = back.pipeline
    p.lock_cohort()
    locked = CO.pre_case(p.root, p._roster, alias, frame_params=p.frame_params)
    CM.require(locked.geometry.lock_sha256 == p._locks[alias], f"{alias}: the EXP029 PRE lock differs")
    return locked.geometry.frame.record(), locked.geometry.lock_sha256


def check_codec_cohort(codec_rec, lock, roles, aliases):
    CM.require(codec_rec["cohort"] == lock["lock_sha256"] and codec_rec["roles"] == roles,
               "The frozen codec was fitted on another cohort lock or other roles")
    fit, check = set(roles["FIT22"]), set(roles["CHECK2"])
    CM.require(not fit & check and fit | check == set(aliases) and len(fit) == 22 and len(check) == 2,
               "FIT22 ∪ CHECK2 is not exactly TRAIN24")


# --------------------------------------------------------------------------------------------- encode ----

@torch.no_grad()
def encode(codec, native, is_mask, device, chunk, scaling):
    """Scaled posterior mean [4, Z, h, w] (CPU float32) of a model-grid volume [Z, H, W]."""
    from ..hybrid034 import bridge

    mean, logvar = bridge._moments(codec, np.asarray(native), is_mask, chunk, device)
    return (scaling * mean).float().contiguous(), float(logvar.mean())


def background(codec, shape_zyx, scaling, device, chunk):
    """z_bg = s·mu(E_mask(ID0 frame)) and its decode check (must be ID0 everywhere)."""
    from ..native24 import cache as CA

    z, rec = CA.background(codec, shape_zyx, scaling, device, chunk)
    CA.check_background({"x".join(map(str, z.shape[1:])): rec})
    return z, rec


# --------------------------------------------------------------------------------------------- decode ----

def _raw(codec, z_scaled, scaling):
    """[S, 4, h, w] scaled latents → raw HR RGB [S, 3, 8h, 8w] (float32)."""
    raw = codec.decode((z_scaled / scaling).float())
    CM.require(raw.ndim == 4 and raw.shape[1] == 3 and torch.isfinite(raw).all(), "Invalid HR decode")
    return raw.float()


def out_of_range(raw):
    """Fraction and largest excess of raw·0.5+0.5 outside [0, 1] before the decoder clip."""
    unit = raw.double() * 0.5 + 0.5
    excess = torch.clamp(unit - 1, min=0) + torch.clamp(-unit, min=0)
    return {"fraction": float((excess > 0).double().mean()), "max": float(excess.max())}


@torch.no_grad()
def decode_slices(codec, z_scaled, hw, scaling, device, chunk, is_mask):
    """Model-grid slices [S, H, W] (float32 MRI in [0, 1] or uint8 IDs) of scaled latents [4, S, h, w] (channels first,
    always; no shape guessing)."""
    from ..msf3d import vae031_grid as grid
    from ..msf3d.vae031_model import _read_rgb

    CM.require(z_scaled.ndim == 4 and z_scaled.shape[0] == 4, "decode_slices takes [4, S, h, w] latents")
    z_scaled = z_scaled.transpose(0, 1)
    n = z_scaled.shape[0]
    out = np.empty((n, *hw), np.uint8 if is_mask else np.float32)
    ranges = []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        raw = _raw(codec, z_scaled[start:stop].to(device), scaling)
        if not is_mask:
            ranges.append(out_of_range(raw))
        back = grid.ids_back if is_mask else grid.image_back
        out[start:stop] = back(_read_rgb(raw, is_mask), tuple(hw)).cpu().numpy()
    excess = {"fraction": float(np.mean([r["fraction"] for r in ranges])) if ranges else 0.0,
              "max": float(max([r["max"] for r in ranges], default=0.0))}
    return out, excess


def decode_train(codec, z_scaled_slice, hw, scaling, *, is_mask):
    """Differentiable decode of one example slice [1, 4, h, w] → (unit MRI [H, W] or raw RGB, raw) for the loss.

    MRI: (raw·0.5+0.5).clamp(0,1).mean(channels) then image_back (card §4). Labels: raw RGB for ret_logits."""
    from torch.utils.checkpoint import checkpoint

    from ..msf3d import vae031_grid as grid

    raw = checkpoint(codec.decode, (z_scaled_slice / scaling).float().contiguous(), use_reentrant=False)
    CM.require(raw.ndim == 4 and raw.shape[:2] == (1, 3) and torch.isfinite(raw).all(), "Invalid HR decode")
    raw = raw.float()
    if is_mask:
        return raw
    unit = (raw * 0.5 + 0.5).clamp(0, 1).mean(1)
    return grid.image_back(unit, tuple(hw))[0], raw


def ret_probability(raw, hw, logit_scale):
    """P3 = image_back(sigmoid(ret_logits(raw, 12))) on the model grid [H, W] (differentiable)."""
    from ..msf3d import vae031_grid as grid
    from ..vae032.fit import ret_logits

    prob = torch.sigmoid(ret_logits(raw, logit_scale))
    return grid.image_back(prob, tuple(hw))[0]


# ----------------------------------------------------------------------------------------------- CLIP ----

def clip_contexts(back, texts):
    """Frozen SD 1.5 CLIP [77, 768] per text (EXP029's pinned fetch, file hashes re-checked), never truncated.

    Returns ({text: tensor}, record with file hashes and token IDs)."""
    from ..hybrid034.bridge import CLIP_FILES
    from ..msf3d import conditions as cond
    from ..msf3d import weights as wt

    p = back.pipeline
    src = p._fetch_clip()
    CM.require(not src.get("blocked") and not src.get("transient") and src.get("repo") == wt.SD_REPO
               and src.get("revision") == wt.SD_REVISION and src.get("licence")
               and set(src.get("files", {})) == set(CLIP_FILES),
               f"CLIP source verification failed: {src.get('reason', 'incomplete source')}")
    for name, digest in src["files"].items():
        CM.require(wt.file_sha256(src["paths"][name]) == digest, f"CLIP hash mismatch for {name}")
    previous = p._sources
    try:
        p._sources = {"clip": src}
        tokenizer, _ = p._clip_models()
        tokens = check_tokens(tokenizer, texts)
        out = {}
        texts = list(dict.fromkeys(texts))
        embedded = p._embed(texts)
        for text, value in zip(texts, embedded):
            CM.require(tuple(value.shape) == (cond.TOKENS, 768) and torch.isfinite(value).all(),
                       "Invalid CLIP embedding")
            out[text] = value.detach().float().cpu().contiguous()
        record = {k: src[k] for k in ("repo", "revision", "licence", "files")}
        return out, {**record, "tokens": tokens}
    finally:
        p._sources = previous
        p._release_clip()


def check_tokens(tokenizer, texts, limit=77):
    """No prompt is truncated; the h = 0 / h = 1 and image / label prompts differ inside the 77 IDs."""
    rows, problems = {}, []
    for text in dict.fromkeys(texts):
        full = tokenizer(text, truncation=False)["input_ids"]
        ids = tokenizer(text, padding="max_length", max_length=limit, truncation=True)["input_ids"]
        if len(full) > limit:
            problems.append(f"truncated ({len(full)} > {limit}): {text}")
        rows[text] = {"length": len(full), "ids": [int(i) for i in ids]}
    if problems:
        raise CM.Blocked("Token check failed: " + "; ".join(problems))
    return {"rows": rows, "sha256": CM.sha256_of(rows)}
