"""Joint DDIM sampling with scope anchors, one decode, RAW and EDIT (contract §4.3; cards B6.2, B7.2b).

Rows [I+, I0, M+, M0] share C and the anchors; ``hybrid034.model.Packed`` runs (I+, M+) and (I0, M0) as two
separate pair passes in eval. eps_g = eps_0 + 7.5 (eps_+ - eps_0) per stream; both streams step from the same
snapshot. The outside of g is reset with each stream's own initial noise at t before every forward and at the
next t after every step; after the last step it becomes the clean anchor (z_bg; zPRE for the B7 image), because
``prev=None`` still uses abar[0]. Inside g every element is kept bit for bit across each reset.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from ..msf3d import rng
from ..msf3d import training as tr
from ..msf3d import vae031_grid as grid
from ..msf3d.geometry import ModelFrame
from ..msf3d.sampling import guided, initial_noise
from ..msf3d.vae031_model import _read_rgb
from . import fit, scope
from .policies import q

RECORD_STEPS = (1, 10, 25, 40, 50)


def noise(history, seeds, latent_shape):
    """The two independent initial volumes of EXP035 (``sampling.initial_noise``) and their hashes."""
    z_image, z_label = initial_noise(history, seeds, latent_shape)
    return z_image, z_label, {"image": rng.tensor_sha256(z_image), "label": rng.tensor_sha256(z_label)}


def _stats(x, mask, base=None):
    v = x[..., mask].double().flatten() if mask is not None else x.double().flatten()
    if v.numel() == 0:
        return None
    finite = torch.isfinite(v)
    out = {"n": int(v.numel()), "nonfinite": float(1 - finite.double().mean())}
    v = v[finite]
    if v.numel():
        # quantile needs <= 2^24 elements; a strided subsample keeps the order statistics' scale.
        sub = v if v.numel() <= (1 << 24) else v[:: math.ceil(v.numel() / (1 << 24))]
        p = torch.quantile(sub, torch.tensor([0.01, 0.5, 0.99], dtype=torch.float64, device=v.device))
        out.update(rms=math.sqrt(float(v.square().mean())), p01=float(p[0]), p50=float(p[1]), p99=float(p[2]))
    if base is not None:
        b = (base[..., mask] if mask is not None else base).double().flatten()[finite]
        if v.numel() > 1 and float(v.std()) > 0 and float(b.std()) > 0:
            out["corr_init"] = float(torch.corrcoef(torch.stack([v, b]))[0, 1])
    return out


def _trace(stream, a, eps, x0, init, g):
    return {f"{stream}_{name}_{dom}": _stats(x, m, init if name == "z" else None)
            for name, x in (("z", a), ("eps", eps), ("x0", x0)) for dom, m in (("g", g), ("out", ~g))}


@torch.no_grad()
def generate(*, model, policy, schedule, condition, contexts, h, init, z_bg, device, dtype, cfg_scale=7.5,
             steps=50, record_steps=RECORD_STEPS, label=None, say=print):
    """``init`` = (eI_init, eM_init) [1, 4, D, H, W] CPU; returns the final latents and the trace."""
    cond = condition.to(device)
    g = scope.g_of(cond)
    e_image, e_label = (x.to(device).float() for x in init)
    z_pre, z_bg = cond[:4].unsqueeze(0), z_bg.to(device).unsqueeze(0).float()
    timesteps = schedule.ddim_timesteps(steps)
    ctx = [contexts[("image", int(h))], contexts["empty"], contexts[("label", int(h))], contexts["empty"]]
    context = torch.stack(ctx).to(device)
    z_i, z_m = e_image.clone(), e_label.clone()
    trace = {"anchor_max_abs": [], "g_preserved": True, "steps": {}}
    model.eval()
    started = time.monotonic()
    for k, t in enumerate(timesteps, start=1):
        t_prev = timesteps[k] if k < len(timesteps) else None
        a_i = policy.anchor_image(schedule, z_i, t=t, z_pre=z_pre, eps0=e_image, g=g)
        a_m = policy.anchor_label(schedule, z_m, t=t, z_bg=z_bg, eps0=e_label, g=g)
        if not (torch.equal(a_i[..., g], z_i[..., g]) and torch.equal(a_m[..., g], z_m[..., g])):
            trace["g_preserved"] = False
            raise RuntimeError(f"step {k}: an anchor reset changed a value inside g")
        out_m = float((a_m - q(schedule, z_bg, t, e_label))[..., ~g].abs().max()) if bool((~g).any()) else 0.0
        out_i = (float((a_i - q(schedule, z_pre, t, e_image))[..., ~g].abs().max())
                 if policy.anchored and bool((~g).any()) else None)
        trace["anchor_max_abs"].append({"step": k, "t": int(t), "label": out_m, "image": out_i})
        rows = tr.rows_of(torch.cat([a_i, a_i]), torch.cat([a_m, a_m]), cond)
        tt = torch.full((4,), int(t), dtype=torch.int64, device=device)
        with fit.autocast(device, dtype):
            eps = model(rows, tt, context)
        e_i, e_m = guided(eps.float(), float(cfg_scale))
        if not (torch.isfinite(e_i).all() and torch.isfinite(e_m).all()):
            raise FloatingPointError(f"non-finite epsilon at step {k} (t={int(t)})")
        if k in record_steps:
            x0_i, x0_m = schedule.x0_of(a_i, e_i, int(t)), schedule.x0_of(a_m, e_m, int(t))
            trace["steps"][str(k)] = {"t": int(t), **_trace("I", a_i, e_i, x0_i, e_image, g),
                                      **_trace("M", a_m, e_m, x0_m, e_label, g),
                                      "seconds": time.monotonic() - started}
            if label:
                say(f"{label} | DDIM {k}/{len(timesteps)} | {time.monotonic() - started:.0f} s")
        u_i, u_m = schedule.ddim_step(a_i, e_i, int(t), t_prev), schedule.ddim_step(a_m, e_m, int(t), t_prev)
        z_i = policy.anchor_image(schedule, u_i, t=t_prev, z_pre=z_pre, eps0=e_image, g=g)
        z_m = policy.anchor_label(schedule, u_m, t=t_prev, z_bg=z_bg, eps0=e_label, g=g)
        if not (torch.equal(z_i[..., g], u_i[..., g]) and torch.equal(z_m[..., g], u_m[..., g])):
            raise RuntimeError(f"step {k}: the post-step reset changed a value inside g")
    final_label = float((z_m - z_bg)[..., ~g].abs().max()) if bool((~g).any()) else 0.0
    final_image = float((z_i - z_pre)[..., ~g].abs().max()) if policy.anchored and bool((~g).any()) else None
    trace.update(final_outside_label=final_label, final_outside_image=final_image,
                 timesteps=[int(t) for t in timesteps], seconds=time.monotonic() - started)
    if not (torch.isfinite(z_i).all() and torch.isfinite(z_m).all()):
        raise FloatingPointError("non-finite final latent")
    return z_i.float().cpu(), z_m.float().cpu(), trace


def frame_of(record):
    return ModelFrame(tuple(record["source_shape_zyx"]), tuple(map(tuple, record["source_affine"])),
                      tuple(record["origin_zyx"]), tuple(record["shape_zyx"]))


@torch.no_grad()
def decode_grid(codec, z_image, z_label, scaling, shape_zyx, device, chunk, audit=True):
    """The single HR decode on the model grid (both rows, ``chunk`` slices at a time): image (float32), IDs
    (uint8), decoder statistics before clipping and (audit) the three clipped unit label channels (float16)."""
    if getattr(codec, "kind", None) != "HR" or type(chunk) is not int or chunk < 1 or not 0 < scaling < math.inf:
        raise ValueError("Expected the HR codec, a positive slice chunk and a positive scale")
    depth, height, width = (int(v) for v in shape_zyx)
    expected = (1, 4, depth, (height + 2) // 3, (width + 2) // 3)
    for z in (z_image, z_label):
        if tuple(z.shape) != expected or not z.is_floating_point() or not torch.isfinite(z).all():
            raise ValueError(f"Expected a finite unpacked HR latent {expected}")
    image = np.empty((depth, height, width), np.float32)
    ids = np.empty((depth, height, width), np.uint8)
    channels = np.empty((3, depth, height, width), np.float16) if audit else None
    outside, total, lo, hi = 0, 0, math.inf, -math.inf
    for start in range(0, depth, chunk):
        stop = min(start + chunk, depth)
        for is_mask, latent in ((False, z_image), (True, z_label)):
            z = latent[0, :, start:stop].transpose(0, 1).contiguous().to(device, torch.float32)
            raw = codec.decode(z / scaling)
            if raw.shape[:2] != (stop - start, 3) or not torch.isfinite(raw).all():
                raise ValueError(f"Invalid HR decode at slices [{start}, {stop})")
            if is_mask:
                ids[start:stop] = grid.ids_back(_read_rgb(raw, True), (height, width)).cpu().numpy()
                if audit:
                    unit = (raw.double() / 2 + 0.5).clamp_(0, 1).float()
                    for c in range(3):
                        channels[c, start:stop] = grid.image_back(unit[:, c], (height, width)).cpu().numpy()
            else:
                outside += int(((raw < -1) | (raw > 1)).sum())
                total += raw.numel()
                lo, hi = min(lo, float(raw.min())), max(hi, float(raw.max()))
                image[start:stop] = grid.image_back(_read_rgb(raw, False), (height, width)).cpu().numpy()
    return {"image": image, "ids": ids, "channels": channels, "out_of_range_fraction": outside / total,
            "decoder_min": lo, "decoder_max": hi}


def decode_once(codec, z_image, z_label, scaling, frame_record, pre, affine, device, chunk, audit=True):
    """``hybrid034.bridge.decode`` plus the decoder statistics it drops, in the same single pass.

    Returns source-grid RAW image (float32), raw IDs (uint8), the out-of-range fraction of the image decoder output
    before clipping, its min/max, and (audit) the mean clipped unit value of the three label channels per native
    voxel before the >0.5 decision (float16, source grid)."""
    frame = frame_of(frame_record)
    if (tuple(np.shape(pre)) != frame.source_shape_zyx
            or not np.array_equal(np.asarray(affine), frame.source_affine_array)
            or not np.array_equal(frame.affine, np.asarray(frame_record["affine"]))):
        raise ValueError("Decoded frame differs from the PRE reference")
    out = decode_grid(codec, z_image, z_label, scaling, frame.shape_zyx, device, chunk, audit)
    result = {"image": frame.to_source(out["image"], 0), "ids": frame.to_source(out["ids"], 0),
              **{k: out[k] for k in ("out_of_range_fraction", "decoder_min", "decoder_max")}}
    if audit:
        result["label_channels"] = np.stack([frame.to_source(out["channels"][c], 0) for c in range(3)])
    return result


def edit_of(raw, pre, f_mask, alpha):
    """EDIT = where(F, alpha RAW + (1 - alpha) PRE, PRE) on the normalised source grid (float32)."""
    raw, pre = np.asarray(raw, np.float32), np.asarray(pre, np.float32)
    alpha = np.asarray(alpha, np.float32)
    edit = np.where(np.asarray(f_mask, bool), alpha * raw + (np.float32(1) - alpha) * pre, pre).astype(np.float32)
    if not np.array_equal(edit[~np.asarray(f_mask, bool)], pre[~np.asarray(f_mask, bool)]):
        raise RuntimeError("EDIT differs from PRE outside F: software error")
    return edit
