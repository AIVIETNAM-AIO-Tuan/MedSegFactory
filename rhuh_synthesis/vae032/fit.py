"""EXP032 §2. HR_A0 plus an ID3-only auxiliary on the mask reconstruction.

The 031 image rows, posterior stream and optimizer contract are shared verbatim.
A positive Tversky case uses two streamed mask passes and one optimizer step.
"""
from __future__ import annotations

import time

import torch
from torch.nn import functional as F

from ..msf3d import rng
from ..msf3d import vae031_fit as baseline
from ..msf3d import vae_fit as VF
from ..msf3d.vae031_grid import spread_weights, upsample

ARMS = ("HR_FOCAL", "HR_ASL", "HR_TVERSKY")


def synthetic_rows(shape_zyx):
    """Profile on the 030 fixture with its actual class masks encoded as RGB."""
    rows = VF.synthetic_rows(shape_zyx)
    row = rows["mask"]
    regions = row["regions"]
    mask = row["x"].fill_(-1)
    for channel, name in enumerate(("ID1", "ID2")):
        mask[0, channel][torch.as_tensor(regions[name])] = 1
    for piece in regions["ID3_pieces"]:
        mask[0, 2][torch.as_tensor(piece)] = 1
    return rows


def ret_logits(raw, scale):
    """Piecewise-linear ID3 margin on unbounded RGB scores. Evaluation keeps the original codec."""
    competitor = raw[:, :2].amax(dim=1).clamp_min(0)
    return float(scale) * (raw[:, 2] - competitor)


def point_loss(logits, positive, arm, cfg):
    """Per-pixel loss including the gradient of the modulating factor."""
    pos_error = torch.sigmoid(-logits)
    p = torch.sigmoid(logits)
    if arm == "HR_FOCAL":
        alpha, gamma = cfg["focal"]["alpha"], cfg["focal"]["gamma"]
        pos = alpha * pos_error.pow(gamma) * F.softplus(-logits)
        neg = (1 - alpha) * p.pow(gamma) * F.softplus(logits)
    elif arm == "HR_ASL":
        asl = cfg["asl"]
        q = (p - asl["margin"]).clamp_min(0)
        pos = pos_error.pow(asl["gamma_pos"]) * F.softplus(-logits)
        neg = -q.pow(asl["gamma_neg"]) * torch.log1p(-q)
    else:
        raise ValueError(f"Not a point loss: {arm}")
    return torch.where(positive, pos, neg)


def _counts(logits, positive, mass):
    """TP, FP, FN in native voxel units, including fractional HR pixels."""
    p = torch.sigmoid(logits)
    fg = mass * positive
    return torch.stack(((p * fg).sum(), (p * (mass - fg)).sum(), ((1 - p) * fg).sum()))


def _tversky(counts, cfg):
    tp, fp, fn = counts.unbind()
    eps = cfg["smooth_voxels"]
    return 1 - (tp + eps) / (tp + cfg["fp"] * fp + cfg["fn"] * fn + eps)


def _fit_mask(model, row, arm, cfg_fit, loss_cfg, update, chunk, autocast_dtype):
    x = row["x"].to(next(model.parameters()))
    depth = x.size(2)
    if not (x.abs() == 1).all() or ((x[0] > 0).sum(0) > 1).any():
        raise VF.DataError("Expected class-separated RGB mask in {-1,+1}")
    weights = baseline.voxel_weights(row, "A0", device=x.device, dtype=x.dtype)
    n = int((weights > 0).sum())
    n_positive = int(((x[0, 2] > 0) & (weights > 0)).sum())
    beta = float(cfg_fit["kl_weight"])
    factor = float(cfg_fit["row_weights"]["mask"])
    strength = float(loss_cfg["weight"])
    noise = None

    def forward(start, stop):
        # A single complete CPU draw is reused by every chunk and every pass.
        nonlocal noise
        target = upsample(x[0, :, start:stop].transpose(0, 1), is_mask=True)
        with VF._autocast(x.device, autocast_dtype):
            mu, lv = model.moments(x, start, stop, is_mask=True)
        mu, lv = mu.to(x.dtype), lv.to(x.dtype)
        if mu.shape != lv.shape or mu.ndim != 4 or mu.shape[0] != stop - start:
            raise VF.DataError("Invalid HR mask posterior shape")
        if noise is None:
            noise = VF.draw_xi((depth, *mu.shape[1:]), update, "mask")
        xi = noise[start:stop].to(mu)
        if mu.shape != xi.shape:
            raise VF.DataError("Mask latent grid changed between chunks")
        z = mu + torch.exp(lv / 2) * xi
        with VF._autocast(x.device, autocast_dtype):
            decoded = model.decode(z)
        raw = decoded.to(x.dtype)
        if raw.shape != target.shape:
            raise VF.DataError("Mask decoder and target grids differ")
        w = spread_weights(weights[start:stop])
        t = ret_logits(raw, loss_cfg["logit_scale"])
        if not torch.isfinite(t).all():
            raise FloatingPointError(f"update {update}: non-finite ID3 logit")
        return raw, target, w, t, mu, lv

    spans = [(i, min(i + chunk, depth)) for i in range(0, depth, chunk)]
    totals = x.new_zeros(3)
    counts = None
    if arm == "HR_TVERSKY" and n_positive:
        # Only the three sufficient statistics survive the first pass. With
        # C=sum C_i, dL/dtheta=sum_i dL/dC @ dC_i/dtheta. No per-slice ratios.
        counts = x.new_zeros(3)
        with torch.no_grad():
            for start, stop in spans:
                _, target, w, t, _, _ = forward(start, stop)
                counts += _counts(t, target[:, 2] > 0, w * n)
        counts.requires_grad_()
        value = _tversky(counts, loss_cfg["tversky"])
        slope = torch.autograd.grad(value, counts)[0]
        totals[2] = value.detach()
        replay = x.new_zeros(3)

    for start, stop in spans:
        raw, target, w, t, mu, lv = forward(start, stop)
        r = ((raw - target).abs().mean(1) * w).sum()
        k = VF.kl_term(mu, lv) * ((stop - start) / depth)
        totals[:2] += torch.stack((r.detach(), k.detach()))
        if counts is not None:
            part = _counts(t, target[:, 2] > 0, w * n)
            replay += part.detach()
            aux = torch.dot(slope, part)  # local gradient only, never logged as loss
        else:
            per_pixel = (torch.sigmoid(t) if arm == "HR_TVERSKY"
                         else point_loss(t, target[:, 2] > 0, arm, loss_cfg))
            aux = (per_pixel * w).sum()
            totals[2] += aux.detach()
        (factor * (r + beta * k + strength * aux)).backward()

    if counts is not None and not torch.allclose(counts.detach(), replay):
        raise VF.DataError("Tversky mask replay changed its whole-volume statistics")
    if not torch.isfinite(totals).all():
        raise FloatingPointError(f"update {update}: non-finite mask loss")
    r, k, aux = totals.tolist()
    return {"R": r, "K": k, "L": r + beta * k + strength * aux, "weight": factor, "aux": aux,
            "aux_weight": strength, "domain_voxels": n, "valid_id3_voxels": n_positive,
            "soft_counts": None if counts is None else dict(zip(("tp", "fp", "fn"), counts.detach().tolist())),
            "mask_passes": 2 if counts is not None else 1, "xi_sha256": rng.tensor_sha256(noise)}


def train_step(model, optimizer, rows, *, arm, cfg_fit, loss_cfg, update, chunk, autocast_dtype=None):
    """One FIT22 subject, one clip, one optimizer step, matching EXP031 HR_A0."""
    started = time.perf_counter()
    if arm not in ARMS or model.kind != "HR":
        raise ValueError(f"Expected EXP032 HR arm and HR model, got {arm!r}, {model.kind!r}")
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    VF._check_trainable(model)
    VF._check_rows(rows, "A0")
    for name in VF.ROWS:
        VF._check_input(rows[name], name, update)
        if rows[name]["x"].shape != rows["pre"]["x"].shape:
            raise VF.DataError("PRE, POST and mask must share the native grid")
    held = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if held != {id(p) for p in model.parameters()}:
        raise ValueError("Optimizer must hold exactly this model's parameters")

    clip = float(cfg_fit["clip_norm"])
    optimizer.zero_grad(set_to_none=True)
    try:
        records = {name: baseline._fit_row(model, rows[name], name, "A0", cfg_fit, update, chunk, autocast_dtype)
                   for name in ("pre", "post")}
        records["mask"] = _fit_mask(model, rows["mask"], arm, cfg_fit, loss_cfg, update, chunk, autocast_dtype)
        missing = [key for key, p in model.named_parameters() if p.grad is None]
        if missing:
            raise VF.DataError(f"Missing gradient at update {update}: {missing[:3]}")
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True))
        optimizer.step()
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    return {"update": int(update), "arm": arm, "rows": records,
            "loss": sum(v["L"] * v["weight"] for v in records.values()),
            "grad_norm": norm, "clip_norm": clip, "clipped": norm > clip, "steps": 1,
            "lr": float(optimizer.param_groups[0]["lr"]), "seconds": time.perf_counter() - started}
