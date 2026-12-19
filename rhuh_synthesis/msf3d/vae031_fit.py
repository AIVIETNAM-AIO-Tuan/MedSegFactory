"""EXP031 §4. One subject, three reconstruction rows, one optimizer step.

The EXP030 objective is linear in the map of voxel errors. Its derivative gives
the exact *whole-volume* weights to apply in each slice batch. A changed batch
size therefore affects neither the loss denominators nor the posterior draws.
"""
from __future__ import annotations

import time

import torch

from . import rng
from . import vae_fit as VF
from .vae031_grid import spread_weights, upsample


def voxel_weights(row, objective, *, device, dtype):
    """Weights on the 1 mm grid. Component identities and domains come from fit_rows."""
    probe = torch.zeros(row["domain"].shape, device=device, dtype=dtype, requires_grad=True)
    value, info = VF.row_objective(probe, row["domain"], arm=objective, regions=row.get("regions"))
    if info.get("domain_voxels_without_class", 0):
        raise VF.DataError("POST regions must partition the row's loss domain")
    return torch.autograd.grad(value, probe)[0]


def _fit_row(model, row, name, objective, cfg, update, chunk, autocast_dtype):
    param = next(model.parameters())
    x = row["x"].to(param)
    depth = x.size(2)
    is_mask = name == "mask"
    high_res = model.kind == "HR"
    weights = voxel_weights(row, objective, device=x.device, dtype=x.dtype)
    factor = float(cfg["row_weights"][name])
    beta = float(cfg["kl_weight"])
    totals = x.new_zeros(2)
    noise = None
    for start in range(0, depth, chunk):
        end = min(start + chunk, depth)
        target = x[0, :, start:end].transpose(0, 1)
        w = weights[start:end]
        if high_res:
            target = upsample(target, is_mask=is_mask)
            w = spread_weights(w)

        with VF._autocast(x.device, autocast_dtype):
            mu, logvar = model.moments(x, start, end, is_mask=is_mask)
        mu, logvar = mu.to(x.dtype), logvar.to(x.dtype)
        if mu.shape != logvar.shape or mu.ndim != 4 or mu.shape[0] != end - start:
            raise VF.DataError("Expected BCHW posterior moments for the core slices only")
        if noise is None:
            noise = VF.draw_xi((depth, *mu.shape[1:]), update, name)
        xi = noise[start:end].to(mu)
        if xi.shape != mu.shape:
            raise VF.DataError("Latent grid changed between chunks")
        z = mu + torch.exp(logvar / 2) * xi
        with VF._autocast(x.device, autocast_dtype):
            decoded = model.decode(z)
        if decoded.shape != target.shape or w.shape != target[:, 0].shape:
            raise VF.DataError("Decoded slices, target and loss weights must share one grid")

        r = ((decoded.to(x.dtype) - target).abs().mean(dim=1) * w).sum()
        k = VF.kl_term(mu, logvar) * ((end - start) / depth)
        totals += torch.stack((r.detach(), k.detach()))
        (factor * (r + beta * k)).backward()

    if not torch.isfinite(totals).all():
        raise FloatingPointError(f"update {update}, row {name}: non-finite loss")
    r_value, k_value = totals.tolist()
    return {"R": r_value, "K": k_value, "L": r_value + beta * k_value, "weight": factor,
            "domain_voxels": int(row["domain"].sum()), "xi_sha256": rng.tensor_sha256(noise)}


def train_step(model, optimizer, rows, *, arm, cfg_fit, update, chunk, autocast_dtype=None):
    """Update the shared VAE once using exactly one FIT22 subject from EXP030 fit_rows."""
    started = time.perf_counter()
    kind, _, objective = arm.partition("_")
    if kind not in {"D2", "HR", "Z3"} or kind != model.kind or objective not in VF.ARMS:
        raise ValueError(f"Wrong model or non-training arm {arm!r} for {model.kind}")
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    VF._check_trainable(model)
    VF._check_rows(rows, objective)
    for name in VF.ROWS:
        VF._check_input(rows[name], name, update)
        if rows[name]["x"].shape != rows["pre"]["x"].shape:
            raise VF.DataError("PRE, POST and mask must share the native grid")
    held = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if held != {id(p) for p in model.parameters()}:
        raise ValueError("Optimizer must hold exactly this model's parameters")

    clip = float(cfg_fit["clip_norm"])
    per_row = {}
    optimizer.zero_grad(set_to_none=True)
    try:
        for name in VF.ROWS:
            per_row[name] = _fit_row(model, rows[name], name, objective, cfg_fit, update, chunk, autocast_dtype)
        missing = [key for key, p in model.named_parameters() if p.grad is None]
        if missing:
            raise VF.DataError(f"Missing gradient at update {update}: {missing[:3]}")
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True))
        optimizer.step()
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    return {"update": int(update), "arm": arm, "rows": per_row,
            "loss": sum(v["L"] * v["weight"] for v in per_row.values()),
            "grad_norm": norm, "clip_norm": clip, "clipped": norm > clip, "steps": 1,
            "lr": float(optimizer.param_groups[0]["lr"]), "seconds": time.perf_counter() - started}
