"""R1 loss of one pair-example (card EXP043 §4; adapted from ``b8_loss`` EXP039, recorded differences below).

L_eps = sum over both rows and the latent cells of w · mean_channels (eps_hat - eps)^2, divided by 2 · sum w, with
w = 1 in g, 0 outside, and at the cells holding a target ID3 voxel (any voxel of the 1×3×3 HR triplet, B8 ``_cells``)
w = min(16, max(1, 0.25·(N - n) / (0.75·n))), N = |g| and n = the ID3 cells OF THIS SLICE (B8 used the volume).

When t <= 500 the frozen HR decoder passes gradients to x0_hat (outside g x0_hat is replaced by the clean anchor):
  I  = B + alpha·(RAW - B), RAW = image_back(mean_channels(clamp(raw·0.5+0.5, 0, 1)))  (alpha applied once, in pixels)
  P3 = image_back(sigmoid(ret_logits(raw_label, 12)))
  L_T    = 1 - (TP + 1e-6) / (TP + 1e-6 + 0.7·(sum P3 - TP) + 0.3·(|ID3| - TP)) on Omega; a slice without ID3 uses
           mean_Omega P3 (as B8)
  L_mass = smoothL1(log1p sum_Omega P3, log1p |ID3|)
  L_C    = |(mean I[ID3] - mean I[rim]) - (mean POST[ID3] - mean POST[rim])|, rim = in-plane 2 mm dilation of ID3 inside
           Omega minus ID3 (NA → 0 without ID3 or rim)
  L_W    = mean_W |I - POST| (NA → 0 with W empty on the slice)
  L = L_eps + 0.05 L_T + 0.01 L_mass + 0.05 L_C + 0.10 L_W;  t > 500: L = L_eps.
Differences from B8, as the card states them: per-slice balancing, the auxiliary terms on every example slice with
t <= 500 (B8 drew one plane per case), the contrast on I (B8 decoded RAW only), the domain Omega (B8: F), L_W.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from ..r12 import common as CM
from . import codec as K

TERMS = ("eps", "tversky", "mass", "contrast", "w")


def cells(mask2d):
    """[h, w] bool: any positive voxel in the exact 1×3×3 HR triplet cell, padded edges included (B8 ``_cells``)."""
    from ..msf3d import vae031_grid as grid

    mask = torch.as_tensor(np.asarray(mask2d, bool))[None]
    pad, _ = grid._geometry(mask.shape[-2:])
    x = F.pad(mask, pad)
    d, h, w = x.shape
    return x.reshape(d, h // 3, 3, w // 3, 3).any(dim=4).any(dim=2)[0]


def weights(g2d, ret2d, share, cap):
    """(w [h, w] float32, multiplier, N, n) of one slice."""
    g2d, ret2d = g2d.bool(), ret2d.bool()
    CM.require(not bool((ret2d & ~g2d).any()), "ID3 cells outside g")
    n, big_n = int(ret2d.sum()), int(g2d.sum())
    CM.require(big_n > 0 and 0 < share < 1 and 1 <= cap < math.inf, "Invalid balancing inputs")
    multiplier = min(float(cap), max(1.0, share * (big_n - n) / ((1 - share) * n))) if n else 1.0
    w = g2d.float() + (multiplier - 1.0) * ret2d.float()
    return w, multiplier, big_n, n


def eps_loss(pred, eps, w):
    """Balanced epsilon loss of one example: pred/eps [2, 4, h, w] FP32, w [h, w]."""
    error = (pred.float() - eps.float()).square().mean(dim=1)
    loss = (error * w).sum() / (2 * w.sum())
    g = w > 0
    stats = {"image_mse": float(error[0].detach()[g].mean()), "label_mse": float(error[1].detach()[g].mean())}
    return loss, error, stats


def rim_of(lesion, omega, radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    disk = x * x + y * y <= radius * radius
    return ndimage.binary_dilation(lesion, structure=disk) & omega & ~lesion


def auxiliary(x0_hat, codec, scaling, hw, arr, cfg, device):
    """The decoded terms on one slice. ``x0_hat`` [2, 4, h, w] (anchors already outside g); ``arr`` holds the
    model-grid B, alpha, post, omega, W, id3 of the slice (numpy)."""
    lc = cfg["loss"]
    unit, raw_img = K.decode_train(codec, x0_hat[0:1], hw, scaling, is_mask=False)
    raw_lab = K.decode_train(codec, x0_hat[1:2], hw, scaling, is_mask=True)
    p3 = K.ret_probability(raw_lab, hw, float(lc["logit_scale"]))
    b = torch.as_tensor(arr["B"], device=device)
    alpha = torch.as_tensor(arr["alpha"], device=device)
    image = b + alpha * (unit - b)
    omega_np, id3_np, w_np = arr["omega"], arr["id3"] & arr["omega"], arr["W"]
    omega = torch.as_tensor(omega_np, device=device)
    lesion = torch.as_tensor(id3_np, device=device)
    post = torch.as_tensor(arr["post"], device=device)
    CM.require(bool(omega.any()), "Empty Omega on a training slice")
    mass = p3[omega].sum()
    count = lesion.sum().float()
    tv = lc["tversky"]
    if float(count) > 0:
        tp = p3[lesion].sum()
        num = tp + float(tv["smooth"])
        tversky = 1 - num / (num + float(tv["fp"]) * (mass - tp) + float(tv["fn"]) * (count - tp))
    else:
        tversky = p3[omega].mean()
    mass_loss = F.smooth_l1_loss(torch.log1p(mass), torch.log1p(count))
    contrast = None
    if id3_np.any():
        rim_np = rim_of(id3_np, omega_np, int(lc["rim_mm"]))
        if rim_np.any():
            rim = torch.as_tensor(rim_np, device=device)
            target = float(arr["post"][id3_np].mean() - arr["post"][rim_np].mean())
            CM.require(math.isfinite(target), "Nonfinite POST contrast")
            contrast = (image[lesion].mean() - image[rim].mean() - target).abs()
    w_loss = None
    if w_np.any():
        wm = torch.as_tensor(w_np, device=device)
        w_loss = (image[wm] - post[wm]).abs().mean()
    stats = {"out_of_range": K.out_of_range(raw_img.detach())["fraction"], "p3_mass": float(mass.detach()),
             "id3_voxels": int(count), "w_voxels": int(w_np.sum()),
             "w_mean_I": float(image.detach()[torch.as_tensor(w_np, device=device)].mean()) if w_np.any() else None}
    return {"tversky": tversky, "mass": mass_loss, "contrast": contrast, "w": w_loss}, stats


def example_loss(*, pred, eps, x_t, anchor, t, g2d, ret2d, schedule, codec, scaling, hw, arr, cfg, device,
                 aux_enabled=True):
    """(scalar loss, terms {name: float or None}, stats) of one pair-example; ``aux_enabled`` False = L_eps only."""
    lc = cfg["loss"]
    w, multiplier, big_n, n = weights(g2d, ret2d, float(lc["ret_share"]), float(lc["ret_cell_cap"]))
    w = w.to(device)
    base, error, stats = eps_loss(pred, eps, w)
    stats.update(multiplier=multiplier, g_cells=big_n, ret_cells=n, t=int(t), aux=False)
    if n:
        stats["ret_mse"] = float(error.detach()[:, ret2d.to(device)].mean())
    terms = {"eps": base}
    loss = base
    if aux_enabled and int(t) <= int(lc["aux_max_t"]):
        x0 = schedule.x0_of(x_t.float(), pred.float(), int(t))
        g = g2d.to(device)[None, None]
        x0 = torch.where(g, x0, anchor.float())
        aux, astats = auxiliary(x0, codec, scaling, hw, arr, cfg, device)
        stats.update(astats, aux=True)
        loss = loss + float(lc["tversky"]["weight"]) * aux["tversky"] + float(lc["mass_weight"]) * aux["mass"]
        if aux["contrast"] is not None:
            loss = loss + float(lc["contrast_weight"]) * aux["contrast"]
        if aux["w"] is not None:
            loss = loss + float(lc["w_weight"]) * aux["w"]
        terms.update(aux)
    CM.require(bool(torch.isfinite(loss)), f"Nonfinite R1 loss at t={int(t)}", kind=FloatingPointError)
    values = {k: (None if terms.get(k) is None else float(terms[k].detach())) for k in TERMS}
    return loss, values, stats
