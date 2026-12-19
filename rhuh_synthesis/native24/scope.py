"""Latent scope g, masked reductions and the label scope on the source grid (contract §3.2, §3.3, §4.2).

g = C[8] > 0 on the HR latent grid before the UNet's own pad: a 1x3x3 cell that touches F with a single voxel is
active (no majority vote, no 8^3 pooling). C[9] is the mean alpha and never used as g. The latent core is
C[9] == 1 (every voxel of the cell in the alpha = 1 core); the band is g without the core.
"""
from __future__ import annotations

import numpy as np
import torch

C_F, C_ALPHA = 8, 9


class ScopeError(ValueError):
    """An empty, misshaped or non-finite domain where the contract requires a valid one."""


def _condition(condition):
    if condition.ndim != 4 or condition.shape[0] != 10:
        raise ScopeError(f"Expected C as [10, D, H, W], got {tuple(condition.shape)}")
    return condition


def g_of(condition):
    return _condition(condition)[C_F] > 0


def core_of(condition):
    c = _condition(condition)
    return (c[C_ALPHA] >= 1) & (c[C_F] > 0)


def band_of(condition):
    return g_of(condition) & ~core_of(condition)


def where(g, inside, outside):
    """``where(g, u, v)`` on [B, C, D, H, W] with g [D, H, W] broadcast over batch and channels."""
    if g.dtype != torch.bool or g.shape != inside.shape[-3:] or inside.shape != outside.shape:
        raise ScopeError(f"where: g {tuple(g.shape)} {g.dtype} vs {tuple(inside.shape)} / {tuple(outside.shape)}")
    return torch.where(g.view(1, 1, *g.shape), inside, outside)


def masked_mse(error, weight, *, name="loss"):
    """R(E, w) = sum_{c,z,y,x} E w / (4 sum w). E is the squared error [1, 4, D, H, W] or [4, D, H, W]."""
    e = error[0] if error.ndim == 5 else error
    if e.ndim != 4 or e.shape[0] != 4 or weight.shape != e.shape[1:]:
        raise ScopeError(f"{name}: E {tuple(error.shape)} and w {tuple(weight.shape)} disagree")
    w = weight.to(e.dtype)
    mass = w.sum()
    if not torch.isfinite(mass) or float(mass) <= 0:
        raise ScopeError(f"{name}: empty or invalid domain (sum w = {float(mass)})")
    out = (e * w).sum() / (4 * mass)
    if not torch.isfinite(out):
        raise ScopeError(f"{name}: non-finite masked loss")
    return out


def maybe_mse(error, weight):
    """Descriptive version: None for an empty domain instead of an error."""
    if not bool(weight.any()):
        return None
    return float(masked_mse(error, weight).detach())


def ids_roi(raw_ids, f_mask):
    """The usable label: generated IDs inside F (ID0 kept), ID0 padding outside F with ``label_valid = F``."""
    raw_ids, f_mask = np.asarray(raw_ids), np.asarray(f_mask, bool)
    if raw_ids.shape != f_mask.shape or raw_ids.dtype != np.uint8:
        raise ScopeError("ids_roi needs uint8 IDs and F on the same grid")
    return np.where(f_mask, raw_ids, 0).astype(np.uint8), f_mask.astype(np.uint8)


def require_scope(label_valid, ids):
    """Every scorer or exporter of scoped labels must pass the scope map; refuse a missing or wrong one."""
    if label_valid is None:
        raise ScopeError("A scoped label needs its label_valid map (outside F is unlabelled, never negative)")
    label_valid = np.asarray(label_valid)
    if label_valid.shape != np.shape(ids) or label_valid.dtype not in (np.uint8, np.bool_):
        raise ScopeError("label_valid must be a uint8/bool map on the label grid")
    if np.any(np.asarray(ids)[label_valid == 0] != 0):
        raise ScopeError("Non-zero IDs outside label_valid: an unscoped label reached a scoped consumer")
    return label_valid.astype(bool)
