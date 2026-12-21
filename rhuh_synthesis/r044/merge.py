"""R2 tile merge (card EXP044 §3.4): r is averaged with the pinned EXP041 Hann window (``k1_tiled_sampling.
hann_window``: each axis floored at 0.05 BEFORE the product), normalised per voxel, and only then beta is applied once:
B_raw = P + beta * r_merged; B = clip(B_raw, 0, 1) inside U and B = PRE outside U. Zero residual gives B_raw = P.
"""
from __future__ import annotations

import numpy as np
import torch

from ..r12 import common as CM
from .inputs import TILE, tile_slices


def window(tile=TILE, floor=0.05):
    from ..k1_tiled_sampling import hann_window

    w = np.asarray(hann_window(tuple(tile), floor), np.float32)
    CM.require(w.shape == tuple(tile) and float(w.min()) > 0, "The Hann window must be positive on the tile")
    return w


def merge(residuals, origins, shape, w):
    """(r_merged float32, weight float32) on the full grid; uncovered voxels hold 0 and weight 0."""
    CM.require(len(residuals) == len(origins) and len(origins) > 0, "One residual per tile, at least one tile")
    acc = np.zeros(shape, np.float64)
    weight = np.zeros(shape, np.float64)
    for r, origin in zip(residuals, origins):
        r = np.asarray(r, np.float64)
        CM.require(r.shape == w.shape, "A residual does not have the tile shape")
        sl = tile_slices(origin, w.shape)
        acc[sl] += r * w
        weight[sl] += w
    out = np.zeros(shape, np.float64)
    np.divide(acc, weight, out=out, where=weight > 0)
    return out.astype(np.float32), weight.astype(np.float32)


def compose(x, r_merged, weight):
    """(B_raw, B, record) for CaseInputs ``x``; every U voxel needs a positive merge weight."""
    CM.require(not (x.U & ~(weight > 0)).any(), f"{x.alias}: a U voxel has no positive merge weight")
    b_raw = (x.P + x.beta * np.asarray(r_merged, np.float32)).astype(np.float32)
    CM.require(np.array_equal(b_raw[~x.U], x.P[~x.U]), f"{x.alias}: B_raw changed outside U")
    b = np.where(x.U, np.clip(b_raw, 0.0, 1.0), x.pre).astype(np.float32)
    u = x.U
    low, high = int((b_raw[u] < 0).sum()), int((b_raw[u] > 1).sum())
    record = {"U_voxels": int(u.sum()), "clip_low": low, "clip_high": high,
              "clip_rate": (low + high) / max(int(u.sum()), 1),
              "raw_min_U": float(b_raw[u].min()) if u.any() else None,
              "raw_max_U": float(b_raw[u].max()) if u.any() else None,
              "outside_U_changed": int((b[~u] != x.pre[~u]).sum())}
    CM.require(record["outside_U_changed"] == 0, f"{x.alias}: B differs from PRE outside U")
    return b_raw, b, record


@torch.no_grad()
def predict(model, x, device, *, batch=4, autocast_dtype=None, w=None):
    """Residuals of every kept tile of ``x`` (eval mode, no gradient), merged and composed: (B_raw, B, record)."""
    w = window() if w is None else w
    stack = x.stack()
    was_training = model.training
    model.eval()
    residuals = []
    try:
        for start in range(0, len(x.tiles), batch):
            origins = x.tiles[start:start + batch]
            inp = torch.from_numpy(np.stack([stack[(slice(None), *tile_slices(o, w.shape))] for o in origins]))
            inp = inp.to(device)
            with torch.autocast(device_type=torch.device(device).type, dtype=autocast_dtype,
                                enabled=autocast_dtype is not None):
                r = model(inp)
            r = r.float()[:, 0].cpu().numpy()
            CM.require(np.isfinite(r).all(), f"{x.alias}: non-finite residual")
            residuals.extend(list(r))
    finally:
        model.train(was_training)
    r_merged, weight = merge(residuals, x.tiles, x.U.shape, w)
    b_raw, b, record = compose(x, r_merged, weight)
    record["tiles"] = len(x.tiles)
    return b_raw, b, record
