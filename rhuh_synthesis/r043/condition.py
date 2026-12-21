"""R1 conditioning (card EXP043 §3.2-§3.3): the 34 input columns, prompts, the B8 wall prior and constants.

Columns (0-based): 0-3 own noisy state at z; 4-11 same stream at z-1 then z+1; 12-19 clean z_B then z_PRE at z;
20-25 HR-cell (1×3×3) fractions of PRE ID1, ID2, ID3, K0, F and the mean alpha; 26 the B8 wall prior on K0
(0 without a direction or without detail); 27-33 [h, known, n/(1+n), d/(5+d), u_z, u_y, u_x] broadcast.
g = (column 24 > 0) = latent cells holding at least one F voxel.
"""
from __future__ import annotations

import numpy as np
import torch

from ..r12 import common as CM
from . import config as RC

MAPS = ("ID1", "ID2", "ID3", "K0", "F", "alpha")
F_MAP = 4


def constants(request):
    """[h, known, n/(1+n), d/(5+d), u_z, u_y, u_x]; the last six are 0 without detail."""
    h = int(request["h"])
    CM.require(h in (0, 1), "h must be 0 or 1")
    if not request.get("known"):
        return torch.tensor([float(h), 0, 0, 0, 0, 0, 0], dtype=torch.float32)
    CM.require(h == 1, "Detail is only defined with h = 1")
    n, d = int(request["count"]), float(request["size"])
    CM.require(n in (1, 2, 3) and d in (8.0, 11.0, 14.0), "Detail must use the locked bins")
    u = [float(v) for v in request["direction"]]
    CM.require(sum(abs(v) for v in u) in (0, 1) and all(v in (-1, 0, 1) for v in u), "Direction is one signed axis")
    return torch.tensor([1.0, 1.0, n / (1 + n), d / (5 + d), *u], dtype=torch.float32)


def request_of_detail(detail, h, known):
    """Training request of one positive pass from the oracle detail (count code, size rep, direction)."""
    if not h:
        return {"h": 0, "known": 0, "count": 0, "size": 0, "direction": [0, 0, 0], "name": "H0"}
    if not known or detail is None:
        return {"h": 1, "known": 0, "count": 0, "size": 0, "direction": [0, 0, 0], "name": "H1"}
    return {"h": 1, "known": 1, "count": int(detail["count_code"]), "size": int(detail["size_rep_mm"]),
            "direction": [int(v) for v in detail["direction_zyx"]], "name": "detail"}


def prompts(request, cfg):
    """(image text, label text) of a request; the detail suffix names count, size bin and RAS direction."""
    p = cfg["prompts"]
    tail = p["tail"][int(request["h"])]
    texts = []
    for kind in ("image", "label"):
        text = p["stem"].format(kind=kind) + tail
        if request.get("known"):
            count = p["count"][str(int(request["count"]))]
            size = p["size"][str(int(request["size"]))]
            code = RC.direction_code(request["direction"])
            if code == "0":
                text += f", {count}, {size}, {p['direction']['0']}"
            else:
                text += p["detail_join"].format(count=count, size=size, direction=p["direction"][code])
        texts.append(text)
    return tuple(texts)


def prior(k0, f, frame_record, latent_shape, request, cfg):
    """Column 26: ``b8_condition._wall`` on K0 (sigma 4 mm, angular 2) when detail with a direction is given, else 0.

    Never training_request (which reads K_obs); zero outside F by construction (the wall is built on F points)."""
    shape = tuple(int(s) for s in latent_shape)
    direction = np.asarray(request.get("direction", [0, 0, 0]), float)
    if not request.get("known") or not direction.any():
        return torch.zeros(shape, dtype=torch.float32)
    from ..b8_condition import _wall

    CM.require(np.asarray(k0, bool).any(), "The wall prior needs a non-empty K0")
    c = cfg["condition"]
    field = _wall(np.asarray(k0, bool), np.asarray(f, bool), frame_record, shape, direction,
                  {"wall_sigma_mm": float(c["wall_sigma_mm"]), "angular_concentration": float(c["angular_concentration"])})
    CM.require(tuple(field.shape) == shape and torch.isfinite(field).all(), "Invalid wall prior")
    return field.float()


def static_columns(z_b, z_pre, maps, prior_field, request):
    """Columns 12-33 of one person for all slices: [22, Z, h, w] (clean z_B, z_PRE, 6 maps, prior, 7 constants)."""
    z = z_b.shape[1:]
    CM.require(z_b.shape == z_pre.shape == (4, *z) and maps.shape == (6, *z) and prior_field.shape == tuple(z),
               "Condition grids differ")
    const = constants(request)[:, None, None, None].expand(7, *z)
    return torch.cat([z_b, z_pre, maps, prior_field[None], const]).float()


def g_of(maps):
    """g = cells with at least one F voxel (column 24 of the layout = maps[4])."""
    return maps[F_MAP] > 0


def rows(state_img, state_lab, z, static):
    """The two 34-column rows at slice z from 3D states [4, Z, h, w] (edge slices repeat): [2, 34, h, w].

    Row 0 = MRI stream, row 1 = label stream; neighbours come from the SAME stream."""
    depth = state_img.shape[1]
    lo, hi = max(z - 1, 0), min(z + 1, depth - 1)
    out = []
    for state in (state_img, state_lab):
        out.append(torch.cat([state[:, z], state[:, lo], state[:, hi], static[:, z]]))
    return torch.stack(out)
