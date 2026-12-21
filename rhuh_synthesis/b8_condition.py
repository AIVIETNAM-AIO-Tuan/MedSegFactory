"""EXP039 B8 scenario conditioning for the paired 14-channel B7 rows.

Only training_request reads the TRAIN reference. At generation the two
scenarios share the same PRE geometry. The spatial cue is a diffuse wall
preference, never an rET contour or a replacement for the generated label.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage
from torch import nn

DEFAULTS = {
    "scenario_count": 1,
    "scenario_diameter_mm": 5.0,
    "scenario_direction_zyx": [0, 0, 1],
    "diameter_scale_mm": 5.0,
    "wall_sigma_mm": 4.0,
    "angular_concentration": 2.0,
    "film_limit": 0.25,
}


def _settings(cfg):
    return cfg.get("condition", cfg)


def _geometry(k, f, frame, shape):
    """Keep the TRAIN24 1 mm grid and the HR codec's exact 1x3x3 pooling."""
    k, f = np.asarray(k, bool), np.asarray(f, bool)
    size = tuple(frame["shape_zyx"])
    if (k.ndim != 3 or k.shape != f.shape or k.shape != tuple(frame["source_shape_zyx"])
            or frame["axes"] != "Z,Y,X" or tuple(frame["spacing_mm"]) != (1, 1, 1)):
        raise ValueError("B8 needs the locked TRAIN24 1 mm ZYX source grid")
    if len(size) != 3 or (size[0], (size[1] + 2) // 3, (size[2] + 2) // 3) != tuple(shape):
        raise ValueError("B8 latent shape differs from the HR grid")
    if not f.any():
        raise ValueError("B8 requires a nonempty edit region")
    return k, f


def _wall(k, f, frame, shape, direction, cfg):
    """Smooth radial and angular weights on the source grid, pooled like bridge._hr_maps."""
    points = np.argwhere(f)
    model = points - np.asarray(frame["origin_zyx"])
    size = np.asarray(frame["shape_zyx"])
    if (model < 0).any() or (model >= size).any():
        raise ValueError("F leaves the B8 model grid")
    # Restrict the distance transform to a box containing all of F and K.
    # The wall comes exclusively from the coarse K, even during training.
    box = ndimage.find_objects((k | f).astype(np.uint8))[0]
    region = k[box]
    surface = region & ~ndimage.binary_erosion(region)
    distance = ndimage.distance_transform_edt(~surface)
    d = distance[tuple((points - np.array([s.start for s in box])).T)]
    offsets = points - np.argwhere(k).mean(axis=0)
    cosine = (offsets @ direction) / np.maximum(np.linalg.norm(offsets, axis=1), 1e-8)
    angular = cfg["angular_concentration"] * (cosine - 1) if direction.any() else 0
    weights = np.exp(-0.5 * (d / cfg["wall_sigma_mm"]) ** 2 + angular)
    # Scatter into padded triplets, averaging over all nine voxels including
    # zeros outside F. Axial indices remain one-to-one. No source resampling.
    model[:, 1:] = (model[:, 1:] + (-size[1:] % 3) // 2) // 3
    index = np.ravel_multi_index(model.T, shape)
    pooled = np.bincount(index, weights=weights / 9, minlength=math.prod(shape))
    return torch.from_numpy(pooled.reshape(shape).astype(np.float32))


def _request(k, f, frame, shape, count, diameter, direction, cfg, kind):
    h = int(count > 0)
    prior = torch.zeros(tuple(shape), dtype=torch.float32)
    if h and k.any():
        prior = _wall(k, f, frame, shape, direction, cfg)
    # Saturating, dimensionless values with no training-cohort statistics.
    vector = torch.tensor([h, count / (count + 1), diameter / (diameter + cfg["diameter_scale_mm"]),
                           *direction], dtype=torch.float32)
    description = (f"{kind} h={h}, pieces={count}, largest equivalent diameter={diameter:.2f} mm, "
                   f"direction ZYX={direction.tolist()}")
    if h and not k.any():
        description += ", empty K, global attributes only"
    return {"h": h, "vector": vector, "prior": prior, "description": description}


def training_request(ref, shape, cfg):
    """Summarize a load_reference TRAIN oracle in Omega. Never pass its ID3 map to the model.

    Count 26-connected components. Use the largest one's equivalent-sphere
    diameter and dominant signed axis relative to the coarse K centroid.
    Ties follow ZYX scan order. A central component gives no preferred axis.
    """
    k, f = _geometry(ref["K_obs"], ref["F"], ref["frame"], shape)
    label, valid = np.asarray(ref["label"]), np.asarray(ref["valid"], bool)
    if label.shape != f.shape or valid.shape != f.shape:
        raise ValueError("TRAIN label or validity grid differs from F")
    positive = label == 3
    inside = positive & f & valid
    if bool(ref["positive"]) != bool(positive.any()) or bool(inside.any()) != bool(positive.any()):
        raise ValueError("TRAIN h disagrees with ID3 presence in Omega")
    count, diameter = 0, 0.0
    direction = np.zeros(3, dtype=int)
    if inside.any():
        box = ndimage.find_objects(inside.astype(np.uint8))[0]
        components, count = ndimage.label(inside[box], structure=np.ones((3, 3, 3), bool))
        sizes = np.bincount(components.ravel())[1:]
        largest = int(sizes.argmax())
        diameter = (6 * int(sizes[largest]) / math.pi) ** (1 / 3)
        if k.any():
            center = np.argwhere(components == largest + 1).mean(axis=0) + [s.start for s in box]
            delta = center - np.argwhere(k).mean(axis=0)
            axis = int(np.abs(delta).argmax())
            direction[axis] = np.sign(delta[axis])
    return _request(k, f, ref["frame"], shape, count, diameter, direction, _settings(cfg), "TRAIN oracle")


def scenario_request(case, h, cfg):
    """PRE-only load_pre view. The positive request is fixed for every person and seed."""
    if case.get("track") != "pre24" or h not in (0, 1) or case["h"] != h:
        raise ValueError("Expected a pre24 case with the declared scenario h")
    cfg = _settings(cfg)
    src, frame = case["source"], case["meta"]["frame"]
    shape = tuple(case["condition"].shape[1:])
    k, f = _geometry(src["K0"], src["F"], frame, shape)
    if not k.any():
        raise ValueError("Missing PRE K0")
    count = cfg["scenario_count"]
    diameter = cfg["scenario_diameter_mm"]
    direction = np.asarray(cfg["scenario_direction_zyx"])
    if (not isinstance(count, int) or count < 1 or not 0 < diameter < math.inf or direction.shape != (3,)
            or not np.isin(direction, (-1, 0, 1)).all() or np.count_nonzero(direction) != 1):
        raise ValueError("Invalid B8 positive scenario")
    return _request(k, f, frame, shape, h * count, h * diameter, h * direction, cfg, "PRE K0")


class Conditioned(nn.Module):
    """Bounded zero-initialized FiLM of the PRE latent channels on both streams.

    Install one request per case, reused over that case's DDIM steps. It is
    not part of the state dict. set_request(None) clears it. Rows retain the
    original noisy latent, PRE labels, K, F and alpha, with no in-place edits.
    """

    def __init__(self, base, cfg):
        super().__init__()
        self.base = base
        self.limit = float(_settings(cfg)["film_limit"])
        if not 0 < self.limit < 1:
            raise ValueError("B8 film_limit must lie in (0, 1)")
        device = next(base.parameters(), torch.empty(0)).device
        self.film = nn.Parameter(torch.zeros(2, 12, 7, device=device, dtype=torch.float32))
        self._request = None

    def set_request(self, req):
        self._request = None
        if req is None:
            return
        v, p = req["vector"], req["prior"]
        if (v.shape != (6,) or p.ndim != 3 or not torch.isfinite(v).all() or not torch.isfinite(p).all()
                or req["h"] not in (0, 1) or v[0] != req["h"] or p.min() < 0 or p.max() > 1
                or (req["h"] == 0 and (v.any() or p.any()))):
            raise ValueError("Invalid B8 request")
        self._request = (v.detach().clone(), p.detach().clone())

    def forward(self, rows, t, context):
        if self._request is None:
            raise RuntimeError("Set a B8 request before each case")
        vector, prior = self._request
        if (rows.ndim != 5 or rows.shape[0] not in (2, 4) or rows.shape[1] != 14
                or prior.shape != rows.shape[2:] or t.shape[0] != rows.shape[0] or context.shape[0] != rows.shape[0]):
            raise ValueError("Expected paired B7 rows [2 or 4,14,D,H,W] aligned to the B8 prior")
        x = torch.cat((vector.new_ones(1), vector)).to(self.film)
        weights = (self.film * x).sum(dim=-1)
        coeff = self.limit * torch.tanh(weights / self.limit)
        # CFG packing is [image+, image-empty, label+, label-empty].
        coeff = coeff.repeat_interleave(rows.shape[0] // 2, dim=0).to(rows)
        scale, shift, spatial = coeff[:, :, None, None, None].chunk(3, dim=1)
        pre = rows[:, 4:8] * (1 + scale) + shift + spatial * prior.to(rows)
        conditioned = torch.cat((rows[:, :4], pre, rows[:, 8:]), dim=1)
        return self.base(conditioned, t, context)
