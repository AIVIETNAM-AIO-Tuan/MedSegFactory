"""R2 inputs and targets (card EXP044 §3.1, §3.2, §3.5).

PRE only (``build_inputs``): P = scaffold.scaffold_image(PRE, pre_label, A, spacing, pieces=None)[0] (fill = the 10th
percentile of PRE > 0 inside A, original ramp), then P = PRE outside U. beta = 1 on K0, max(0, 1 - d(K0)/3 mm) in
U \\ K0, 0 outside U (d = Euclidean distance in mm on the verified 1 mm frame). Model input = the four channels
[P, K0, A, beta]. Tiles = the EXP022 tile origins of the PRE geometry (16x48x48, stride 8x24x24) that touch U.

POST derived (``build_targets``, training and scoring only): support, the exclusion X = ID3 ∪ {d(ID3) <= 2 mm} built
from all ID3 voxels (also those outside U), the loss domain U ∩ support ∩ {beta > 0} \\ X and clean U = U ∩ support
\\ X. The model never receives a target or label tensor; the exclusion never changes inputs, beta, tiles or outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..r12 import common as CM

TILE = (16, 48, 48)
CHANNELS = ("P", "K0", "A", "beta")


def spacing_of(affine):
    a = np.asarray(affine, float)
    CM.require(a.shape == (4, 4) and np.allclose(a[:3, :3], np.eye(3), atol=1e-6, rtol=0),
               "R2 needs the verified RAS 1 mm frame (identity rotation)")
    return (1.0, 1.0, 1.0)


def beta_map(k0, u, spacing=(1.0, 1.0, 1.0), width_mm=3.0):
    k0, u = np.asarray(k0, bool), np.asarray(u, bool)
    CM.require(not (k0 & ~u).any(), "K0 must lie inside U")
    if not k0.any():
        return np.zeros(k0.shape, np.float32)
    d = ndimage.distance_transform_edt(~k0, sampling=spacing)
    beta = np.where(k0, 1.0, np.maximum(0.0, 1.0 - d / float(width_mm)))
    return np.where(u, beta, 0.0).astype(np.float32)


def fill_image(pre, pre_label, a, u, spacing=(1.0, 1.0, 1.0)):
    """(P, mu): the pinned C1 scaffold with P forced to PRE outside U."""
    from ..scaffold import scaffold_image

    pre = np.asarray(pre, np.float32)
    p, _, mu = scaffold_image(pre, pre_label, a, spacing, pieces=None)
    return np.where(np.asarray(u, bool), p, pre).astype(np.float32), float(mu)


def tile_slices(origin, tile=TILE):
    return tuple(slice(int(o), int(o) + int(n)) for o, n in zip(origin, tile))


def kept_tiles(tiles, u, tile=TILE):
    """Indices (in EXP022 order) of the tiles that touch U; every tile must lie inside the grid."""
    u = np.asarray(u, bool)
    keep = []
    for i, origin in enumerate(np.asarray(tiles, np.int64)):
        CM.require(all(0 <= o and o + n <= s for o, n, s in zip(origin, tile, u.shape)), "A tile leaves the grid")
        if u[tile_slices(origin, tile)].any():
            keep.append(i)
    return np.asarray(keep, np.int64)


def coverage(tiles, shape, tile=TILE):
    """Number of kept tiles over each voxel (int32)."""
    out = np.zeros(shape, np.int32)
    for origin in np.asarray(tiles, np.int64):
        out[tile_slices(origin, tile)] += 1
    return out


@dataclass(frozen=True)
class CaseInputs:
    """PRE-only arrays of one person on the full PRE grid (ZYX, RAS 1 mm)."""

    alias: str
    pre: np.ndarray = field(repr=False)
    P: np.ndarray = field(repr=False)
    beta: np.ndarray = field(repr=False)
    K0: np.ndarray = field(repr=False)
    A: np.ndarray = field(repr=False)
    U: np.ndarray = field(repr=False)
    F: np.ndarray = field(repr=False)
    affine: np.ndarray = field(repr=False)
    tiles: np.ndarray = field(repr=False)       # kept origins (absolute, EXP022 order)
    mu: float = 0.0
    lock: str = ""
    tiles_all: int = 0

    def stack(self, box=None):
        """[4, Z, Y, X] float32 = [P, K0, A, beta], optionally cut to ``box`` (three slices)."""
        sl = tuple(box) if box is not None else (slice(None),) * 3
        return np.stack([self.P[sl], self.K0[sl].astype(np.float32), self.A[sl].astype(np.float32),
                         self.beta[sl]]).astype(np.float32, copy=False)

    def hashes(self):
        return {k: CM.array_sha256(getattr(self, k)) for k in ("pre", "P", "beta", "K0", "A", "U", "F", "affine",
                                                               "tiles")}

    def arrays(self):
        return {"pre": self.pre, "P": self.P, "beta": self.beta, "K0": self.K0, "A": self.A, "U": self.U, "F": self.F,
                "affine": self.affine, "tiles": self.tiles, "mu": np.float64(self.mu), "lock": np.asarray(self.lock),
                "tiles_all": np.int64(self.tiles_all), "alias": np.asarray(self.alias)}


def build_inputs(item, cfg_inputs):
    """CaseInputs of one r12.data.PreItem (no POST byte is read)."""
    from ..scaffold import FILL_QUANTILE

    spacing = spacing_of(item.affine)
    CM.require(tuple(cfg_inputs["spacing_mm"]) == spacing, "Spacing differs from the lock")
    CM.require(float(FILL_QUANTILE) == float(cfg_inputs["fill_quantile"]), "The pinned fill quantile differs")
    pre, u, k0, a = item.pre, item.U, item.K0, item.A
    p, mu = fill_image(pre, item.pre_label, a, u, spacing)
    beta = beta_map(k0, u, spacing, cfg_inputs["beta_mm"])
    keep = kept_tiles(item.tiles, u, tuple(cfg_inputs["tile"]))
    tiles = item.tiles[keep] if len(keep) else np.zeros((0, 3), np.int64)
    out = CaseInputs(alias=item.alias, pre=pre, P=p, beta=beta, K0=k0, A=a, U=u, F=item.F, affine=item.affine,
                     tiles=np.asarray(tiles, np.int64), mu=mu, lock=item.lock, tiles_all=len(item.tiles))
    check_inputs(out, tuple(cfg_inputs["tile"]), float(cfg_inputs["hann_floor"]))
    return out


def check_inputs(x, tile=TILE, floor=0.05):
    CM.require(np.array_equal(x.P[~x.U], x.pre[~x.U]), f"{x.alias}: P differs from PRE outside U")
    CM.require(not (x.beta[~x.U] != 0).any() and np.all(x.beta[x.K0] == 1), f"{x.alias}: beta outside U or K0")
    CM.require(np.isfinite(x.P).all() and np.isfinite(x.beta).all(), f"{x.alias}: non-finite input")
    CM.require(len(x.tiles) > 0, f"{x.alias}: no EXP022 tile touches U")
    cov = coverage(x.tiles, x.U.shape, tile)
    CM.require(not (x.U & (cov == 0)).any(), f"{x.alias}: a U voxel has no positive merge weight")
    return True


def from_arrays(arrays):
    a = arrays
    return CaseInputs(alias=str(a["alias"].item()), pre=a["pre"], P=a["P"], beta=a["beta"], K0=a["K0"].astype(bool),
                      A=a["A"].astype(bool), U=a["U"].astype(bool), F=a["F"].astype(bool), affine=a["affine"],
                      tiles=a["tiles"].astype(np.int64), mu=float(a["mu"]), lock=str(a["lock"].item()),
                      tiles_all=int(a["tiles_all"]))


# ------------------------------------------------------------------------------------------- targets ----

def exclusion(expert, mm=2.0, spacing=(1.0, 1.0, 1.0)):
    """ID3 ∪ {voxels within ``mm`` of ID3}, from every ID3 voxel of the volume (also outside U)."""
    id3 = np.asarray(expert) == 3
    if not id3.any():
        return np.zeros(id3.shape, bool)
    return ndimage.distance_transform_edt(~id3, sampling=spacing) <= float(mm) + 1e-9


@dataclass(frozen=True)
class CaseTargets:
    """POST-derived arrays of one person (training targets and scoring references only)."""

    alias: str
    post: np.ndarray = field(repr=False)
    support: np.ndarray = field(repr=False)
    expert: np.ndarray = field(repr=False)
    W: np.ndarray = field(repr=False)
    excl: np.ndarray = field(repr=False)
    loss_mask: np.ndarray = field(repr=False)
    clean_u: np.ndarray = field(repr=False)
    h: int = 0

    def arrays(self):
        return {"post": self.post, "support": self.support, "expert": self.expert, "W": self.W, "excl": self.excl,
                "loss_mask": self.loss_mask, "clean_u": self.clean_u, "h": np.int64(self.h),
                "alias": np.asarray(self.alias)}

    def record(self, x):
        return {"alias": self.alias, "h": int(self.h), "loss_voxels": int(self.loss_mask.sum()),
                "clean_u": int(self.clean_u.sum()), "U": int(x.U.sum()),
                "U_support": int((x.U & self.support).sum()), "excluded_in_U": int((x.U & self.excl).sum()),
                "beta_zero_in_U": int((x.U & (x.beta <= 0)).sum()),
                "supervised_share_of_U": float(self.loss_mask.sum() / max(int(x.U.sum()), 1)),
                "tiles_with_target": int(sum(bool(self.loss_mask[tile_slices(o)].any()) for o in x.tiles)),
                "tiles": len(x.tiles)}


def build_targets(x, target, cfg_loss):
    """CaseTargets from the r12 TargetBuilder output of the same alias."""
    CM.require(target.alias == x.alias, f"Target {target.alias} is not {x.alias}")
    spacing = spacing_of(x.affine)
    excl = exclusion(target.expert, cfg_loss["exclude_id3_mm"], spacing)
    support = np.asarray(target.support, bool)
    loss_mask = x.U & support & (x.beta > 0) & ~excl
    clean_u = x.U & support & ~excl
    return CaseTargets(alias=x.alias, post=np.asarray(target.post, np.float32), support=support,
                       expert=np.asarray(target.expert, np.uint8), W=np.asarray(target.W, bool), excl=excl,
                       loss_mask=loss_mask, clean_u=clean_u, h=int(target.h))


def targets_from_arrays(arrays):
    a = arrays
    return CaseTargets(alias=str(a["alias"].item()), post=a["post"], support=a["support"].astype(bool),
                       expert=a["expert"].astype(np.uint8), W=a["W"].astype(bool), excl=a["excl"].astype(bool),
                       loss_mask=a["loss_mask"].astype(bool), clean_u=a["clean_u"].astype(bool), h=int(a["h"]))
